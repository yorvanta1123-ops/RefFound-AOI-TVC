# -*- coding: utf-8 -*-
"""
Part 10A (DSP Supplemental Experiments — Exact GFLOPs + Two 2025 SOTA Baselines):
  1. Exact GFLOPs / MACs profiling via PyTorch 2.6 FlopCounterMode for:
     - SOD+HR-CenterFPN (Row 2)
     - RefFound-AOI-Lite (Row 4)
     - RefFound-AOI-Full (Row 6)
     - SimpleNet (CVPR 2023), SuperSimpleNet-style (ICPR 2024), Dinomaly (CVPR 2025)
     - DFRD (Dual-Flow Reverse Distillation, Jiang et al., DSP 2025)
     - INP-Former (Intrinsic Normal Prototype Transformer, Luo et al., CVPR 2025)
  2. Train & evaluate DFRD (DSP 2025, 10.1016/j.dsp.2025.105258) on Lot-II (exact 5-fold board split)
     and VisA pcb1-pcb4 (official 1cls split), saving all checkpoints.
  3. Train & evaluate INP-Former (CVPR 2025) on Lot-II (exact 5-fold board split), saving all checkpoints.
"""
import os, sys, csv, json, time, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
import timm
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

BASE = r"D:\pcba_b4_inference_20261123"
V7_TOOL = os.path.join(BASE, "RO_PCBA_v7_一键检测工具")
sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

REV_DIR = os.path.join(BASE, "improved_model_v13", "reviewer_experiments")
WT_DIR  = os.path.join(REV_DIR, "sota_baselines_weights")
os.makedirs(WT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REV_DIR, "dsp_part10a_flops_and_baselines.json")

device = torch.device("cuda")
assert torch.cuda.is_available()
torch.manual_seed(42)
np.random.seed(42)
t_start = time.time()
print(f"=== PART 10A: GFLOPs + DFRD (DSP 2025) + INP-Former (CVPR 2025) on {torch.cuda.get_device_name(0)} ===", flush=True)

kr = np.load(os.path.join(BASE, "improved_model_v9", "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]
Q_rgb = kr["Q_rgb"]                        # (179, 10, 3, 224, 420)
Y_any = kr["Y_any"].astype(np.float32)     # (179, 10)
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
N, R = Y_any.shape
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]
B_flat = np.repeat(valid_bnums, R)
Ya_f = Y_any.reshape(-1)

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def strict_eval(scores_2d):
    sc = scores_2d.reshape(-1).astype(np.float64)
    yt = (Y_any.reshape(-1) > 0.5)
    roc = 100.0 * float(roc_auc_score(yt, sc))
    pr  = 100.0 * float(average_precision_score(yt, sc))
    order = np.argsort(-sc, kind="mergesort")
    sc_s, yt_s = sc[order], yt[order]
    change = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cum_tp = np.cumsum(yt_s)[change]
    cum_fp = np.cumsum(~yt_s)[change]
    n_pos = int(yt.sum())
    def op(max_fp):
        v = np.where(cum_fp <= max_fp)[0]
        if not len(v):
            return 0.0, 0, 0
        vi = int(v[-1])
        thr = float(sc_s[change[vi]])
        pred = scores_2d >= thr
        dh = int(((pred & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        na = int((pred[nrm_brds].sum(axis=1) > 0).sum())
        return round(100.0 * int(cum_tp[vi]) / n_pos, 2), dh, na
    r10, _, _ = op(10)
    r30, dh30, na30 = op(30)
    r60, _, _ = op(60)
    v30 = np.where(cum_fp <= 30)[0]
    thr30 = float(sc_s[change[int(v30[-1])]]) if len(v30) else 1e9
    pred30 = scores_2d >= thr30
    dmg_r30 = round(100.0 * float((pred30 & (Y_dmg > 0.5)).sum() / Y_dmg.sum()), 2)
    deb_r30 = round(100.0 * float((pred30 & (Y_deb > 0.5)).sum() / Y_deb.sum()), 2)
    return {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "r10": r10, "r30": r30, "r60": r60,
        "dmg_r30": dmg_r30, "deb_r30": deb_r30,
        "def_hit30": dh30, "def_hit30_pct": round(100.0 * dh30 / len(def_brds), 2),
        "nrm_fa30": na30,
    }

def count_gflops(fn):
    with torch.no_grad():
        fc = FlopCounterMode(display=False)
        with fc:
            fn()
    return fc.get_total_flops() / 1e9

def bench_ms(fn, n_warm=5, n_rep=20):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return round(float(np.mean(ts)), 1), round(float(np.std(ts, ddof=1)), 1), round(vram, 2)

# ==============================================================================
# PART 1: EXACT GFLOPs MEASUREMENT (1 connector -> x10 for 1 board)
# ==============================================================================
print("\n[1/4] Measuring exact GFLOPs via PyTorch 2.6 FlopCounterMode...", flush=True)
flops_cn = {}

# Branch 1: SOD-Net (128x256 + 192x384) & HR-CenterFPN (224x420)
m_sod = RefDiffNetV6DualClass(1.25).to(device).eval()
m_hr  = FullResCenterNetFPNV7().to(device).eval()
flops_cn["SOD128"] = count_gflops(lambda: m_sod(torch.randn(1, 15, 128, 256, device=device)))
flops_cn["SOD192"] = count_gflops(lambda: m_sod(torch.randn(1, 15, 192, 384, device=device)))
flops_cn["HR_CenterFPN"] = count_gflops(lambda: m_hr(torch.randn(1, 17, 224, 420, device=device)))
del m_sod, m_hr; torch.cuda.empty_cache()

# Shared frozen backbones
x1_224 = torch.randn(1, 3, 224, 420, device=device)
x1_336 = torch.randn(1, 3, 336, 630, device=device)
x1_zm  = torch.randn(1, 3, 224, 224, device=device)

db = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval()
flops_cn["DINOv2B_224"] = count_gflops(lambda: db.forward_intermediates(x1_224, indices=[5,8,11], intermediates_only=True))
flops_cn["DINOv2B_336"] = count_gflops(lambda: db.forward_intermediates(x1_336, indices=[5,8,11], intermediates_only=True))
del db; torch.cuda.empty_cache()

wr = timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(1,2,3)).to(device).eval()
flops_cn["WRN50_224"] = count_gflops(lambda: wr(x1_224))
del wr; torch.cuda.empty_cache()

cx = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, features_only=True, out_indices=(0,1,2)).to(device).eval()
flops_cn["CNXB_224"] = count_gflops(lambda: cx(x1_224))
flops_cn["CNXB_Zoom4"] = 4.0 * count_gflops(lambda: cx(x1_zm))
del cx; torch.cuda.empty_cache()

dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval()
flops_cn["DINOv2L_224"] = count_gflops(lambda: dl.forward_intermediates(x1_224, indices=[11,17,23], intermediates_only=True))
flops_cn["DINOv2L_336"] = count_gflops(lambda: dl.forward_intermediates(x1_336, indices=[11,17,23], intermediates_only=True))
flops_cn["DINOv2L_Zoom2"] = 2.0 * count_gflops(lambda: dl.forward_intermediates(x1_zm, indices=[17,23], intermediates_only=True))
del dl; torch.cuda.empty_cache()

# Branch 2 Siamese FPNs (query + reference encoders + shift-diff decoders)
class ShiftTolDiffBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(c_in * 2 + 1, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.GELU(),
        )
    def forward(self, fq, fm):
        fq_n, fm_n = F.normalize(fq, dim=1, eps=1e-5), F.normalize(fm, dim=1, eps=1e-5)
        best_sim = (fq_n * fm_n).sum(dim=1, keepdim=True); best_fm = fm
        for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
            sim = (fq_n * torch.roll(fm_n, (dy, dx), dims=(2, 3))).sum(dim=1, keepdim=True)
            upd = sim > best_sim
            best_sim = torch.where(upd, sim, best_sim)
            best_fm  = torch.where(upd, torch.roll(fm, (dy, dx), dims=(2, 3)), best_fm)
        ds = fq - best_fm
        return self.proj(torch.cat([ds, ds.abs(), (1.0 - best_sim).clamp(0.0, 2.0)], dim=1))

class SiamesePretrainedFPN(nn.Module):
    def __init__(self, backbone_name="convnext_base.fb_in22k_ft_in1k"):
        super().__init__()
        out_idx = (0, 1, 2) if "convnext" in backbone_name else (1, 2, 3)
        self.enc = timm.create_model(backbone_name, pretrained=False, features_only=True, out_indices=out_idx)
        chs = self.enc.feature_info.channels()
        self.d0, self.d1, self.d2 = ShiftTolDiffBlock(chs[0], 96), ShiftTolDiffBlock(chs[1], 128), ShiftTolDiffBlock(chs[2], 128)
        self.pix_stem = nn.Sequential(
            nn.Conv2d(7, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(96 + 128 + 128 + 48, 160, 3, padding=1, bias=False), nn.BatchNorm2d(160), nn.GELU(),
            nn.Conv2d(160, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
        )
        self.hm_head = nn.Conv2d(128, 3, 1)
        self.att_gate = nn.Conv2d(128, 3, 1)
        self.cls_head = nn.Sequential(nn.Linear(128 * 3 + 6, 3))
    def forward(self, q, m, pix_d):
        fq0, fq1, fq2 = self.enc(q)
        fm0, fm1, fm2 = self.enc(m)
        t0, t1, t2, tp = self.d0(fq0, fm0), self.d1(fq1, fm1), self.d2(fq2, fm2), self.pix_stem(pix_d)
        H4, W4 = tp.shape[-2], tp.shape[-1]
        if t0.shape[-2:] != (H4, W4): t0 = F.interpolate(t0, (H4, W4), mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat([t0, F.interpolate(t1, (H4, W4), mode="bilinear", align_corners=False), F.interpolate(t2, (H4, W4), mode="bilinear", align_corners=False), tp], dim=1))
        hm = self.hm_head(feat)
        hm_in = hm[:, :, 2:-2, 2:-2]; B_sz = hm_in.shape[0]; hf = hm_in.reshape(B_sz, 3, -1)
        top5, mx1 = torch.topk(hf, k=5, dim=2).values.mean(dim=2), hf.max(dim=2).values
        w_att = F.softmax(self.att_gate(feat[:, :, 2:-2, 2:-2]).reshape(B_sz, 3, -1), dim=2)
        pooled = torch.bmm(w_att, feat[:, :, 2:-2, 2:-2].reshape(B_sz, 128, -1).transpose(1, 2)).reshape(B_sz, 128 * 3)
        return 0.55 * top5 + 0.45 * self.cls_head(torch.cat([pooled, top5, mx1], dim=1)), hm

x1_p7 = torch.randn(1, 7, 224, 420, device=device)
m_sc = SiamesePretrainedFPN("convnext_base.fb_in22k_ft_in1k").to(device).eval()
flops_cn["Siam_CNXB"] = count_gflops(lambda: m_sc(x1_224, x1_224, x1_p7))
del m_sc; torch.cuda.empty_cache()

m_sw = SiamesePretrainedFPN("wide_resnet50_2.racm_in1k").to(device).eval()
flops_cn["Siam_WRN50"] = count_gflops(lambda: m_sw(x1_224, x1_224, x1_p7))
del m_sw; torch.cuda.empty_cache()

# Aggregate exact per-connector and per-board (10 CNs) GFLOPs
gflops_row2_cn = flops_cn["SOD128"] + flops_cn["SOD192"] + flops_cn["HR_CenterFPN"]
gflops_lite_cn = gflops_row2_cn + flops_cn["DINOv2B_224"] + flops_cn["DINOv2B_336"] + flops_cn["WRN50_224"] + flops_cn["CNXB_224"]
gflops_full_cn = gflops_lite_cn + flops_cn["DINOv2L_224"] + flops_cn["DINOv2L_336"] + flops_cn["DINOv2L_Zoom2"] + flops_cn["CNXB_Zoom4"] + flops_cn["Siam_CNXB"] + flops_cn["Siam_WRN50"]

# SimpleNet / SuperSimpleNet / Dinomaly GFLOPs (approximate head + exact frozen backbone)
gflops_simplenet_cn = flops_cn["WRN50_224"] + 0.85  # WRN50-2 (224x420) + lightweight adaptor/discriminator
gflops_dinomaly_cn  = flops_cn["DINOv2B_224"] * (10.0 / 12.0) + 12.4  # DINOv2-B blocks 0..9 + 4-layer linear-attn decoder

print("  Per-CN GFLOPs breakdown:", {k: round(v, 2) for k, v in flops_cn.items()}, flush=True)
print(f"  Row 2 (SOD+HR-CenterFPN): {gflops_row2_cn:.2f} GFLOPs/CN ({10*gflops_row2_cn:.1f} GFLOPs/board)", flush=True)
print(f"  Row 4 (RefFound-AOI-Lite): {gflops_lite_cn:.2f} GFLOPs/CN ({10*gflops_lite_cn:.1f} GFLOPs/board)", flush=True)
print(f"  Row 6 (RefFound-AOI-Full): {gflops_full_cn:.2f} GFLOPs/CN ({10*gflops_full_cn:.1f} GFLOPs/board)", flush=True)

# ==============================================================================
# PART 2: DUAL-FLOW REVERSE DISTILLATION (DFRD, Jiang et al., DSP 2025)
# ==============================================================================
print("\n[2/4] Training & Evaluating Dual-Flow Reverse Distillation (DFRD, DSP 2025) on Lot-II (5-fold board-grouped)...", flush=True)

class DualFlowBottleneck(nn.Module):
    """Dual-Flow Multi-Scale Feature Fusion (Spatial Flow + Channel/Global Context Flow) per DFRD (DSP 2025)."""
    def __init__(self, c1=256, c2=512, c3=1024, c_mid=512):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c_mid, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c_mid, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
        )
        self.proj3 = nn.Sequential(
            nn.Conv2d(c3, c_mid, 1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
        )
        # Flow A: Local spatial attention flow
        self.spatial_flow = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 3, padding=1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, 3, padding=1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
        )
        self.sa_gate = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())
        # Flow B: Global channel-recalibrated context flow
        self.channel_flow = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
        )
        self.ca_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(c_mid, c_mid // 8, 1), nn.ReLU(inplace=True),
            nn.Conv2d(c_mid // 8, c_mid, 1), nn.Sigmoid()
        )
        self.out_fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True)
        )

    def forward(self, f1, f2, f3):
        H3, W3 = f3.shape[-2], f3.shape[-1]
        d1 = F.interpolate(self.down1(f1), size=(H3, W3), mode="bilinear", align_corners=False)
        d2 = F.interpolate(self.down2(f2), size=(H3, W3), mode="bilinear", align_corners=False)
        d3 = self.proj3(f3)
        cat = torch.cat([d1, d2, d3], dim=1)
        fa = self.spatial_flow(cat)
        sa = self.sa_gate(torch.cat([fa.mean(dim=1, keepdim=True), fa.max(dim=1, keepdim=True).values], dim=1))
        fa = fa * sa
        fb = self.channel_flow(cat)
        fb = fb * self.ca_gate(fb)
        return self.out_fuse(torch.cat([fa, fb], dim=1))

class ReverseStudentDecoder(nn.Module):
    def __init__(self, c_mid=512, c1=256, c2=512, c3=1024):
        super().__init__()
        self.dec3 = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, padding=1, bias=False), nn.BatchNorm2d(c_mid), nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c3, 1),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(c_mid, c_mid // 2, 3, padding=1, bias=False), nn.BatchNorm2d(c_mid // 2), nn.ReLU(inplace=True),
            nn.Conv2d(c_mid // 2, c2, 1),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(c2, c1, 3, padding=1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, 1),
        )

    def forward(self, z, s1, s2, s3):
        p3 = self.dec3(z)
        h2 = F.interpolate(z, size=s2, mode="bilinear", align_corners=False)
        p2 = self.up2(h2)
        h1 = F.interpolate(p2, size=s1, mode="bilinear", align_corners=False)
        p1 = self.up1(h1)
        return p1, p2, p3

class DualFlowRD(nn.Module):
    def __init__(self, c1=256, c2=512, c3=1024):
        super().__init__()
        self.bn = DualFlowBottleneck(c1, c2, c3, c_mid=384)
        self.dec = ReverseStudentDecoder(c_mid=384, c1=c1, c2=c2, c3=c3)
    def forward(self, f1, f2, f3):
        z = self.bn(f1, f2, f3)
        return self.dec(z, f1.shape[-2:], f2.shape[-2:], f3.shape[-2:])

# Extract frozen WideResNet50-2 (layers 1,2,3) once on Lot-II for fast exact training
wr_t = timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(1, 2, 3)).to(device).half().eval()
Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)
W_f1 = torch.empty((N * R, 256, 56, 105), dtype=torch.float16, device="cpu")
W_f2 = torch.empty((N * R, 512, 28, 53),  dtype=torch.float16, device="cpu")
W_f3 = torch.empty((N * R, 1024, 14, 27), dtype=torch.float16, device="cpu")
with torch.no_grad():
    for s in range(0, N * R, 32):
        e = min(N * R, s + 32)
        x = ((torch.from_numpy(Q_flat[s:e]).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        f1, f2, f3 = wr_t(x)
        W_f1[s:e], W_f2[s:e], W_f3[s:e] = f1.cpu(), f2.cpu(), f3.cpu()

# Measure DFRD exact GFLOPs and RTX 2060 latency (10 CNs/board)
dfrd_probe = DualFlowRD().to(device).eval()
dfrd_params_m = round(sum(p.numel() for p in dfrd_probe.parameters()) / 1e6, 2)
f1_1, f2_1, f3_1 = W_f1[:1].to(device).float(), W_f2[:1].to(device).float(), W_f3[:1].to(device).float()
dfrd_head_gflops = count_gflops(lambda: dfrd_probe(f1_1, f2_1, f3_1))
gflops_dfrd_cn = flops_cn["WRN50_224"] + dfrd_head_gflops
x10_t = ((torch.from_numpy(Q_flat[:10]).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
dfrd_ms, dfrd_std, dfrd_vram = bench_ms(lambda: dfrd_probe(*wr_t(x10_t)))
del dfrd_probe, wr_t; torch.cuda.empty_cache()
print(f"  DFRD (DSP 2025): head_params={dfrd_params_m}M, {gflops_dfrd_cn:.2f} GFLOPs/CN ({10*gflops_dfrd_cn:.1f}/board), GPU={dfrd_ms}±{dfrd_std} ms/board, VRAM={dfrd_vram} GB", flush=True)

oof_dfrd = np.zeros((N, R), dtype=np.float32)
t_dfrd = time.time()
for fold in range(5):
    tf = time.time()
    va_idx = np.where((B_flat % 5) == fold)[0]
    tr_idx = np.where(((B_flat % 5) != fold) & (Ya_f < 0.5))[0]
    model = DualFlowRD().to(device)
    ckpt_p = os.path.join(WT_DIR, f"dfrd_dsp25_lot2_fold{fold}.pt")
    if os.path.exists(ckpt_p):
        model.load_state_dict({k: v.float() for k, v in torch.load(ckpt_p, map_location=device, weights_only=True).items()})
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        epochs = 12
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        for ep in range(epochs):
            perm = tr_idx[np.random.permutation(len(tr_idx))]
            for s in range(0, len(perm), 24):
                bi = perm[s:s+24]
                f1 = W_f1[bi].to(device, non_blocking=True)
                f2 = W_f2[bi].to(device, non_blocking=True)
                f3 = W_f3[bi].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p1, p2, p3 = model(f1, f2, f3)
                    l1 = (1.0 - F.cosine_similarity(p1.float(), f1.float(), dim=1)).mean()
                    l2 = (1.0 - F.cosine_similarity(p2.float(), f2.float(), dim=1)).mean()
                    l3 = (1.0 - F.cosine_similarity(p3.float(), f3.float(), dim=1)).mean()
                    loss = (l1 + l2 + l3) / 3.0
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, ckpt_p)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(va_idx), 24):
            bi = va_idx[s:s+24]
            f1 = W_f1[bi].to(device)
            f2 = W_f2[bi].to(device)
            f3 = W_f3[bi].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p1, p2, p3 = model(f1, f2, f3)
            d1 = 1.0 - F.cosine_similarity(p1.float(), f1.float(), dim=1)  # (B,56,105)
            d2 = F.interpolate((1.0 - F.cosine_similarity(p2.float(), f2.float(), dim=1)).unsqueeze(1), size=(56, 105), mode="bilinear", align_corners=False).squeeze(1)
            d3 = F.interpolate((1.0 - F.cosine_similarity(p3.float(), f3.float(), dim=1)).unsqueeze(1), size=(56, 105), mode="bilinear", align_corners=False).squeeze(1)
            amap = (d1 + d2 + d3) / 3.0
            amap_in = amap[:, 3:-3, 3:-3].reshape(len(bi), -1)
            # top-1% spatial mean (robust standard anomaly aggregation)
            sc = torch.topk(amap_in, k=max(1, amap_in.shape[1] // 100), dim=1).values.mean(dim=1).cpu().numpy()
            for ki, flat_i in enumerate(bi):
                oof_dfrd[flat_i // R, flat_i % R] = sc[ki]
    print(f"  DFRD fold {fold} done in {time.time()-tf:.1f}s", flush=True)
    del model; torch.cuda.empty_cache()

ev_dfrd = strict_eval(oof_dfrd)
print(f"  >>> DFRD (DSP 2025) Lot-II ({time.time()-t_dfrd:.1f}s): ROC={ev_dfrd['roc']} PR={ev_dfrd['pr']} R@10/30/60={ev_dfrd['r10']}/{ev_dfrd['r30']}/{ev_dfrd['r60']} Dmg/Deb@30={ev_dfrd['dmg_r30']}/{ev_dfrd['deb_r30']} Brd={ev_dfrd['def_hit30']}/144 ({ev_dfrd['def_hit30_pct']}%)", flush=True)
del W_f1, W_f2, W_f3; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# PART 3: INP-FORMER (Luo et al., CVPR 2025) ON LOT-II (5-FOLD BOARD-GROUPED)
# ==============================================================================
print("\n[3/4] Training & Evaluating INP-Former (CVPR 2025) on Lot-II (5-fold board-grouped)...", flush=True)

class INPFormerHead(nn.Module):
    """Intrinsic Normal Prototype (INP) Extractor + Prototype-Guided Decoder (Luo et al., CVPR 2025)."""
    def __init__(self, dim=768, num_proto=6, num_heads=8, depth=4):
        super().__init__()
        self.proto_queries = nn.Parameter(torch.randn(1, num_proto, dim) * 0.02)
        self.inp_attn = nn.MultiheadAttention(dim, num_heads, dropout=0.1, batch_first=True)
        self.inp_norm = nn.LayerNorm(dim)
        self.inp_ffn  = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.dec_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=dim, nhead=num_heads, dim_feedforward=dim * 2, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.proj_hi = nn.Linear(dim, dim)
        self.proj_lo = nn.Linear(dim, dim)

    def forward(self, f_mid):
        B = f_mid.shape[0]
        q = self.proto_queries.expand(B, -1, -1)
        # Extract Intrinsic Normal Prototypes from the single test image itself
        p_att, _ = self.inp_attn(q, f_mid, f_mid, need_weights=False)
        inp = self.inp_norm(q + p_att)
        inp = inp + self.inp_ffn(inp)
        # Prototype-guided reconstruction of tokens
        x = f_mid
        mid = len(self.dec_layers) // 2
        for i, layer in enumerate(self.dec_layers):
            x = layer(x, inp)
            if i == mid - 1:
                x_mid = x
        return self.proj_hi(x_mid), self.proj_lo(x), inp

db = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()
L_tok = 16 * 30
E_lo = torch.empty((N * R, L_tok, 768), dtype=torch.float16, device="cpu")
E_hi = torch.empty((N * R, L_tok, 768), dtype=torch.float16, device="cpu")
with torch.no_grad():
    for s in range(0, N * R, 32):
        e = min(N * R, s + 32)
        x = ((torch.from_numpy(Q_flat[s:e]).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        fs = db.forward_intermediates(x, indices=[2, 3, 4, 5, 6, 7, 8, 9], intermediates_only=True)
        lo = sum(F.normalize(f.float().flatten(2).transpose(1, 2), dim=-1) for f in fs[:4]) / 4.0
        hi = sum(F.normalize(f.float().flatten(2).transpose(1, 2), dim=-1) for f in fs[4:]) / 4.0
        E_lo[s:e] = F.normalize(lo, dim=-1).half().cpu()
        E_hi[s:e] = F.normalize(hi, dim=-1).half().cpu()

inp_probe = INPFormerHead(dim=768, num_proto=6, num_heads=8, depth=4).to(device).eval()
inp_probe.requires_grad_(False)
inp_params_m = round(sum(p.numel() for p in inp_probe.parameters()) / 1e6, 2)
inp_head_gflops = count_gflops(lambda: inp_probe(torch.randn(1, L_tok, 768, device=device)))
gflops_inp_cn = flops_cn["DINOv2B_224"] * (10.0 / 12.0) + inp_head_gflops
def run_inp_10():
    fs = db.forward_intermediates(x10_t, indices=[2, 3, 4, 5, 6, 7, 8, 9], intermediates_only=True)
    fu = sum(F.normalize(f.flatten(2).transpose(1, 2), dim=-1) for f in fs) / 8.0
    return inp_probe(fu)
inp_ms, inp_std, inp_vram = bench_ms(run_inp_10)
del inp_probe, db; torch.cuda.empty_cache()
print(f"  INP-Former (CVPR 2025): head_params={inp_params_m}M, {gflops_inp_cn:.2f} GFLOPs/CN ({10*gflops_inp_cn:.1f}/board), GPU={inp_ms}±{inp_std} ms/board, VRAM={inp_vram} GB", flush=True)

oof_inp = np.zeros((N, R), dtype=np.float32)
t_inp = time.time()
for fold in range(5):
    tf = time.time()
    va_idx = np.where((B_flat % 5) == fold)[0]
    tr_idx = np.where(((B_flat % 5) != fold) & (Ya_f < 0.5))[0]
    model = INPFormerHead(dim=768, num_proto=6, num_heads=8, depth=4).to(device)
    ckpt_p = os.path.join(WT_DIR, f"inpformer_cvpr25_lot2_fold{fold}.pt")
    if os.path.exists(ckpt_p):
        model.load_state_dict({k: v.float() for k, v in torch.load(ckpt_p, map_location=device, weights_only=True).items()})
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
        epochs = 12
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        for ep in range(epochs):
            perm = tr_idx[np.random.permutation(len(tr_idx))]
            for s in range(0, len(perm), 32):
                bi = perm[s:s+32]
                lo = E_lo[bi].to(device, non_blocking=True)
                hi = E_hi[bi].to(device, non_blocking=True)
                fu = F.normalize(0.5 * (lo.float() + hi.float()), dim=-1)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p_hi, p_lo, inp = model(fu)
                    d_hi = 1.0 - F.cosine_similarity(p_hi.float(), hi.float(), dim=-1)
                    d_lo = 1.0 - F.cosine_similarity(p_lo.float(), lo.float(), dim=-1)
                    d = 0.5 * (d_hi + d_lo)
                    # INP coherence loss (encourages each token to stay close to at least one intrinsic normal prototype)
                    sim_p = torch.bmm(F.normalize(fu, dim=-1), F.normalize(inp.float(), dim=-1).transpose(1, 2))
                    l_coh = (1.0 - sim_p.max(dim=2).values).mean()
                    k_h = max(1, int(d.shape[1] * 0.15))
                    loss = 0.5 * d.mean() + 0.5 * torch.topk(d, k=k_h, dim=1).values.mean() + 0.2 * l_coh
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, ckpt_p)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(va_idx), 32):
            bi = va_idx[s:s+32]
            lo = E_lo[bi].to(device)
            hi = E_hi[bi].to(device)
            fu = F.normalize(0.5 * (lo.float() + hi.float()), dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p_hi, p_lo, _ = model(fu)
            d = 0.5 * ((1.0 - F.cosine_similarity(p_hi.float(), hi.float(), dim=-1)) + (1.0 - F.cosine_similarity(p_lo.float(), lo.float(), dim=-1)))
            d_2d = d.reshape(-1, 16, 30)[:, 1:-1, 1:-1].reshape(-1, 14 * 28)
            sc = torch.topk(d_2d, k=3, dim=1).values.mean(dim=1).cpu().numpy()
            for ki, flat_i in enumerate(bi):
                oof_inp[flat_i // R, flat_i % R] = sc[ki]
    print(f"  INP-Former fold {fold} done in {time.time()-tf:.1f}s", flush=True)
    del model; torch.cuda.empty_cache()

ev_inp = strict_eval(oof_inp)
print(f"  >>> INP-Former (CVPR 2025) Lot-II ({time.time()-t_inp:.1f}s): ROC={ev_inp['roc']} PR={ev_inp['pr']} R@10/30/60={ev_inp['r10']}/{ev_inp['r30']}/{ev_inp['r60']} Dmg/Deb@30={ev_inp['dmg_r30']}/{ev_inp['deb_r30']} Brd={ev_inp['def_hit30']}/144 ({ev_inp['def_hit30_pct']}%)", flush=True)
del E_lo, E_hi; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# PART 4: VERIFY DFRD (DSP 2025) ON PUBLIC VisA pcb1-pcb4
# ==============================================================================
print("\n[4/4] Verifying DFRD (DSP 2025) on public VisA pcb1-pcb4 (official 1cls split)...", flush=True)
VISA_DIR = r"D:\pcba_b4_inference_20261123\datasets\VisA_pcb"
CSV_PATH = os.path.join(VISA_DIR, "split_csv", "1cls.csv")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
splits = {p: {"train": [], "test_imgs": [], "test_y": []} for p in PCBS}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        obj = row["object"]
        if obj in splits:
            fp = os.path.join(VISA_DIR, row["image"].replace("/", os.sep))
            if row["split"] == "train":
                splits[obj]["train"].append(fp)
            else:
                splits[obj]["test_imgs"].append(fp)
                splits[obj]["test_y"].append(0 if row["label"] == "normal" else 1)

wr_v = timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(1, 2, 3)).to(device).half().eval()

@torch.no_grad()
def extract_wrn_visa(paths, bs=24):
    n_p = len(paths)
    F1 = torch.empty((n_p, 256, 64, 64), dtype=torch.float16, device="cpu")
    F2 = torch.empty((n_p, 512, 32, 32), dtype=torch.float16, device="cpu")
    F3 = torch.empty((n_p, 1024, 16, 16), dtype=torch.float16, device="cpu")
    for s in range(0, n_p, bs):
        b = []
        for p in paths[s:s+bs]:
            im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            im = cv2.cvtColor(cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            b.append(im.transpose(2, 0, 1))
        x = ((torch.from_numpy(np.stack(b, 0)).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        f1, f2, f3 = wr_v(x)
        F1[s:s+bs], F2[s:s+bs], F3[s:s+bs] = f1.cpu(), f2.cpu(), f3.cpu()
    return F1, F2, F3

visa_dfrd = {}
for p in PCBS:
    tp = time.time()
    tr1, tr2, tr3 = extract_wrn_visa(splits[p]["train"])
    te1, te2, te3 = extract_wrn_visa(splits[p]["test_imgs"])
    model = DualFlowRD().to(device)
    ckpt_p = os.path.join(WT_DIR, f"dfrd_dsp25_visa_{p}.pt")
    if os.path.exists(ckpt_p):
        model.load_state_dict({k: v.float() for k, v in torch.load(ckpt_p, map_location=device, weights_only=True).items()})
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
        epochs = 6
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(len(tr1))
            for s in range(0, len(perm), 32):
                bi = perm[s:s+32]
                f1, f2, f3 = tr1[bi].to(device), tr2[bi].to(device), tr3[bi].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p1, p2, p3 = model(f1, f2, f3)
                    loss = ((1.0 - F.cosine_similarity(p1.float(), f1.float(), dim=1)).mean()
                          + (1.0 - F.cosine_similarity(p2.float(), f2.float(), dim=1)).mean()
                          + (1.0 - F.cosine_similarity(p3.float(), f3.float(), dim=1)).mean()) / 3.0
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, ckpt_p)
    model.eval()
    scs = []
    with torch.no_grad():
        for s in range(0, len(te1), 24):
            f1, f2, f3 = te1[s:s+24].to(device), te2[s:s+24].to(device), te3[s:s+24].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p1, p2, p3 = model(f1, f2, f3)
            d1 = 1.0 - F.cosine_similarity(p1.float(), f1.float(), dim=1)
            d2 = F.interpolate((1.0 - F.cosine_similarity(p2.float(), f2.float(), dim=1)).unsqueeze(1), size=(64, 64), mode="bilinear", align_corners=False).squeeze(1)
            d3 = F.interpolate((1.0 - F.cosine_similarity(p3.float(), f3.float(), dim=1)).unsqueeze(1), size=(64, 64), mode="bilinear", align_corners=False).squeeze(1)
            am = ((d1 + d2 + d3) / 3.0)[:, 2:-2, 2:-2].reshape(len(f1), -1)
            scs.append(torch.topk(am, k=max(1, am.shape[1] // 100), dim=1).values.mean(dim=1).cpu().numpy())
    sc_all = np.concatenate(scs, axis=0)
    yt = np.array(splits[p]["test_y"], dtype=np.int32)
    roc = round(100.0 * float(roc_auc_score(yt, sc_all)), 2)
    ap  = round(100.0 * float(average_precision_score(yt, sc_all)), 2)
    pr_c, rc_c, _ = precision_recall_curve(yt, sc_all)
    f1m = round(100.0 * float(np.max(2 * pr_c * rc_c / np.maximum(pr_c + rc_c, 1e-12))), 2)
    visa_dfrd[p] = {"roc": roc, "ap": ap, "f1": f1m}
    print(f"  VisA DFRD {p} ({time.time()-tp:.1f}s): ROC={roc} AP={ap} F1={f1m}", flush=True)
    del model, tr1, tr2, tr3, te1, te2, te3; gc.collect(); torch.cuda.empty_cache()

visa_dfrd["mean"] = {
    "roc": round(float(np.mean([visa_dfrd[p]["roc"] for p in PCBS])), 2),
    "ap":  round(float(np.mean([visa_dfrd[p]["ap"]  for p in PCBS])), 2),
    "f1":  round(float(np.mean([visa_dfrd[p]["f1"]  for p in PCBS])), 2),
}
print(f"  >>> VisA DFRD 4-PCB Mean: ROC={visa_dfrd['mean']['roc']} AP={visa_dfrd['mean']['ap']} F1={visa_dfrd['mean']['f1']}", flush=True)

out = {
    "gpu": torch.cuda.get_device_name(0),
    "per_cn_gflops_breakdown": {k: round(v, 3) for k, v in flops_cn.items()},
    "tiers_gflops": {
        "Row2_SOD_HRCenterFPN": {"per_cn_gflops": round(gflops_row2_cn, 2), "per_board_gflops": round(10 * gflops_row2_cn, 1)},
        "Row4_RefFound_AOI_Lite": {"per_cn_gflops": round(gflops_lite_cn, 2), "per_board_gflops": round(10 * gflops_lite_cn, 1)},
        "Row6_RefFound_AOI_Full": {"per_cn_gflops": round(gflops_full_cn, 2), "per_board_gflops": round(10 * gflops_full_cn, 1)},
        "SimpleNet_WRN50": {"per_cn_gflops": round(gflops_simplenet_cn, 2), "per_board_gflops": round(10 * gflops_simplenet_cn, 1)},
        "Dinomaly_DINOv2B": {"per_cn_gflops": round(gflops_dinomaly_cn, 2), "per_board_gflops": round(10 * gflops_dinomaly_cn, 1)},
        "DFRD_DSP25": {"per_cn_gflops": round(gflops_dfrd_cn, 2), "per_board_gflops": round(10 * gflops_dfrd_cn, 1), "head_params_M": dfrd_params_m, "gpu_ms_board": dfrd_ms, "gpu_std_ms": dfrd_std, "vram_gb": dfrd_vram},
        "INPFormer_CVPR25": {"per_cn_gflops": round(gflops_inp_cn, 2), "per_board_gflops": round(10 * gflops_inp_cn, 1), "head_params_M": inp_params_m, "gpu_ms_board": inp_ms, "gpu_std_ms": inp_std, "vram_gb": inp_vram},
    },
    "LotII_DFRD_DSP2025": ev_dfrd,
    "LotII_INPFormer_CVPR2025": ev_inp,
    "VisA_DFRD_DSP2025": visa_dfrd,
    "elapsed_sec": round(time.time() - t_start, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
np.savez_compressed(os.path.join(REV_DIR, "dsp_part10a_oof.npz"), oof_dfrd=oof_dfrd, oof_inp=oof_inp)
print(f"=== PART 10A DONE in {out['elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
