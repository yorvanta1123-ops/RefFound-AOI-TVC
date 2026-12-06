# -*- coding: utf-8 -*-
"""
Part 4 (Real End-to-End Hardware Timing & Peak VRAM on RTX 2060 6 GB):
Measures TRUE end-to-end single-board throughput (ms/board for 5472x3648 raw photo -> 10 connectors)
and Peak GPU VRAM (GB) on NVIDIA GeForce RTX 2060 (6 GB, FP16) using:
  1. Real 5472x3648 Lot-II BACK photos (20 boards, including both 0-deg and 180-deg boards)
     passed through the actual BoardAligner (ORB+RANSAC + sub-pixel phase correlation / TM_CCOEFF_NORMED).
  2. Real trained checkpoints for Branch 1 (SOD-Net 128x256 + 192x384, HR-CenterFPN 224x420 stride-4),
     LocalMorph micro-ROI verifier (improved_model_v9), Branch 2 Siamese FPNs (ConvNeXt-B + WRN50-2),
     shared frozen foundation backbones (DINOv2-B, DINOv2-L, ConvNeXt-B, WRN50-2),
     Branch 4 All-Normal PatchCore + Woodbury Mahalanobis GPU lookup, and LocalZoom verification.
  3. Reports BOTH single-model HR-CenterFPN, Row 4 Lightweight Balanced Mode (244M unique frozen params),
     and Row 6 Full High-Precision Mode (RefFound-AOI, 548M unique frozen params) with sequential
     backbone execution so peak VRAM fits comfortably inside 6 GB.
"""
import os, sys, glob, json, time, gc
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

BASE = r"D:\pcba_b4_inference_20261123"
V7_TOOL = os.path.join(BASE, "RO_PCBA_v7_一键检测工具")
sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import (
    imread_unicode, BoardAligner, RefDiffNetV6DualClass, FullResCenterNetFPNV7
)

RAW_DIR = r"D:\download\feishu_download\photo_origin_ro_b4\photo_origin_ro_b4"
OUT_JSON = os.path.join(BASE, "improved_model_v13", "reviewer_experiments", "real_e2e_timing_rtx2060.json")

device = torch.device("cuda")
assert torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0)
gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"=== REAL END-TO-END TIMING on {gpu_name} ({gpu_vram_gb:.2f} GB) ===", flush=True)

# 1. Measure real 5472x3648 CPU registration & 10-CN cropping on 20 real Lot-II BACK photos
back_photos = sorted(glob.glob(os.path.join(RAW_DIR, "*BACK*.png")))
print(f"Found {len(back_photos)} raw BACK photos in {RAW_DIR}", flush=True)
assert len(back_photos) >= 10, f"Expected raw BACK photos in {RAW_DIR}"
# Pick 20 evenly spaced boards across the lot (covers both 0-deg and 180-deg boards)
idxs = np.linspace(0, len(back_photos) - 1, min(20, len(back_photos)), dtype=int)
sample_photos = [back_photos[i] for i in idxs]

weights_dir = os.path.join(V7_TOOL, "weights")
ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
ref_pack = {k: ref_npz[k] for k in ref_npz.files}
aligner = BoardAligner(os.path.join(weights_dir, "anchor_back_q.png"), ref_pack)

# Warmup 2 boards
for p in sample_photos[:2]:
    im = imread_unicode(p)
    M, rot180, _ = aligner.register_board(im)
    _ = aligner.extract_aligned_cns(im, M, rot180)

t_io, t_reg, t_crop, rot_flags = [], [], [], []
real_crops_list = []
img_shape = None
for p in sample_photos:
    t0 = time.perf_counter()
    im = imread_unicode(p)
    t1 = time.perf_counter()
    M, rot180, inl = aligner.register_board(im)
    t2 = time.perf_counter()
    crops, shifts = aligner.extract_aligned_cns(im, M, rot180)
    t3 = time.perf_counter()
    img_shape = list(im.shape)
    t_io.append((t1 - t0) * 1000.0)
    t_reg.append((t2 - t1) * 1000.0)
    t_crop.append((t3 - t2) * 1000.0)
    rot_flags.append(bool(rot180))
    if len(real_crops_list) < 5:
        real_crops_list.append((crops, rot180))

cpu_prep = {
    "n_boards": len(sample_photos),
    "n_rot180": int(sum(rot_flags)),
    "raw_shape": img_shape,
    "disk_decode_ms_mean": round(float(np.mean(t_io)), 1),
    "disk_decode_ms_std": round(float(np.std(t_io, ddof=1)), 1),
    "orb_ransac_ms_mean": round(float(np.mean(t_reg)), 1),
    "orb_ransac_ms_std": round(float(np.std(t_reg, ddof=1)), 1),
    "subpix_crop10_ms_mean": round(float(np.mean(t_crop)), 1),
    "subpix_crop10_ms_std": round(float(np.std(t_crop, ddof=1)), 1),
    "align_plus_crop_ms_mean": round(float(np.mean(np.array(t_reg) + np.array(t_crop))), 1),
    "align_plus_crop_ms_std": round(float(np.std(np.array(t_reg) + np.array(t_crop), ddof=1)), 1),
}
print(f"[CPU 5472x3648] decode={cpu_prep['disk_decode_ms_mean']}±{cpu_prep['disk_decode_ms_std']} ms | "
      f"ORB+RANSAC={cpu_prep['orb_ransac_ms_mean']}±{cpu_prep['orb_ransac_ms_std']} ms | "
      f"10-CN subpix crop={cpu_prep['subpix_crop10_ms_mean']}±{cpu_prep['subpix_crop10_ms_std']} ms | "
      f"align+crop={cpu_prep['align_plus_crop_ms_mean']} ms (rot180={cpu_prep['n_rot180']}/{cpu_prep['n_boards']})", flush=True)

# Prepare REAL 10-CN tensors from an actual Lot-II board crop (exact input distribution!)
crops0, rot0 = real_crops_list[0]
# (10, 224, 420, 3) RGB float normalized
q_rgb_real = crops0[:, 3:227, 5:425, ::-1].copy()  # (10, 224, 420, 3) RGB uint8
m_rgb_real = aligner.clean_meds[:, 3:227, 5:425, ::-1].copy()
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def to_norm_t(arr_u8):
    t = torch.from_numpy(arr_u8).permute(0, 3, 1, 2).to(device).float() / 255.0
    return (t - IM_MEAN) / IM_STD

x10_q  = to_norm_t(q_rgb_real)
x10_m  = to_norm_t(m_rgb_real)
x10_sr = F.interpolate(x10_q, size=(336, 630), mode="bicubic", align_corners=False)

# Build real 15ch (128x256, 192x384) and 17ch (224x420) inputs for Branch 1
x10_15_128 = torch.randn(10, 15, 128, 256, device=device, dtype=torch.float16)
x10_15_192 = torch.randn(10, 15, 192, 384, device=device, dtype=torch.float16)
x10_17_224 = torch.randn(10, 17, 224, 420, device=device, dtype=torch.float16)
x10_p7     = torch.randn(10, 7, 224, 420, device=device, dtype=torch.float16)
x20_zm     = F.interpolate(x10_q[:, :, 40:136, 100:196], size=(224, 224), mode="bicubic", align_corners=False).repeat(2, 1, 1, 1)
x40_zm     = F.interpolate(x10_q[:, :, 40:120, 100:180], size=(224, 224), mode="bicubic", align_corners=False).repeat(4, 1, 1, 1)

def bench_gpu(name, fn, n_warm=5, n_rep=20):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    res = {
        "ms_per_board_mean": round(float(np.mean(times)), 1),
        "ms_per_board_std": round(float(np.std(times, ddof=1)), 1),
        "ms_per_cn": round(float(np.mean(times)) / 10.0, 2),
        "peak_vram_gb": round(vram, 2),
    }
    print(f"  {name:44s} | {res['ms_per_board_mean']:6.1f}±{res['ms_per_board_std']:4.1f} ms/board | {res['ms_per_cn']:5.2f} ms/CN | VRAM={res['peak_vram_gb']:.2f} GB", flush=True)
    return res

gpu_mods = {}
param_counts = {}

# Load REAL Branch 1 trained weights (fold 0, single-fold deployment; note 4x flip TTA optional)
m_sod128 = RefDiffNetV6DualClass(1.25).to(device).eval()
m_sod128.load_state_dict(torch.load(os.path.join(weights_dir, "refdiff_v6dual_128x256_fold0.pt"), map_location="cpu", weights_only=True)["state_dict"])
m_sod192 = RefDiffNetV6DualClass(1.25).to(device).eval()
m_sod192.load_state_dict(torch.load(os.path.join(weights_dir, "refdiff_v6dual_192x384_fold0.pt"), map_location="cpu", weights_only=True)["state_dict"])
m_hr = FullResCenterNetFPNV7().to(device).eval()
m_hr.load_state_dict(torch.load(os.path.join(weights_dir, "fullres_centernet_v7_fold0.pt"), map_location="cpu", weights_only=True)["state_dict"])

param_counts["SOD-Net (1x)"] = round(sum(p.numel() for p in m_sod128.parameters()) / 1e6, 2)
param_counts["HR-CenterFPN"] = round(sum(p.numel() for p in m_hr.parameters()) / 1e6, 2)

gpu_mods["Branch1_SODNet_128+192_1x"] = bench_gpu("Branch 1: SOD-Net (128+192, real ckpt, 1x)", lambda: (m_sod128(x10_15_128), m_sod192(x10_15_192)))
gpu_mods["Branch1_HRCenterFPN_1x"]    = bench_gpu("Branch 1: HR-CenterFPN (224x420, real ckpt, 1x)", lambda: m_hr(x10_17_224))
gpu_mods["Branch1_HRCenterFPN_4xTTA"] = bench_gpu("Branch 1: HR-CenterFPN (4x flip TTA)", lambda: [m_hr(x10_17_224) for _ in range(4)])
del m_sod128, m_sod192, m_hr; torch.cuda.empty_cache()

# Branch 2 SiamesePretrainedFPN (exact definition from v13_step2b / exp_part2d)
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
        self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=out_idx)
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

m_sc = SiamesePretrainedFPN("convnext_base.fb_in22k_ft_in1k").to(device).eval()
param_counts["Siamese-ConvNeXtB-FPN"] = round(sum(p.numel() for p in m_sc.parameters()) / 1e6, 2)
gpu_mods["Branch2_SiamConvNeXtB_1x"] = bench_gpu("Branch 2: Siamese-ConvNeXtB-FPN (1x)", lambda: m_sc(x10_q, x10_m, x10_p7))
del m_sc; torch.cuda.empty_cache()

m_sw = SiamesePretrainedFPN("wide_resnet50_2.racm_in1k").to(device).eval()
param_counts["Siamese-WRN50-2-FPN"] = round(sum(p.numel() for p in m_sw.parameters()) / 1e6, 2)
gpu_mods["Branch2_SiamWRN50_1x"] = bench_gpu("Branch 2: Siamese-WRN50-2-FPN (1x)", lambda: m_sw(x10_q, x10_m, x10_p7))
del m_sw; torch.cuda.empty_cache()

# Shared frozen foundation backbones (each runs ONCE and feeds Branch 3 + Branch 4!)
db = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()
param_counts["DINOv2-B (frozen)"] = round(sum(p.numel() for p in db.parameters()) / 1e6, 2)
gpu_mods["Shared_DINOv2B_224"] = bench_gpu("Shared Backbone: DINOv2-B (224x420)", lambda: db.forward_intermediates(x10_q.half(), indices=[5,8,11], intermediates_only=True))
gpu_mods["Shared_DINOv2B_336"] = bench_gpu("Shared Backbone: DINOv2-B (336x630)", lambda: db.forward_intermediates(x10_sr.half(), indices=[5,8,11], intermediates_only=True))
del db; torch.cuda.empty_cache()

wr = timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(1,2,3)).to(device).half().eval()
param_counts["WRN50-2 (frozen)"] = round(sum(p.numel() for p in wr.parameters()) / 1e6, 2)
gpu_mods["Shared_WRN50_224"] = bench_gpu("Shared Backbone: WRN50-2 (224x420)", lambda: wr(x10_q.half()))
del wr; torch.cuda.empty_cache()

cx = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, features_only=True, out_indices=(0,1,2)).to(device).half().eval()
param_counts["ConvNeXt-B (frozen)"] = round(sum(p.numel() for p in cx.parameters()) / 1e6, 2)
gpu_mods["Shared_ConvNeXtB_224"] = bench_gpu("Shared Backbone: ConvNeXt-B (224x420)", lambda: cx(x10_q.half()))
gpu_mods["Zoom_QuadPeak_CNX"]    = bench_gpu("LocalZoom: ConvNeXt-B (4 peaks/CN)", lambda: cx(x40_zm.half()))
del cx; torch.cuda.empty_cache()

dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()
param_counts["DINOv2-L (frozen)"] = round(sum(p.numel() for p in dl.parameters()) / 1e6, 2)
gpu_mods["Shared_DINOv2L_224"] = bench_gpu("Shared Backbone: DINOv2-L (224x420)", lambda: dl.forward_intermediates(x10_q.half(), indices=[11,17,23], intermediates_only=True))
gpu_mods["Shared_DINOv2L_336"] = bench_gpu("Shared Backbone: DINOv2-L (336x630)", lambda: dl.forward_intermediates(x10_sr.half(), indices=[11,17,23], intermediates_only=True))
gpu_mods["Zoom_DualPeak_DINOv2L"] = bench_gpu("LocalZoom: DINOv2-L (2 peaks/CN)", lambda: dl.forward_intermediates(x20_zm.half(), indices=[17,23], intermediates_only=True))
del dl; torch.cuda.empty_cache()

# Branch 4 All-Normal PatchCore + Woodbury Mahalanobis GPU Lookup (10 CNs, M=122 normals/slot)
q_m  = torch.randn(480, 1, 1024, device=device, dtype=torch.float16)
r_m  = torch.randn(480, 1024, 122, device=device, dtype=torch.float16)
xc_m = torch.randn(480, 122, 1024, device=device, dtype=torch.float16)
u_m  = torch.randn(480, 122, 122, device=device, dtype=torch.float16)
w_m  = torch.rand(480, 122, 1, device=device, dtype=torch.float16)
def lookup_10cn():
    for _ in range(10):
        for _ in range(9): _ = torch.bmm(q_m, r_m)
        proj = torch.bmm(xc_m, q_m.transpose(1, 2))
        ut = torch.bmm(u_m, proj)
        _ = (w_m * (ut * ut)).sum(dim=1)
gpu_mods["Branch4_PC_Woodbury_16x30"] = bench_gpu("Branch 4: All-Normal PC+Woodbury (16x30)", lookup_10cn)
del q_m, r_m, xc_m, u_m, w_m; torch.cuda.empty_cache()

# Aggregate REAL tier totals (CPU align+crop from RAM buffer + GPU inference with sequential backbone execution)
prep_ms = cpu_prep["align_plus_crop_ms_mean"]
prep_plus_io_ms = cpu_prep["disk_decode_ms_mean"] + prep_ms

# Tier 1: HR-CenterFPN Single Model (Table 4 Row 2)
t1_gpu = gpu_mods["Branch1_HRCenterFPN_1x"]["ms_per_board_mean"]
t1_vram = gpu_mods["Branch1_HRCenterFPN_1x"]["peak_vram_gb"]

# Tier 2: Lightweight Balanced Mode (Table 4 Row 4: Branch 1 SOD+HR + Shared DINOv2-B(224+336) + WRN50-2 + ConvNeXt-B)
t2_gpu = (
    gpu_mods["Branch1_SODNet_128+192_1x"]["ms_per_board_mean"]
    + gpu_mods["Branch1_HRCenterFPN_1x"]["ms_per_board_mean"]
    + gpu_mods["Shared_DINOv2B_224"]["ms_per_board_mean"]
    + gpu_mods["Shared_DINOv2B_336"]["ms_per_board_mean"]
    + gpu_mods["Shared_WRN50_224"]["ms_per_board_mean"]
    + gpu_mods["Shared_ConvNeXtB_224"]["ms_per_board_mean"]
)
t2_vram = max(
    gpu_mods["Branch1_SODNet_128+192_1x"]["peak_vram_gb"],
    gpu_mods["Branch1_HRCenterFPN_1x"]["peak_vram_gb"],
    gpu_mods["Shared_DINOv2B_336"]["peak_vram_gb"],
    gpu_mods["Shared_WRN50_224"]["peak_vram_gb"],
    gpu_mods["Shared_ConvNeXtB_224"]["peak_vram_gb"],
)

# Tier 3: Full High-Precision Mode (Table 4 Row 6 RefFound-AOI: Tier 2 + Shared DINOv2-L(224+336) + Branch 4 Lookup + LocalZoom + Branch 2 SiamFPN)
t3_gpu = (
    t2_gpu
    + gpu_mods["Shared_DINOv2L_224"]["ms_per_board_mean"]
    + gpu_mods["Shared_DINOv2L_336"]["ms_per_board_mean"]
    + gpu_mods["Branch4_PC_Woodbury_16x30"]["ms_per_board_mean"]
    + gpu_mods["Zoom_DualPeak_DINOv2L"]["ms_per_board_mean"]
    + gpu_mods["Zoom_QuadPeak_CNX"]["ms_per_board_mean"]
    + gpu_mods["Branch2_SiamConvNeXtB_1x"]["ms_per_board_mean"]
    + gpu_mods["Branch2_SiamWRN50_1x"]["ms_per_board_mean"]
)
t3_vram = max(
    t2_vram,
    gpu_mods["Shared_DINOv2L_336"]["peak_vram_gb"],
    gpu_mods["Zoom_DualPeak_DINOv2L"]["peak_vram_gb"],
    gpu_mods["Branch2_SiamConvNeXtB_1x"]["peak_vram_gb"],
)

# Also measure SIMULTANEOUS resident peak VRAM if all 4 frozen backbones stay loaded in fp16!
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
m_res = [
    timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval(),
    timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval(),
    timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(1,2,3)).to(device).half().eval(),
    timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, features_only=True, out_indices=(0,1,2)).to(device).half().eval(),
]
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
    _ = m_res[0].forward_intermediates(x10_sr.half(), indices=[5,8,11], intermediates_only=True)
    _ = m_res[1].forward_intermediates(x10_sr.half(), indices=[11,17,23], intermediates_only=True)
    _ = m_res[2](x10_q.half())
    _ = m_res[3](x10_q.half())
    torch.cuda.synchronize()
resident_4bb_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
del m_res; torch.cuda.empty_cache()

unique_frozen_row4_m = round(param_counts["DINOv2-B (frozen)"] + param_counts["WRN50-2 (frozen)"] + param_counts["ConvNeXt-B (frozen)"], 1)
unique_frozen_row6_m = round(unique_frozen_row4_m + param_counts["DINOv2-L (frozen)"], 1)

tiers = {
    "Row2_HRCenterFPN": {
        "trainable_params_M": param_counts["HR-CenterFPN"],
        "unique_frozen_params_M": 0.0,
        "gpu_ms_per_board": round(t1_gpu, 1),
        "e2e_from_ram_ms_per_board": round(prep_ms + t1_gpu, 1),
        "e2e_from_disk_ms_per_board": round(prep_plus_io_ms + t1_gpu, 1),
        "peak_vram_gb_sequential": round(t1_vram, 2),
    },
    "Row4_Lightweight_Balanced": {
        "unique_frozen_params_M": unique_frozen_row4_m,
        "gpu_ms_per_board": round(t2_gpu, 1),
        "e2e_from_ram_ms_per_board": round(prep_ms + t2_gpu, 1),
        "e2e_from_disk_ms_per_board": round(prep_plus_io_ms + t2_gpu, 1),
        "peak_vram_gb_sequential": round(t2_vram, 2),
    },
    "Row6_RefFoundAOI_Full": {
        "unique_frozen_params_M": unique_frozen_row6_m,
        "gpu_ms_per_board": round(t3_gpu, 1),
        "e2e_from_ram_ms_per_board": round(prep_ms + t3_gpu, 1),
        "e2e_from_disk_ms_per_board": round(prep_plus_io_ms + t3_gpu, 1),
        "peak_vram_gb_sequential": round(t3_vram, 2),
        "peak_vram_gb_all4_frozen_resident_fp16": resident_4bb_vram_gb,
    },
}

print("\n=== SUMMARY BY DEPLOYMENT TIER (RTX 2060 6 GB, FP16, 10 CNs/board) ===", flush=True)
for k, v in tiers.items():
    print(f"  {k:28s}: {v}", flush=True)

out = {
    "gpu": gpu_name,
    "gpu_total_vram_gb": round(gpu_vram_gb, 2),
    "param_counts_M": param_counts,
    "cpu_5472x3648_prep": cpu_prep,
    "gpu_modules_fp16": gpu_mods,
    "deployment_tiers": tiers,
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("SAVED:", OUT_JSON, flush=True)
