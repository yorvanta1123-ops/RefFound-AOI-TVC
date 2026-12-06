# -*- coding: utf-8 -*-
"""
The Visual Computer (Springer Journal 371) Dedicated RTX A5000 Experiment Suite:
  TVC-Exp 1: Visual Foundation Model Layer-Depth & Resolution Geometry (DINOv2-B/L-Reg4, ConvNeXt-B, WRN50-2)
             under strict 5-fold per-slot normal banks on Lot-II (1,790 connectors, 22 hard-glare normals).
  TVC-Exp 2: Physical Reflectance & Spatial-Spectral Component Ablation of FDSS-Net
             (RGB Diff Only vs +Dichromatic Specular-Free vs +Haar DWT/FFT vs Full FDSS-Net)
             + visual decomposition export for real hard-glare & micro-defect connectors.
  TVC-Exp 3: VisA pcb1-pcb4 Pixel-Level Shift-Radius Sweep (r = 0, 1, 2, 3)
             + qualitative pixel localization map export for Fig. 9.
All GPU training & inference runs 100% on remote NVIDIA RTX A5000 (24 GB, offline HF cache).
"""
import os, sys, csv, json, time, random, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = os.path.expanduser("~/dsp_a5000_exp/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = os.path.expanduser("~/dsp_a5000_exp/torch_cache")

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from scipy.ndimage import gaussian_filter, label as cc_label
from sklearn.metrics import roc_auc_score, average_precision_score, auc

t_global = time.time()
device = torch.device("cuda")
assert torch.cuda.is_available(), "CUDA required on A5000!"
print(f"=== TVC A5000 SUITE on {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__}) ===", flush=True)

OUT_DIR = os.path.expanduser("~/tvc_exp")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "tvc_a5000_results.json")
OUT_VIS_NPZ = os.path.join(OUT_DIR, "tvc_visual_samples.npz")

BASE_DSP = os.path.expanduser("~/dsp_a5000_exp")
VISA_DIR = os.path.expanduser("~/caee_exp/VisA_pcb")

kr = np.load(os.path.join(BASE_DSP, "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]
Q_rgb = kr["Q_rgb"]        # (179, 10, 3, 224, 420) uint8
M_adp = kr["M_adapt"]      # (179, 10, 3, 224, 420) uint8
MD_k  = kr["MinDiff_K"]    # (179, 10, 1, 224, 420) uint8
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
Y_any = kr["Y_any"].astype(np.float32)
HN    = kr["HARD_NEG"].astype(np.float32)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
S_flat = np.tile(np.arange(R), N)
Ya_f, Yd_f, Yb_f, HN_f = Y_any.reshape(-1), Y_dmg.reshape(-1), Y_deb.reshape(-1), HN.reshape(-1)
Q_flat  = Q_rgb.reshape(n_tot, 3, 224, 420)
M_flat  = M_adp.reshape(n_tot, 3, 224, 420)
MD_flat = MD_k.reshape(n_tot, 1, 224, 420)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def set_seed(sd):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)

def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def cohens_d_glare(scores):
    """Cohen's d separation between true defective connectors and the 22 hard-glare normal connectors."""
    pos = scores[Ya_f > 0.5].astype(np.float64)
    glr = scores[HN_f > 0.5].astype(np.float64)
    sp = np.sqrt(0.5 * (pos.var(ddof=1) + glr.var(ddof=1)) + 1e-12)
    return round(float((pos.mean() - glr.mean()) / sp), 3)

def strict_metrics(pa, pd=None, pb=None):
    yt = (Ya_f > 0.5)
    sc = pa.astype(np.float64)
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
        if not len(v): return 0.0, 0, 0
        vi = int(v[-1])
        thr = float(sc_s[change[vi]])
        pred2 = (pa >= thr).reshape(N, R)
        dh = int(((pred2 & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        na = int((pred2[nrm_brds].sum(axis=1) > 0).sum())
        return round(100.0 * int(cum_tp[vi]) / n_pos, 2), dh, na
    r10, dh10, na10 = op(10)
    r30, dh30, na30 = op(30)
    r60, _, _ = op(60)
    res = {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "r10": r10, "r30": r30, "r60": r60,
        "def_hit30": dh30, "nrm_fa30": na30,
        "def_hit10": dh10, "nrm_fa10": na10,
        "glare_cohens_d": cohens_d_glare(pa),
    }
    if pd is not None:
        res["dmg_roc"] = round(100.0 * float(roc_auc_score(Yd_f > 0.5, pd)), 2)
        res["dmg_pr"]  = round(100.0 * float(average_precision_score(Yd_f > 0.5, pd)), 2)
    if pb is not None:
        res["deb_roc"] = round(100.0 * float(roc_auc_score(Yb_f > 0.5, pb)), 2)
        res["deb_pr"]  = round(100.0 * float(average_precision_score(Yb_f > 0.5, pb)), 2)
    if (pa.min() >= 0.0) and (pa.max() <= 1.0):
        res["glare_fp50"] = int((pa[HN_f > 0.5] >= 0.50).sum())
    return res

results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "timm": timm.__version__}

# ==============================================================================
# TVC-EXP 1: VISUAL FOUNDATION MODEL LAYER-DEPTH & SCALE GEOMETRY (LOT-II)
# ==============================================================================
print("\n[TVC-Exp 1] Visual Foundation Model Layer-Depth & Resolution Study (Lot-II, 5-fold per-slot)...", flush=True)
t1 = time.time()

def make_shifts(rad):
    return [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]

@torch.no_grad()
def eval_per_slot_patchcore(F_all_cpu, rad=1, topk_nn=3, agg_top_pct=0.01):
    """
    F_all_cpu: (1790, C, H, W) float16 L2-normalized along C.
    Strict 5-fold board-grouped per-slot normal bank (all confirmed normals in train folds).
    Returns connector-level anomaly scores (1790,) using top-1% spatial patch mean.
    """
    N_tot, C, H, W = F_all_cpu.shape
    HW = H * W
    scores = np.zeros(N_tot, dtype=np.float32)
    k_agg = max(1, int(round(HW * agg_top_pct)))
    shifts = make_shifts(rad)
    for fold in range(5):
        va_m = (B_flat % 5) == fold
        tr_nrm_m = (~va_m) & (Ya_f < 0.5)
        for slot in range(R):
            va_idx = np.where(va_m & (S_flat == slot))[0]
            tr_idx = np.where(tr_nrm_m & (S_flat == slot))[0]
            q_gpu = F_all_cpu[va_idx].to(device, non_blocking=True)   # (V, C, H, W)
            r_gpu = F_all_cpu[tr_idx].to(device, non_blocking=True)   # (M, C, H, W)
            V, M = q_gpu.shape[0], r_gpu.shape[0]
            q_flat = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                r_sh = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
                r_flat = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                for h0 in range(0, HW, 512):
                    h1 = min(HW, h0 + 512)
                    sims = torch.bmm(q_flat[h0:h1], r_flat[h0:h1])
                    if dy != 0 or dx != 0:
                        idx = torch.arange(h0, h1, device=device)
                        yy, xx = idx // W, idx % W
                        bad = ((yy - dy) < 0) | ((yy - dy) >= H) | ((xx - dx) < 0) | ((xx - dx) >= W)
                        if bad.any():
                            sims[bad] = -2.0
                    top_s = torch.topk(sims, k=min(topk_nn, M), dim=2).values
                    best_k[h0:h1] = torch.topk(torch.cat([best_k[h0:h1], top_s], dim=2), k=topk_nn, dim=2).values
            dist = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0)  # (HW, V)
            top_v = torch.topk(dist, k=k_agg, dim=0).values.mean(dim=0)
            scores[va_idx] = top_v.cpu().numpy()
            del q_gpu, r_gpu, q_flat, best_k, dist
    return scores

@torch.no_grad()
def extract_vit_layers(model_name, img_hw, layer_indices, bs=32):
    H_in, W_in = img_hw
    m = timm.create_model(model_name, pretrained=True, dynamic_img_size=True).to(device).half().eval()
    outs = {li: [] for li in layer_indices}
    for s in range(0, n_tot, bs):
        x = torch.from_numpy(Q_flat[s:s+bs]).to(device).float() / 255.0
        if (H_in, W_in) != (224, 420):
            x = F.interpolate(x, size=(H_in, W_in), mode="bilinear", align_corners=False)
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = m.forward_intermediates(x, indices=layer_indices, intermediates_only=True)
        for li, f in zip(layer_indices, fs):
            outs[li].append(F.normalize(f.float(), dim=1, eps=1e-5).half().cpu())
    del m; torch.cuda.empty_cache()
    return {li: torch.cat(outs[li], dim=0) for li in layer_indices}

@torch.no_grad()
def extract_cnn_stages(model_name, stage_indices, bs=32):
    m = timm.create_model(model_name, pretrained=True, features_only=True, out_indices=stage_indices).to(device).half().eval()
    outs = {si: [] for si in stage_indices}
    for s in range(0, n_tot, bs):
        x = torch.from_numpy(Q_flat[s:s+bs]).to(device).float() / 255.0
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = m(x)
        for si, f in zip(stage_indices, fs):
            outs[si].append(F.normalize(f.float(), dim=1, eps=1e-5).half().cpu())
    del m; torch.cuda.empty_cache()
    return {si: torch.cat(outs[si], dim=0) for si in stage_indices}

exp1 = {}

# 1A. DINOv2-ViT-B/14-Reg4 (224x420 -> 16x30, r=1)
print("  Extracting DINOv2-B/14-Reg4 (16x30) blocks [2, 5, 8, 11]...", flush=True)
fb = extract_vit_layers("vit_base_patch14_reg4_dinov2.lvd142m", (224, 420), [2, 5, 8, 11], bs=48)
for li in [2, 5, 8, 11]:
    sc = eval_per_slot_patchcore(fb[li], rad=1)
    exp1[f"DINOv2-B_16x30_blk{li}_r1"] = strict_metrics(sc)
    print(f"    DINOv2-B blk{li}: {exp1[f'DINOv2-B_16x30_blk{li}_r1']}", flush=True)
f_mid = F.normalize(0.5 * (fb[5].float() + fb[8].float()), dim=1, eps=1e-5).half()
sc = eval_per_slot_patchcore(f_mid, rad=1)
exp1["DINOv2-B_16x30_blk5+8_r1"] = strict_metrics(sc)
print(f"    DINOv2-B blk5+8: {exp1['DINOv2-B_16x30_blk5+8_r1']}", flush=True)
del fb, f_mid; gc.collect()

# 1B. DINOv2-ViT-L/14-Reg4 (224x420 -> 16x30, r=1)
print("  Extracting DINOv2-L/14-Reg4 (16x30) blocks [5, 11, 17, 23]...", flush=True)
fl16 = extract_vit_layers("vit_large_patch14_reg4_dinov2.lvd142m", (224, 420), [5, 11, 17, 23], bs=32)
for li in [5, 11, 17, 23]:
    sc = eval_per_slot_patchcore(fl16[li], rad=1)
    exp1[f"DINOv2-L_16x30_blk{li}_r1"] = strict_metrics(sc)
    print(f"    DINOv2-L 16x30 blk{li}: {exp1[f'DINOv2-L_16x30_blk{li}_r1']}", flush=True)
f_mid = F.normalize(0.5 * (fl16[11].float() + fl16[17].float()), dim=1, eps=1e-5).half()
sc = eval_per_slot_patchcore(f_mid, rad=1)
exp1["DINOv2-L_16x30_blk11+17_r1"] = strict_metrics(sc)
print(f"    DINOv2-L 16x30 blk11+17: {exp1['DINOv2-L_16x30_blk11+17_r1']}", flush=True)
del fl16, f_mid; gc.collect()

# 1C. DINOv2-ViT-L/14-Reg4 (336x630 -> 24x45, r=2)
print("  Extracting DINOv2-L/14-Reg4 (24x45) blocks [5, 11, 17, 23]...", flush=True)
fl24 = extract_vit_layers("vit_large_patch14_reg4_dinov2.lvd142m", (336, 630), [5, 11, 17, 23], bs=16)
for li in [5, 11, 17, 23]:
    sc = eval_per_slot_patchcore(fl24[li], rad=2)
    exp1[f"DINOv2-L_24x45_blk{li}_r2"] = strict_metrics(sc)
    print(f"    DINOv2-L 24x45 blk{li}: {exp1[f'DINOv2-L_24x45_blk{li}_r2']}", flush=True)
f_mid = F.normalize(0.5 * (fl24[11].float() + fl24[17].float()), dim=1, eps=1e-5).half()
sc = eval_per_slot_patchcore(f_mid, rad=2)
exp1["DINOv2-L_24x45_blk11+17_r2"] = strict_metrics(sc)
print(f"    DINOv2-L 24x45 blk11+17: {exp1['DINOv2-L_24x45_blk11+17_r2']}", flush=True)
del fl24, f_mid; gc.collect()

# 1D. ConvNeXt-Base stages [1, 2] (28x52 r=2, 14x26 r=1) & WideResNet50-2 stages [2, 3] (28x53 r=2, 14x27 r=1)
print("  Extracting ConvNeXt-Base stages [1, 2] & WRN50-2 stages [2, 3]...", flush=True)
fcx = extract_cnn_stages("convnext_base.fb_in22k_ft_in1k", [1, 2], bs=32)
for si, rad, tag in [(1, 2, "28x52_s2"), (2, 1, "14x26_s3")]:
    sc = eval_per_slot_patchcore(fcx[si], rad=rad)
    exp1[f"ConvNeXt-B_{tag}_r{rad}"] = strict_metrics(sc)
    print(f"    ConvNeXt-B {tag}: {exp1[f'ConvNeXt-B_{tag}_r{rad}']}", flush=True)
del fcx; gc.collect()

fwr = extract_cnn_stages("wide_resnet50_2.racm_in1k", [2, 3], bs=32)
for si, rad, tag in [(2, 2, "28x53_L2"), (3, 1, "14x27_L3")]:
    sc = eval_per_slot_patchcore(fwr[si], rad=rad)
    exp1[f"WRN50-2_{tag}_r{rad}"] = strict_metrics(sc)
    print(f"    WRN50-2 {tag}: {exp1[f'WRN50-2_{tag}_r{rad}']}", flush=True)
del fwr; gc.collect()

results["tvc_exp1_layer_depth_geometry"] = exp1
print(f"[TVC-Exp 1] Finished in {time.time()-t1:.1f}s", flush=True)

# ==============================================================================
# TVC-EXP 2: PHYSICAL REFLECTANCE & SPATIAL-SPECTRAL COMPONENT ABLATION (FDSS)
# ==============================================================================
print("\n[TVC-Exp 2] Dichromatic Reflectance & Spatial-Spectral Component Ablation of FDSS-Net (5-fold)...", flush=True)
t2 = time.time()

class DSPWaveletDiffuseFrontEndAbl(nn.Module):
    """Exact FDSS front-end with clean mode switch for controlled physical component ablation."""
    def __init__(self, H=224, W=420, use_dichromatic=True, use_freq=True):
        super().__init__()
        self.use_dichromatic = use_dichromatic
        self.use_freq = use_freq
        ll = torch.tensor([[1, 1], [1, 1]], dtype=torch.float32) * 0.5
        lh = torch.tensor([[-1, -1], [1, 1]], dtype=torch.float32) * 0.5
        hl = torch.tensor([[-1, 1], [-1, 1]], dtype=torch.float32) * 0.5
        hh = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) * 0.5
        self.register_buffer("haar", torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1))
        fy = torch.fft.fftfreq(H).view(H, 1)
        fx = torch.fft.rfftfreq(W).view(1, W // 2 + 1)
        fr = torch.sqrt(fy ** 2 + fx ** 2)
        hp = 1.0 / (1.0 + (0.042 / (fr + 1e-6)) ** 4)
        lp = 1.0 / (1.0 + (fr / 0.36) ** 4)
        self.register_buffer("fft_bp", (hp * lp).unsqueeze(0).unsqueeze(0))

    def _dwt_hf(self, x1):
        return F.conv2d(x1, self.haar, stride=2)[:, 1:4]

    def _shift_min_abs(self, fq, fm):
        best = (fq - fm).abs()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            best = torch.minimum(best, (fq - torch.roll(fm, (dy, dx), dims=(2, 3))).abs())
        return best

    def forward(self, q, m, md, return_vis=False):
        q_l = 0.299 * q[:, 0:1] + 0.587 * q[:, 1:2] + 0.114 * q[:, 2:3]
        m_l = 0.299 * m[:, 0:1] + 0.587 * m[:, 1:2] + 0.114 * m[:, 2:3]
        valid = ((q_l > 0.04) & (q_l < 0.72) & (m_l > 0.04) & (m_l < 0.72)).float()
        gain = ((m_l * valid).sum(dim=(2, 3), keepdim=True) / (q_l * valid).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
        qn = (q * gain).clamp(0.0, 1.0)
        qn_l = (q_l * gain).clamp(0.0, 1.0)

        q_min = qn.min(dim=1, keepdim=True).values
        m_min = m.min(dim=1, keepdim=True).values
        q_sf = qn - q_min
        m_sf = m - m_min
        sf_signed = (q_sf - m_sf) * 6.0
        sf_abs = self._shift_min_abs(q_sf, m_sf) * 6.0

        q_max = qn.max(dim=1, keepdim=True).values
        q_sat = (q_max - q_min) / (q_max + 0.05)
        spec_prob = torch.sigmoid((q_min - 0.72) * 10.0) * torch.sigmoid((0.18 - q_sat) * 12.0)

        q_rg = qn[:, 0:1] - qn[:, 1:2]
        m_rg = m[:, 0:1] - m[:, 1:2]
        q_yb = 0.5 * (qn[:, 0:1] + qn[:, 1:2]) - qn[:, 2:3]
        m_yb = 0.5 * (m[:, 0:1] + m[:, 1:2]) - m[:, 2:3]
        d_rg = (q_rg - m_rg) * 5.0
        d_yb = (q_yb - m_yb) * 5.0
        chr_mag = torch.sqrt((q_rg - m_rg) ** 2 + (q_yb - m_yb) ** 2 + 1e-6)
        d_pos = F.relu(qn_l - m_l) * 5.0
        d_neg = F.relu(m_l - qn_l) * 5.0
        spec_idx = (d_pos / (chr_mag * 10.0 + 0.25)).clamp(0.0, 4.0)

        if not self.use_dichromatic:
            sf_signed = torch.zeros_like(sf_signed)
            sf_abs = torch.zeros_like(sf_abs)
            d_rg = torch.zeros_like(d_rg)
            d_yb = torch.zeros_like(d_yb)
            spec_prob_in = torch.zeros_like(spec_prob)
            spec_idx_in = torch.zeros_like(spec_idx)
        else:
            spec_prob_in = spec_prob
            spec_idx_in = spec_idx

        x_spat = torch.cat([
            sf_signed, sf_abs, d_pos, d_neg, d_rg, d_yb, spec_prob_in, spec_idx_in, md * 4.0, qn_l - m_l
        ], dim=1)

        dwt_l_res = self._shift_min_abs(self._dwt_hf(qn_l), self._dwt_hf(m_l)) * 8.0
        q_sf_e = q_sf.norm(dim=1, keepdim=True)
        m_sf_e = m_sf.norm(dim=1, keepdim=True)
        dwt_sf_res = self._shift_min_abs(self._dwt_hf(q_sf_e), self._dwt_hf(m_sf_e)) * 10.0
        with torch.amp.autocast("cuda", enabled=False):
            ql32, ml32 = qn_l.float(), m_l.float()
            q_bp = torch.fft.irfft2(torch.fft.rfft2(ql32) * self.fft_bp, s=ql32.shape[-2:])
            m_bp = torch.fft.irfft2(torch.fft.rfft2(ml32) * self.fft_bp, s=ml32.shape[-2:])
            bp_res = self._shift_min_abs(q_bp, m_bp)
            bp_112 = F.avg_pool2d(bp_res, 2) * 10.0
            bp_signed = F.avg_pool2d(q_bp - m_bp, 2) * 8.0
        x_freq = torch.cat([dwt_l_res, dwt_sf_res, bp_112.to(x_spat.dtype), bp_signed.to(x_spat.dtype)], dim=1)
        if not self.use_freq:
            x_freq = torch.zeros_like(x_freq)
        elif not self.use_dichromatic:
            x_freq[:, 3:6] = 0.0  # remove diffuse DWT channels when dichromatic is disabled
        if return_vis:
            return x_spat, x_freq, {
                "qn": qn, "q_sf": q_sf, "m_sf": m_sf, "sf_abs": sf_abs / 6.0,
                "spec_prob": spec_prob, "dwt_l_res": dwt_l_res.mean(dim=1, keepdim=True) / 8.0,
                "dwt_sf_res": dwt_sf_res.mean(dim=1, keepdim=True) / 10.0,
            }
        return x_spat, x_freq

class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, max(8, ch // r), 1)
        self.fc2 = nn.Conv2d(max(8, ch // r), ch, 1)
    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(F.adaptive_avg_pool2d(x, 1)))))

class ResSE(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout)
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)) if (stride != 1 or cin != cout) else nn.Identity()
    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))

class FDSSNetAbl(nn.Module):
    def __init__(self, use_dichromatic=True, use_freq=True):
        super().__init__()
        self.fe = DSPWaveletDiffuseFrontEndAbl(224, 420, use_dichromatic=use_dichromatic, use_freq=use_freq)
        self.sp_stem = nn.Sequential(nn.Conv2d(14, 40, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(40), nn.SiLU(inplace=True))
        self.sp_s1   = ResSE(40, 64, stride=2)
        self.sp_s2   = ResSE(64, 96, stride=1, dilation=1)
        self.fr_stem = nn.Sequential(nn.Conv2d(8, 32, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.fr_s1   = ResSE(32, 64, stride=2)
        self.fr_s2   = ResSE(64, 96, stride=1, dilation=2)
        self.freq_gate = nn.Sequential(
            nn.Conv2d(192, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, 1), nn.Sigmoid()
        )
        self.fuse = nn.Sequential(ResSE(192, 128, 1, 1), ResSE(128, 128, 1, 2))
        self.hm_head  = nn.Conv2d(128, 3, 1)
        self.att_gate = nn.Conv2d(128, 3, 1)
        self.cls_head = nn.Linear(128 * 3 + 6, 3)

    def forward(self, q, m, md):
        x_sp, x_fr = self.fe(q, m, md)
        fs = self.sp_s2(self.sp_s1(self.sp_stem(x_sp)))
        ff = self.fr_s2(self.fr_s1(self.fr_stem(x_fr)))
        gate = self.freq_gate(torch.cat([fs, ff], dim=1))
        feat = self.fuse(torch.cat([fs * (0.5 + gate), ff], dim=1))
        hm = self.hm_head(feat)
        hm_in = hm[:, :, 2:-2, 2:-2]
        B_sz = hm_in.shape[0]
        hf = hm_in.reshape(B_sz, 3, -1)
        top5 = torch.topk(hf, k=5, dim=2).values.mean(dim=2)
        mx1  = hf.max(dim=2).values
        w_att = F.softmax(self.att_gate(feat[:, :, 2:-2, 2:-2]).reshape(B_sz, 3, -1), dim=2)
        pooled = torch.bmm(w_att, feat[:, :, 2:-2, 2:-2].reshape(B_sz, 128, -1).transpose(1, 2)).reshape(B_sz, 128 * 3)
        logits = 0.55 * top5 + 0.45 * self.cls_head(torch.cat([pooled, top5, mx1], dim=1))
        return logits, hm

@torch.no_grad()
def gpu_augment_batch(q, m, md, y, use_glare_aug=True):
    B, _, H, W = q.shape
    if random.random() < 0.5:
        q = torch.flip(q, [3]); m = torch.flip(m, [3]); md = torch.flip(md, [3])
    if random.random() < 0.5:
        q = torch.flip(q, [2]); m = torch.flip(m, [2]); md = torch.flip(md, [2])
    if random.random() < 0.65:
        dy, dx = random.randint(-6, 6), random.randint(-6, 6)
        q = torch.roll(q, (dy, dx), dims=(2, 3)); m = torch.roll(m, (dy, dx), dims=(2, 3)); md = torch.roll(md, (dy, dx), dims=(2, 3))
    if random.random() < 0.5:
        jdy, jdx = random.randint(-2, 2), random.randint(-2, 2)
        q = torch.roll(q, (jdy, jdx), dims=(2, 3))
    gain = torch.empty((B, 1, 1, 1), device=q.device).uniform_(0.80, 1.22)
    bias = torch.empty((B, 1, 1, 1), device=q.device).uniform_(-0.04, 0.04)
    q = (q * gain + bias).clamp(0.0, 1.0)
    if use_glare_aug:
        yy = torch.arange(H, device=q.device, dtype=torch.float32).view(1, 1, H, 1)
        xx = torch.arange(W, device=q.device, dtype=torch.float32).view(1, 1, 1, W)
        nrm_idx = torch.where(y[:, 2] < 0.5)[0]
        for bi in nrm_idx.tolist():
            if random.random() < 0.40:
                for _ in range(random.randint(1, 2)):
                    cy, cx = random.uniform(25, H - 25), random.uniform(30, W - 30)
                    ry, rx = random.uniform(6.0, 22.0), random.uniform(6.0, 26.0)
                    amp = random.uniform(0.35, 0.85)
                    spot = amp * torch.exp(-0.5 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2))[0]
                    q[bi] = (q[bi] + spot).clamp(0.0, 1.0)
                    md[bi] = (md[bi] + 0.5 * spot).clamp(0.0, 1.0)
    return q, m, md

def load_batch_gpu(idxs):
    q  = torch.from_numpy(Q_flat[idxs]).to(device, non_blocking=True).float() / 255.0
    m  = torch.from_numpy(M_flat[idxs]).to(device, non_blocking=True).float() / 255.0
    md = torch.from_numpy(MD_flat[idxs]).to(device, non_blocking=True).float() / 255.0
    y  = torch.from_numpy(np.stack([Yd_f[idxs], Yb_f[idxs], Ya_f[idxs]], axis=1)).to(device, non_blocking=True)
    hn = torch.from_numpy(HN_f[idxs]).to(device, non_blocking=True)
    return q, m, md, y, hn

def train_eval_fdss_variant(name, use_dichromatic, use_freq, use_glare_mining):
    oof = np.zeros((n_tot, 3), dtype=np.float32)
    t_v = time.time()
    for fold in range(5):
        set_seed(108 + fold * 29)
        va_idx = np.where((B_flat % 5) == fold)[0]
        tr_idx = np.where((B_flat % 5) != fold)[0]
        model = FDSSNetAbl(use_dichromatic=use_dichromatic, use_freq=use_freq).to(device)
        epochs, bs = 16, 24
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda")
        pos_w = torch.tensor([6.0, 11.0, 4.2], device=device, dtype=torch.float32)
        last2 = []
        for ep in range(epochs):
            model.train()
            perm = tr_idx[np.random.permutation(len(tr_idx))]
            for s in range(0, len(perm) - bs + 1, bs):
                q, m, md, y, hn = load_batch_gpu(perm[s:s+bs])
                q, m, md = gpu_augment_batch(q, m, md, y, use_glare_aug=use_glare_mining)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, hm = model(q, m, md)
                    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w, reduction="none")
                    pt  = torch.exp(-F.binary_cross_entropy_with_logits(logits, y, reduction="none"))
                    focal = ((1.0 - pt) ** 1.5) * bce
                    if use_glare_mining:
                        sw = torch.where(hn > 0.5, 3.5, 1.0).unsqueeze(1)
                        is_nrm = (y[:, 2] < 0.5)
                        if is_nrm.sum() >= 3:
                            nrm_sc = logits[:, 2].detach().float().masked_fill(~is_nrm, -1e9)
                            sw[torch.topk(nrm_sc, k=3).indices] = torch.maximum(sw[torch.topk(nrm_sc, k=3).indices], torch.tensor(2.2, device=device))
                    else:
                        sw = torch.ones((y.shape[0], 1), device=device)
                        is_nrm = (y[:, 2] < 0.5)
                    hm_reg = (F.relu(hm + 1.5) * is_nrm.float().view(-1, 1, 1, 1)).mean() * 0.10
                    loss = (focal * sw).mean() + hm_reg
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            sched.step()
            if ep >= epochs - 2:
                model.eval()
                ep_lg = []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    for s in range(0, len(va_idx), 24):
                        q, m, md, _, _ = load_batch_gpu(va_idx[s:s+24])
                        l0, _ = model(q, m, md)
                        l1, _ = model(torch.flip(q, [3]), torch.flip(m, [3]), torch.flip(md, [3]))
                        l2, _ = model(torch.flip(q, [2]), torch.flip(m, [2]), torch.flip(md, [2]))
                        l3, _ = model(torch.flip(q, [2, 3]), torch.flip(m, [2, 3]), torch.flip(md, [2, 3]))
                        ep_lg.append((0.25 * (l0 + l1 + l2 + l3)).float().cpu().numpy())
                last2.append(np.concatenate(ep_lg, axis=0))
        oof[va_idx] = sig(0.5 * (last2[0] + last2[1]))
        del model; torch.cuda.empty_cache()
    met = strict_metrics(oof[:, 2], oof[:, 0], oof[:, 1])
    met["train_time_s"] = round(time.time() - t_v, 1)
    print(f"  {name}: ROC={met['roc']} PR={met['pr']} R@10/30={met['r10']}/{met['r30']} Dmg/Deb={met['dmg_pr']}/{met['deb_pr']} GlareFP={met['glare_fp50']}/22 d={met['glare_cohens_d']} ({met['train_time_s']}s)", flush=True)
    return met, oof

exp2 = {}
exp2["A_Spatial_LumDiff_Only"], _        = train_eval_fdss_variant("A_Spatial_LumDiff_Only",        False, False, False)
exp2["B_Plus_Dichromatic_Diffuse"], _    = train_eval_fdss_variant("B_Plus_Dichromatic_Diffuse",    True,  False, False)
exp2["C_Plus_HaarDWT_FFT_Only"], _       = train_eval_fdss_variant("C_Plus_HaarDWT_FFT_Only",       False, True,  False)
exp2["D_Dichromatic_Plus_HaarDWT_FFT"], _ = train_eval_fdss_variant("D_Dichromatic_Plus_HaarDWT_FFT", True,  True,  False)
exp2["E_Full_FDSS_Plus_GlareMining"], oof_full = train_eval_fdss_variant("E_Full_FDSS_Plus_GlareMining", True, True, True)
results["tvc_exp2_fdss_physical_ablation"] = exp2

# Export qualitative dichromatic visual decomposition on 3 real connectors (1 hard-glare normal, 1 debris, 1 dual-defect)
vis_dict = {}
fe_vis = DSPWaveletDiffuseFrontEndAbl(224, 420, True, True).to(device).eval()
# Find board indices for B048-CN2 (bnum=48, slot=1), B087-CN6 (bnum=87, slot=5), B164-CN2 (bnum=164, slot=1)
target_samples = [("B048_CN2_HardGlare", 48, 1), ("B087_CN6_SolderBall", 87, 5), ("B164_CN2_DualDefect", 164, 1)]
for tag, bnum, sl in target_samples:
    bi_arr = np.where(valid_bnums == bnum)[0]
    if len(bi_arr):
        idx = int(bi_arr[0] * R + sl)
        q, m, md, _, _ = load_batch_gpu(np.array([idx]))
        with torch.no_grad():
            _, _, vd = fe_vis(q, m, md, return_vis=True)
        vis_dict[f"{tag}_q"] = (vd["qn"][0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        vis_dict[f"{tag}_m"] = M_flat[idx].transpose(1, 2, 0)
        vis_dict[f"{tag}_sf"] = np.clip(vd["q_sf"][0].cpu().numpy().transpose(1, 2, 0) * 255 * 1.4, 0, 255).astype(np.uint8)
        vis_dict[f"{tag}_sf_abs"] = vd["sf_abs"][0].mean(dim=0).cpu().numpy().astype(np.float32)
        vis_dict[f"{tag}_spec"] = vd["spec_prob"][0, 0].cpu().numpy().astype(np.float32)
        vis_dict[f"{tag}_dwt_sf"] = vd["dwt_sf_res"][0, 0].cpu().numpy().astype(np.float32)
        vis_dict[f"{tag}_score_full"] = np.array([oof_full[idx, 2], oof_full[idx, 0], oof_full[idx, 1]], dtype=np.float32)
print(f"[TVC-Exp 2] Finished in {time.time()-t2:.1f}s", flush=True)

# ==============================================================================
# TVC-EXP 3: VisA pcb1-pcb4 PIXEL-LEVEL SHIFT-RADIUS SWEEP (r=0,1,2,3) + VISUALS
# ==============================================================================
print("\n[TVC-Exp 3] VisA pcb1-pcb4 Shift-Radius Sweep (r=0,1,2,3) + Pixel Localization Maps...", flush=True)
t3 = time.time()
CSV_PATH = os.path.join(VISA_DIR, "split_csv", "1cls.csv")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
IMG_SIZE, GRID, EVAL_SIZE = 336, 24, 256
splits = {p: {"train": [], "test_imgs": [], "test_masks": [], "test_y": []} for p in PCBS}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        obj = row["object"]
        if obj not in splits: continue
        fp = os.path.join(VISA_DIR, row["image"])
        if row["split"] == "train":
            splits[obj]["train"].append(fp)
        else:
            splits[obj]["test_imgs"].append(fp)
            is_a = 0 if row["label"] == "normal" else 1
            splits[obj]["test_y"].append(is_a)
            splits[obj]["test_masks"].append(os.path.join(VISA_DIR, row["mask"]) if (is_a and row.get("mask")) else "")

dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()

@torch.no_grad()
def extract_visa_feats(img_paths, bs=48):
    F_out = torch.empty((len(img_paths), 1024, GRID, GRID), dtype=torch.float16, device="cpu")
    for s in range(0, len(img_paths), bs):
        batch = []
        for p in img_paths[s:s+bs]:
            im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            batch.append(im.transpose(2, 0, 1))
        x = ((torch.from_numpy(np.stack(batch, 0)).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        F_out[s:s+bs] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    return F_out

@torch.no_grad()
def visa_patchcore(F_q_cpu, F_ref_cpu, rad=0, topk_nn=3):
    V, C, H, W = F_q_cpu.shape
    M, HW = F_ref_cpu.shape[0], H * W
    q_flat = F_q_cpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous().to(device)
    best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
    for dy, dx in make_shifts(rad):
        r_sh = torch.roll(F_ref_cpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else F_ref_cpu
        r_flat = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
        for h0 in range(0, HW, 192):
            h1 = min(HW, h0 + 192)
            sims = torch.bmm(q_flat[h0:h1], r_flat[h0:h1].to(device))
            if dy != 0 or dx != 0:
                idx = torch.arange(h0, h1, device=device)
                yy, xx = idx // W, idx % W
                bad = ((yy - dy) < 0) | ((yy - dy) >= H) | ((xx - dx) < 0) | ((xx - dx) >= W)
                if bad.any(): sims[bad] = -2.0
            top_s = torch.topk(sims, k=topk_nn, dim=2).values
            best_k[h0:h1] = torch.topk(torch.cat([best_k[h0:h1], top_s], dim=2), k=topk_nn, dim=2).values
    dist = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0)
    return dist.T.reshape(V, H, W).cpu().numpy()

def visa_eval(amaps_24, mask_paths, y_img, sigma=4.0, n_steps=200, fpr_limit=0.30):
    V = len(mask_paths)
    gt_masks = np.zeros((V, EVAL_SIZE, EVAL_SIZE), dtype=np.uint8)
    pred_maps = np.zeros((V, EVAL_SIZE, EVAL_SIZE), dtype=np.float32)
    img_scores = np.zeros(V, dtype=np.float32)
    for i in range(V):
        up = cv2.resize(amaps_24[i].astype(np.float32), (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_LINEAR)
        pred_maps[i] = gaussian_filter(up, sigma=sigma)
        # Image score: top-1% of 24x24 patch map (6 patches)
        img_scores[i] = float(np.sort(amaps_24[i].reshape(-1))[-6:].mean())
        if mask_paths[i]:
            mk = cv2.resize(cv2.imread(mask_paths[i], cv2.IMREAD_GRAYSCALE), (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_NEAREST)
            gt_masks[i] = (mk > 0).astype(np.uint8)
    i_roc = 100.0 * float(roc_auc_score(y_img, img_scores))
    i_ap  = 100.0 * float(average_precision_score(y_img, img_scores))
    p_roc = 100.0 * float(roc_auc_score(gt_masks.reshape(-1), pred_maps.reshape(-1)))
    p_ap  = 100.0 * float(average_precision_score(gt_masks.reshape(-1), pred_maps.reshape(-1)))
    neg_scores = pred_maps[gt_masks == 0]
    neg_total = float(neg_scores.size)
    cc_regions = []
    for i in range(V):
        if gt_masks[i].sum() == 0: continue
        lbl, n_cc = cc_label(gt_masks[i])
        for c in range(1, n_cc + 1):
            cc_regions.append(pred_maps[i][lbl == c])
    q_low = float(np.quantile(neg_scores, 1.0 - min(0.35, fpr_limit + 0.05)))
    q_high = float(pred_maps.max())
    thrs = np.linspace(q_high, q_low, n_steps)
    neg_sorted = np.sort(neg_scores)
    fprs, pros = [0.0], [0.0]
    for thr in thrs:
        fpr = (neg_total - float(np.searchsorted(neg_sorted, thr, side="left"))) / neg_total
        if fpr > fpr_limit: continue
        overlaps = [float((r >= thr).mean()) for r in cc_regions]
        fprs.append(fpr); pros.append(float(np.mean(overlaps)))
    fprs.append(fpr_limit); pros.append(pros[-1])
    ord_i = np.argsort(fprs)
    pro30 = 100.0 * float(auc(np.array(fprs)[ord_i], np.array(pros)[ord_i]) / fpr_limit)
    return {
        "img_roc": round(i_roc, 2), "img_ap": round(i_ap, 2),
        "pixel_auroc": round(p_roc, 2), "pixel_ap": round(p_ap, 2), "pro30": round(pro30, 2),
        "n_cc": len(cc_regions)
    }, pred_maps, gt_masks

exp3 = {f"r{r}": {} for r in [0, 1, 2, 3]}
for p in PCBS:
    print(f"  VisA {p} extracting features (train={len(splits[p]['train'])}, test={len(splits[p]['test_imgs'])})...", flush=True)
    F_ref = extract_visa_feats(splits[p]["train"])
    F_q   = extract_visa_feats(splits[p]["test_imgs"])
    maps_cache = {}
    for r in [0, 1, 2, 3]:
        am = visa_patchcore(F_q, F_ref, rad=r)
        met, pmaps, gtm = visa_eval(am, splits[p]["test_masks"], np.array(splits[p]["test_y"]))
        exp3[f"r{r}"][p] = met
        if r in (0, 2):
            maps_cache[r] = (pmaps, gtm)
        print(f"    {p} r={r}: I-ROC={met['img_roc']} I-AP={met['img_ap']} P-ROC={met['pixel_auroc']} P-AP={met['pixel_ap']} PRO30={met['pro30']}", flush=True)
    # Pick 1 representative anomalous sample where r=2 strongly improves pixel localization over r=0
    pm0, gtm = maps_cache[0]
    pm2, _   = maps_cache[2]
    anom_idxs = [i for i, yv in enumerate(splits[p]["test_y"]) if yv == 1 and gtm[i].sum() >= 20]
    best_i, best_gain = anom_idxs[0], -1e9
    for i in anom_idxs:
        m = gtm[i] > 0
        # contrast improvement (mean inside defect / mean outside defect)
        s0 = float(pm0[i][m].mean() / (pm0[i][~m].mean() + 1e-6))
        s2 = float(pm2[i][m].mean() / (pm2[i][~m].mean() + 1e-6))
        if (s2 - s0) > best_gain:
            best_gain = s2 - s0; best_i = i
    im_vis = cv2.resize(cv2.cvtColor(cv2.imread(splits[p]["test_imgs"][best_i]), cv2.COLOR_BGR2RGB), (EVAL_SIZE, EVAL_SIZE))
    vis_dict[f"visa_{p}_rgb"] = im_vis
    vis_dict[f"visa_{p}_gt"]  = gtm[best_i]
    vis_dict[f"visa_{p}_r0"]  = pm0[best_i]
    vis_dict[f"visa_{p}_r2"]  = pm2[best_i]
    del F_ref, F_q, maps_cache; gc.collect(); torch.cuda.empty_cache()

for r in [0, 1, 2, 3]:
    rk = f"r{r}"
    exp3[rk]["mean"] = {
        k: round(float(np.mean([exp3[rk][p][k] for p in PCBS])), 2)
        for k in ["img_roc", "img_ap", "pixel_auroc", "pixel_ap", "pro30"]
    }
    print(f"  >>> VisA Mean r={r}: {exp3[rk]['mean']}", flush=True)

results["tvc_exp3_visa_shift_sweep"] = exp3
results["total_elapsed_s"] = round(time.time() - t_global, 1)

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
np.savez_compressed(OUT_VIS_NPZ, **vis_dict)
print(f"\n=== ALL TVC A5000 EXPERIMENTS COMPLETE in {results['total_elapsed_s']}s -> {OUT_JSON} ===", flush=True)
