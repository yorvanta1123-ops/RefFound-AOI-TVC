# -*- coding: utf-8 -*-
"""
TVC Unified VisA Audit, RTX A5000 Timing/VRAM Benchmark (Table 6),
Same-Shift Fig. 1 Verification, and Raw PNG Metadata Audit.
Runs on an NVIDIA RTX A5000 GPU workstation.
"""
import os, sys, csv, gc, json, time, platform, subprocess, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

_parser = argparse.ArgumentParser(description="TVC Unified VisA Audit (and optional Lot-II Fig.1 / Timing Audit)")
_parser.add_argument("--visa-only", action="store_true", help="Run only the public VisA official 1-class audit (Table 7) with zero proprietary Lot-II inputs.")
_args, _ = _parser.parse_known_args()
VISA_ONLY = bool(_args.visa_only)

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
from scipy.ndimage import gaussian_filter, label as cc_label
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
)

BASE_DSP = os.environ.get("BASE_DSP", "./lot2_data")
VISA_DIR = os.environ.get("VISA_DIR", "./data/VisA_pcb")
RAW_DIR  = os.environ.get("LOT2_RAW_DIR", "./lot2_raw_png")
OUT_DIR  = os.environ.get("OUT_DIR", "./visa_outputs")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "tvc_visa_timing_fig1_audit.json")
OUT_VISA_NPZ = os.path.join(OUT_DIR, "tvc_visa_audit_vis.npz")
OUT_FIG1_NPZ = os.path.join(OUT_DIR, "tvc_fig1_same_shift_audit.npz")

if not VISA_ONLY:
    _v7_dir = os.environ.get("V7_TOOL_DIR", os.path.join(BASE_DSP, "v7_tool"))
    if _v7_dir not in sys.path:
        sys.path.insert(0, _v7_dir)
    from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True

sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0
sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0

def build_15ch_gpu(q, m, mad, H, W):
    ql = q.mean(dim=1, keepdim=True)
    ml = m.mean(dim=1, keepdim=True)
    vm = ((ql > 0.031) & (ql < 0.667) & (ml > 0.031) & (ml < 0.667)).float()
    gain = ((ml * vm).sum(dim=(2, 3), keepdim=True) / (ql * vm).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
    qn = (q * gain).clamp(0.0, 1.0)
    if H != 224 or W != 420:
        qn = F.interpolate(qn, size=(H, W), mode="area")
        mn = F.interpolate(m, size=(H, W), mode="area")
        mdn = F.interpolate(mad, size=(H, W), mode="area")
    else:
        mn, mdn = m, mad
    diff = (qn - mn) * (255.0 / 42.0)
    return torch.cat([qn, mn, F.relu(diff).clamp(0.0, 4.0), F.relu(-diff).clamp(0.0, 4.0), ((qn - mn).abs() / mdn / 3.0).clamp(0.0, 4.0)], dim=1)

def build_17ch_gpu(q, m, mad):
    ql = q.mean(dim=1, keepdim=True)
    ml = m.mean(dim=1, keepdim=True)
    vm = ((ql > 0.031) & (ql < 0.667) & (ml > 0.031) & (ml < 0.667)).float()
    gain = ((ml * vm).sum(dim=(2, 3), keepdim=True) / (ql * vm).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
    qn = (q * gain).clamp(0.0, 1.0)
    diff = (qn - m) * (255.0 / 42.0)
    q_hp = qn - F.avg_pool2d(F.avg_pool2d(qn, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = m - F.avg_pool2d(F.avg_pool2d(m, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = ((q_hp - m_hp) * 6.0).clamp(-3.5, 3.5)
    qg = qn.mean(dim=1, keepdim=True); mg = m.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, sobel_x, padding=1) ** 2 + F.conv2d(qg, sobel_y, padding=1) ** 2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, sobel_x, padding=1) ** 2 + F.conv2d(mg, sobel_y, padding=1) ** 2 + 1e-6)
    ed_diff = ((q_ed - m_ed).abs() * 5.0).clamp(0.0, 4.0)
    zdiff = ((qn - m).abs().mean(dim=1, keepdim=True) / mad / 3.0).clamp(0.0, 4.0)
    return torch.cat([qn, m, F.relu(diff).clamp(0.0, 4.0), F.relu(-diff).clamp(0.0, 4.0), hp_diff, ed_diff, zdiff], dim=1)

class DSPWaveletDiffuseFrontEnd(nn.Module):
    def __init__(self, H=224, W=420):
        super().__init__()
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
    def forward(self, q, m, md):
        q_l = 0.299 * q[:, 0:1] + 0.587 * q[:, 1:2] + 0.114 * q[:, 2:3]
        m_l = 0.299 * m[:, 0:1] + 0.587 * m[:, 1:2] + 0.114 * m[:, 2:3]
        valid = ((q_l > 0.04) & (q_l < 0.72) & (m_l > 0.04) & (m_l < 0.72)).float()
        gain = ((m_l * valid).sum(dim=(2, 3), keepdim=True) / (q_l * valid).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
        qn = (q * gain).clamp(0.0, 1.0); qn_l = (q_l * gain).clamp(0.0, 1.0)
        q_min = qn.min(dim=1, keepdim=True).values; m_min = m.min(dim=1, keepdim=True).values
        q_sf = qn - q_min; m_sf = m - m_min
        sf_diff = (q_sf - m_sf).abs() * 3.5
        q_sat = (qn.max(dim=1, keepdim=True).values - q_min) / (qn.max(dim=1, keepdim=True).values + 1e-3)
        spec_gate = torch.sigmoid((qn_l - 0.62) * 10.0) * torch.sigmoid((0.20 - q_sat) * 14.0)
        lum_pos = F.relu(qn_l - m_l) * (1.0 - 0.80 * spec_gate) * 4.0
        lum_neg = F.relu(m_l - qn_l) * 4.0
        spatial_7 = torch.cat([sf_diff, lum_pos, lum_neg, spec_gate, md * 3.5], dim=1).clamp(0.0, 5.0)
        dwt_lum = self._shift_min_abs(self._dwt_hf(qn_l), self._dwt_hf(m_l)) * 5.0
        dwt_sf = self._shift_min_abs(self._dwt_hf(q_sf.mean(dim=1, keepdim=True)), self._dwt_hf(m_sf.mean(dim=1, keepdim=True))) * 6.0
        fft_q = torch.fft.irfft2(torch.fft.rfft2(qn_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_m = torch.fft.irfft2(torch.fft.rfft2(m_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_res = self._shift_min_abs(fft_q, fft_m) * (1.0 - 0.65 * spec_gate) * 6.0
        freq_7 = torch.cat([dwt_lum, dwt_sf, F.avg_pool2d(fft_res, 2, 2)], dim=1).clamp(0.0, 5.0)
        return spatial_7, freq_7

class SELayer(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, max(8, ch // r), 1), nn.SiLU(), nn.Conv2d(max(8, ch // r), ch, 1), nn.Sigmoid())
    def forward(self, x):
        return x * self.fc(x)

class ResSEBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SELayer(cout)
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)) if (stride != 1 or cin != cout) else nn.Identity()
    def forward(self, x):
        return F.silu(self.se(self.bn2(self.conv2(F.silu(self.bn1(self.conv1(x)))))) + self.skip(x))

class FDSSNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fe = DSPWaveletDiffuseFrontEnd(224, 420)
        self.sp_stem = nn.Sequential(nn.Conv2d(7, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(), ResSEBlock(24, 36, stride=2))
        self.fr_stem = nn.Sequential(nn.Conv2d(7, 28, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(28), nn.SiLU(), ResSEBlock(28, 36, stride=2))
        self.gate_sp = nn.Sequential(nn.Conv2d(72, 36, 1), nn.Sigmoid())
        self.gate_fr = nn.Sequential(nn.Conv2d(72, 36, 1), nn.Sigmoid())
        self.body1 = ResSEBlock(72, 96, stride=2)
        self.body2 = ResSEBlock(96, 128, stride=1, dilation=2)
        self.body3 = ResSEBlock(128, 128, stride=1)
        self.head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(), nn.Dropout2d(0.20), nn.Conv2d(64, 3, 1))
    def forward(self, q, m, md):
        sp7, fr7 = self.fe(q, m, md)
        sp = self.sp_stem(sp7); fr = self.fr_stem(fr7)
        cat = torch.cat([sp, fr], dim=1)
        fused = torch.cat([sp * (0.5 + self.gate_sp(cat)), fr * (0.5 + self.gate_fr(cat))], dim=1)
        hmap = self.head(self.body3(self.body2(self.body1(fused))))
        flat = hmap.view(hmap.shape[0], hmap.shape[1], -1)
        return 0.55 * flat.max(dim=2).values + 0.30 * flat.topk(4, dim=2).values.mean(dim=2) + 0.15 * flat.topk(10, dim=2).values.mean(dim=2)
t_global = time.time()

# ==============================================================================
# 0. ENVIRONMENT, HARDWARE & RAW PNG METADATA AUDIT
# ==============================================================================
cpu_model = "unknown"
try:
    out_lscpu = subprocess.check_output(["lscpu"], text=True)
    for ln in out_lscpu.splitlines():
        if "Model name:" in ln:
            cpu_model = ln.split(":", 1)[1].strip()
            break
except Exception:
    pass

sample_pngs = sorted([f for f in os.listdir(RAW_DIR) if f.endswith(".png")]) if (not VISA_ONLY and os.path.isdir(RAW_DIR)) else []
png_meta = {}
for tag, prefix in [("lot1_b2", "GPPD-RO-26B2"), ("lot1_b3", "GPPD-RO-26B3"), ("lot2_b4", "GPPD-RO-26B4")]:
    matches = [f for f in sample_pngs if f.startswith(prefix)]
    if matches:
        fp = os.path.join(RAW_DIR, matches[0])
        im = Image.open(fp)
        png_meta[tag] = {
            "count": len(matches),
            "sample": matches[0],
            "size": list(im.size),
            "mode": im.mode,
            "info_keys": list(im.info.keys()),
            "info_str": {k: str(v)[:120] for k, v in im.info.items()},
        }

env_info = {
    "hostname": platform.node(),
    "os": platform.platform(),
    "cpu_model": cpu_model,
    "cpu_logical_cores": os.cpu_count(),
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_total_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
    "python": platform.python_version(),
    "pytorch": torch.__version__,
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "timm": timm.__version__,
    "opencv": cv2.__version__,
    "numpy": np.__version__,
    "raw_png_metadata": png_meta,
}
print("=== [0] ENV & RAW PNG METADATA ===", flush=True)
print(json.dumps(env_info, indent=2), flush=True)

# ==============================================================================
# 1. UNIFIED VisA AUDIT (pcb1-pcb4, 4,416 images, 400 official masks)
# ==============================================================================
print("\n=== [1] UNIFIED VisA AUDIT (K=3, boundary-masked, macro-avg, AUPRO@0.30, F1-max) ===", flush=True)
t1 = time.time()
CSV_PATH = os.path.join(VISA_DIR, "split_csv", "1cls.csv")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
IMG_SIZE, GRID, EVAL_SIZE = 336, 24, 256
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

splits = {p: {"train": [], "test_imgs": [], "test_masks": [], "test_y": []} for p in PCBS}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        obj = row["object"]
        if obj not in splits:
            continue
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
        for p in img_paths[s:s + bs]:
            im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            batch.append(im.transpose(2, 0, 1))
        x = ((torch.from_numpy(np.stack(batch, 0)).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        F_out[s:s + bs] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    return F_out

@torch.no_grad()
def visa_local_match(F_q_cpu, F_ref_cpu, rad=0, topk_nn=3):
    """Strictly boundary-masked local shift matching (zero wrap-around, GPU-resident bank)."""
    V, C, H, W = F_q_cpu.shape
    M, HW = F_ref_cpu.shape[0], H * W
    q_flat = F_q_cpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous().to(device)
    r_gpu  = F_ref_cpu.to(device)  # ~1.0 GB in fp16, fits easily in 24 GB A5000 VRAM
    best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W
    for dy, dx in shifts:
        r_sh = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
        r_flat = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
        bad_all = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
        for h0 in range(0, HW, 192):
            h1 = min(HW, h0 + 192)
            sims = torch.bmm(q_flat[h0:h1], r_flat[h0:h1])
            if bad_all is not None and bad_all[h0:h1].any():
                sims[bad_all[h0:h1]] = -2.0
            top_s = torch.topk(sims, k=min(topk_nn, M), dim=2).values
            best_k[h0:h1] = torch.topk(torch.cat([best_k[h0:h1], top_s], dim=2), k=topk_nn, dim=2).values
    dist = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0)
    del q_flat, r_gpu, best_k
    return dist.T.reshape(V, H, W).cpu().numpy()

@torch.no_grad()
def visa_global_match(F_q_cpu, F_ref_cpu, topk_nn=1):
    V, C, H, W = F_q_cpu.shape
    M, HW = F_ref_cpu.shape[0], H * W
    bank_T = F_ref_cpu.permute(1, 0, 2, 3).reshape(C, M * HW).contiguous().to(device)
    q_2d = F_q_cpu.permute(0, 2, 3, 1).reshape(V * HW, C).contiguous().to(device)
    topk_all = torch.empty((V * HW, topk_nn), device=device, dtype=torch.float16)
    for q0 in range(0, V * HW, 1024):
        q1 = min(V * HW, q0 + 1024)
        sims = torch.matmul(q_2d[q0:q1], bank_T)
        topk_all[q0:q1] = torch.topk(sims, k=topk_nn, dim=1).values
    dist = (1.0 - topk_all.float().mean(dim=1)).clamp(0.0, 2.0).reshape(V, H, W).cpu().numpy()
    del bank_T, q_2d, topk_all
    return dist

def calc_f1_max(y_true, scores):
    prec, rec, _ = precision_recall_curve(y_true, scores)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
    return round(100.0 * float(f1.max()), 2)

def visa_eval_full(amaps_24, mask_paths, y_img, sigma=4.0, n_steps=200, fpr_limit=0.30):
    V = len(mask_paths)
    gt_masks = np.zeros((V, EVAL_SIZE, EVAL_SIZE), dtype=np.uint8)
    pred_maps = np.zeros((V, EVAL_SIZE, EVAL_SIZE), dtype=np.float32)
    img_top6_full = np.zeros(V, dtype=np.float32)
    img_top3_b2   = np.zeros(V, dtype=np.float32)
    for i in range(V):
        up = cv2.resize(amaps_24[i].astype(np.float32), (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_LINEAR)
        pred_maps[i] = gaussian_filter(up, sigma=sigma)
        img_top6_full[i] = float(np.sort(amaps_24[i].reshape(-1))[-6:].mean())
        inner_b2 = amaps_24[i, 2:-2, 2:-2].reshape(-1)
        img_top3_b2[i] = float(np.sort(inner_b2)[-3:].mean())
        if mask_paths[i]:
            mk_raw = cv2.imread(mask_paths[i], cv2.IMREAD_GRAYSCALE)
            if mk_raw is None:
                raise FileNotFoundError(
                    f"Missing or unreadable VisA ground-truth mask: {mask_paths[i]}. "
                    f"Run python 06_sota_baselines_and_visa/download_visa_pcb.py to download all 4,416 images and 400 anomaly masks."
                )
            mk = cv2.resize(mk_raw, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_NEAREST)
            gt_masks[i] = (mk > 0).astype(np.uint8)
    # Metrics under BOTH aggregation protocols for 100% transparency
    res = {
        "img_top6_full": {
            "auroc": round(100.0 * float(roc_auc_score(y_img, img_top6_full)), 2),
            "ap": round(100.0 * float(average_precision_score(y_img, img_top6_full)), 2),
            "f1_max": calc_f1_max(y_img, img_top6_full),
        },
        "img_top3_border2": {
            "auroc": round(100.0 * float(roc_auc_score(y_img, img_top3_b2)), 2),
            "ap": round(100.0 * float(average_precision_score(y_img, img_top3_b2)), 2),
            "f1_max": calc_f1_max(y_img, img_top3_b2),
        },
        "pixel_auroc": round(100.0 * float(roc_auc_score(gt_masks.reshape(-1), pred_maps.reshape(-1))), 2),
        "pixel_ap": round(100.0 * float(average_precision_score(gt_masks.reshape(-1), pred_maps.reshape(-1))), 2),
    }
    # Normalized AUPRO@0.30 (AUC of PRO over FPR in [0, 0.30] divided by 0.30)
    neg_scores = pred_maps[gt_masks == 0]
    neg_total = float(neg_scores.size)
    cc_regions = []
    for i in range(V):
        if gt_masks[i].sum() == 0:
            continue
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
        if fpr > fpr_limit:
            continue
        overlaps = [float((r >= thr).mean()) for r in cc_regions]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))
    fprs.append(fpr_limit)
    pros.append(pros[-1])
    ord_i = np.argsort(fprs)
    res["normalized_aupro_030"] = round(100.0 * float(auc(np.array(fprs)[ord_i], np.array(pros)[ord_i]) / fpr_limit), 2)
    res["n_cc"] = len(cc_regions)
    return res, pred_maps, gt_masks

visa_audit = {
    "dataset_counts": {},
    "full_bank_k3": {f"r{r}": {} for r in [0, 1, 2, 3]},
    "sub200_seed42_k1": {"r0": {}, "r2": {}, "global": {}},
    "sample_selection_log": {},
}
vis_dict = {}

for p in PCBS:
    n_tr = len(splits[p]["train"])
    y_np = np.array(splits[p]["test_y"])
    visa_audit["dataset_counts"][p] = {
        "train_normal": n_tr,
        "test_normal": int((y_np == 0).sum()),
        "test_anomaly": int((y_np == 1).sum()),
    }
    print(f"  VisA {p}: train={n_tr}, test={len(y_np)} (nrm={(y_np==0).sum()}, anom={(y_np==1).sum()})", flush=True)
    F_ref = extract_visa_feats(splits[p]["train"])
    F_q   = extract_visa_feats(splits[p]["test_imgs"])

    # Full-bank K=3 sweep (r=0,1,2,3)
    maps_cache = {}
    for r in [0, 1, 2, 3]:
        am = visa_local_match(F_q, F_ref, rad=r, topk_nn=3)
        met, pmaps, gtm = visa_eval_full(am, splits[p]["test_masks"], y_np)
        visa_audit["full_bank_k3"][f"r{r}"][p] = met
        if r in (0, 2):
            maps_cache[r] = (pmaps, gtm)
        print(
            f"    [Full K=3 r={r}] top6(AP={met['img_top6_full']['ap']}, F1max={met['img_top6_full']['f1_max']}) "
            f"top3b2(AP={met['img_top3_border2']['ap']}, F1max={met['img_top3_border2']['f1_max']}) "
            f"P-AP={met['pixel_ap']} nAUPRO30={met['normalized_aupro_030']}",
            flush=True,
        )

    # 200-image deterministic subset (seed=42, K=1) for r=0, r=2, global
    rng_sub = np.random.default_rng(42)
    sub_idx = np.sort(rng_sub.choice(n_tr, size=200, replace=False))
    F_sub = F_ref[sub_idx]
    for tag, am in [
        ("r0", visa_local_match(F_q, F_sub, rad=0, topk_nn=1)),
        ("r2", visa_local_match(F_q, F_sub, rad=2, topk_nn=1)),
        ("global", visa_global_match(F_q, F_sub, topk_nn=1)),
    ]:
        met, _, _ = visa_eval_full(am, splits[p]["test_masks"], y_np)
        visa_audit["sub200_seed42_k1"][tag][p] = met

    # Transparent sample selection: best-gain, median-gain, and worst/failure-gain on contrast ratio (s2 - s0)
    pm0, gtm = maps_cache[0]
    pm2, _   = maps_cache[2]
    anom_idxs = [i for i, yv in enumerate(splits[p]["test_y"]) if yv == 1 and gtm[i].sum() >= 20]
    gains = []
    for i in anom_idxs:
        m = gtm[i] > 0
        s0 = float(pm0[i][m].mean() / (pm0[i][~m].mean() + 1e-6))
        s2 = float(pm2[i][m].mean() / (pm2[i][~m].mean() + 1e-6))
        gains.append((s2 - s0, i, s0, s2))
    gains.sort(key=lambda t: t[0])
    worst_rec  = gains[0]
    median_rec = gains[len(gains) // 2]
    best_rec   = gains[-1]
    visa_audit["sample_selection_log"][p] = {
        "n_eligible_anomalies": len(gains),
        "best":   {"idx": best_rec[1],   "file": os.path.basename(splits[p]["test_imgs"][best_rec[1]]),   "s0": round(best_rec[2], 3),   "s2": round(best_rec[3], 3),   "gain": round(best_rec[0], 3)},
        "median": {"idx": median_rec[1], "file": os.path.basename(splits[p]["test_imgs"][median_rec[1]]), "s0": round(median_rec[2], 3), "s2": round(median_rec[3], 3), "gain": round(median_rec[0], 3)},
        "worst":  {"idx": worst_rec[1],  "file": os.path.basename(splits[p]["test_imgs"][worst_rec[1]]),  "s0": round(worst_rec[2], 3),  "s2": round(worst_rec[3], 3),  "gain": round(worst_rec[0], 3)},
    }
    for label_k, rec in [("best", best_rec), ("median", median_rec), ("worst", worst_rec)]:
        ii = rec[1]
        im_vis = cv2.resize(cv2.cvtColor(cv2.imread(splits[p]["test_imgs"][ii]), cv2.COLOR_BGR2RGB), (EVAL_SIZE, EVAL_SIZE))
        vis_dict[f"visa_{p}_{label_k}_rgb"] = im_vis
        vis_dict[f"visa_{p}_{label_k}_gt"]  = gtm[ii]
        vis_dict[f"visa_{p}_{label_k}_r0"]  = pm0[ii]
        vis_dict[f"visa_{p}_{label_k}_r2"]  = pm2[ii]
    del F_ref, F_q, F_sub, maps_cache
    gc.collect()
    torch.cuda.empty_cache()

# Compute 4-board macro-averages
def add_macro(block):
    for rk, per_pcb in block.items():
        per_pcb["macro_avg_4pcb"] = {
            "img_top6_full": {
                m: round(float(np.mean([per_pcb[p]["img_top6_full"][m] for p in PCBS])), 2)
                for m in ("auroc", "ap", "f1_max")
            },
            "img_top3_border2": {
                m: round(float(np.mean([per_pcb[p]["img_top3_border2"][m] for p in PCBS])), 2)
                for m in ("auroc", "ap", "f1_max")
            },
            "pixel_auroc": round(float(np.mean([per_pcb[p]["pixel_auroc"] for p in PCBS])), 2),
            "pixel_ap": round(float(np.mean([per_pcb[p]["pixel_ap"] for p in PCBS])), 2),
            "normalized_aupro_030": round(float(np.mean([per_pcb[p]["normalized_aupro_030"] for p in PCBS])), 2),
        }

add_macro(visa_audit["full_bank_k3"])
add_macro(visa_audit["sub200_seed42_k1"])
np.savez_compressed(OUT_VISA_NPZ, **vis_dict)
print(f"VisA audit finished in {time.time() - t1:.1f}s -> {OUT_VISA_NPZ}", flush=True)
print("  Full K=3 macro:", json.dumps({k: v["macro_avg_4pcb"] for k, v in visa_audit["full_bank_k3"].items()}, indent=2), flush=True)

if VISA_ONLY:
    out_visa = {
        "mode": "visa_only",
        "environment_and_hardware": env_info,
        "visa_unified_audit": visa_audit,
        "total_seconds": round(time.time() - t_global, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out_visa, fp, indent=2)
    print(f"\n=== PUBLIC VisA-ONLY AUDIT DONE in {out_visa['total_seconds']}s -> {OUT_JSON} ===", flush=True)
    sys.exit(0)

# ==============================================================================
# 2. SAME-IMAGE, SAME-SHIFT, SAME-MASK FIG. 1 VERIFICATION
# ==============================================================================
print("\n=== [2] SAME-IMAGE SAME-SHIFT FIG. 1 MECHANISM AUDIT (B048-CN2 & B087-CN6) ===", flush=True)
kr = np.load(os.path.join(BASE_DSP, "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"].astype(np.int32)
Q_rgb = kr["Q_rgb"]  # (179, 10, 3, 224, 420) uint8
Y_any = kr["Y_any"].astype(np.float32)

# Find B048 (idx for bnum 48) CN2 (slot 1) and B087 (bnum 87) CN6 (slot 5)
fig1_audit = {}
fig1_arrays = {}
H_C, W_C = 224, 420
hann = np.outer(np.hanning(H_C), np.hanning(W_C)).astype(np.float32)

def grad_mag_f32(rgb_u8):
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)

# Use DINOv2-L already loaded on GPU
for tag, bnum, sl in [("B048_CN2_normal_glare", 48, 1), ("B087_CN6_solder_ball", 87, 5)]:
    bi = int(np.where(valid_bnums == bnum)[0][0])
    fold_b = bnum % 5
    # Training-only normal median reference strictly excluding fold_b
    tr_nrm = np.where(((valid_bnums % 5) != fold_b) & (Y_any[:, sl] < 0.5))[0]
    ref_u8 = np.median(Q_rgb[tr_nrm, sl], axis=0).astype(np.uint8).transpose(1, 2, 0)  # (224, 420, 3)
    q_u8   = Q_rgb[bi, sl].transpose(1, 2, 0)  # already Stage-2 registered real crop

    # Apply EXACT synthetic shift (+4 px x, +4 px y) to the SAME image
    M_shift = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    q_shifted = cv2.warpAffine(q_u8, M_shift, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Now apply EXACT Stage-2 cv2.phaseCorrelate refinement ON THAT SAME SHIFTED IMAGE
    g_ref = grad_mag_f32(ref_u8) * hann
    g_sh  = grad_mag_f32(q_shifted) * hann
    (dx, dy), resp = cv2.phaseCorrelate(g_ref, g_sh)
    sx = float(np.clip(-dx, -10.0, 10.0))
    sy = float(np.clip(-dy, -10.0, 10.0))
    M_fix = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float64)
    q_recovered = cv2.warpAffine(q_shifted, M_fix, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Identical interior mask (exclude 8-px border where synthetic shift replicates border)
    diff_before = np.abs(q_shifted.astype(np.float32) - ref_u8.astype(np.float32)).mean(axis=2) / 255.0
    diff_after  = np.abs(q_recovered.astype(np.float32) - ref_u8.astype(np.float32)).mean(axis=2) / 255.0
    diff_orig   = np.abs(q_u8.astype(np.float32) - ref_u8.astype(np.float32)).mean(axis=2) / 255.0
    mask_int = np.zeros((H_C, W_C), dtype=bool)
    mask_int[8:-8, 8:-8] = True

    # DINOv2-L r=0 vs r=2 anomaly map on the SAME shifted image using strictly training-fold normal bank
    with torch.no_grad():
        def ext_one(imgs_hwc):
            xs = [cv2.resize(im, (630, 336), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) for im in imgs_hwc]
            x = ((torch.from_numpy(np.stack(xs, 0)).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
            fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
            dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
            return F.normalize(dm, dim=1, eps=1e-5).half()

        # Extract training bank for this slot
        bank_list = []
        for s0 in range(0, len(tr_nrm), 16):
            ims = [Q_rgb[idx, sl].transpose(1, 2, 0) for idx in tr_nrm[s0:s0 + 16]]
            bank_list.append(ext_one(ims).cpu())
        F_bank = torch.cat(bank_list, dim=0)  # (Ms, 1024, 24, 45)
        F_qsh  = ext_one([q_shifted]).cpu()   # (1, 1024, 24, 45)

        def match_24x45(Fq, Fb, rad):
            V, C, H, W = Fq.shape
            M, HW = Fb.shape[0], H * W
            qf = Fq.permute(2, 3, 0, 1).reshape(HW, V, C).to(device)
            bk = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            idx_a = torch.arange(HW, device=device)
            yy, xx = idx_a // W, idx_a % W
            for ddy in range(-rad, rad + 1):
                for ddx in range(-rad, rad + 1):
                    rs = torch.roll(Fb, shifts=(ddy, ddx), dims=(2, 3)) if (ddy or ddx) else Fb
                    rf = rs.permute(2, 3, 1, 0).reshape(HW, C, M).to(device)
                    sims = torch.bmm(qf, rf)
                    if ddy or ddx:
                        bad = ((yy - ddy) < 0) | ((yy - ddy) >= H) | ((xx - ddx) < 0) | ((xx - ddx) >= W)
                        sims[bad] = -2.0
                    ts = torch.topk(sims, k=3, dim=2).values
                    bk = torch.topk(torch.cat([bk, ts], dim=2), k=3, dim=2).values
            return (1.0 - bk.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(H, W).cpu().numpy()

        map_r0 = match_24x45(F_qsh, F_bank, rad=0)
        map_r2 = match_24x45(F_qsh, F_bank, rad=2)

    fig1_audit[tag] = {
        "board": bnum,
        "slot": f"CN{sl + 1}",
        "synthetic_shift_xy_px": [4.0, 4.0],
        "phaseCorrelate_recovered_xy_px": [round(sx, 3), round(sy, 3)],
        "phaseCorrelate_response": round(float(resp), 4),
        "interior_mean_diff_shifted": round(float(diff_before[mask_int].mean()), 4),
        "interior_mean_diff_after_stage2": round(float(diff_after[mask_int].mean()), 4),
        "interior_mean_diff_original_real": round(float(diff_orig[mask_int].mean()), 4),
        "dino_r0_interior_max": round(float(map_r0[1:-1, 1:-1].max()), 4),
        "dino_r2_interior_max": round(float(map_r2[1:-1, 1:-1].max()), 4),
        "dino_r0_top3_mean": round(float(np.sort(map_r0[1:-1, 1:-1].reshape(-1))[-3:].mean()), 4),
        "dino_r2_top3_mean": round(float(np.sort(map_r2[1:-1, 1:-1].reshape(-1))[-3:].mean()), 4),
    }
    fig1_arrays[f"{tag}_ref"] = ref_u8
    fig1_arrays[f"{tag}_q_orig"] = q_u8
    fig1_arrays[f"{tag}_q_shifted"] = q_shifted
    fig1_arrays[f"{tag}_q_recovered"] = q_recovered
    fig1_arrays[f"{tag}_diff_shifted"] = diff_before.astype(np.float32)
    fig1_arrays[f"{tag}_diff_recovered"] = diff_after.astype(np.float32)
    fig1_arrays[f"{tag}_dino_r0"] = map_r0.astype(np.float32)
    fig1_arrays[f"{tag}_dino_r2"] = map_r2.astype(np.float32)
    print(f"  {tag}: {fig1_audit[tag]}", flush=True)

np.savez_compressed(OUT_FIG1_NPZ, **fig1_arrays)

# ==============================================================================
# 3. TABLE 6 UNIFIED TIMING & PEAK VRAM BENCHMARK ON RTX A5000 (10 slots/board)
# ==============================================================================
print("\n=== [3] TABLE 6 UNIFIED TIMING & VRAM BENCHMARK (warmup=5, repeats=20, 10 slots/board) ===", flush=True)
wrn = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).to(device).half().eval()
sod128 = RefDiffNetV6DualClass(width=1.25).to(device).eval()
sod192 = RefDiffNetV6DualClass(width=1.25).to(device).eval()
hr224  = FullResCenterNetFPNV7().to(device).eval()
fdss   = FDSSNet().to(device).eval()

q10 = torch.from_numpy(Q_rgb[0].astype(np.float32) / 255.0).to(device)  # (10, 3, 224, 420)
m10 = torch.from_numpy(Q_rgb[1].astype(np.float32) / 255.0).to(device)
md10 = torch.full((10, 1, 224, 420), 0.05, device=device, dtype=torch.float32)

# Pre-build dummy slot normal banks on GPU (M=115 typical per-slot bank size)
bank_dino = F.normalize(torch.randn((10, 115, 1024, 24, 45), device=device, dtype=torch.float16), dim=2)
bank_wrn  = F.normalize(torch.randn((10, 115, 512, 28, 53), device=device, dtype=torch.float16), dim=2)

def bench_gpu(fn, warmup=5, repeats=20):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    peak_bytes = torch.cuda.max_memory_allocated(device)
    return {
        "mean_ms": round(float(np.mean(times)), 2),
        "std_ms": round(float(np.std(times, ddof=1)), 2),
        "median_ms": round(float(np.median(times)), 2),
        "peak_vram_gib": round(float(peak_bytes / (1024 ** 3)), 3),
        "peak_vram_mib": round(float(peak_bytes / (1024 ** 2)), 1),
    }

def run_b1(tta=1):
    flips_list = ([],) if tta == 1 else ([], [3], [2], [2, 3])
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for fl in flips_list:
            q_t = torch.flip(q10, dims=fl) if fl else q10
            m_t = torch.flip(m10, dims=fl) if fl else m10
            md_t = torch.flip(md10, dims=fl) if fl else md10
            sod128(build_15ch_gpu(q_t, m_t, md_t, 128, 256))
            sod192(build_15ch_gpu(q_t, m_t, md_t, 192, 384))
            hr224(build_17ch_gpu(q_t, m_t, md_t))

def run_fdss(tta=1):
    flips_list = ([],) if tta == 1 else ([], [3], [2], [2, 3])
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for fl in flips_list:
            q_t = torch.flip(q10, dims=fl) if fl else q10
            m_t = torch.flip(m10, dims=fl) if fl else m10
            md_t = torch.flip(md10, dims=fl) if fl else md10
            fdss(q_t, m_t, md_t)

def run_found_extract():
    with torch.amp.autocast("cuda", dtype=torch.float16):
        xd = (F.interpolate(q10, size=(336, 630), mode="bilinear", align_corners=False) - IM_MEAN) / IM_STD
        fs = dl.forward_intermediates(xd.half(), indices=[11, 17], intermediates_only=True)
        fd_out = F.normalize(0.5 * (F.normalize(fs[0].float(), dim=1) + F.normalize(fs[1].float(), dim=1)), dim=1).half()
        xw = (q10 - IM_MEAN) / IM_STD
        fw_out = F.normalize(wrn(xw.half())[0].float(), dim=1).half()
    return fd_out, fw_out

def run_local_match_board(fq_d, fq_w, rad=2):
    # Fast per-slot vectorized shift match for 1 board (10 slots)
    for fq, bk in [(fq_d, bank_dino), (fq_w, bank_wrn)]:
        _, C, H, W = fq.shape
        for s in range(10):
            q_s = fq[s:s+1]  # (1, C, H, W)
            b_s = bk[s]      # (M, C, H, W)
            best = torch.full((b_s.shape[0], H, W), -2.0, device=device, dtype=torch.float16)
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    # Slice-based shift (zero wrap-around, faster than torch.roll!)
                    y0q, y1q = max(0, dy), min(H, H + dy)
                    x0q, x1q = max(0, dx), min(W, W + dx)
                    y0b, y1b = max(0, -dy), min(H, H - dy)
                    x0b, x1b = max(0, -dx), min(W, W - dx)
                    sim = (q_s[:, :, y0q:y1q, x0q:x1q] * b_s[:, :, y0b:y1b, x0b:x1b]).sum(dim=1)
                    best[:, y0q:y1q, x0q:x1q] = torch.maximum(best[:, y0q:y1q, x0q:x1q], sim)
            _ = best.topk(3, dim=0).values

def run_global_match_board(fq_d):
    _, C, H, W = fq_d.shape
    for s in range(10):
        q2 = fq_d[s].permute(1, 2, 0).reshape(H * W, C)
        bT = bank_dino[s].permute(1, 0, 2, 3).reshape(C, -1)
        _ = torch.matmul(q2, bT).topk(3, dim=1).values

fq_d_c, fq_w_c = run_found_extract()
timing_bench = {
    "protocol": {"warmup_boards": 5, "repeats": 20, "batch_slots_per_board": 10, "precision": "FP16 autocast", "scope": "GPU compute from resident tensors + H2D separately"},
    "h2d_10slots_ms": bench_gpu(lambda: torch.from_numpy(Q_rgb[0]).to(device, non_blocking=False)),
    "branch1_1x_noTTA": bench_gpu(lambda: run_b1(tta=1)),
    "branch1_4x_TTA": bench_gpu(lambda: run_b1(tta=4)),
    "fdss_1x_noTTA": bench_gpu(lambda: run_fdss(tta=1)),
    "fdss_4x_TTA": bench_gpu(lambda: run_fdss(tta=4)),
    "dinov2L_plus_wrn50_extract": bench_gpu(run_found_extract),
    "slice_local_shift_r2_both_backbones": bench_gpu(lambda: run_local_match_board(fq_d_c, fq_w_c, rad=2)),
    "global_match_dinov2L_only": bench_gpu(lambda: run_global_match_board(fq_d_c)),
    "lite_fdss_gpu_1x_noTTA": bench_gpu(lambda: (run_b1(1), run_fdss(1), run_local_match_board(*run_found_extract(), rad=2))),
    "lite_fdss_gpu_4x_TTA": bench_gpu(lambda: (run_b1(4), run_fdss(4), run_local_match_board(*run_found_extract(), rad=2))),
}
print("Timing results:", json.dumps(timing_bench, indent=2), flush=True)

out = {
    "environment_and_hardware": env_info,
    "visa_unified_audit": visa_audit,
    "fig1_same_shift_audit": fig1_audit,
    "table6_timing_vram_benchmark": timing_bench,
    "total_seconds": round(time.time() - t_global, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as fp:
    json.dump(out, fp, indent=2)
print(f"\n=== ALL AUDIT BENCHMARKS DONE in {out['total_seconds']}s -> {OUT_JSON} ===", flush=True)
