# -*- coding: utf-8 -*-
"""
Complete End-to-End Supervised Fusion Evaluation on Public VisA PCB (pcb1-pcb4, 4,416 images)
=============================================================================================
Directly tests whether the full RefFound-AOI end-to-end pipeline transfers to FOUR completely
different PCB assembly layouts WITHOUT any original factory line calibration or slot crops:
  - Layouts: VisA pcb1 (1,104), pcb2 (1,101), pcb3 (1,106), pcb4 (1,105) -> 4,416 images total
  - Protocol: Strict zero-leakage stratified 5x4 outer-fold isolated nested CV per layout
      * Stage-1 coarse board registration: ORB+RANSAC 2D similarity to a single fixed normal
        anchor image per layout (zero defect labels, zero multi-board statistics).
      * Strictly inside EVERY training split (10 inner 3-fold splits + 5 outer 4-fold splits):
          - Stage-2 Hann-windowed Sobel phase-correlation sub-pixel refinement (256x256 RGB)
          - Eq. (3) masked photometric gain reference M_phot + optical median/MAD templates
          - Frozen DINOv2-L (336x336 -> 24x24, blocks 11+17) & WRN50-2 (256x256 -> 32x32, stg 2)
          - Boundary-masked local-shift (r=2, Knn=3, 1-cell border excluded) per-layout normal banks
          - Branch 1 optical differencing: RefDiffNet-128 (15ch), RefDiffNet-192 (15ch), HR-FPN-256 (17ch)
          - Optional glare/wavelet branch: FDSS-Net (256x256 dual-stream dichromatic + Haar DWT/FFT)
          - Branch 3 residual verification heads: ResHead-DINOv2L & ResHead-WRN50 (LR + 3-seed MLP)
          - Non-negative L2 fusion weights + inner-OOF locked operating thresholds (1% & 2% FPR)
      * Compares: DINOv2L_Scalar_Unlabeled, Branch1_Nested, Lite_Scalar_Nested,
        Lite_Residual_Nested, Lite_Scalar_FDSS_Nested, Lite_Residual_FDSS_Nested,
        plus EqualWt controls, under both 4x TTA and 1x no-TTA.
      * Saves per-split caches for crash-safe resumability + outer-fold checkpoints + reload parity.
"""
import os, sys, csv, gc, json, time, math, random, argparse, itertools
from concurrent.futures import ThreadPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = os.environ.get("HF_HOME", r"D:\pcba_b4_inference_20261123\.hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = os.environ.get("TORCH_HOME", r"D:\pcba_b4_inference_20261123\.torch_cache")

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import timm

VISA_DIR = os.environ.get("VISA_DIR", r"D:\pcba_b4_inference_20261123\datasets\VisA_pcb")
OUT_DIR  = os.environ.get("VISA_E2E_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "visa_e2e_outputs"))
os.makedirs(OUT_DIR, exist_ok=True)

H_F, W_F = 256, 256
H_D, W_D = 336, 336  # Native DINOv2-L resolution (no edge cropping, no 256->336 blur)

device = torch.device("cuda")
assert torch.cuda.is_available(), "CUDA GPU required!"
torch.backends.cudnn.benchmark = True


def set_seed(sd=42):
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)


def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def grad_mag_f32(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


# ==============================================================================
# EXACT REFFOUND-AOI ARCHITECTURES (ADAPTED CLEANLY TO 256x256 BINARY VisA)
# ==============================================================================
sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0
sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0


def build_15ch_gpu(q, m, mad, H, W):
    ql = q.mean(dim=1, keepdim=True)
    ml = m.mean(dim=1, keepdim=True)
    vm = ((ql > 0.031) & (ql < 0.667) & (ml > 0.031) & (ml < 0.667)).float()
    gain = ((ml * vm).sum(dim=(2, 3), keepdim=True) / (ql * vm).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
    qn = (q * gain).clamp(0.0, 1.0)
    if H != H_F or W != W_F:
        qn = F.interpolate(qn, size=(H, W), mode="area")
        mn = F.interpolate(m, size=(H, W), mode="area")
        mdn = F.interpolate(mad, size=(H, W), mode="area")
    else:
        mn, mdn = m, mad
    diff = (qn - mn) * (255.0 / 42.0)
    return torch.cat([
        qn, mn,
        F.relu(diff).clamp(0.0, 4.0),
        F.relu(-diff).clamp(0.0, 4.0),
        ((qn - mn).abs() / mdn / 3.0).clamp(0.0, 4.0),
    ], dim=1)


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
    return torch.cat([
        qn, m,
        F.relu(diff).clamp(0.0, 4.0),
        F.relu(-diff).clamp(0.0, 4.0),
        hp_diff, ed_diff, zdiff,
    ], dim=1)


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
        self.skip = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
            if (stride != 1 or cin != cout) else nn.Identity()
        )

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class RefDiffNetV6Binary(nn.Module):
    """Exact RefDiffNetV6 architecture (15-ch optical diff) for binary defect detection."""
    def __init__(self, width=1.25):
        super().__init__()
        c0, c1, c2, c3 = int(32 * width), int(56 * width), int(96 * width), int(144 * width)
        self.stem = nn.Sequential(nn.Conv2d(15, c0, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c0), nn.SiLU(inplace=True))
        self.s1 = ResSE(c0, c1, stride=2)
        self.s2 = ResSE(c1, c2, stride=2)
        self.s3a = ResSE(c2, c3, stride=1, dilation=1)
        self.s3b = ResSE(c3, c3, stride=1, dilation=2)
        self.head = nn.Sequential(
            nn.Conv2d(c3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Dropout2d(0.25), nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        h = self.s3b(self.s3a(self.s2(self.s1(self.stem(x)))))
        s = self.head(h).squeeze(1)
        f = s.flatten(1)
        logit = 0.55 * f.max(1).values + 0.35 * f.topk(4, 1).values.mean(1) + 0.10 * f.topk(8, 1).values.mean(1)
        return logit


class CBAM(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Conv2d(ch, max(8, ch // r), 1), nn.SiLU(inplace=True), nn.Conv2d(max(8, ch // r), ch, 1))
        self.sp = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        x = x * torch.sigmoid(self.fc(F.adaptive_avg_pool2d(x, 1) + F.adaptive_max_pool2d(x, 1)))
        return x * torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))


class ResCBAM(nn.Module):
    def __init__(self, ci, co, stride=1, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, stride=1, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(co)
        self.cbam = CBAM(co)
        self.skip = (
            nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride, bias=False), nn.BatchNorm2d(co))
            if (stride != 1 or ci != co) else nn.Identity()
        )

    def forward(self, x):
        return F.silu(self.cbam(self.b2(self.c2(F.silu(self.b1(self.c1(x)))))) + self.skip(x))


class FullResCenterNetFPNBinary(nn.Module):
    """Exact FullResCenterNetFPNV7 architecture (17-ch FPN+CBAM) with dynamic feature sizes."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(17, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(inplace=True),
            ResCBAM(24, 40, stride=1),
        )
        self.enc1 = ResCBAM(40, 64, stride=2)
        self.enc2 = ResCBAM(64, 96, stride=2)
        self.enc3 = nn.Sequential(ResCBAM(96, 128, stride=2), ResCBAM(128, 128, stride=1, dilation=2))
        self.lat2 = nn.Conv2d(96, 80, 1, bias=False)
        self.dec2 = ResCBAM(128 + 80, 88, stride=1)
        self.lat1 = nn.Conv2d(64, 64, 1, bias=False)
        self.dec1 = ResCBAM(88 + 64, 80, stride=1)
        self.head = nn.Sequential(
            nn.Conv2d(80, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            nn.Dropout2d(0.22), nn.Conv2d(48, 1, 1),
        )

    def forward(self, x17):
        s0 = self.stem(x17)
        e1 = self.enc1(s0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), self.lat2(e2)], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), self.lat1(e1)], dim=1))
        s = self.head(d1).squeeze(1)
        f = s.flatten(1)
        return 0.50 * f.max(1).values + 0.35 * f.topk(4, 1).values.mean(1) + 0.15 * f.topk(12, 1).values.mean(1)


class DSPWaveletDiffuseFrontEnd(nn.Module):
    def __init__(self, H=256, W=256):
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

    def _shift_min_abs_noboundwrap(self, fq, fm):
        best = (fq - fm).abs()
        _, _, H, W = fq.shape
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y0q, y1q = max(0, dy), min(H, H + dy)
            x0q, x1q = max(0, dx), min(W, W + dx)
            y0m, y1m = max(0, -dy), min(H, H - dy)
            x0m, x1m = max(0, -dx), min(W, W - dx)
            diff = (fq[:, :, y0q:y1q, x0q:x1q] - fm[:, :, y0m:y1m, x0m:x1m]).abs()
            best[:, :, y0q:y1q, x0q:x1q] = torch.minimum(best[:, :, y0q:y1q, x0q:x1q], diff)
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
        dwt_lum = self._shift_min_abs_noboundwrap(self._dwt_hf(qn_l), self._dwt_hf(m_l)) * 5.0
        dwt_sf = self._shift_min_abs_noboundwrap(self._dwt_hf(q_sf.mean(dim=1, keepdim=True)), self._dwt_hf(m_sf.mean(dim=1, keepdim=True))) * 6.0
        fft_q = torch.fft.irfft2(torch.fft.rfft2(qn_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_m = torch.fft.irfft2(torch.fft.rfft2(m_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_res = self._shift_min_abs_noboundwrap(fft_q, fft_m) * (1.0 - 0.65 * spec_gate) * 6.0
        freq_7 = torch.cat([dwt_lum, dwt_sf, F.avg_pool2d(fft_res, 2, 2)], dim=1).clamp(0.0, 5.0)
        return spatial_7, freq_7


class FDSSNetBinary(nn.Module):
    """Exact FDSSNet architecture (dual-stream spatial + Haar DWT/FFT) for 256x256 binary VisA."""
    def __init__(self, H=256, W=256):
        super().__init__()
        self.fe = DSPWaveletDiffuseFrontEnd(H, W)
        self.sp_stem = nn.Sequential(nn.Conv2d(7, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(), ResSE(24, 36, stride=2))
        self.fr_stem = nn.Sequential(nn.Conv2d(7, 28, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(28), nn.SiLU(), ResSE(28, 36, stride=2))
        self.gate_sp = nn.Sequential(nn.Conv2d(72, 36, 1), nn.Sigmoid())
        self.gate_fr = nn.Sequential(nn.Conv2d(72, 36, 1), nn.Sigmoid())
        self.body1 = ResSE(72, 96, stride=2)
        self.body2 = ResSE(96, 128, stride=1, dilation=2)
        self.body3 = ResSE(128, 128, stride=1)
        self.head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(), nn.Dropout2d(0.20), nn.Conv2d(64, 1, 1))

    def forward(self, q, m, md):
        sp7, fr7 = self.fe(q, m, md)
        sp = self.sp_stem(sp7); fr = self.fr_stem(fr7)
        cat = torch.cat([sp, fr], dim=1)
        fused = torch.cat([sp * (0.5 + self.gate_sp(cat)), fr * (0.5 + self.gate_fr(cat))], dim=1)
        hmap = self.head(self.body3(self.body2(self.body1(fused)))).squeeze(1)
        flat = hmap.flatten(1)
        return 0.55 * flat.max(dim=1).values + 0.30 * flat.topk(4, dim=1).values.mean(dim=1) + 0.15 * flat.topk(10, dim=1).values.mean(dim=1)


class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(d_e, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(224, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1))

    def forward(self, xe, xt):
        return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)


# ==============================================================================
# FROZEN BACKBONES (OFFLINE LOCAL CACHE, MOVED TO GPU ON DEMAND FOR 6GB VRAM)
# ==============================================================================
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

print("[Init] Loading frozen DINOv2-L and WRN50-2 from local offline HF cache...", flush=True)
DINO_MODEL = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).eval()
WRN_MODEL  = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).eval()
for p in DINO_MODEL.parameters():
    p.requires_grad = False
for p in WRN_MODEL.parameters():
    p.requires_grad = False


# ==============================================================================
# STAGE-1 (ORB+RANSAC) & STAGE-2 (HANN SOBEL PHASE CORRELATION) FOR VisA PCBs
# ==============================================================================
HANN_336 = cv2.createHanningWindow((W_D, H_D), cv2.CV_32F)


def load_and_stage1_align_pcb(pcb_name):
    """Load all VisA images for pcb_name and run tight-gated Stage-1 ORB+RANSAC (zero edge crop) at native 336x336."""
    csv_path = os.path.join(VISA_DIR, "split_csv", "1cls.csv")
    img_paths, labels = [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["object"] != pcb_name:
                continue
            fp = os.path.join(VISA_DIR, row["image"].replace("/", os.sep))
            img_paths.append(fp)
            labels.append(0 if row["label"] == "normal" else 1)
    labels = np.array(labels, dtype=np.float32)
    N = len(img_paths)
    assert N > 1000 and int(labels.sum()) == 100, f"Unexpected VisA {pcb_name} counts: N={N}, pos={labels.sum()}"

    # Single fixed label-free normal anchor (first normal image in official CSV, zero multi-board stats)
    anchor_idx = int(np.where(labels < 0.5)[0][0])
    anchor_bgr = imread_unicode(img_paths[anchor_idx])
    H0, W0 = anchor_bgr.shape[:2]

    orb0 = cv2.ORB_create(nfeatures=4000)
    anc_half = cv2.cvtColor(cv2.resize(anchor_bgr, (W0 // 2, H0 // 2)), cv2.COLOR_BGR2GRAY)
    kp_r, des_r = orb0.detectAndCompute(anc_half, None)

    s1_336 = np.zeros((N, H_D, W_D, 3), dtype=np.uint8)
    raw_256 = np.zeros((N, H_F, W_F, 3), dtype=np.uint8)
    inlier_ratios = np.zeros(N, dtype=np.float32)
    accepted = np.zeros(N, dtype=np.bool_)
    rot180 = np.zeros(N, dtype=np.bool_)

    def _align_one(i):
        im = imread_unicode(img_paths[i])
        r256 = cv2.resize(im, (W_F, H_F), interpolation=cv2.INTER_AREA)
        r336 = cv2.resize(im, (W_D, H_D), interpolation=cv2.INTER_AREA)
        if i == anchor_idx:
            return i, r336, r256, 1.0, True, False
        orb = cv2.ORB_create(nfeatures=4000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        h, w = im.shape[:2]
        g = cv2.cvtColor(cv2.resize(im, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(g, None)
        if des is None or len(kp) < 20:
            return i, r336, r256, 0.0, False, False
        ms = sorted(bf.match(des, des_r), key=lambda x: x.distance)[:450]
        if len(ms) < 15:
            return i, r336, r256, 0.0, False, False
        pts_q = np.float32([kp[m.queryIdx].pt for m in ms]) * 2.0
        pts_r = np.float32([kp_r[m.trainIdx].pt for m in ms]) * 2.0
        M, inl = cv2.estimateAffinePartial2D(pts_q, pts_r, method=cv2.RANSAC, ransacReprojThreshold=6.0, maxIters=3000)
        rat = float(inl.mean()) if inl is not None else 0.0
        n_inl = int(inl.sum()) if inl is not None else 0
        if M is None or n_inl < 20:
            return i, r336, r256, rat, False, False
        sc = float(math.hypot(M[0, 0], M[0, 1]))
        ang = abs(math.degrees(math.atan2(M[1, 0], M[0, 0])))
        if not (0.94 <= sc <= 1.06):
            return i, r336, r256, rat, False, False
        warped = cv2.warpAffine(im, M, (W0, H0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return i, cv2.resize(warped, (W_D, H_D), interpolation=cv2.INTER_AREA), r256, rat, True, (ang > 150.0)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, p_im, r256, rat, acc, is180 in ex.map(_align_one, range(N)):
            s1_336[i] = p_im
            raw_256[i] = r256
            inlier_ratios[i] = rat
            accepted[i] = acc
            rot180[i] = is180

    nrm_idx = np.where(labels < 0.5)[0]
    s1_256_diag = np.array([cv2.resize(s1_336[i], (W_F, H_F), interpolation=cv2.INTER_AREA) for i in nrm_idx[:250]])
    med_raw = np.median(raw_256[nrm_idx[:100]], axis=0).astype(np.float32)
    med_s1  = np.median(s1_256_diag[:100], axis=0).astype(np.float32)
    res_raw = float(np.abs(raw_256[nrm_idx[100:250], 16:-16, 16:-16].astype(np.float32) - med_raw[16:-16, 16:-16]).mean() / 255.0)
    res_s1  = float(np.abs(s1_256_diag[100:250, 16:-16, 16:-16].astype(np.float32) - med_s1[16:-16, 16:-16]).mean() / 255.0)

    s1_stats = {
        "N": N,
        "n_normal": int((labels < 0.5).sum()),
        "n_anomaly": int((labels > 0.5).sum()),
        "raw_shape": [H0, W0],
        "anchor_rel": os.path.relpath(img_paths[anchor_idx], VISA_DIR),
        "stage1_accepted_pct": round(100.0 * float(accepted.mean()), 2),
        "n_rot180_corrected": int(rot180.sum()),
        "inlier_ratio_median": round(float(np.median(inlier_ratios)), 4),
        "interior_residual_raw": round(res_raw, 4),
        "interior_residual_stage1": round(res_s1, 4),
    }
    del raw_256, s1_256_diag
    return img_paths, labels, s1_336, s1_stats


def build_split_isolated_inputs(s1_336, labels, tr_mask, active_indices):
    """Build Stage-2 templates, aligned 336x336 & 256x256 RGB (no edge crop), Eq.(3) M_phot, and med/MAD STRICTLY from tr_mask."""
    N = len(labels)
    tr_nrm = np.where(tr_mask & (labels < 0.5))[0]
    med0 = np.median(s1_336[tr_nrm], axis=0).astype(np.uint8)
    tpl_grad = grad_mag_f32(med0) * HANN_336

    raw_336 = np.zeros((N, 3, H_D, W_D), dtype=np.float32)
    raw_256 = np.zeros((N, 3, H_F, W_F), dtype=np.float32)
    shifts_mag = []

    def _s2(bi):
        im = s1_336[bi]
        g_cur = grad_mag_f32(im) * HANN_336
        (dx, dy), _ = cv2.phaseCorrelate(tpl_grad, g_cur)
        sx = float(np.clip(-dx, -16.0, 16.0))
        sy = float(np.clip(-dy, -16.0, 16.0))
        M_sub = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float64)
        fine336 = cv2.warpAffine(im, M_sub, (W_D, H_D), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        fine256 = cv2.resize(fine336, (W_F, H_F), interpolation=cv2.INTER_AREA)
        rgb336 = fine336[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        rgb256 = fine256[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return bi, rgb336, rgb256, float(math.hypot(sx, sy))

    with ThreadPoolExecutor(max_workers=8) as ex:
        for bi, r336, r256, sm in ex.map(_s2, active_indices):
            raw_336[bi] = r336
            raw_256[bi] = r256
            shifts_mag.append(sm)

    # Eq. (3) masked photometric gain reference strictly from Stage-2-aligned training normal boards
    M_phot = np.median(raw_256[tr_nrm], axis=0)  # (3, 256, 256)
    ml = M_phot.mean(axis=0)
    m_valid = (ml > 0.031) & (ml < 0.667)

    Q_336 = np.zeros((N, 3, H_D, W_D), dtype=np.float32)
    Q_norm = np.zeros((N, 3, H_F, W_F), dtype=np.float32)
    for bi in active_indices:
        q = raw_256[bi]
        ql = q.mean(axis=0)
        vm = m_valid & (ql > 0.031) & (ql < 0.667)
        if int(vm.sum()) > 200:
            gain = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55))
        else:
            gain = 1.0
        Q_norm[bi] = np.clip(q * gain, 0.0, 1.0)
        Q_336[bi]  = np.clip(raw_336[bi] * gain, 0.0, 1.0)

    stack = Q_norm[tr_nrm]
    med = np.median(stack, axis=0)  # (3, 256, 256)
    mad = np.clip(np.median(np.abs(stack - med[None]), axis=0).mean(axis=0, keepdims=True), 0.015, 0.25)  # (1, 256, 256)
    s2_diag = {
        "s2_shift_mean_px": round(float(np.mean(shifts_mag)), 3),
        "s2_shift_p95_px": round(float(np.percentile(shifts_mag, 95)), 3),
    }
    del raw_336, raw_256
    return Q_norm, Q_336, med, mad, s2_diag


@torch.no_grad()
def extract_split_features(Q_norm, Q_336, active_indices):
    """Extract frozen DINOv2-L (native 336x336 -> 24x24, blocks 11+17) and WRN50-2 (256x256 -> 32x32, stg 2)."""
    N = Q_norm.shape[0]
    feats_d = torch.zeros((N, 1024, 24, 24), dtype=torch.float16)
    feats_w = torch.zeros((N, 512, 32, 32), dtype=torch.float16)
    Q_act_d = Q_336[active_indices]
    Q_act_w = Q_norm[active_indices]

    DINO_MODEL.to(device)
    out_d = []
    for i in range(0, len(Q_act_d), 12):
        x = (torch.from_numpy(Q_act_d[i:i + 12]).to(device) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            outs = DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
        out_d.append(fc)
    DINO_MODEL.cpu()
    cat_d = torch.cat(out_d, dim=0)
    for k, bi in enumerate(active_indices):
        feats_d[bi] = cat_d[k]
    del out_d, cat_d
    torch.cuda.empty_cache()

    WRN_MODEL.to(device)
    out_w = []
    for i in range(0, len(Q_act_w), 32):
        x = (torch.from_numpy(Q_act_w[i:i + 32]).to(device) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            o = WRN_MODEL(x)[0].float()
        out_w.append(F.normalize(o, dim=1).half().cpu())
    WRN_MODEL.cpu()
    cat_w = torch.cat(out_w, dim=0)
    for k, bi in enumerate(active_indices):
        feats_w[bi] = cat_w[k]
    del out_w, cat_w
    torch.cuda.empty_cache()
    return feats_d, feats_w


@torch.no_grad()
def compute_boundary_masked_residuals(feats_4d, labels, tr_mask, eval_lists, r=2):
    """Exact RefFound-AOI boundary-masked local-shift matching (r=2, Knn=3, 1-cell border excluded), chunked for 6GB VRAM."""
    _, C, H, W = feats_4d.shape
    HW = H * W
    tr_b = np.where(tr_mask)[0].tolist()
    tr_nrm = [b for b in tr_b if labels[b] < 0.5]
    M = len(tr_nrm)
    b2m = {b: mi for mi, b in enumerate(tr_nrm)}
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

    r_hwmc = feats_4d[tr_nrm].permute(2, 3, 0, 1).reshape(HW, M, C).contiguous().to(device)  # Single ~0.94 GB fp16 tensor

    def pool_self(q_vchw, ref_vchw, dist_vhw):
        V = q_vchw.shape[0]
        delta = q_vchw.float() - ref_vchw.float()
        qf = q_vchw.float()
        inner = dist_vhw[:, 1:-1, 1:-1].reshape(V, -1)
        s_sorted, _ = torch.sort(inner, dim=1)
        q95_idx = int(0.95 * (inner.shape[1] - 1))
        stats = torch.stack([
            s_sorted[:, -1],
            s_sorted[:, -3:].mean(dim=1),
            s_sorted[:, -5:].mean(dim=1),
            s_sorted[:, -10:].mean(dim=1),
            inner.mean(dim=1),
            inner.std(dim=1),
            s_sorted[:, q95_idx],
            s_sorted[:, -1] - inner.mean(dim=1),
        ], dim=1)
        arg_in = torch.argmax(inner, dim=1)
        sy = (arg_in // (W - 2) + 1).cpu().numpy()
        sx = (arg_in % (W - 2) + 1).cpu().numpy()
        q_self = torch.empty((V, C), device=device, dtype=torch.float16)
        d_self = torch.empty((V, C), device=device, dtype=torch.float16)
        for vi in range(V):
            y1, y2 = max(0, int(sy[vi]) - 1), min(H, int(sy[vi]) + 2)
            x1, x2 = max(0, int(sx[vi]) - 1), min(W, int(sx[vi]) + 2)
            wl = dist_vhw[vi, y1:y2, x1:x2]
            ws = torch.softmax(wl.reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
            q_self[vi] = (qf[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            d_self[vi] = (delta[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        k1 = max(1, int(round(0.01 * inner.shape[1])))
        sc_t1 = s_sorted[:, -k1:].mean(dim=1).cpu().numpy()
        sc_t3 = s_sorted[:, -3:].mean(dim=1).cpu().numpy()
        return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy(), sc_t1, sc_t3

    def query_subset(b_list, exclude_self):
        # Process queries in batches of 160 to stay comfortably under 3 GB peak VRAM on RTX 2060
        V_tot = len(b_list)
        qs_all = np.zeros((V_tot, C), dtype=np.float16)
        ds_all = np.zeros((V_tot, C), dtype=np.float16)
        st_all = np.zeros((V_tot, 8), dtype=np.float32)
        t1_all = np.zeros(V_tot, dtype=np.float64)
        t3_all = np.zeros(V_tot, dtype=np.float64)

        hw_step = 192 if C == 1024 else 256
        for q0 in range(0, V_tot, 160):
            q1 = min(V_tot, q0 + 160)
            sub_b = b_list[q0:q1]
            V = len(sub_b)
            q_gpu = feats_4d[sub_b].to(device)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            self_mask = None
            if exclude_self:
                sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                for vi, b in enumerate(sub_b):
                    if b in b2m:
                        sm[vi, b2m[b]] = True
                if sm.any():
                    self_mask = sm.unsqueeze(0)
            best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            best_m = torch.zeros((HW, V), device=device, dtype=torch.long)
            best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)

            for si, (dy, dx) in enumerate(shifts):
                bad_hw = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
                for h0 in range(0, HW, hw_step):
                    h1 = min(HW, h0 + hw_step)
                    src_hw = (((yy_all[h0:h1] - dy) % H) * W + ((xx_all[h0:h1] - dx) % W)) if (dy or dx) else idx_all[h0:h1]
                    rf_chunk = r_hwmc[src_hw].transpose(1, 2)  # (chunk, C, M)
                    sims = torch.bmm(qf[h0:h1], rf_chunk)
                    if bad_hw is not None and bad_hw[h0:h1].any():
                        sims[bad_hw[h0:h1]] = -2.0
                    if self_mask is not None:
                        sims.masked_fill_(self_mask, -2.0)
                    ms, am = sims.max(dim=2)
                    better = ms > best_sim[h0:h1]
                    best_sim[h0:h1] = torch.where(better, ms, best_sim[h0:h1])
                    best_m[h0:h1] = torch.where(better, am, best_m[h0:h1])
                    best_sh[h0:h1] = torch.where(better, torch.full_like(am, si), best_sh[h0:h1])
                    ts3 = torch.topk(sims, k=3, dim=2).values
                    best_top3[h0:h1] = torch.topk(torch.cat([best_top3[h0:h1], ts3], dim=2), k=3, dim=2).values
                    del rf_chunk, sims

            sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
            sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
            ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
            rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
            best_ref = r_hwmc[ry * W + rx, best_m].permute(1, 2, 0).reshape(V, C, H, W)
            dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
            qs, ds, st, t1, t3 = pool_self(q_gpu, best_ref, dist_top3)
            qs_all[q0:q1], ds_all[q0:q1], st_all[q0:q1] = qs, ds, st
            t1_all[q0:q1], t3_all[q0:q1] = t1, t3
            del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref
        return qs_all, ds_all, st_all, t1_all, t3_all

    tr_qs, tr_ds, tr_st, _, _ = query_subset(tr_b, exclude_self=True)
    eval_out = {}
    for ef, eb_list in eval_lists.items():
        qs, ds, st, t1, t3 = query_subset(eb_list, exclude_self=False)
        eval_out[ef] = {"qs": qs, "ds": ds, "st": st, "t1": t1, "t3": t3}
    del r_hwmc
    torch.cuda.empty_cache()
    return (tr_qs, tr_ds, tr_st), eval_out


def fit_predict_residual_head(tr_pack, y_tr, eval_packs, seeds=(101, 202, 303), epochs=34, save_path=None):
    tr_qs, tr_ds, tr_st = tr_pack
    n_s, C = tr_qs.shape
    Xe_tr = np.hstack([normalize(tr_qs.astype(np.float32), axis=1), normalize(tr_ds.astype(np.float32), axis=1)])
    Xt_tr_raw = tr_st.astype(np.float32)
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5, 5)
    sw = np.where(y_tr > 0.5, 4.0, 1.0)

    lr = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe_tr, Xt_tr * 0.18]), y_tr, sample_weight=sw)
    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw.astype(np.float32)).to(device)

    mlps = []
    for sd in seeds:
        set_seed(sd)
        m = ResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        mlps.append(m)

    if save_path is not None:
        torch.save({
            "d_e": int(Xe_tr.shape[1]), "d_t": int(Xt_tr.shape[1]),
            "scaler_mean": sc.mean_.astype(np.float64), "scaler_scale": sc.scale_.astype(np.float64),
            "lr_coef": lr.coef_.astype(np.float64), "lr_intercept": lr.intercept_.astype(np.float64),
            "seeds": list(seeds),
            "mlp_state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in mlps],
        }, save_path)

    preds_out = {}
    for ef, ep in eval_packs.items():
        Xe_ev = np.hstack([normalize(ep["qs"].astype(np.float32), axis=1), normalize(ep["ds"].astype(np.float32), axis=1)])
        Xt_ev = np.clip(sc.transform(ep["st"].astype(np.float32)), -5, 5)
        p_lr = lr.predict_proba(np.hstack([Xe_ev, Xt_ev * 0.18]))[:, 1]
        xe_v = torch.from_numpy(Xe_ev).to(device); xt_v = torch.from_numpy(Xt_ev).to(device)
        p_mlp = np.zeros(len(Xe_ev), dtype=np.float64)
        with torch.no_grad():
            for m in mlps:
                p_mlp += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(mlps)
        preds_out[ef] = 0.45 * p_lr + 0.55 * p_mlp

    del mlps, xe_t, xt_t; torch.cuda.empty_cache()
    return preds_out


# ==============================================================================
# OPTICAL BRANCH 1 (SOD128, SOD192, HR256) & FDSS-NET TRAINING / EVALUATION
# ==============================================================================
def eval_cnn_model(model, Q_norm, va_idx, med_t, mad_t, H, W, is_17ch):
    model.eval()
    p1 = np.zeros(len(va_idx), dtype=np.float64)
    p4 = np.zeros(len(va_idx), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(va_idx), 32):
            bi = va_idx[i:i + 32]
            qb = torch.from_numpy(Q_norm[bi]).to(device)
            mb = med_t.expand(len(bi), -1, -1, -1)
            mdb = mad_t.expand(len(bi), -1, -1, -1)
            probs = []
            for flips in ([], [3], [2], [2, 3]):
                q_t = torch.flip(qb, dims=flips) if flips else qb
                m_t = torch.flip(mb, dims=flips) if flips else mb
                md_t = torch.flip(mdb, dims=flips) if flips else mdb
                with torch.amp.autocast("cuda"):
                    x = build_17ch_gpu(q_t, m_t, md_t) if is_17ch else build_15ch_gpu(q_t, m_t, md_t, H, W)
                    logits = model(x)
                probs.append(torch.sigmoid(logits).float())
            p1[i:i + len(bi)] = probs[0].cpu().numpy()
            p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
    return p1, p4


def train_cnn_split(Q_norm, Q_tr_gpu, labels, tr_idx, eval_idx_map, med_t, mad_t, H, W, is_17ch, epochs, lr, seed, save_path=None):
    set_seed(seed)
    model = (FullResCenterNetFPNBinary() if is_17ch else RefDiffNetV6Binary(width=1.25)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    pos_ratio = float((labels[tr_idx] < 0.5).sum() / max((labels[tr_idx] > 0.5).sum(), 1))
    pw = torch.tensor([min(pos_ratio, 6.0)], device=device)
    y_tr_gpu = torch.from_numpy(labels[tr_idx]).to(device)
    bs = 32 if is_17ch else 48

    # Precompute flip-equivariant 15-ch inputs on GPU for sod128/sod192 (~0.4-0.9 GB fp16) to eliminate per-epoch overhead
    X_pre = None
    if not is_17ch:
        with torch.no_grad():
            chunks = []
            for i in range(0, len(tr_idx), 64):
                qb = Q_tr_gpu[i:i + 64].float()
                chunks.append(build_15ch_gpu(qb, med_t.expand(len(qb), -1, -1, -1), mad_t.expand(len(qb), -1, -1, -1), H, W).half())
            X_pre = torch.cat(chunks, dim=0)
            del chunks

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=device)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            yb = y_tr_gpu[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                if X_pre is not None:
                    x = X_pre[idx]
                    if np.random.rand() < 0.5:
                        x = torch.flip(x, dims=[3])
                    if np.random.rand() < 0.5:
                        x = torch.flip(x, dims=[2])
                else:
                    qb = Q_tr_gpu[idx].float()
                    mb = med_t.expand(len(idx), -1, -1, -1)
                    mdb = mad_t.expand(len(idx), -1, -1, -1)
                    if np.random.rand() < 0.5:
                        qb = torch.flip(qb, dims=[3]); mb = torch.flip(mb, dims=[3]); mdb = torch.flip(mdb, dims=[3])
                    if np.random.rand() < 0.5:
                        qb = torch.flip(qb, dims=[2]); mb = torch.flip(mb, dims=[2]); mdb = torch.flip(mdb, dims=[2])
                    x = build_17ch_gpu(qb, mb, mdb)
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
    del X_pre, y_tr_gpu

    if save_path is not None:
        torch.save({
            "arch": "FullResCenterNetFPNBinary" if is_17ch else "RefDiffNetV6Binary",
            "H": H, "W": W, "is_17ch": is_17ch, "seed": seed, "epochs": epochs, "lr": lr,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        }, save_path)

    out_1x, out_4x = {}, {}
    for ef, va_idx in eval_idx_map.items():
        p1, p4 = eval_cnn_model(model, Q_norm, va_idx, med_t, mad_t, H, W, is_17ch)
        out_1x[ef], out_4x[ef] = p1, p4
    del model; torch.cuda.empty_cache()
    return out_1x, out_4x


def eval_fdss_model(model, Q_norm, va_idx, med_t, mad_t):
    model.eval()
    p1 = np.zeros(len(va_idx), dtype=np.float64)
    p4 = np.zeros(len(va_idx), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(va_idx), 32):
            bi = va_idx[i:i + 32]
            qb = torch.from_numpy(Q_norm[bi]).to(device)
            mb = med_t.expand(len(bi), -1, -1, -1)
            mdb = mad_t.expand(len(bi), -1, -1, -1)
            probs = []
            for flips in ([], [3], [2], [2, 3]):
                q_t = torch.flip(qb, dims=flips) if flips else qb
                m_t = torch.flip(mb, dims=flips) if flips else mb
                md_t = torch.flip(mdb, dims=flips) if flips else mdb
                with torch.amp.autocast("cuda"):
                    logits = model(q_t, m_t, md_t)
                probs.append(torch.sigmoid(logits).float())
            p1[i:i + len(bi)] = probs[0].cpu().numpy()
            p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
    return p1, p4


def train_fdss_split(Q_norm, Q_tr_gpu, labels, tr_idx, eval_idx_map, med_t, mad_t, epochs=26, lr=1.2e-3, seed=101, save_path=None):
    set_seed(seed)
    model = FDSSNetBinary(H_F, W_F).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    pos_ratio = float((labels[tr_idx] < 0.5).sum() / max((labels[tr_idx] > 0.5).sum(), 1))
    pw = torch.tensor([min(pos_ratio, 6.0)], device=device)
    y_tr_gpu = torch.from_numpy(labels[tr_idx]).to(device)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=device)
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            qb = Q_tr_gpu[idx].float()
            mb = med_t.expand(len(idx), -1, -1, -1)
            mdb = mad_t.expand(len(idx), -1, -1, -1)
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[3]); mb = torch.flip(mb, dims=[3]); mdb = torch.flip(mdb, dims=[3])
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[2]); mb = torch.flip(mb, dims=[2]); mdb = torch.flip(mdb, dims=[2])
            yb = y_tr_gpu[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(qb, mb, mdb)
                loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
    del y_tr_gpu

    if save_path is not None:
        torch.save({
            "arch": "FDSSNetBinary", "H": H_F, "W": W_F, "seed": seed, "epochs": epochs, "lr": lr,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        }, save_path)

    out_1x, out_4x = {}, {}
    for ef, va_idx in eval_idx_map.items():
        p1, p4 = eval_fdss_model(model, Q_norm, va_idx, med_t, mad_t)
        out_1x[ef], out_4x[ef] = p1, p4
    del model; torch.cuda.empty_cache()
    return out_1x, out_4x


# ==============================================================================
# FUSION, LOCKED THRESHOLDS, TIE-GROUPED RECALL & PAIRED BOOTSTRAP
# ==============================================================================
def fit_nonneg_logreg(X_tr, y_tr, reg_l2=0.5):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xn = (X_tr - mu) / sd
    d = Xn.shape[1]
    w0 = np.full(d, 1.0 / d)
    def loss_fn(params):
        w, b = params[:d], params[d]
        z = Xn @ w + b
        bce = np.mean(np.logaddexp(0.0, z) - y_tr * z)
        return float(bce + reg_l2 * np.sum((w - w0) ** 2))
    bounds = [(0.0, 4.0)] * d + [(-10.0, 10.0)]
    res = minimize(loss_fn, np.concatenate([w0, [-1.5]]), method="L-BFGS-B", bounds=bounds)
    return res.x[:d], res.x[d], mu, sd


def make_features(rec, mode, tta_sfx):
    s128 = lg(rec[f"s128_{tta_sfx}"])
    s192 = lg(rec[f"s192_{tta_sfx}"])
    hr25 = lg(rec[f"hr25_{tta_sfx}"])
    fdss = lg(rec[f"fdss_{tta_sfx}"])
    dt1, dt3, wt1, wt3 = rec["d_t1"], rec["d_t3"], rec["w_t1"], rec["w_t3"]
    rd, rw = lg(rec["res_d"]), lg(rec["res_w"])
    if mode == "DINOv2L_Scalar":
        return np.stack([dt3], axis=1)
    elif mode == "Branch1":
        return np.stack([s128, s192, hr25], axis=1)
    elif mode == "Lite_Scalar":
        return np.stack([s128, s192, hr25, dt1, dt3, wt1, wt3], axis=1)
    elif mode == "Lite_Residual":
        return np.stack([s128, s192, hr25, rd, rw], axis=1)
    elif mode == "Lite_Scalar_FDSS":
        return np.stack([s128, s192, hr25, dt1, dt3, wt1, wt3, fdss], axis=1)
    elif mode == "Lite_Residual_FDSS":
        return np.stack([s128, s192, hr25, rd, rw, fdss], axis=1)
    raise ValueError(mode)


def tie_grouped_recall_at_fp(y_bool, scores, max_fp):
    order = np.argsort(-scores, kind="mergesort")
    sc_s, yt_s = scores[order], y_bool[order]
    ch = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cum_tp = np.cumsum(yt_s)[ch]
    cum_fp = np.cumsum(~yt_s)[ch]
    v = np.where(cum_fp <= max_fp)[0]
    if len(v) == 0:
        return 0.0, float("inf")
    vi = int(v[-1])
    return 100.0 * float(cum_tp[vi] / max(int(y_bool.sum()), 1)), float(sc_s[ch[vi]])


def f1_max(y_bool, scores):
    prec, rec, _ = precision_recall_curve(y_bool, scores)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
    return 100.0 * float(np.max(f1))


def paired_bootstrap_images(y_bool, sc_a, sc_b, max_fp=10, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(y_bool)
    dap, dr = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y_bool[idx]
        if yb.sum() == 0 or (~yb).sum() == 0:
            continue
        sa, sb = sc_a[idx], sc_b[idx]
        dap.append(100.0 * (average_precision_score(yb, sa) - average_precision_score(yb, sb)))
        ra, _ = tie_grouped_recall_at_fp(yb, sa, max_fp)
        rb, _ = tie_grouped_recall_at_fp(yb, sb, max_fp)
        dr.append(ra - rb)
    dap, dr = np.array(dap), np.array(dr)
    B = len(dap)
    raw_dap = round(100.0 * float(average_precision_score(y_bool, sc_a) - average_precision_score(y_bool, sc_b)), 2)
    ra0, _ = tie_grouped_recall_at_fp(y_bool, sc_a, max_fp)
    rb0, _ = tie_grouped_recall_at_fp(y_bool, sc_b, max_fp)
    raw_dr = round(float(ra0 - rb0), 2)

    def p_stats(arr):
        n_le = int((arr <= 0.0).sum())
        n_ge = int((arr >= 0.0).sum())
        p_raw = float(2.0 * min(n_le, n_ge) / B)
        p_corr = min(1.0, float((2 * min(n_le, n_ge) + 1) / (B + 1)))
        return round(p_raw, 4), round(p_corr, 4)

    p_ap_raw, p_ap_corr = p_stats(dap)
    p_r_raw, p_r_corr = p_stats(dr)
    return {
        "n_boot": B, "max_fp": max_fp,
        "raw_delta_ap_pp": raw_dap,
        "boot_mean_delta_ap_pp": round(float(dap.mean()), 2),
        "ci95_ap": [round(float(np.quantile(dap, 0.025)), 2), round(float(np.quantile(dap, 0.975)), 2)],
        "p_ap_raw": p_ap_raw, "p_ap_finite_corr": p_ap_corr,
        "raw_delta_rfp_pp": raw_dr,
        "boot_mean_delta_rfp_pp": round(float(dr.mean()), 2),
        "ci95_rfp": [round(float(np.quantile(dr, 0.025)), 2), round(float(np.quantile(dr, 0.975)), 2)],
        "p_rfp_raw": p_r_raw, "p_rfp_finite_corr": p_r_corr,
    }


def run_pcb_layout(pcb_name, smoke=False):
    t_pcb = time.time()
    print(f"\n{'='*76}\n[VisA E2E] Starting layout: {pcb_name} (smoke={smoke})\n{'='*76}", flush=True)
    cache_dir = os.path.join(OUT_DIR, "cache", pcb_name)
    wt_dir = os.path.join(OUT_DIR, "weights", pcb_name)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(wt_dir, exist_ok=True)

    img_paths, labels, s1_336, s1_stats = load_and_stage1_align_pcb(pcb_name)
    N = len(labels)
    print(f"  [{pcb_name}] Stage-1 stats: {s1_stats}", flush=True)

    # Deterministic Stratified 5-Fold assignment (exact 20 anomalies + ~200 normals per fold)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_ids = np.zeros(N, dtype=np.int32)
    for fi, (_, va_i) in enumerate(skf.split(np.arange(N), labels.astype(int))):
        fold_ids[va_i] = fi

    parity_records = {}
    s2_diags = []

    def run_split_bundle(excl_folds, is_outer=False):
        tag = "_".join(str(x) for x in excl_folds)
        cache_path = os.path.join(cache_dir, f"split_excl_{tag}.npz")
        parity_path = os.path.join(wt_dir, f"outer_fold{excl_folds[0]}_parity.json") if is_outer else None
        if os.path.exists(cache_path) and (not is_outer or os.path.exists(os.path.join(wt_dir, f"outer_fold{excl_folds[0]}_fdss.pt"))):
            z = np.load(cache_path)
            bundle = {ef: {k[len(f"f{ef}_"):]: z[k] for k in z.files if k.startswith(f"f{ef}_")} for ef in excl_folds}
            if is_outer and parity_path and os.path.exists(parity_path):
                with open(parity_path, encoding="utf-8") as fp:
                    parity_records[f"outer_fold_{excl_folds[0]}"] = json.load(fp)
            print(f"  [{pcb_name} excl={excl_folds}] loaded from cache", flush=True)
            return bundle

        ts = time.time()
        excl_set = set(excl_folds)
        tr_mask = ~np.isin(fold_ids, list(excl_set))
        tr_idx = np.where(tr_mask)[0]
        eval_lists = {ef: np.where(fold_ids == ef)[0].tolist() for ef in excl_folds}
        eval_idx_map = {ef: np.where(fold_ids == ef)[0] for ef in excl_folds}
        active_idx = sorted(set(tr_idx.tolist()) | set(sum(eval_lists.values(), [])))
        for ef, va_idx in eval_idx_map.items():
            assert len(np.intersect1d(tr_idx, va_idx)) == 0

        Q_norm, Q_336, med_np, mad_np, s2_d = build_split_isolated_inputs(s1_336, labels, tr_mask, active_idx)
        s2_diags.append(s2_d)
        med_t = torch.from_numpy(med_np[None]).to(device)  # (1, 3, 256, 256)
        mad_t = torch.from_numpy(mad_np[None]).to(device)  # (1, 1, 256, 256)
        Q_tr_gpu = torch.from_numpy(Q_norm[tr_idx]).half().to(device)  # (~340 MB fp16 resident on GPU)

        f_out = excl_folds[0] if is_outer else None
        sp_s128 = os.path.join(wt_dir, f"outer_fold{f_out}_sod128.pt") if is_outer else None
        sp_s192 = os.path.join(wt_dir, f"outer_fold{f_out}_sod192.pt") if is_outer else None
        sp_hr25 = os.path.join(wt_dir, f"outer_fold{f_out}_hr256.pt")  if is_outer else None
        sp_fdss = os.path.join(wt_dir, f"outer_fold{f_out}_fdss.pt")   if is_outer else None
        sp_rd   = os.path.join(wt_dir, f"outer_fold{f_out}_reshead_dinov2l.pt") if is_outer else None
        sp_rw   = os.path.join(wt_dir, f"outer_fold{f_out}_reshead_wrn50.pt")   if is_outer else None

        s128_1x, s128_4x = train_cnn_split(Q_norm, Q_tr_gpu, labels, tr_idx, eval_idx_map, med_t, mad_t, 128, 128, False, 24, 1.2e-3, 42, save_path=sp_s128)
        s192_1x, s192_4x = train_cnn_split(Q_norm, Q_tr_gpu, labels, tr_idx, eval_idx_map, med_t, mad_t, 192, 192, False, 24, 1.0e-3, 77, save_path=sp_s192)
        hr25_1x, hr25_4x = train_cnn_split(Q_norm, Q_tr_gpu, labels, tr_idx, eval_idx_map, med_t, mad_t, 256, 256, True,  24, 1.0e-3, 123, save_path=sp_hr25)
        fdss_1x, fdss_4x = train_fdss_split(Q_norm, Q_tr_gpu, labels, tr_idx, eval_idx_map, med_t, mad_t, 26, 1.2e-3, 101, save_path=sp_fdss)
        del Q_tr_gpu; torch.cuda.empty_cache()

        feats_d, feats_w = extract_split_features(Q_norm, Q_336, active_idx)
        del Q_336
        y_tr = labels[tr_mask]
        d_tr_pk, d_ev_pks = compute_boundary_masked_residuals(feats_d, labels, tr_mask, eval_lists, r=2)
        w_tr_pk, w_ev_pks = compute_boundary_masked_residuals(feats_w, labels, tr_mask, eval_lists, r=2)
        res_d = fit_predict_residual_head(d_tr_pk, y_tr, d_ev_pks, save_path=sp_rd)
        res_w = fit_predict_residual_head(w_tr_pk, y_tr, w_ev_pks, save_path=sp_rw)

        if is_outer:
            va_idx = eval_idx_map[f_out]
            p_chk = {}
            for nm, sp, ref4, H, W, is17 in [
                ("sod128", sp_s128, s128_4x[f_out], 128, 128, False),
                ("sod192", sp_s192, s192_4x[f_out], 192, 192, False),
                ("hr256",  sp_hr25, hr25_4x[f_out], 256, 256, True),
            ]:
                ck = torch.load(sp, map_location="cpu", weights_only=False)
                m = (FullResCenterNetFPNBinary() if is17 else RefDiffNetV6Binary(width=1.25)).to(device)
                m.load_state_dict(ck["state_dict"], strict=True)
                _, p4_re = eval_cnn_model(m, Q_norm, va_idx, med_t, mad_t, H, W, is17)
                p_chk[nm] = float(np.max(np.abs(p4_re - ref4)))
                del m
            ck_f = torch.load(sp_fdss, map_location="cpu", weights_only=False)
            mf = FDSSNetBinary(H_F, W_F).to(device)
            mf.load_state_dict(ck_f["state_dict"], strict=True)
            _, p4_f = eval_fdss_model(mf, Q_norm, va_idx, med_t, mad_t)
            p_chk["fdss"] = float(np.max(np.abs(p4_f - fdss_4x[f_out])))
            del mf
            parity_records[f"outer_fold_{f_out}"] = p_chk
            if parity_path:
                with open(parity_path, "w", encoding="utf-8") as fp:
                    json.dump(p_chk, fp, indent=2)

        bundle, save_dict = {}, {}
        for ef in excl_folds:
            rec = {
                "s128_1x": s128_1x[ef], "s128_4x": s128_4x[ef],
                "s192_1x": s192_1x[ef], "s192_4x": s192_4x[ef],
                "hr25_1x": hr25_1x[ef], "hr25_4x": hr25_4x[ef],
                "fdss_1x": fdss_1x[ef], "fdss_4x": fdss_4x[ef],
                "d_t1": d_ev_pks[ef]["t1"], "d_t3": d_ev_pks[ef]["t3"],
                "w_t1": w_ev_pks[ef]["t1"], "w_t3": w_ev_pks[ef]["t3"],
                "res_d": res_d[ef], "res_w": res_w[ef],
            }
            bundle[ef] = rec
            for k, v in rec.items():
                save_dict[f"f{ef}_{k}"] = v
        np.savez_compressed(cache_path, **save_dict)
        yt_e = labels[eval_idx_map[excl_folds[0]]] > 0.5
        r0 = bundle[excl_folds[0]]
        ap_b1 = 100.0 * average_precision_score(yt_e, (lg(r0["s128_4x"]) + lg(r0["s192_4x"]) + lg(r0["hr25_4x"])) / 3.0)
        ap_rd = 100.0 * average_precision_score(yt_e, r0["res_d"])
        ap_d3 = 100.0 * average_precision_score(yt_e, r0["d_t3"])
        ap_fd = 100.0 * average_precision_score(yt_e, r0["fdss_4x"])
        print(
            f"  [{pcb_name} excl={excl_folds}] {time.time()-ts:.1f}s | s2={s2_d['s2_shift_mean_px']}px | "
            f"f{excl_folds[0]} AP: B1={ap_b1:.2f} DINO_unlab={ap_d3:.2f} ResD={ap_rd:.2f} FDSS={ap_fd:.2f}",
            flush=True,
        )
        del Q_norm, feats_d, feats_w, med_t, mad_t
        torch.cuda.empty_cache(); gc.collect()
        return bundle

    if smoke:
        run_split_bundle((0,), is_outer=True)
        print(f"=== SMOKE TEST OK on {pcb_name} Fold 0 in {time.time()-t_pcb:.1f}s | parity={parity_records} ===", flush=True)
        return None

    inner_cache = {}
    for fa, fb in itertools.combinations(range(5), 2):
        inner_cache[(fa, fb)] = run_split_bundle((fa, fb), is_outer=False)

    outer_cache = {}
    for f_out in range(5):
        outer_cache[f_out] = run_split_bundle((f_out,), is_outer=True)[f_out]

    # Strictly isolated outer fusion & locked threshold evaluation
    def evaluate_mode(mode, tta_sfx, equal_weight=False, reg_grid=(0.05, 0.2, 0.5, 1.0, 2.5, 5.0)):
        oof_scores = np.zeros(N, dtype=np.float64)
        lock1_pred = np.zeros(N, dtype=bool)
        lock2_pred = np.zeros(N, dtype=bool)
        per_fold = []

        for f_out in range(5):
            va_out_idx = np.where(fold_ids == f_out)[0]
            inner_folds = [k for k in range(5) if k != f_out]

            X_in_parts, y_in_parts, f_in_parts = [], [], []
            for f_in in inner_folds:
                pair = (min(f_out, f_in), max(f_out, f_in))
                rec = inner_cache[pair][f_in]
                idx_k = np.where(fold_ids == f_in)[0]
                X_in_parts.append(make_features(rec, mode, tta_sfx))
                y_in_parts.append(labels[idx_k])
                f_in_parts.append(np.full(len(idx_k), f_in, dtype=np.int32))
            X_in = np.concatenate(X_in_parts, axis=0)
            y_in = np.concatenate(y_in_parts, axis=0)
            f_in_arr = np.concatenate(f_in_parts, axis=0)
            X_out = make_features(outer_cache[f_out], mode, tta_sfx)

            if mode == "DINOv2L_Scalar":
                p_in_oof = X_in[:, 0]
                p_out = X_out[:, 0]
                sel_reg, w_norm = None, [1.0]
            elif equal_weight:
                p_in_oof = np.zeros(len(y_in), dtype=np.float64)
                for f_in in inner_folds:
                    m_tr, m_va = f_in_arr != f_in, f_in_arr == f_in
                    mu_i = X_in[m_tr].mean(axis=0, keepdims=True)
                    sd_i = np.maximum(X_in[m_tr].std(axis=0, keepdims=True), 1e-4)
                    p_in_oof[m_va] = sig(((X_in[m_va] - mu_i) / sd_i).mean(axis=1))
                mu = X_in.mean(axis=0, keepdims=True)
                sd = np.maximum(X_in.std(axis=0, keepdims=True), 1e-4)
                w = np.full(X_in.shape[1], 1.0 / X_in.shape[1])
                p_out = sig(((X_out - mu) / sd) @ w)
                sel_reg, w_norm = None, [round(1.0 / X_in.shape[1], 3)] * X_in.shape[1]
            else:
                best_reg, best_pr, best_in_p = reg_grid[0], -1.0, None
                for reg in reg_grid:
                    in_p = np.zeros(len(y_in), dtype=np.float64)
                    for f_in in inner_folds:
                        m_tr, m_va = f_in_arr != f_in, f_in_arr == f_in
                        w_i, b_i, mu_i, sd_i = fit_nonneg_logreg(X_in[m_tr], y_in[m_tr], reg_l2=reg)
                        in_p[m_va] = sig(((X_in[m_va] - mu_i) / sd_i) @ w_i + b_i)
                    pr_i = average_precision_score(y_in > 0.5, in_p)
                    if pr_i > best_pr:
                        best_pr, best_reg, best_in_p = pr_i, reg, in_p
                p_in_oof = best_in_p
                w, b, mu, sd = fit_nonneg_logreg(X_in, y_in, reg_l2=best_reg)
                p_out = sig(((X_out - mu) / sd) @ w + b)
                sel_reg = best_reg
                w_norm = (w / max(w.sum(), 1e-8)).round(3).tolist()

            thr_1pct = float(np.quantile(p_in_oof[y_in < 0.5], 0.990))
            thr_2pct = float(np.quantile(p_in_oof[y_in < 0.5], 0.980))

            oof_scores[va_out_idx] = p_out
            pr1_f = p_out >= thr_1pct
            pr2_f = p_out >= thr_2pct
            lock1_pred[va_out_idx] = pr1_f
            lock2_pred[va_out_idx] = pr2_f

            yt_f = labels[va_out_idx] > 0.5
            per_fold.append({
                "outer_fold": f_out, "selected_reg": sel_reg, "norm_weights": w_norm,
                "roc": round(100.0 * float(roc_auc_score(yt_f, p_out)), 2),
                "ap": round(100.0 * float(average_precision_score(yt_f, p_out)), 2),
                "lock1_rec": round(100.0 * float(pr1_f[yt_f].sum() / yt_f.sum()), 2),
                "lock1_fpr": round(100.0 * float(pr1_f[~yt_f].sum() / (~yt_f).sum()), 2),
                "lock2_rec": round(100.0 * float(pr2_f[yt_f].sum() / yt_f.sum()), 2),
                "lock2_fpr": round(100.0 * float(pr2_f[~yt_f].sum() / (~yt_f).sum()), 2),
            })

        yt = labels > 0.5
        r10, _ = tie_grouped_recall_at_fp(yt, oof_scores, 10)
        r20, _ = tie_grouped_recall_at_fp(yt, oof_scores, 20)
        summ = {
            "roc": round(100.0 * float(roc_auc_score(yt, oof_scores)), 2),
            "ap": round(100.0 * float(average_precision_score(yt, oof_scores)), 2),
            "f1_max": round(f1_max(yt, oof_scores), 2),
            "retro_r_fp10": round(r10, 2),
            "retro_r_fp20": round(r20, 2),
            "locked_1pct": {
                "recall": round(100.0 * float(lock1_pred[yt].sum() / yt.sum()), 2),
                "tp": int(lock1_pred[yt].sum()), "fp": int(lock1_pred[~yt].sum()),
                "actual_fpr": round(100.0 * float(lock1_pred[~yt].sum() / (~yt).sum()), 2),
            },
            "locked_2pct": {
                "recall": round(100.0 * float(lock2_pred[yt].sum() / yt.sum()), 2),
                "tp": int(lock2_pred[yt].sum()), "fp": int(lock2_pred[~yt].sum()),
                "actual_fpr": round(100.0 * float(lock2_pred[~yt].sum() / (~yt).sum()), 2),
            },
            "per_fold": per_fold,
        }
        return summ, oof_scores, lock1_pred, lock2_pred

    MODEL_SPECS = [
        ("DINOv2L_Scalar",     False, "DINOv2L_Scalar_Unlabeled"),
        ("Branch1",            False, "Branch1_Nested"),
        ("Lite_Scalar",        False, "Lite_Scalar_Nested"),
        ("Lite_Residual",      False, "Lite_Residual_Nested"),
        ("Lite_Scalar_FDSS",   False, "Lite_Scalar_FDSS_Nested"),
        ("Lite_Residual_FDSS", False, "Lite_Residual_FDSS_Nested"),
        ("Branch1",            True,  "Branch1_EqualWt"),
        ("Lite_Residual_FDSS", True,  "Lite_Residual_FDSS_EqualWt"),
    ]

    pcb_res = {
        "pcb": pcb_name,
        "stage1_stats": s1_stats,
        "stage2_mean_shift_px": round(float(np.mean([d["s2_shift_mean_px"] for d in s2_diags])), 3) if s2_diags else None,
        "reload_parity_max_abs_diff": parity_records,
        "tta_4x": {}, "no_tta_1x": {}, "bootstraps": {},
    }
    raw_scores = {"labels": labels, "fold_ids": fold_ids}

    for tta_key, tta_sfx in [("tta_4x", "4x"), ("no_tta_1x", "1x")]:
        sc_map = {}
        for mode, eqw, lbl in MODEL_SPECS:
            summ, sc, l1, l2 = evaluate_mode(mode, tta_sfx, equal_weight=eqw)
            pcb_res[tta_key][lbl] = summ
            sc_map[lbl] = sc
            raw_scores[f"{tta_sfx}_{lbl}"] = sc
            raw_scores[f"{tta_sfx}_{lbl}_lock1"] = l1
            raw_scores[f"{tta_sfx}_{lbl}_lock2"] = l2
            print(
                f"  [{pcb_name} {tta_key:9s}] {lbl:27s}: ROC={summ['roc']:5.2f} AP={summ['ap']:5.2f} F1={summ['f1_max']:5.2f} | "
                f"R@FP10={summ['retro_r_fp10']:5.2f} | Lock1%={summ['locked_1pct']['recall']:5.2f} (FPR={summ['locked_1pct']['actual_fpr']:4.2f}%) | "
                f"Lock2%={summ['locked_2pct']['recall']:5.2f} (FPR={summ['locked_2pct']['actual_fpr']:4.2f}%)",
                flush=True,
            )
        yt = labels > 0.5
        pcb_res["bootstraps"][f"{tta_key}_LiteScalar_vs_B1"]       = paired_bootstrap_images(yt, sc_map["Lite_Scalar_Nested"], sc_map["Branch1_Nested"], max_fp=10)
        pcb_res["bootstraps"][f"{tta_key}_LiteResidual_vs_B1"]     = paired_bootstrap_images(yt, sc_map["Lite_Residual_Nested"], sc_map["Branch1_Nested"], max_fp=10)
        pcb_res["bootstraps"][f"{tta_key}_LiteResFDSS_vs_B1"]      = paired_bootstrap_images(yt, sc_map["Lite_Residual_FDSS_Nested"], sc_map["Branch1_Nested"], max_fp=10)
        pcb_res["bootstraps"][f"{tta_key}_LiteResFDSS_vs_LiteRes"] = paired_bootstrap_images(yt, sc_map["Lite_Residual_FDSS_Nested"], sc_map["Lite_Residual_Nested"], max_fp=10)
        pcb_res["bootstraps"][f"{tta_key}_LiteRes_vs_DINO_Unlab"]  = paired_bootstrap_images(yt, sc_map["Lite_Residual_Nested"], sc_map["DINOv2L_Scalar_Unlabeled"], max_fp=10)

    pcb_res["elapsed_sec"] = round(time.time() - t_pcb, 1)
    with open(os.path.join(OUT_DIR, f"visa_e2e_{pcb_name}.json"), "w", encoding="utf-8") as fp:
        json.dump(pcb_res, fp, indent=2)
    np.savez_compressed(os.path.join(OUT_DIR, f"visa_e2e_{pcb_name}_oofs.npz"), **raw_scores)
    return pcb_res, raw_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcbs", nargs="+", default=["pcb1", "pcb2", "pcb3", "pcb4"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    all_res = {
        "gpu": torch.cuda.get_device_name(0),
        "protocol": "Zero-leakage outer-fold isolated 5x4 nested CV per VisA PCB layout (Stage-1 ORB+RANSAC to single normal anchor + split-isolated Stage-2 Sobel phase-corr, Eq.(3) photometric norm, optical med/MAD, DINOv2-L & WRN50-2 r=2 banks, Branch 1 CNNs, FDSS-Net, Branch 3 residual verifiers, locked 1%/2% FPR thresholds).",
        "per_pcb": {},
        "macro_avg_4pcb": {},
        "pooled_4pcb": {},
        "pooled_bootstraps": {},
    }
    all_raw = {}

    for pcb in args.pcbs:
        out = run_pcb_layout(pcb, smoke=args.smoke)
        if args.smoke:
            return
        all_res["per_pcb"][pcb], all_raw[pcb] = out

    # Aggregate 4-PCB macro-average and pooled 4,416-image metrics + paired bootstraps
    if len(args.pcbs) == 4:
        labels_pooled = np.concatenate([all_raw[p]["labels"] > 0.5 for p in args.pcbs])
        model_names = list(all_res["per_pcb"][args.pcbs[0]]["tta_4x"].keys())

        for tta_key, tta_sfx in [("tta_4x", "4x"), ("no_tta_1x", "1x")]:
            all_res["macro_avg_4pcb"][tta_key] = {}
            all_res["pooled_4pcb"][tta_key] = {}
            pooled_sc = {}

            for lbl in model_names:
                per_m = [all_res["per_pcb"][p][tta_key][lbl] for p in args.pcbs]
                all_res["macro_avg_4pcb"][tta_key][lbl] = {
                    "roc": round(float(np.mean([m["roc"] for m in per_m])), 2),
                    "ap": round(float(np.mean([m["ap"] for m in per_m])), 2),
                    "f1_max": round(float(np.mean([m["f1_max"] for m in per_m])), 2),
                    "retro_r_fp10": round(float(np.mean([m["retro_r_fp10"] for m in per_m])), 2),
                    "retro_r_fp20": round(float(np.mean([m["retro_r_fp20"] for m in per_m])), 2),
                    "locked_1pct_rec": round(float(np.mean([m["locked_1pct"]["recall"] for m in per_m])), 2),
                    "locked_1pct_fpr": round(float(np.mean([m["locked_1pct"]["actual_fpr"] for m in per_m])), 2),
                    "locked_2pct_rec": round(float(np.mean([m["locked_2pct"]["recall"] for m in per_m])), 2),
                    "locked_2pct_fpr": round(float(np.mean([m["locked_2pct"]["actual_fpr"] for m in per_m])), 2),
                }
                sc_p = np.concatenate([all_raw[p][f"{tta_sfx}_{lbl}"] for p in args.pcbs])
                l1_p = np.concatenate([all_raw[p][f"{tta_sfx}_{lbl}_lock1"] for p in args.pcbs])
                l2_p = np.concatenate([all_raw[p][f"{tta_sfx}_{lbl}_lock2"] for p in args.pcbs])
                pooled_sc[lbl] = sc_p
                r40, _ = tie_grouped_recall_at_fp(labels_pooled, sc_p, 40)
                r80, _ = tie_grouped_recall_at_fp(labels_pooled, sc_p, 80)
                all_res["pooled_4pcb"][tta_key][lbl] = {
                    "roc": round(100.0 * float(roc_auc_score(labels_pooled, sc_p)), 2),
                    "ap": round(100.0 * float(average_precision_score(labels_pooled, sc_p)), 2),
                    "f1_max": round(f1_max(labels_pooled, sc_p), 2),
                    "retro_r_fp40": round(r40, 2),
                    "retro_r_fp80": round(r80, 2),
                    "locked_1pct_rec": round(100.0 * float(l1_p[labels_pooled].sum() / labels_pooled.sum()), 2),
                    "locked_1pct_tp": int(l1_p[labels_pooled].sum()),
                    "locked_1pct_fp": int(l1_p[~labels_pooled].sum()),
                    "locked_1pct_fpr": round(100.0 * float(l1_p[~labels_pooled].sum() / (~labels_pooled).sum()), 2),
                    "locked_2pct_rec": round(100.0 * float(l2_p[labels_pooled].sum() / labels_pooled.sum()), 2),
                    "locked_2pct_tp": int(l2_p[labels_pooled].sum()),
                    "locked_2pct_fp": int(l2_p[~labels_pooled].sum()),
                    "locked_2pct_fpr": round(100.0 * float(l2_p[~labels_pooled].sum() / (~labels_pooled).sum()), 2),
                }

            all_res["pooled_bootstraps"][f"{tta_key}_LiteScalar_vs_B1"]       = paired_bootstrap_images(labels_pooled, pooled_sc["Lite_Scalar_Nested"], pooled_sc["Branch1_Nested"], max_fp=40)
            all_res["pooled_bootstraps"][f"{tta_key}_LiteResidual_vs_B1"]     = paired_bootstrap_images(labels_pooled, pooled_sc["Lite_Residual_Nested"], pooled_sc["Branch1_Nested"], max_fp=40)
            all_res["pooled_bootstraps"][f"{tta_key}_LiteResFDSS_vs_B1"]      = paired_bootstrap_images(labels_pooled, pooled_sc["Lite_Residual_FDSS_Nested"], pooled_sc["Branch1_Nested"], max_fp=40)
            all_res["pooled_bootstraps"][f"{tta_key}_LiteResFDSS_vs_LiteRes"] = paired_bootstrap_images(labels_pooled, pooled_sc["Lite_Residual_FDSS_Nested"], pooled_sc["Lite_Residual_Nested"], max_fp=40)
            all_res["pooled_bootstraps"][f"{tta_key}_LiteRes_vs_DINO_Unlab"]  = paired_bootstrap_images(labels_pooled, pooled_sc["Lite_Residual_Nested"], pooled_sc["DINOv2L_Scalar_Unlabeled"], max_fp=40)

        all_res["total_seconds"] = round(time.time() - t0, 1)
        out_json = os.path.join(OUT_DIR, "visa_pcb1_to_pcb4_e2e_summary.json")
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(all_res, fp, indent=2)
        print(f"\n{'='*76}\n=== ALL 4 VisA PCB LAYOUTS COMPLETE in {all_res['total_seconds']}s -> {out_json} ===\n{'='*76}", flush=True)
        print("\n--- 4-PCB MACRO-AVERAGE (4x TTA) ---")
        for lbl, m in all_res["macro_avg_4pcb"]["tta_4x"].items():
            print(f"  {lbl:27s}: ROC={m['roc']:5.2f} AP={m['ap']:5.2f} F1={m['f1_max']:5.2f} | R@FP10={m['retro_r_fp10']:5.2f} | Lock1%={m['locked_1pct_rec']:5.2f} (FPR={m['locked_1pct_fpr']:4.2f}%)")
        print("\n--- POOLED 4,416 BOOTSTRAPS (4x TTA) ---")
        print(json.dumps({k: v for k, v in all_res["pooled_bootstraps"].items() if k.startswith("tta_4x")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
