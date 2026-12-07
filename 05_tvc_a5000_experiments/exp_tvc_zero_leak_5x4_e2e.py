# -*- coding: utf-8 -*-
"""
TVC ZERO-LEAKAGE END-TO-END 5x4 OUTER-FOLD ISOLATED NESTED CV ON RTX A5000
==========================================================================
Fixes ALL preprocessing leakage and checkpoint-reproducibility issues:
  1. Raw full-board inputs: reads the 179 raw 20 MP Lot-II BACK PNGs directly
     from /home/gongwl/photo/RO/ (NEVER reads pre-normalized Q_rgb or shared
     clean_meds from v9_local_kref_224x420.npz).
  2. Stage-1 coarse registration: single fixed geometric coordinate frame
     defined by the first acquired Lot-II board (GPPD-RO-26B4-001-BACK,
     quarter-resolution ORB+RANSAC planar transform; zero labels, zero
     multi-board statistics).
  3. STRICT split isolation for EVERY split (all 10 inner 3-fold splits AND
     all 5 outer 4-fold splits):
     - Stage-2 fine registration templates (0 deg Sobel-gradient median with
       Hann window; 180 deg rotated grayscale median) are built STRICTLY from
       training-split boards.
     - Photometric gain reference templates M_phot (Eq. 3 masked luminance
       gain), optical median/MAD templates (med_t, mad_t), frozen DINOv2-L &
       WRN50-2 features on split-isolated ROIs, same-slot boundary-masked r=2
       normal feature banks, 4 optical CNN/FDSS networks, 2 residual verifier
       heads (LR + 3-seed MLP), non-negative L2 fusion weights, and locked
       operating thresholds (upper-1.65% connector quantile & Q85 defect-free
       board quantile) are ALL computed strictly inside the training folds.
  4. Exact checkpoint persistence & reload parity:
     - Directly saves all 30 outer-fold checkpoints (20 CNN/FDSS + 10 residual
       verifier head bundles) + 5 preprocessing template packs + 5 fusion/
       threshold JSONs during the exact Table 5 run itself (zero re-training
       discrepancy!), and verifies reload forward parity on every outer fold.
  5. Tie-grouped paired board bootstrap (2,000 draws, seed=42) matching the
     formal R@FP30 sweep rule, reporting both raw and Phipson-Smyth finite-
     sample corrected two-sided p-values plus 95% CIs for delta-AP and
     delta-R@FP30.
"""
import os, sys, re, gc, glob, json, time, math, random, hashlib, itertools, csv
from concurrent.futures import ThreadPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/home/gongwl/.cache/torch"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import roc_auc_score, average_precision_score
import timm

BASE     = "/home/gongwl/dsp_a5000_exp"
V7_TOOL  = os.path.join(BASE, "v7_tool")
RAW_DIR  = "/home/gongwl/photo/RO"
OUT_DIR  = "/home/gongwl/tvc_exp"
CACHE_DIR = os.path.join(OUT_DIR, "zero_leak_5x4_cache")
WT_DIR    = os.path.join(OUT_DIR, "zero_leak_5x4_outer_weights")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(WT_DIR, exist_ok=True)

OUT_JSON   = os.path.join(OUT_DIR, "tvc_zero_leak_5x4_e2e.json")
OUT_NPZ    = os.path.join(OUT_DIR, "tvc_zero_leak_5x4_oofs.npz")
OUT_CSV    = os.path.join(OUT_DIR, "tvc_zero_leak_5x4_per_connector_scores.csv")
PARITY_JS  = os.path.join(OUT_DIR, "tvc_zero_leak_5x4_weights_parity.json")

sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import (
    imread_unicode, grad_mag_f32, BoardAligner,
    RefDiffNetV6DualClass, FullResCenterNetFPNV7,
)

device = torch.device("cuda")
assert torch.cuda.is_available(), "CUDA GPU required!"
torch.backends.cudnn.benchmark = True


def set_seed(sd=42):
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)


# ==============================================================================
# STEP 0: LOAD ONLY LABELS & BOARD IDs (NEVER PRE-NORMALIZED Q_rgb!) + RAW PNGs
# ==============================================================================
t0 = time.time()
kr_meta = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr_meta["valid_bnums"].astype(np.int32)
Y_any = kr_meta["Y_any"].astype(np.float32)
Y_dmg = kr_meta["Y_dmg"].astype(np.float32)
Y_deb = kr_meta["Y_deb"].astype(np.float32)
HN    = kr_meta["HARD_NEG"].astype(np.float32)
del kr_meta

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
F_flat = B_flat % 5
S_flat = np.tile(np.arange(R), N)
Ya_f = Y_any.reshape(-1)
Yd_f = Y_dmg.reshape(-1)
Yb_f = Y_deb.reshape(-1)
HN_f = HN.reshape(-1)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

png_map = {}
for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
    m = re.search(r"-(\d+)-BACK", os.path.basename(p))
    if m:
        png_map[int(m.group(1))] = p
raw_paths = [png_map[int(b)] for b in valid_bnums]
assert len(raw_paths) == N, f"Expected {N} raw PNGs, got {len(raw_paths)}"

weights_dir = os.path.join(V7_TOOL, "weights")
ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
sites = {s["refdes"]: s for s in json.loads(str(ref_npz["sites_json"]))}
refs = list(ref_npz["refs"])
anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
del ref_npz

outer_fold_board_ids = {
    f"fold_{f}": {
        "board_ids": [int(b) for b in valid_bnums[(valid_bnums % 5) == f]],
        "n_boards": int(((valid_bnums % 5) == f).sum()),
        "n_defective_boards": int((((valid_bnums % 5) == f) & (Y_any.sum(axis=1) > 0)).sum()),
        "n_normal_boards": int((((valid_bnums % 5) == f) & (Y_any.sum(axis=1) == 0)).sum()),
        "n_defective_connectors": int(Ya_f[F_flat == f].sum()),
    }
    for f in range(5)
}
print("=== ZERO-LEAKAGE END-TO-END 5x4 NESTED CV (RAW PNG -> STAGE-2 -> PHOTOMETRIC -> MODELS) ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Fold board distribution:", json.dumps(outer_fold_board_ids), flush=True)

# ==============================================================================
# STEP 1: STAGE-1 COARSE ALIGNMENT FROM RAW 20 MP PNGs (FIXED B001-BACK FRAME)
# ==============================================================================
print("\n[Step 1] Stage-1 coarse ORB+RANSAC alignment from 179 raw 20 MP PNGs...", flush=True)
t1 = time.time()
PAD180 = 28
H_C, W_C = 230, 430
H_F, W_F = 224, 420
crops_coarse = np.zeros((N, R, H_C, W_C, 3), dtype=np.uint8)
padded_all   = np.zeros((N, R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
rot180_all   = np.zeros(N, dtype=bool)
inliers_all  = np.zeros(N, dtype=np.float32)


def stage1_one(idx):
    al = BoardAligner(anchor_path, ref_pack_dummy)
    im = imread_unicode(raw_paths[idx])
    M, is_rot, inl = al.register_board(im)
    cc = np.zeros((R, H_C, W_C, 3), dtype=np.uint8)
    pp = np.zeros((R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
    for ri, ref in enumerate(refs):
        sb = sites[ref]["box"]
        M_c = M.copy(); M_c[0, 2] -= sb[0]; M_c[1, 2] -= sb[1]
        cc[ri] = cv2.warpAffine(im, M_c, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        M_p = M.copy(); M_p[0, 2] -= (sb[0] - PAD180); M_p[1, 2] -= (sb[1] - PAD180)
        pp[ri] = cv2.warpAffine(im, M_p, (W_C + 2 * PAD180, H_C + 2 * PAD180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return idx, cc, pp, is_rot, inl


with ThreadPoolExecutor(max_workers=8) as ex:
    for cnt, (idx, cc, pp, is_rot, inl) in enumerate(ex.map(stage1_one, range(N)), 1):
        crops_coarse[idx] = cc
        padded_all[idx] = pp
        rot180_all[idx] = is_rot
        inliers_all[idx] = inl
        if cnt % 60 == 0 or cnt == N:
            print(f"  Stage-1 done {cnt}/{N} ({time.time() - t1:.1f}s)", flush=True)

rot_bnums = [int(valid_bnums[i]) for i in np.where(rot180_all)[0]]
print(f"  180-deg boards (n={len(rot_bnums)}): {rot_bnums}, folds={[b % 5 for b in rot_bnums]}", flush=True)


def stage2_align_slot(padded_ri, is_rot, tpl_grad, rot_gray):
    """Exact Stage-2 sub-pixel fine registration using ONLY split training templates."""
    if not is_rot:
        center = padded_ri[PAD180:PAD180 + H_C, PAD180:PAD180 + W_C]
        g_cur = grad_mag_f32(center) * hann
        (dx, dy), _ = cv2.phaseCorrelate(tpl_grad, g_cur)
        sx = float(np.clip(-dx, -10.0, 10.0))
        sy = float(np.clip(-dy, -10.0, 10.0))
        M_sub = np.array([[1.0, 0.0, -PAD180 + sx], [0.0, 1.0, -PAD180 + sy]], dtype=np.float64)
    else:
        pg = cv2.cvtColor(padded_ri, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(pg, rot_gray, cv2.TM_CCOEFF_NORMED)
        _, _, _, (mx, my) = cv2.minMaxLoc(res)
        sx_f, sy_f = float(mx), float(my)
        if 1 <= mx < res.shape[1] - 1:
            denom = float(res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1])
            if abs(denom) > 1e-6:
                sx_f += float(np.clip(0.5 * (res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
        if 1 <= my < res.shape[0] - 1:
            denom = float(res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx])
            if abs(denom) > 1e-6:
                sy_f += float(np.clip(0.5 * (res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))
        sx = float(PAD180 - sx_f)
        sy = float(PAD180 - sy_f)
        M_sub = np.array([[1.0, 0.0, -PAD180 + sx], [0.0, 1.0, -PAD180 + sy]], dtype=np.float64)
    fine_230 = cv2.warpAffine(padded_ri, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # Native 1x 224x420 RGB crop [3:227, 5:425]
    return fine_230[3:227, 5:425, ::-1].copy()  # (224, 420, 3) uint8 RGB


def build_split_isolated_inputs(tr_b_mask, active_b_indices):
    """
    Build Stage-2 templates, aligned ROIs, Eq. (3) photometric gain reference,
    photometrically normalized Q_split, and optical med/MAD templates STRICTLY
    from training-split boards (tr_b_mask). Zero held-out board pixels ever
    enter any template, gain reference, or MAD!
    """
    tpl_grad_0 = np.zeros((R, H_C, W_C), dtype=np.float32)
    rot_gray_180 = np.zeros((R, H_C, W_C), dtype=np.uint8)
    for s in range(R):
        nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
        assert len(nrm0) >= 10, f"Too few normal 0-deg training boards for slot {s}"
        med0 = np.median(crops_coarse[nrm0, s], axis=0).astype(np.uint8)
        tpl_grad_0[s] = grad_mag_f32(med0) * hann

        nrm180 = np.where(tr_b_mask & rot180_all & (Y_any[:, s] < 0.5))[0]
        if len(nrm180) >= 1:
            med180 = np.median(crops_coarse[nrm180, s], axis=0).astype(np.uint8)
        else:
            all180_tr = np.where(tr_b_mask & rot180_all)[0]
            med180 = np.median(crops_coarse[all180_tr, s], axis=0).astype(np.uint8) if len(all180_tr) >= 1 else med0
        rot_gray_180[s] = cv2.cvtColor(med180, cv2.COLOR_BGR2GRAY)

    # Stage-2 align all active boards (training + eval) using ONLY split templates
    raw_rgb = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)

    def align_board(bi):
        out_b = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
        isr = bool(rot180_all[bi])
        for s in range(R):
            rgb = stage2_align_slot(padded_all[bi, s], isr, tpl_grad_0[s], rot_gray_180[s])
            out_b[s] = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        return bi, out_b

    with ThreadPoolExecutor(max_workers=8) as ex:
        for bi, out_b in ex.map(align_board, active_b_indices):
            raw_rgb[bi] = out_b

    # Photometric gain reference M_phot strictly from Stage-2-aligned 0-deg normal training boards
    M_phot = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
    for s in range(R):
        nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
        M_phot[s] = np.median(raw_rgb[nrm0, s], axis=0)

    # Apply Eq. (3) masked luminance gain strictly against M_phot[s]
    Q_norm = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)
    for s in range(R):
        ml = M_phot[s].mean(axis=0)  # (224, 420)
        m_valid = (ml > 0.031) & (ml < 0.667)
        for bi in active_b_indices:
            q = raw_rgb[bi, s]
            ql = q.mean(axis=0)
            vm = m_valid & (ql > 0.031) & (ql < 0.667)
            if int(vm.sum()) > 200:
                gain = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55))
            else:
                gain = 1.0
            Q_norm[bi, s] = np.clip(q * gain, 0.0, 1.0)

    # Optical median & MAD templates strictly from normalized normal training boards
    meds = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
    mads = np.zeros((R, 1, H_F, W_F), dtype=np.float32)
    for s in range(R):
        nrm_tr = np.where(tr_b_mask & (Y_any[:, s] < 0.5))[0]
        stack = Q_norm[nrm_tr, s]
        med = np.median(stack, axis=0)
        mad = np.median(np.abs(stack - med[None]), axis=0).mean(axis=0, keepdims=True)
        meds[s] = med
        mads[s] = np.clip(mad, 0.015, 0.25)

    return Q_norm, meds, mads, M_phot, tpl_grad_0, rot_gray_180


# ==============================================================================
# MODEL DEFINITIONS & FRONT-ENDS
# ==============================================================================
def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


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


class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(d_e, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(224, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1))
    def forward(self, xe, xt):
        return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)


# ==============================================================================
# FROZEN BACKBONES (LOADED ONCE, MOVED TO GPU PER SPLIT)
# ==============================================================================
print("\n[Step 1b] Loading frozen DINOv2-L and WRN50-2 backbones (offline local cache)...", flush=True)
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
DINO_MODEL = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).eval()
WRN_MODEL  = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).eval()
for p in DINO_MODEL.parameters():
    p.requires_grad = False
for p in WRN_MODEL.parameters():
    p.requires_grad = False


@torch.no_grad()
def extract_split_features(Q_norm, active_b_indices):
    """Extract frozen DINOv2-L (24x45) and WRN50-2 (28x53) strictly on split-isolated Q_norm."""
    feats_d = torch.zeros((N, R, 1024, 24, 45), dtype=torch.float16)
    feats_w = torch.zeros((N, R, 512, 28, 53), dtype=torch.float16)
    act_flat = []
    for bi in active_b_indices:
        for s in range(R):
            act_flat.append((bi, s))
    Q_act = np.stack([Q_norm[bi, s] for bi, s in act_flat], axis=0)  # (K, 3, 224, 420)

    DINO_MODEL.to(device)
    out_d = []
    for i in range(0, len(Q_act), 16):
        x = torch.from_numpy(Q_act[i:i + 16]).to(device)
        x = (F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            outs = DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
        out_d.append(fc)
    DINO_MODEL.cpu()
    cat_d = torch.cat(out_d, dim=0)
    for k, (bi, s) in enumerate(act_flat):
        feats_d[bi, s] = cat_d[k]
    del out_d, cat_d
    torch.cuda.empty_cache()

    WRN_MODEL.to(device)
    out_w = []
    for i in range(0, len(Q_act), 32):
        x = (torch.from_numpy(Q_act[i:i + 32]).to(device) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            o = WRN_MODEL(x)[0].float()
        out_w.append(F.normalize(o, dim=1).half().cpu())
    WRN_MODEL.cpu()
    cat_w = torch.cat(out_w, dim=0)
    for k, (bi, s) in enumerate(act_flat):
        feats_w[bi, s] = cat_w[k]
    del out_w, cat_w
    torch.cuda.empty_cache()
    return feats_d, feats_w


@torch.no_grad()
def compute_boundary_masked_residuals(feats_5d, tr_b_mask, eval_b_lists, r=2):
    _, _, C, H, W = feats_5d.shape
    HW = H * W
    tr_b = np.where(tr_b_mask)[0].tolist()
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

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

    n_tr = len(tr_b)
    tr_qs = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_ds = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_st = np.zeros((n_tr, R, 8), dtype=np.float32)

    eval_out = {}
    for ef, eb_list in eval_b_lists.items():
        ne = len(eb_list)
        eval_out[ef] = {
            "qs": np.zeros((ne, R, C), dtype=np.float16),
            "ds": np.zeros((ne, R, C), dtype=np.float16),
            "st": np.zeros((ne, R, 8), dtype=np.float32),
            "t1": np.zeros((ne, R), dtype=np.float64),
            "t3": np.zeros((ne, R), dtype=np.float64),
        }

    for sl in range(R):
        tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
        M = len(tr_nrm_sl)
        b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
        r_gpu = feats_5d[tr_nrm_sl, sl].to(device)
        r_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous()

        def query_subset(b_list, exclude_self):
            q_gpu = feats_5d[b_list, sl].to(device)
            V = len(b_list)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            self_mask = None
            if exclude_self:
                sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                for vi, b in enumerate(b_list):
                    if b in b2m:
                        sm[vi, b2m[b]] = True
                if sm.any():
                    self_mask = sm.unsqueeze(0)
            best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            best_m  = torch.zeros((HW, V), device=device, dtype=torch.long)
            best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)
            for si, (dy, dx) in enumerate(shifts):
                rs = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
                rf = rs.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                bad_hw = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
                for h0 in range(0, HW, 540):
                    h1 = min(HW, h0 + 540)
                    sims = torch.bmm(qf[h0:h1], rf[h0:h1])
                    if bad_hw is not None and bad_hw[h0:h1].any():
                        sims[bad_hw[h0:h1]] = -2.0
                    if self_mask is not None:
                        sims.masked_fill_(self_mask, -2.0)
                    ms, am = sims.max(dim=2)
                    better = ms > best_sim[h0:h1]
                    best_sim[h0:h1] = torch.where(better, ms, best_sim[h0:h1])
                    best_m[h0:h1]   = torch.where(better, am, best_m[h0:h1])
                    best_sh[h0:h1]  = torch.where(better, torch.full_like(am, si), best_sh[h0:h1])
                    ts3 = torch.topk(sims, k=3, dim=2).values
                    best_top3[h0:h1] = torch.topk(torch.cat([best_top3[h0:h1], ts3], dim=2), k=3, dim=2).values

            sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
            sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
            ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
            rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
            flat_idx = (best_m * HW + ry * W + rx).T.reshape(-1)
            best_ref = r_flat[flat_idx].reshape(V, H, W, C).permute(0, 3, 1, 2)
            dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
            qs, ds, st, t1, t3 = pool_self(q_gpu, best_ref, dist_top3)
            del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref
            return qs, ds, st, t1, t3

        qs, ds, st, _, _ = query_subset(tr_b, exclude_self=True)
        tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st

        for ef, eb_list in eval_b_lists.items():
            qs, ds, st, t1, t3 = query_subset(eb_list, exclude_self=False)
            eval_out[ef]["qs"][:, sl] = qs; eval_out[ef]["ds"][:, sl] = ds
            eval_out[ef]["st"][:, sl] = st; eval_out[ef]["t1"][:, sl] = t1; eval_out[ef]["t3"][:, sl] = t3

        del r_gpu, r_flat
    return (tr_qs, tr_ds, tr_st), eval_out


def fit_predict_residual_head(tr_pack, y_tr, hn_tr, eval_packs, seeds=(101, 202, 303), epochs=34, save_path=None):
    tr_qs, tr_ds, tr_st = tr_pack
    n_s = tr_qs.shape[0] * tr_qs.shape[1]
    C = tr_qs.shape[2]
    Xe_tr = np.hstack([normalize(tr_qs.reshape(n_s, C).astype(np.float32), axis=1), normalize(tr_ds.reshape(n_s, C).astype(np.float32), axis=1)])
    Xt_tr_raw = tr_st.reshape(n_s, -1).astype(np.float32)
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5, 5)
    sw = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr)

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
            "d_e": int(Xe_tr.shape[1]),
            "d_t": int(Xt_tr.shape[1]),
            "scaler_mean": sc.mean_.astype(np.float64),
            "scaler_scale": sc.scale_.astype(np.float64),
            "lr_coef": lr.coef_.astype(np.float64),
            "lr_intercept": lr.intercept_.astype(np.float64),
            "seeds": list(seeds),
            "mlp_state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in mlps],
        }, save_path)

    preds_out = {}
    for ef, ep in eval_packs.items():
        ne = ep["qs"].shape[0] * ep["qs"].shape[1]
        Xe_ev = np.hstack([normalize(ep["qs"].reshape(ne, C).astype(np.float32), axis=1), normalize(ep["ds"].reshape(ne, C).astype(np.float32), axis=1)])
        Xt_ev = np.clip(sc.transform(ep["st"].reshape(ne, -1).astype(np.float32)), -5, 5)
        p_lr = lr.predict_proba(np.hstack([Xe_ev, Xt_ev * 0.18]))[:, 1]
        xe_v = torch.from_numpy(Xe_ev).to(device); xt_v = torch.from_numpy(Xt_ev).to(device)
        p_mlp = np.zeros(ne, dtype=np.float64)
        with torch.no_grad():
            for m in mlps:
                p_mlp += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(mlps)
        preds_out[ef] = 0.45 * p_lr + 0.55 * p_mlp

    del mlps, xe_t, xt_t; torch.cuda.empty_cache()
    return preds_out


def eval_cnn_model(model, Q_flat_s, va_idx, med_t, mad_t, H, W, is_17ch):
    model.eval()
    p1 = np.zeros(len(va_idx), dtype=np.float64)
    p4 = np.zeros(len(va_idx), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(va_idx), 64):
            bi = va_idx[i:i + 64]
            qb = torch.from_numpy(Q_flat_s[bi]).to(device)
            sb = torch.from_numpy(S_flat[bi]).long().to(device)
            mb = med_t[sb]; mdb = mad_t[sb]
            probs = []
            for flips in ([], [3], [2], [2, 3]):
                q_t = torch.flip(qb, dims=flips) if flips else qb
                m_t = torch.flip(mb, dims=flips) if flips else mb
                md_t = torch.flip(mdb, dims=flips) if flips else mdb
                with torch.amp.autocast("cuda"):
                    x = build_17ch_gpu(q_t, m_t, md_t) if is_17ch else build_15ch_gpu(q_t, m_t, md_t, H, W)
                    logits, _ = model(x)
                pr = torch.sigmoid(logits).float()
                pa = 1.0 - (1.0 - pr[:, 0]) * (1.0 - pr[:, 1])
                probs.append(pa)
            p1[i:i + len(bi)] = probs[0].cpu().numpy()
            p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
    return p1, p4


def train_cnn_split(Q_flat_s, tr_idx, eval_idx_map, med_t, mad_t, H, W, is_17ch, epochs, lr, seed, save_path=None):
    set_seed(seed)
    model = (FullResCenterNetFPNV7() if is_17ch else RefDiffNetV6DualClass(width=1.25)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    w_tr = np.ones(len(tr_idx), dtype=np.float32)
    w_tr[HN_f[tr_idx] > 0.5] = 3.0
    pos_d = float((Yd_f[tr_idx] < 0.5).sum() / max((Yd_f[tr_idx] > 0.5).sum(), 1))
    pos_b = float((Yb_f[tr_idx] < 0.5).sum() / max((Yb_f[tr_idx] > 0.5).sum(), 1))
    pw = torch.tensor([min(pos_d, 6.0), min(pos_b, 8.0)], device=device)
    bs = 48 if is_17ch else 64
    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_idx))
        for i in range(0, len(perm), bs):
            bi = tr_idx[perm[i:i + bs]]
            qb = torch.from_numpy(Q_flat_s[bi]).to(device, non_blocking=True)
            sb = torch.from_numpy(S_flat[bi]).long().to(device, non_blocking=True)
            mb = med_t[sb]; mdb = mad_t[sb]
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[3]); mb = torch.flip(mb, dims=[3]); mdb = torch.flip(mdb, dims=[3])
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[2]); mb = torch.flip(mb, dims=[2]); mdb = torch.flip(mdb, dims=[2])
            yb = torch.stack([torch.from_numpy(Yd_f[bi]), torch.from_numpy(Yb_f[bi])], dim=1).to(device)
            wb = torch.from_numpy(w_tr[perm[i:i + bs]]).to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                x = build_17ch_gpu(qb, mb, mdb) if is_17ch else build_15ch_gpu(qb, mb, mdb, H, W)
                logits, _ = model(x)
                loss = (F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw, reduction="none") * wb).mean()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()

    if save_path is not None:
        torch.save({
            "arch": "FullResCenterNetFPNV7" if is_17ch else "RefDiffNetV6DualClass",
            "H": H, "W": W, "is_17ch": is_17ch, "seed": seed, "epochs": epochs, "lr": lr,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        }, save_path)

    out_1x, out_4x = {}, {}
    for ef, va_idx in eval_idx_map.items():
        p1, p4 = eval_cnn_model(model, Q_flat_s, va_idx, med_t, mad_t, H, W, is_17ch)
        out_1x[ef] = p1
        out_4x[ef] = p4
    del model; torch.cuda.empty_cache()
    return out_1x, out_4x


def eval_fdss_model(model, Q_flat_s, va_idx, med_t, mad_t):
    model.eval()
    p1 = np.zeros(len(va_idx), dtype=np.float64)
    p4 = np.zeros(len(va_idx), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(va_idx), 64):
            bi = va_idx[i:i + 64]
            qb = torch.from_numpy(Q_flat_s[bi]).to(device)
            sb = torch.from_numpy(S_flat[bi]).long().to(device)
            mb = med_t[sb]; mdb = mad_t[sb]
            probs = []
            for flips in ([], [3], [2], [2, 3]):
                q_t = torch.flip(qb, dims=flips) if flips else qb
                m_t = torch.flip(mb, dims=flips) if flips else mb
                md_t = torch.flip(mdb, dims=flips) if flips else mdb
                with torch.amp.autocast("cuda"):
                    logits = model(q_t, m_t, md_t)
                probs.append(torch.sigmoid(logits[:, 2]).float())
            p1[i:i + len(bi)] = probs[0].cpu().numpy()
            p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
    return p1, p4


def train_fdss_split(Q_flat_s, tr_idx, eval_idx_map, med_t, mad_t, epochs=30, lr=1.2e-3, seed=101, save_path=None):
    set_seed(seed)
    model = FDSSNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    w_tr = np.ones(len(tr_idx), dtype=np.float32)
    w_tr[HN_f[tr_idx] > 0.5] = 3.5
    pw = torch.tensor([5.0, 7.0, 4.0], device=device)
    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_idx))
        for i in range(0, len(perm), 48):
            bi = tr_idx[perm[i:i + 48]]
            qb = torch.from_numpy(Q_flat_s[bi]).to(device, non_blocking=True)
            sb = torch.from_numpy(S_flat[bi]).long().to(device, non_blocking=True)
            mb = med_t[sb]; mdb = mad_t[sb]
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[3]); mb = torch.flip(mb, dims=[3]); mdb = torch.flip(mdb, dims=[3])
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[2]); mb = torch.flip(mb, dims=[2]); mdb = torch.flip(mdb, dims=[2])
            yb = torch.stack([torch.from_numpy(Yd_f[bi]), torch.from_numpy(Yb_f[bi]), torch.from_numpy(Ya_f[bi])], dim=1).to(device)
            wb = torch.from_numpy(w_tr[perm[i:i + 48]]).to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(qb, mb, mdb)
                loss = (F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw, reduction="none") * wb).mean()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()

    if save_path is not None:
        torch.save({
            "arch": "FDSSNet", "H": 224, "W": 420, "seed": seed, "epochs": epochs, "lr": lr,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        }, save_path)

    out_1x, out_4x = {}, {}
    for ef, va_idx in eval_idx_map.items():
        p1, p4 = eval_fdss_model(model, Q_flat_s, va_idx, med_t, mad_t)
        out_1x[ef] = p1
        out_4x[ef] = p4
    del model; torch.cuda.empty_cache()
    return out_1x, out_4x


# ==============================================================================
# STEP 2: RUN ALL 10 INNER 3-FOLD SPLITS + 5 OUTER 4-FOLD SPLITS (SAVE WEIGHTS!)
# ==============================================================================
parity_records = {}


def run_split_bundle(excl_folds, is_outer=False):
    tag = "_".join(str(x) for x in excl_folds)
    cache_path = os.path.join(CACHE_DIR, f"split_excl_{tag}.npz")
    if os.path.exists(cache_path) and not is_outer:
        z = np.load(cache_path)
        bundle = {ef: {k[len(f"f{ef}_"):]: z[k] for k in z.files if k.startswith(f"f{ef}_")} for ef in excl_folds}
        print(f"  [Split excl={excl_folds}] loaded from cache", flush=True)
        return bundle

    ts = time.time()
    excl_set = set(excl_folds)
    tr_b_mask = np.array([(b % 5) not in excl_set for b in valid_bnums], dtype=bool)
    tr_idx = np.where(~np.isin(F_flat, list(excl_set)))[0]
    eval_b_lists = {ef: np.where((valid_bnums % 5) == ef)[0].tolist() for ef in excl_folds}
    eval_idx_map = {ef: np.where(F_flat == ef)[0] for ef in excl_folds}
    active_b = sorted(set(np.where(tr_b_mask)[0].tolist()) | set(sum(eval_b_lists.values(), [])))
    for ef, va_idx in eval_idx_map.items():
        assert len(np.intersect1d(tr_idx, va_idx)) == 0

    # STRICT split-isolated Stage-2 alignment + Eq. (3) photometric gain + med/MAD
    Q_norm, meds_np, mads_np, M_phot, tpl_grad_0, rot_gray_180 = build_split_isolated_inputs(tr_b_mask, active_b)
    Q_flat_s = Q_norm.reshape(n_tot, 3, H_F, W_F)
    med_t = torch.from_numpy(meds_np).to(device)
    mad_t = torch.from_numpy(mads_np).to(device)

    f_out = excl_folds[0] if is_outer else None
    sp_s128 = os.path.join(WT_DIR, f"outer_fold{f_out}_sod128.pt") if is_outer else None
    sp_s192 = os.path.join(WT_DIR, f"outer_fold{f_out}_sod192.pt") if is_outer else None
    sp_hr22 = os.path.join(WT_DIR, f"outer_fold{f_out}_hr224.pt")  if is_outer else None
    sp_fdss = os.path.join(WT_DIR, f"outer_fold{f_out}_fdss.pt")   if is_outer else None
    sp_rd   = os.path.join(WT_DIR, f"outer_fold{f_out}_reshead_dinov2l.pt") if is_outer else None
    sp_rw   = os.path.join(WT_DIR, f"outer_fold{f_out}_reshead_wrn50.pt")   if is_outer else None

    if is_outer:
        np.savez_compressed(
            os.path.join(WT_DIR, f"outer_fold{f_out}_preproc_templates.npz"),
            tpl_grad_0=tpl_grad_0,
            rot_gray_180=rot_gray_180,
            M_phot=M_phot,
            med_t=meds_np,
            mad_t=mads_np,
            tr_bnums=valid_bnums[tr_b_mask],
            eval_bnums=valid_bnums[~tr_b_mask],
        )

    s128_1x, s128_4x = train_cnn_split(Q_flat_s, tr_idx, eval_idx_map, med_t, mad_t, 128, 256, False, 28, 1.2e-3, 42, save_path=sp_s128)
    s192_1x, s192_4x = train_cnn_split(Q_flat_s, tr_idx, eval_idx_map, med_t, mad_t, 192, 384, False, 28, 1.0e-3, 77, save_path=sp_s192)
    hr22_1x, hr22_4x = train_cnn_split(Q_flat_s, tr_idx, eval_idx_map, med_t, mad_t, 224, 420, True,  28, 1.0e-3, 123, save_path=sp_hr22)
    fdss_1x, fdss_4x = train_fdss_split(Q_flat_s, tr_idx, eval_idx_map, med_t, mad_t, 30, 1.2e-3, 101, save_path=sp_fdss)

    feats_d, feats_w = extract_split_features(Q_norm, active_b)
    y_tr_b  = Y_any[tr_b_mask].reshape(-1)
    hn_tr_b = HN[tr_b_mask].reshape(-1)
    d_tr_pk, d_ev_pks = compute_boundary_masked_residuals(feats_d, tr_b_mask, eval_b_lists, r=2)
    w_tr_pk, w_ev_pks = compute_boundary_masked_residuals(feats_w, tr_b_mask, eval_b_lists, r=2)
    res_d = fit_predict_residual_head(d_tr_pk, y_tr_b, hn_tr_b, d_ev_pks, save_path=sp_rd)
    res_w = fit_predict_residual_head(w_tr_pk, y_tr_b, hn_tr_b, w_ev_pks, save_path=sp_rw)

    # Exact reload-from-disk forward verification for outer folds
    if is_outer:
        va_idx = eval_idx_map[f_out]
        p_check = {}
        for name, sp, ref_4x, H, W, is17 in [
            ("sod128", sp_s128, s128_4x[f_out], 128, 256, False),
            ("sod192", sp_s192, s192_4x[f_out], 192, 384, False),
            ("hr224",  sp_hr22, hr22_4x[f_out], 224, 420, True),
        ]:
            ck = torch.load(sp, map_location="cpu", weights_only=False)
            m = (FullResCenterNetFPNV7() if is17 else RefDiffNetV6DualClass(width=1.25)).to(device)
            m.load_state_dict(ck["state_dict"], strict=True)
            _, p4_re = eval_cnn_model(m, Q_flat_s, va_idx, med_t, mad_t, H, W, is17)
            p_check[name] = float(np.max(np.abs(p4_re - ref_4x)))
            del m
        ck_f = torch.load(sp_fdss, map_location="cpu", weights_only=False)
        mf = FDSSNet().to(device)
        mf.load_state_dict(ck_f["state_dict"], strict=True)
        _, p4_f = eval_fdss_model(mf, Q_flat_s, va_idx, med_t, mad_t)
        p_check["fdss"] = float(np.max(np.abs(p4_f - fdss_4x[f_out])))
        del mf
        for name, sp, ep, ref_r in [
            ("reshead_dinov2l", sp_rd, d_ev_pks[f_out], res_d[f_out]),
            ("reshead_wrn50",   sp_rw, w_ev_pks[f_out], res_w[f_out]),
        ]:
            ck = torch.load(sp, map_location="cpu", weights_only=False)
            ne = ep["qs"].shape[0] * ep["qs"].shape[1]
            C = ep["qs"].shape[2]
            Xe = np.hstack([normalize(ep["qs"].reshape(ne, C).astype(np.float32), axis=1), normalize(ep["ds"].reshape(ne, C).astype(np.float32), axis=1)])
            Xt = np.clip((ep["st"].reshape(ne, -1).astype(np.float32) - ck["scaler_mean"]) / ck["scaler_scale"], -5, 5).astype(np.float32)
            X_lr = np.hstack([Xe, Xt * 0.18])
            p_lr = sig(X_lr @ ck["lr_coef"].ravel() + ck["lr_intercept"].ravel()[0])
            xe_v = torch.from_numpy(Xe).to(device); xt_v = torch.from_numpy(Xt).to(device)
            p_mlp = np.zeros(ne, dtype=np.float64)
            with torch.no_grad():
                for sd_m in ck["mlp_state_dicts"]:
                    mm = ResHeadMLP(ck["d_e"], ck["d_t"]).to(device)
                    mm.load_state_dict(sd_m, strict=True); mm.eval()
                    p_mlp += torch.sigmoid(mm(xe_v, xt_v)).cpu().numpy() / len(ck["mlp_state_dicts"])
                    del mm
            p_re = 0.45 * p_lr + 0.55 * p_mlp
            p_check[name] = float(np.max(np.abs(p_re - ref_r)))
        parity_records[f"outer_fold_{f_out}"] = p_check
        print(f"  [Outer fold {f_out} reload parity max_abs_diff]: {p_check}", flush=True)

    bundle = {}
    save_dict = {}
    for ef in excl_folds:
        rec = {
            "s128_1x": s128_1x[ef], "s128_4x": s128_4x[ef],
            "s192_1x": s192_1x[ef], "s192_4x": s192_4x[ef],
            "hr22_1x": hr22_1x[ef], "hr22_4x": hr22_4x[ef],
            "fdss_1x": fdss_1x[ef], "fdss_4x": fdss_4x[ef],
            "d_t1": d_ev_pks[ef]["t1"].reshape(-1),
            "d_t3": d_ev_pks[ef]["t3"].reshape(-1),
            "w_t1": w_ev_pks[ef]["t1"].reshape(-1),
            "w_t3": w_ev_pks[ef]["t3"].reshape(-1),
            "res_d": res_d[ef],
            "res_w": res_w[ef],
        }
        bundle[ef] = rec
        for k, v in rec.items():
            save_dict[f"f{ef}_{k}"] = v
    np.savez_compressed(cache_path, **save_dict)
    print(f"  [Split excl={excl_folds}] finished in {time.time() - ts:.1f}s", flush=True)
    del Q_norm, Q_flat_s, feats_d, feats_w, med_t, mad_t
    torch.cuda.empty_cache(); gc.collect()
    return bundle


print("\n[Step 2a] Running 10 distinct 3-fold inner splits C(5,2) = 10...", flush=True)
inner_cache = {}
for fa, fb in itertools.combinations(range(5), 2):
    inner_cache[(fa, fb)] = run_split_bundle((fa, fb), is_outer=False)

print("\n[Step 2b] Running 5 outer 4-fold splits (saving exact checkpoints & verifying reload parity)...", flush=True)
outer_cache = {}
for f_out in range(5):
    outer_cache[f_out] = run_split_bundle((f_out,), is_outer=True)[f_out]


# ==============================================================================
# STEP 3: STRICTLY ISOLATED OUTER FUSION, THRESHOLD LOCKING & TIE-GROUPED BOOTSTRAP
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
    hr22 = lg(rec[f"hr22_{tta_sfx}"])
    fdss = lg(rec[f"fdss_{tta_sfx}"])
    dt1, dt3, wt1, wt3 = rec["d_t1"], rec["d_t3"], rec["w_t1"], rec["w_t3"]
    rd, rw = lg(rec["res_d"]), lg(rec["res_w"])
    if mode == "Branch1":
        return np.stack([s128, s192, hr22], axis=1)
    elif mode == "Lite_Scalar":
        return np.stack([s128, s192, hr22, dt1, dt3, wt1, wt3], axis=1)
    elif mode == "Lite_Residual":
        return np.stack([s128, s192, hr22, rd, rw], axis=1)
    elif mode == "Lite_Scalar_FDSS":
        return np.stack([s128, s192, hr22, dt1, dt3, wt1, wt3, fdss], axis=1)
    elif mode == "Lite_Residual_FDSS":
        return np.stack([s128, s192, hr22, rd, rw, fdss], axis=1)
    raise ValueError(mode)


def tie_grouped_r30(y_bool, scores, max_fp=30):
    """Exact tie-grouped R@FP<=max_fp rule used in both formal sweep and bootstrap."""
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


fusion_export = {f: {} for f in range(5)}


def evaluate_outer_isolated(mode, tta_sfx, label, equal_weight=False, reg_grid=(0.05, 0.2, 0.5, 1.0, 2.5, 5.0)):
    oof_scores = np.zeros(n_tot, dtype=np.float64)
    lock165_pred = np.zeros(n_tot, dtype=bool)
    lockq85_brd_pred = np.zeros(N, dtype=bool)
    lockq85_conn_pred = np.zeros(n_tot, dtype=bool)
    per_fold_report = []

    for f_out in range(5):
        va_out_idx = np.where(F_flat == f_out)[0]
        va_out_brds = np.where((valid_bnums % 5) == f_out)[0]
        inner_folds = [k for k in range(5) if k != f_out]

        X_in_parts, y_in_parts, f_in_parts, b_in_parts = [], [], [], []
        for f_in in inner_folds:
            pair = (min(f_out, f_in), max(f_out, f_in))
            rec = inner_cache[pair][f_in]
            idx_k = np.where(F_flat == f_in)[0]
            X_in_parts.append(make_features(rec, mode, tta_sfx))
            y_in_parts.append(Ya_f[idx_k])
            f_in_parts.append(np.full(len(idx_k), f_in, dtype=np.int32))
            b_in_parts.append(B_flat[idx_k])

        X_in = np.concatenate(X_in_parts, axis=0)
        y_in = np.concatenate(y_in_parts, axis=0)
        f_in_arr = np.concatenate(f_in_parts, axis=0)
        b_in_arr = np.concatenate(b_in_parts, axis=0)
        X_out = make_features(outer_cache[f_out], mode, tta_sfx)

        if equal_weight:
            p_in_oof = np.zeros(len(y_in), dtype=np.float64)
            for f_in in inner_folds:
                m_tr = f_in_arr != f_in
                m_va = f_in_arr == f_in
                mu_i = X_in[m_tr].mean(axis=0, keepdims=True)
                sd_i = np.maximum(X_in[m_tr].std(axis=0, keepdims=True), 1e-4)
                p_in_oof[m_va] = sig(((X_in[m_va] - mu_i) / sd_i).mean(axis=1))
            mu = X_in.mean(axis=0, keepdims=True)
            sd = np.maximum(X_in.std(axis=0, keepdims=True), 1e-4)
            w = np.full(X_in.shape[1], 1.0 / X_in.shape[1])
            b = 0.0
            p_out = sig(((X_out - mu) / sd) @ w + b)
            sel_reg, w_norm = None, [round(1.0 / X_in.shape[1], 3)] * X_in.shape[1]
        else:
            best_reg, best_pr, best_in_p = reg_grid[0], -1.0, None
            for reg in reg_grid:
                in_p = np.zeros(len(y_in), dtype=np.float64)
                for f_in in inner_folds:
                    m_tr = f_in_arr != f_in
                    m_va = f_in_arr == f_in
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

        thr_165 = float(np.quantile(p_in_oof[y_in < 0.5], 0.9835))
        nrm_in_brd_max = []
        for bn in np.unique(b_in_arr):
            m_b = (b_in_arr == bn)
            if y_in[m_b].sum() == 0:
                nrm_in_brd_max.append(float(p_in_oof[m_b].max()))
        thr_q85 = float(np.quantile(nrm_in_brd_max, 0.85))

        fusion_export[f_out][f"{tta_sfx}_{label}"] = {
            "mode": mode, "tta": tta_sfx, "equal_weight": equal_weight,
            "selected_reg": sel_reg,
            "w": w.tolist(), "b": float(b),
            "mu": mu.ravel().tolist(), "sd": sd.ravel().tolist(),
            "thr_165": thr_165, "thr_q85": thr_q85,
        }

        oof_scores[va_out_idx] = p_out
        pr165_f = p_out >= thr_165
        prq85_f = p_out >= thr_q85
        lock165_pred[va_out_idx] = pr165_f
        lockq85_conn_pred[va_out_idx] = prq85_f
        lockq85_brd_pred[va_out_brds] = prq85_f.reshape(len(va_out_brds), R).any(axis=1)

        yt_f = Ya_f[va_out_idx] > 0.5
        p2_165 = pr165_f.reshape(len(va_out_brds), R)
        y2_f = Y_any[va_out_brds] > 0.5
        def_f = y2_f.any(axis=1)
        nrm_f = ~def_f
        per_fold_report.append({
            "outer_fold": f_out,
            "board_ids": [int(x) for x in valid_bnums[va_out_brds]],
            "selected_reg": sel_reg,
            "norm_weights": w_norm,
            "locked_thr_165": round(thr_165, 5),
            "locked_thr_q85": round(thr_q85, 5),
            "roc": round(100.0 * float(roc_auc_score(yt_f, p_out)), 2),
            "ap": round(100.0 * float(average_precision_score(yt_f, p_out)), 2),
            "locked165_rec": round(100.0 * float(pr165_f[yt_f].sum() / yt_f.sum()), 2),
            "locked165_fpr": round(100.0 * float(pr165_f[~yt_f].sum() / (~yt_f).sum()), 2),
            "locked165_fp": int(pr165_f[~yt_f].sum()),
            "locked165_def_brds": f"{int((p2_165 & y2_f)[def_f].any(axis=1).sum())}/{int(def_f.sum())}",
            "locked165_nrm_fa": f"{int(p2_165[nrm_f].any(axis=1).sum())}/{int(nrm_f.sum())}",
            "locked165_glare_fp": int((pr165_f & (HN_f[va_out_idx] > 0.5)).sum()),
        })

    yt = Ya_f > 0.5
    p2_165_all = lock165_pred.reshape(N, R)
    p2_q85_all = lockq85_conn_pred.reshape(N, R)
    y2_all = Y_any > 0.5

    r30_val, thr_r30 = tie_grouped_r30(yt, oof_scores, 30)
    pred_r30 = oof_scores >= thr_r30
    p2_r30 = pred_r30.reshape(N, R)

    summary = {
        "roc": round(100.0 * float(roc_auc_score(yt, oof_scores)), 2),
        "ap": round(100.0 * float(average_precision_score(yt, oof_scores)), 2),
        "retrospective_pooled_fp30": {
            "recall": round(r30_val, 2),
            "tp": int(pred_r30[yt].sum()),
            "fp": int(pred_r30[~yt].sum()),
            "correct_slot_brds": int((p2_r30 & y2_all)[def_brds].any(axis=1).sum()),
            "nrm_brds_fa": int(p2_r30[nrm_brds].any(axis=1).sum()),
            "glare_fp": int((pred_r30 & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((pred_r30 & (Yd_f > 0.5)).sum() / (Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((pred_r30 & (Yb_f > 0.5)).sum() / (Yb_f > 0.5).sum()), 2),
        },
        "true_isolated_locked_165": {
            "recall": round(100.0 * float(lock165_pred[yt].sum() / yt.sum()), 2),
            "tp": int(lock165_pred[yt].sum()),
            "fp": int(lock165_pred[~yt].sum()),
            "actual_fpr": round(100.0 * float(lock165_pred[~yt].sum() / (~yt).sum()), 2),
            "correct_slot_brds": int((p2_165_all & y2_all)[def_brds].any(axis=1).sum()),
            "nrm_brds_fa": int(p2_165_all[nrm_brds].any(axis=1).sum()),
            "glare_fp": int((lock165_pred & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((lock165_pred & (Yd_f > 0.5)).sum() / (Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((lock165_pred & (Yb_f > 0.5)).sum() / (Yb_f > 0.5).sum()), 2),
        },
        "true_isolated_board_q85": {
            "board_recall": round(100.0 * float(lockq85_brd_pred[def_brds].sum() / len(def_brds)), 2),
            "board_hits": int(lockq85_brd_pred[def_brds].sum()),
            "correct_slot_brds": int((p2_q85_all & y2_all)[def_brds].any(axis=1).sum()),
            "nrm_brds_fa": int(lockq85_brd_pred[nrm_brds].sum()),
            "nrm_brds_fa_pct": round(100.0 * float(lockq85_brd_pred[nrm_brds].sum() / len(nrm_brds)), 2),
            "conn_recall": round(100.0 * float(lockq85_conn_pred[yt].sum() / yt.sum()), 2),
            "conn_fpr": round(100.0 * float(lockq85_conn_pred[~yt].sum() / (~yt).sum()), 2),
        },
        "per_fold": per_fold_report,
    }
    return summary, oof_scores


def paired_bootstrap_vs(sc_a, sc_b, n_boot=2000, seed=42):
    """Board-grouped paired bootstrap using exact tie-grouped R@FP30 and finite-sample corrected p-values."""
    rng = np.random.default_rng(seed)
    a2, b2, y2 = sc_a.reshape(N, R), sc_b.reshape(N, R), (Y_any > 0.5)
    dap, dr30 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y2[idx].reshape(-1)
        if yb.sum() == 0 or (~yb).sum() == 0:
            continue
        sa, sb = a2[idx].reshape(-1), b2[idx].reshape(-1)
        dap.append(100.0 * (average_precision_score(yb, sa) - average_precision_score(yb, sb)))
        ra, _ = tie_grouped_r30(yb, sa, 30)
        rb, _ = tie_grouped_r30(yb, sb, 30)
        dr30.append(ra - rb)
    dap, dr30 = np.array(dap), np.array(dr30)
    B = len(dap)
    yt = Y_any.reshape(-1) > 0.5
    raw_dap = round(100.0 * float(average_precision_score(yt, sc_a) - average_precision_score(yt, sc_b)), 2)
    r30a, _ = tie_grouped_r30(yt, sc_a, 30)
    r30b, _ = tie_grouped_r30(yt, sc_b, 30)
    raw_dr30 = round(float(r30a - r30b), 2)

    def p_stats(arr):
        n_le = int((arr <= 0.0).sum())
        n_ge = int((arr >= 0.0).sum())
        p_raw = float(2.0 * min(n_le, n_ge) / B)
        p_corr = min(1.0, float((2 * min(n_le, n_ge) + 1) / (B + 1)))
        return round(p_raw, 4), round(p_corr, 4)

    p_ap_raw, p_ap_corr = p_stats(dap)
    p_r30_raw, p_r30_corr = p_stats(dr30)
    return {
        "n_boot": B, "seed": seed,
        "tie_grouped_fp30": True,
        "raw_delta_ap_pp": raw_dap,
        "boot_mean_delta_ap_pp": round(float(dap.mean()), 2),
        "ci95_ap": [round(float(np.quantile(dap, 0.025)), 2), round(float(np.quantile(dap, 0.975)), 2)],
        "p_ap_raw": p_ap_raw,
        "p_ap_finite_corr": p_ap_corr,
        "raw_delta_r30_pp": raw_dr30,
        "boot_mean_delta_r30_pp": round(float(dr30.mean()), 2),
        "ci95_r30": [round(float(np.quantile(dr30, 0.025)), 2), round(float(np.quantile(dr30, 0.975)), 2)],
        "p_r30_raw": p_r30_raw,
        "p_r30_finite_corr": p_r30_corr,
    }


results = {
    "gpu": torch.cuda.get_device_name(0),
    "protocol": (
        "Zero-leakage end-to-end 5x4 outer-fold isolated nested CV from raw 20 MP PNGs. "
        "Stage-1 coarse alignment uses fixed single-board geometric frame GPPD-RO-26B4-001-BACK "
        "(quarter-res ORB+RANSAC; zero labels, zero multi-board statistics). "
        "Stage-2 templates, Eq.(3) photometric gain references, optical median/MADs, "
        "split-isolated DINOv2-L & WRN50-2 banks, CNNs, FDSS, residual heads, fusion weights, "
        "and locked operating thresholds are ALL built strictly inside each training split."
    ),
    "stage1_anchor_board": "GPPD-RO-26B4-001-BACK",
    "outer_fold_board_ids": outer_fold_board_ids,
    "tta_4x": {},
    "no_tta_1x": {},
    "bootstraps": {},
    "reload_parity_max_abs_diff": parity_records,
}
oof_save = {"valid_bnums": valid_bnums, "Y_any": Y_any, "Y_dmg": Y_dmg, "Y_deb": Y_deb, "HN": HN}

MODEL_SPECS = [
    ("Branch1",            False, "Branch1_Nested"),
    ("Lite_Scalar",        False, "Lite_Scalar_Nested"),
    ("Lite_Residual",      False, "Lite_Residual_Nested"),
    ("Lite_Scalar_FDSS",   False, "Lite_Scalar_FDSS_Nested"),
    ("Lite_Residual_FDSS", False, "Lite_Residual_FDSS_Nested"),
    ("Branch1",            True,  "Branch1_EqualWt"),
    ("Lite_Residual_FDSS", True,  "Lite_Residual_FDSS_EqualWt"),
]

all_scores_csv = {}
for tta_key, tta_sfx in [("tta_4x", "4x"), ("no_tta_1x", "1x")]:
    scores_map = {}
    for mode, eqw, label in MODEL_SPECS:
        summ, sc = evaluate_outer_isolated(mode, tta_sfx, label, equal_weight=eqw)
        results[tta_key][label] = summ
        scores_map[label] = sc
        oof_save[f"{tta_sfx}_{label}"] = sc.reshape(N, R).astype(np.float32)
        all_scores_csv[f"{tta_sfx}_{label}"] = sc
        l165 = summ["true_isolated_locked_165"]
        r30 = summ["retrospective_pooled_fp30"]
        bq = summ["true_isolated_board_q85"]
        print(
            f"  [{tta_key:9s}] {label:28s}: ROC={summ['roc']:5.2f} AP={summ['ap']:5.2f} | "
            f"RetroR30={r30['recall']:5.2f} (B={r30['correct_slot_brds']}/144, FA={r30['nrm_brds_fa']}/35) | "
            f"Lock165={l165['recall']:5.2f} (FPR={l165['actual_fpr']:4.2f}%, B={l165['correct_slot_brds']}/144, FA={l165['nrm_brds_fa']}/35, Gl={l165['glare_fp']}/22) | "
            f"Q85={bq['board_recall']:5.2f} ({bq['board_hits']}/144 hits, {bq['correct_slot_brds']}/144 loc, FA={bq['nrm_brds_fa']}/35)",
            flush=True,
        )
    results["bootstraps"][f"{tta_key}_LiteScalar_vs_B1"]       = paired_bootstrap_vs(scores_map["Lite_Scalar_Nested"], scores_map["Branch1_Nested"])
    results["bootstraps"][f"{tta_key}_LiteResidual_vs_B1"]     = paired_bootstrap_vs(scores_map["Lite_Residual_Nested"], scores_map["Branch1_Nested"])
    results["bootstraps"][f"{tta_key}_LiteScalarFDSS_vs_B1"]   = paired_bootstrap_vs(scores_map["Lite_Scalar_FDSS_Nested"], scores_map["Branch1_Nested"])
    results["bootstraps"][f"{tta_key}_LiteResidualFDSS_vs_B1"] = paired_bootstrap_vs(scores_map["Lite_Residual_FDSS_Nested"], scores_map["Branch1_Nested"])
    results["bootstraps"][f"{tta_key}_LiteResFDSS_vs_LiteRes"] = paired_bootstrap_vs(scores_map["Lite_Residual_FDSS_Nested"], scores_map["Lite_Residual_Nested"])

for f_out in range(5):
    with open(os.path.join(WT_DIR, f"outer_fold{f_out}_fusion_and_thresholds.json"), "w", encoding="utf-8") as fp:
        json.dump(fusion_export[f_out], fp, indent=2)

# Export anonymized 1,790-row per-connector CSV
csv_cols = [
    "board_idx", "board_id", "outer_fold", "slot_idx", "slot_name",
    "y_any", "y_dmg", "y_deb", "hard_neg_glare",
] + list(all_scores_csv.keys())
with open(OUT_CSV, "w", newline="", encoding="utf-8") as fp:
    wr = csv.writer(fp)
    wr.writerow(csv_cols)
    for bi in range(N):
        bn = int(valid_bnums[bi])
        fo = bn % 5
        for si in range(R):
            fi = bi * R + si
            row = [
                bi, f"B{bn:03d}", fo, si, refs[si],
                int(Ya_f[fi] > 0.5), int(Yd_f[fi] > 0.5), int(Yb_f[fi] > 0.5), int(HN_f[fi] > 0.5),
            ] + [f"{all_scores_csv[k][fi]:.6f}" for k in all_scores_csv.keys()]
            wr.writerow(row)

results["total_seconds"] = round(time.time() - t0, 1)
with open(OUT_JSON, "w", encoding="utf-8") as fp:
    json.dump(results, fp, indent=2)
with open(PARITY_JS, "w", encoding="utf-8") as fp:
    json.dump(parity_records, fp, indent=2)
np.savez_compressed(OUT_NPZ, **oof_save)

print(f"\n=== ZERO-LEAKAGE 5x4 E2E COMPLETE in {results['total_seconds']}s ===", flush=True)
print("Bootstraps:", json.dumps(results["bootstraps"], indent=2), flush=True)
