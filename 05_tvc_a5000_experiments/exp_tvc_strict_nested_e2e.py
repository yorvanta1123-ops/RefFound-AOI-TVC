# -*- coding: utf-8 -*-
"""
TVC Strict Nested-CV & End-to-End Zero-Leakage 5-Fold Retraining Verification on RTX A5000:
  Part A: Strict outer-fold nested 5x4-fold inner-CV fusion re-fit on the saved 5-fold paper OOFs
          (zero fusion-weight leakage: weights, C, and 1.65% locked threshold fit strictly on 4 train folds).
  Part B: Fresh end-to-end 5-fold retraining from scratch on RTX A5000 using strictly training-fold-only
          per-slot median/MAD templates (zero template leakage):
            - Branch 1: RefDiffNetV6DualClass (128x256 + 192x384) + FullResCenterNetFPNV7 (224x420)
            - Local-Shift Verifier: Frozen DINOv2-L (blk11+17, 24x45, r=2) + WRN50-2 (Stage 2, 28x53, r=2)
            - Dichromatic-Wavelet Branch: FDSS-Net (1.16M, 224x420)
          Evaluated under BOTH unfitted equal-weight fusion and strict outer-fold regularized fusion.
"""
import os, sys, json, time, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/home/gongwl/.cache/torch"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score
import timm

BASE = "/home/gongwl/dsp_a5000_exp"
OUT_DIR = "/home/gongwl/tvc_exp"
W_DIR = os.path.join(OUT_DIR, "nested_e2e_weights")
os.makedirs(W_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "tvc_strict_nested_e2e.json")

sys.path.insert(0, os.path.join(BASE, "v7_tool"))
from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True

def set_seed(sd=42):
    np.random.seed(sd)
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)

# Load Lot-II compact aligned crops (179 boards x 10 slots = 1,790 connectors)
kr = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"].astype(np.int32)
Q_rgb = kr["Q_rgb"]  # (179, 10, 3, 224, 420) uint8 RGB
Y_any = kr["Y_any"].astype(np.float32)
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
HN = kr["HARD_NEG"].astype(np.float32)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
F_flat = B_flat % 5
Ya_f = Y_any.reshape(-1)
Yd_f = Y_dmg.reshape(-1)
Yb_f = Y_deb.reshape(-1)
HN_f = HN.reshape(-1)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def eval_full(pa):
    yt = Ya_f > 0.5
    sc = pa.astype(np.float64)
    roc = 100.0 * float(roc_auc_score(yt, sc))
    pr = 100.0 * float(average_precision_score(yt, sc))
    order = np.argsort(-sc, kind="mergesort")
    sc_s, yt_s = sc[order], yt[order]
    ch = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    ctp, cfp = np.cumsum(yt_s)[ch], np.cumsum(~yt_s)[ch]
    n_pos = int(yt.sum())

    def pooled_op(max_fp):
        v = np.where(cfp <= max_fp)[0]
        vi = int(v[-1])
        thr = float(sc_s[ch[vi]])
        pred = sc >= thr
        p2 = pred.reshape(N, R)
        cs = int(((p2 & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        ah = int((p2[def_brds].sum(axis=1) > 0).sum())
        return {
            "recall": round(100.0 * int(pred[yt].sum()) / n_pos, 2),
            "tp": int(pred[yt].sum()),
            "fp": int(pred[~yt].sum()),
            "correct_slot_brds": cs,
            "mislocated_brds": ah - cs,
            "nrm_brds_fa": int((p2[nrm_brds].sum(axis=1) > 0).sum()),
            "glare_fp": int((pred & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((pred & (Yd_f > 0.5)).sum() / (Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((pred & (Yb_f > 0.5)).sum() / (Yb_f > 0.5).sum()), 2),
        }

    def locked_op(q_fpr):
        pred = np.zeros(n_tot, dtype=bool)
        for f in range(5):
            tr_neg = (F_flat != f) & (~yt)
            va = F_flat == f
            thr = float(np.quantile(sc[tr_neg], 1.0 - q_fpr))
            pred[va] = sc[va] >= thr
        p2 = pred.reshape(N, R)
        cs = int(((p2 & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        ah = int((p2[def_brds].sum(axis=1) > 0).sum())
        fp = int(pred[~yt].sum())
        return {
            "target_fpr": round(100.0 * q_fpr, 2),
            "tp": int(pred[yt].sum()),
            "recall": round(100.0 * int(pred[yt].sum()) / n_pos, 2),
            "fp": fp,
            "actual_fpr": round(100.0 * fp / int((~yt).sum()), 2),
            "correct_slot_brds": cs,
            "mislocated_brds": ah - cs,
            "nrm_brds_fa": int((p2[nrm_brds].sum(axis=1) > 0).sum()),
            "glare_fp": int((pred & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((pred & (Yd_f > 0.5)).sum() / (Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((pred & (Yb_f > 0.5)).sum() / (Yb_f > 0.5).sum()), 2),
        }

    return {
        "roc": round(roc, 2),
        "pr": round(pr, 2),
        "pooled_fp10": pooled_op(10),
        "pooled_fp30": pooled_op(30),
        "locked_165": locked_op(0.0165),
        "locked_198": locked_op(0.0198),
    }

def paired_bootstrap_vs(sc_a, sc_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a2 = sc_a.reshape(N, R)
    b2 = sc_b.reshape(N, R)
    y2 = Y_any > 0.5
    dpr, dr30 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y2[idx].reshape(-1)
        if yb.sum() == 0 or (~yb).sum() == 0:
            continue
        sa = a2[idx].reshape(-1)
        sb = b2[idx].reshape(-1)
        dpr.append(100.0 * (average_precision_score(yb, sa) - average_precision_score(yb, sb)))
        # R@FP<=30 scaled to N
        def r30(s):
            o = np.argsort(-s, kind="mergesort")
            ys = yb[o]
            cfp = np.cumsum(~ys)
            v = np.where(cfp <= 30)[0]
            return 100.0 * float(ys[:v[-1] + 1].sum() / yb.sum()) if len(v) > 0 else 0.0
        dr30.append(r30(sa) - r30(sb))
    dpr, dr30 = np.array(dpr), np.array(dr30)
    return {
        "delta_pr_pp": round(float(dpr.mean()), 2),
        "p_pr": round(float(2.0 * min((dpr <= 0).mean(), (dpr >= 0).mean())), 4),
        "ci95_pr": [round(float(np.quantile(dpr, 0.025)), 2), round(float(np.quantile(dpr, 0.975)), 2)],
        "delta_r30_pp": round(float(dr30.mean()), 2),
        "p_r30": round(float(2.0 * min((dr30 <= 0).mean(), (dr30 >= 0).mean())), 4),
    }

def fit_nonneg_logreg(X_tr, y_tr, reg_l2=0.5):
    """Fit non-negative weights + intercept on standardized logits with L2 shrinkage toward uniform weights."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xn = (X_tr - mu) / sd
    d = Xn.shape[1]
    w0 = np.full(d, 1.0 / d)

    def loss_fn(params):
        w = params[:d]
        b = params[d]
        z = Xn @ w + b
        # Stable BCE
        bce = np.mean(np.logaddexp(0.0, z) - y_tr * z)
        reg = reg_l2 * np.sum((w - w0) ** 2)
        return float(bce + reg)

    bounds = [(0.0, 4.0)] * d + [(-10.0, 10.0)]
    init = np.concatenate([w0, [-1.5]])
    res = minimize(loss_fn, init, method="L-BFGS-B", bounds=bounds)
    return res.x[:d], res.x[d], mu, sd

def nested_5x4_fuse(X_logits, reg_grid=(0.05, 0.2, 0.5, 1.0, 2.5, 5.0)):
    """Strict nested 5x4-fold CV: outer fold f is NEVER touched during C selection or weight fitting."""
    oof_p = np.zeros(n_tot, dtype=np.float64)
    fold_info = []
    for f_out in range(5):
        tr_out = F_flat != f_out
        va_out = F_flat == f_out
        inner_folds = [k for k in range(5) if k != f_out]
        best_reg, best_pr = reg_grid[0], -1.0
        for reg in reg_grid:
            in_p = np.zeros(tr_out.sum(), dtype=np.float64)
            tr_idx = np.where(tr_out)[0]
            for f_in in inner_folds:
                m_tr = tr_out & (F_flat != f_in)
                m_va = F_flat == f_in
                w, b, mu, sd = fit_nonneg_logreg(X_logits[m_tr], Ya_f[m_tr], reg_l2=reg)
                z_va = ((X_logits[m_va] - mu) / sd) @ w + b
                # Map into in_p
                loc = F_flat[tr_idx] == f_in
                in_p[loc] = sig(z_va)
            pr_in = average_precision_score(Ya_f[tr_out] > 0.5, in_p)
            if pr_in > best_pr:
                best_pr = pr_in
                best_reg = reg
        # Refit on all 4 outer training folds using selected best_reg
        w, b, mu, sd = fit_nonneg_logreg(X_logits[tr_out], Ya_f[tr_out], reg_l2=best_reg)
        z_out = ((X_logits[va_out] - mu) / sd) @ w + b
        oof_p[va_out] = sig(z_out)
        w_norm = (w / max(w.sum(), 1e-8)).round(3).tolist()
        fold_info.append({"outer_fold": f_out, "selected_reg": best_reg, "inner_pr": round(100.0 * best_pr, 2), "norm_weights": w_norm})
    return oof_p, fold_info

# ==============================================================================
# PART A: Strict Nested 5x4-Fold CV Fusion Audit on Saved 5-Fold Paper OOFs
# ==============================================================================
t0 = time.time()
print("=== [Part A] Strict Nested 5x4-Fold Inner-CV Fusion on Saved 5-Fold OOFs ===")
v7  = np.load(os.path.join(BASE, "oof_npz", "v7_grand_dualclass_oof.npz"))
v9m = np.load(os.path.join(BASE, "oof_npz", "v9_micro_roi_verifier_oof.npz"))
v9f = np.load(os.path.join(BASE, "oof_npz", "v9_freqlab_stride2_oof.npz"))
v10 = np.load(os.path.join(BASE, "oof_npz", "v10_symdiff_anat_oof.npz"))
v11a = np.load(os.path.join(BASE, "oof_npz", "v11_2x_dinov2_wrn_oof.npz"))
v11b = np.load(os.path.join(BASE, "oof_npz", "v11_trifoundation_guided_oof.npz"))
fd  = np.load(os.path.join(BASE, "results", "dsp_part11_fdss_oof.npz"))

def any_from_2ch(arr):
    a = arr.astype(np.float64)
    return (1.0 - (1.0 - a[..., 0]) * (1.0 - a[..., 1])).reshape(-1)

b1_a = v7["p_any_v7"].reshape(-1).astype(np.float64)
mr_a = any_from_2ch(v9m["oof_p"])
fl_a = any_from_2ch(v9f["oof_p"])
sy_a = any_from_2ch(v10["oof_p"])
ms_a = any_from_2ch(v11a["oof_p"])
tf_a = v11b["p_any_tri"].reshape(-1).astype(np.float64)
fd_a = fd["oof_fdss"][:, :, 2].reshape(-1).astype(np.float64)

X_lite = np.stack([lg(b1_a), lg(mr_a), lg(fl_a), lg(sy_a), lg(ms_a), lg(tf_a)], axis=1)
X_lite_fdss = np.stack([lg(b1_a), lg(mr_a), lg(fl_a), lg(sy_a), lg(ms_a), lg(tf_a), lg(fd_a)], axis=1)

# Unfitted equal-weight controls (zero learned weights)
eq_lite = sig(X_lite.mean(axis=1))
eq_lite_fdss = sig(X_lite_fdss.mean(axis=1))

# Strict nested 5x4-fold CV fusion
nest_lite, fi_lite = nested_5x4_fuse(X_lite)
nest_lite_fdss, fi_lf = nested_5x4_fuse(X_lite_fdss)

part_a = {
    "Branch1_Optical_Base": eval_full(b1_a),
    "EqualWeight_Lite": eval_full(eq_lite),
    "EqualWeight_Lite_FDSS": eval_full(eq_lite_fdss),
    "StrictNested_5x4_Lite": eval_full(nest_lite),
    "StrictNested_5x4_Lite_FDSS": eval_full(nest_lite_fdss),
    "bootstrap_StrictNestedLite_vs_Branch1": paired_bootstrap_vs(nest_lite, b1_a),
    "bootstrap_StrictNestedLiteFDSS_vs_Branch1": paired_bootstrap_vs(nest_lite_fdss, b1_a),
    "fold_details_Lite": fi_lite,
    "fold_details_Lite_FDSS": fi_lf,
}
print(f"  Branch 1 Optical Base     : ROC={part_a['Branch1_Optical_Base']['roc']} PR={part_a['Branch1_Optical_Base']['pr']} R@30={part_a['Branch1_Optical_Base']['pooled_fp30']['recall']} Locked165={part_a['Branch1_Optical_Base']['locked_165']['recall']} (FPR={part_a['Branch1_Optical_Base']['locked_165']['actual_fpr']}%)")
print(f"  Strict Nested 5x4 Lite    : ROC={part_a['StrictNested_5x4_Lite']['roc']} PR={part_a['StrictNested_5x4_Lite']['pr']} R@30={part_a['StrictNested_5x4_Lite']['pooled_fp30']['recall']} Locked165={part_a['StrictNested_5x4_Lite']['locked_165']['recall']} (FPR={part_a['StrictNested_5x4_Lite']['locked_165']['actual_fpr']}%) | boot_p(PR/R30)={part_a['bootstrap_StrictNestedLite_vs_Branch1']['p_pr']}/{part_a['bootstrap_StrictNestedLite_vs_Branch1']['p_r30']}")
print(f"  Strict Nested 5x4 L+FDSS  : ROC={part_a['StrictNested_5x4_Lite_FDSS']['roc']} PR={part_a['StrictNested_5x4_Lite_FDSS']['pr']} R@30={part_a['StrictNested_5x4_Lite_FDSS']['pooled_fp30']['recall']} Locked165={part_a['StrictNested_5x4_Lite_FDSS']['locked_165']['recall']} (FPR={part_a['StrictNested_5x4_Lite_FDSS']['locked_165']['actual_fpr']}%) | boot_p(PR/R30)={part_a['bootstrap_StrictNestedLiteFDSS_vs_Branch1']['p_pr']}/{part_a['bootstrap_StrictNestedLiteFDSS_vs_Branch1']['p_r30']}")

# ==============================================================================
# PART B: Fresh End-to-End Zero-Leakage 5-Fold Retraining From Scratch on A5000
# ==============================================================================
print("\n=== [Part B] Fresh End-to-End Zero-Leakage 5-Fold Retraining on RTX A5000 ===")

# Precompute strictly per-fold training-only median & MAD templates (ZERO held-out boards!)
fold_meds = np.zeros((5, R, 3, 224, 420), dtype=np.float32)
fold_mads = np.zeros((5, R, 1, 224, 420), dtype=np.float32)
Q_f32 = Q_rgb.astype(np.float32) / 255.0  # (179, 10, 3, 224, 420)

for f in range(5):
    tr_b = (valid_bnums % 5) != f
    for s in range(R):
        nrm_mask = tr_b & (Y_any[:, s] < 0.5)
        stack = Q_f32[nrm_mask, s]  # (Ms, 3, 224, 420)
        med = np.median(stack, axis=0)
        mad = np.median(np.abs(stack - med[None]), axis=0).mean(axis=0, keepdims=True)
        fold_meds[f, s] = med
        fold_mads[f, s] = np.clip(mad, 0.015, 0.25)
print(f"  Built strictly per-fold training-only median/MAD templates in {time.time()-t0:.1f}s")

# Sobel kernels on GPU
sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0
sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0

def build_15ch_gpu(q, m, mad, H, W):
    # Gain normalize luminance on unsaturated pixels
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
    pos_ex = F.relu(diff).clamp(0.0, 4.0)
    neg_def = F.relu(-diff).clamp(0.0, 4.0)
    zdiff = ((qn - mn).abs() / mdn / 3.0).clamp(0.0, 4.0)
    return torch.cat([qn, mn, pos_ex, neg_def, zdiff], dim=1)

def build_17ch_gpu(q, m, mad):
    ql = q.mean(dim=1, keepdim=True)
    ml = m.mean(dim=1, keepdim=True)
    vm = ((ql > 0.031) & (ql < 0.667) & (ml > 0.031) & (ml < 0.667)).float()
    gain = ((ml * vm).sum(dim=(2, 3), keepdim=True) / (ql * vm).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
    qn = (q * gain).clamp(0.0, 1.0)
    diff = (qn - m) * (255.0 / 42.0)
    pos_ex = F.relu(diff).clamp(0.0, 4.0)
    neg_def = F.relu(-diff).clamp(0.0, 4.0)
    q_hp = qn - F.avg_pool2d(F.avg_pool2d(qn, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = m - F.avg_pool2d(F.avg_pool2d(m, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = ((q_hp - m_hp) * 6.0).clamp(-3.5, 3.5)
    qg = qn.mean(dim=1, keepdim=True)
    mg = m.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, sobel_x, padding=1) ** 2 + F.conv2d(qg, sobel_y, padding=1) ** 2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, sobel_x, padding=1) ** 2 + F.conv2d(mg, sobel_y, padding=1) ** 2 + 1e-6)
    ed_diff = ((q_ed - m_ed).abs() * 5.0).clamp(0.0, 4.0)
    zdiff = ((qn - m).abs().mean(dim=1, keepdim=True) / mad / 3.0).clamp(0.0, 4.0)
    return torch.cat([qn, m, pos_ex, neg_def, hp_diff, ed_diff, zdiff], dim=1)

# FDSS-Net exact architecture from exp_part11_a5000.py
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
        qn = (q * gain).clamp(0.0, 1.0)
        qn_l = (q_l * gain).clamp(0.0, 1.0)
        q_min = qn.min(dim=1, keepdim=True).values
        m_min = m.min(dim=1, keepdim=True).values
        q_sf = qn - q_min
        m_sf = m - m_min
        sf_diff = (q_sf - m_sf).abs() * 3.5
        q_sat = (qn.max(dim=1, keepdim=True).values - q_min) / (qn.max(dim=1, keepdim=True).values + 1e-3)
        spec_gate = torch.sigmoid((qn_l - 0.62) * 10.0) * torch.sigmoid((0.20 - q_sat) * 14.0)
        lum_pos = F.relu(qn_l - m_l) * (1.0 - 0.80 * spec_gate) * 4.0
        lum_neg = F.relu(m_l - qn_l) * 4.0
        spatial_7 = torch.cat([sf_diff, lum_pos, lum_neg, spec_gate, md * 3.5], dim=1).clamp(0.0, 5.0)
        fq_l = self._dwt_hf(qn_l)
        fm_l = self._dwt_hf(m_l)
        dwt_lum = self._shift_min_abs(fq_l, fm_l) * 5.0
        q_sfg = q_sf.mean(dim=1, keepdim=True)
        m_sfg = m_sf.mean(dim=1, keepdim=True)
        dwt_sf = self._shift_min_abs(self._dwt_hf(q_sfg), self._dwt_hf(m_sfg)) * 6.0
        fft_q = torch.fft.irfft2(torch.fft.rfft2(qn_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_m = torch.fft.irfft2(torch.fft.rfft2(m_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_res = self._shift_min_abs(fft_q, fft_m) * (1.0 - 0.65 * spec_gate) * 6.0
        fft_half = F.avg_pool2d(fft_res, 2, 2)
        freq_7 = torch.cat([dwt_lum, dwt_sf, fft_half], dim=1).clamp(0.0, 5.0)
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
        sp = self.sp_stem(sp7)
        fr = self.fr_stem(fr7)
        cat = torch.cat([sp, fr], dim=1)
        fused = torch.cat([sp * (0.5 + self.gate_sp(cat)), fr * (0.5 + self.gate_fr(cat))], dim=1)
        feat = self.body3(self.body2(self.body1(fused)))
        hmap = self.head(feat)
        b, c, h, w = hmap.shape
        flat = hmap.view(b, c, -1)
        logits = 0.55 * flat.max(dim=2).values + 0.30 * flat.topk(4, dim=2).values.mean(dim=2) + 0.15 * flat.topk(10, dim=2).values.mean(dim=2)
        return logits

# Flatten arrays with slot index
Q_flat = Q_f32.reshape(n_tot, 3, 224, 420)
S_flat = np.tile(np.arange(R), N)

def train_branch1_family(tag, H, W, is_17ch=False, epochs=28, lr=1.2e-3, seed=42):
    set_seed(seed)
    oof_any = np.zeros(n_tot, dtype=np.float64)
    oof_dmg = np.zeros(n_tot, dtype=np.float64)
    oof_deb = np.zeros(n_tot, dtype=np.float64)
    t_start = time.time()
    for f in range(5):
        tr_idx = np.where(F_flat != f)[0]
        va_idx = np.where(F_flat == f)[0]
        med_t = torch.from_numpy(fold_meds[f]).to(device)  # (10, 3, 224, 420)
        mad_t = torch.from_numpy(fold_mads[f]).to(device)  # (10, 1, 224, 420)

        model = (FullResCenterNetFPNV7() if is_17ch else RefDiffNetV6DualClass(width=1.25)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        scaler = torch.amp.GradScaler("cuda")

        # Sample weights: boost positives and hard-glare normals strictly on training fold
        w_tr = np.ones(len(tr_idx), dtype=np.float32)
        w_tr[HN_f[tr_idx] > 0.5] = 3.0
        pos_d = float((Yd_f[tr_idx] < 0.5).sum() / max((Yd_f[tr_idx] > 0.5).sum(), 1))
        pos_b = float((Yb_f[tr_idx] < 0.5).sum() / max((Yb_f[tr_idx] > 0.5).sum(), 1))
        pw = torch.tensor([min(pos_d, 6.0), min(pos_b, 8.0)], device=device)

        bs = 48 if is_17ch else 64
        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(len(tr_idx))
            for i in range(0, len(perm), bs):
                bi = tr_idx[perm[i:i + bs]]
                qb = torch.from_numpy(Q_flat[bi]).to(device, non_blocking=True)
                sb = torch.from_numpy(S_flat[bi]).long().to(device, non_blocking=True)
                mb = med_t[sb]
                mdb = mad_t[sb]
                # Light photometric & flip augmentation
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
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

        # Save fresh checkpoint & evaluate strictly on outer fold f with 4-flip TTA
        torch.save(model.state_dict(), os.path.join(W_DIR, f"fresh_{tag}_fold{f}.pt"))
        model.eval()
        with torch.no_grad():
            for i in range(0, len(va_idx), 64):
                bi = va_idx[i:i + 64]
                qb = torch.from_numpy(Q_flat[bi]).to(device)
                sb = torch.from_numpy(S_flat[bi]).long().to(device)
                mb = med_t[sb]
                mdb = mad_t[sb]
                probs = []
                for flips in ([], [3], [2], [2, 3]):
                    q_t = torch.flip(qb, dims=flips) if flips else qb
                    m_t = torch.flip(mb, dims=flips) if flips else mb
                    md_t = torch.flip(mdb, dims=flips) if flips else mdb
                    with torch.amp.autocast("cuda"):
                        x = build_17ch_gpu(q_t, m_t, md_t) if is_17ch else build_15ch_gpu(q_t, m_t, md_t, H, W)
                        logits, _ = model(x)
                    probs.append(torch.sigmoid(logits).float())
                pm = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
                oof_dmg[bi] = pm[:, 0]
                oof_deb[bi] = pm[:, 1]
                oof_any[bi] = 1.0 - (1.0 - pm[:, 0]) * (1.0 - pm[:, 1])
        del model
        torch.cuda.empty_cache()
    m = eval_full(oof_any)
    print(f"  [Fresh {tag}] {time.time()-t_start:.1f}s -> ROC={m['roc']} PR={m['pr']} R@30={m['pooled_fp30']['recall']} Locked165={m['locked_165']['recall']}")
    return oof_any, oof_dmg, oof_deb

def train_fdss_fresh(epochs=30, lr=1.2e-3, seed=101):
    set_seed(seed)
    oof_any = np.zeros(n_tot, dtype=np.float64)
    t_start = time.time()
    for f in range(5):
        tr_idx = np.where(F_flat != f)[0]
        va_idx = np.where(F_flat == f)[0]
        med_t = torch.from_numpy(fold_meds[f]).to(device)
        mad_t = torch.from_numpy(fold_mads[f]).to(device)
        model = FDSSNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        scaler = torch.amp.GradScaler("cuda")

        w_tr = np.ones(len(tr_idx), dtype=np.float32)
        w_tr[HN_f[tr_idx] > 0.5] = 3.5
        pw = torch.tensor([5.0, 7.0, 4.0], device=device)

        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(len(tr_idx))
            for i in range(0, len(perm), 48):
                bi = tr_idx[perm[i:i + 48]]
                qb = torch.from_numpy(Q_flat[bi]).to(device, non_blocking=True)
                sb = torch.from_numpy(S_flat[bi]).long().to(device, non_blocking=True)
                mb = med_t[sb]
                mdb = mad_t[sb]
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
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

        torch.save(model.state_dict(), os.path.join(W_DIR, f"fresh_fdss_fold{f}.pt"))
        model.eval()
        with torch.no_grad():
            for i in range(0, len(va_idx), 64):
                bi = va_idx[i:i + 64]
                qb = torch.from_numpy(Q_flat[bi]).to(device)
                sb = torch.from_numpy(S_flat[bi]).long().to(device)
                mb = med_t[sb]
                mdb = mad_t[sb]
                probs = []
                for flips in ([], [3], [2], [2, 3]):
                    q_t = torch.flip(qb, dims=flips) if flips else qb
                    m_t = torch.flip(mb, dims=flips) if flips else mb
                    md_t = torch.flip(mdb, dims=flips) if flips else mdb
                    with torch.amp.autocast("cuda"):
                        logits = model(q_t, m_t, md_t)
                    probs.append(torch.sigmoid(logits[:, 2]).float())
                oof_any[bi] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
        del model
        torch.cuda.empty_cache()
    m = eval_full(oof_any)
    print(f"  [Fresh FDSS-Net] {time.time()-t_start:.1f}s -> ROC={m['roc']} PR={m['pr']} R@30={m['pooled_fp30']['recall']} Locked165={m['locked_165']['recall']}")
    return oof_any

@torch.no_grad()
def compute_fresh_local_shift_scores():
    """Zero-leakage per-slot local-shift DINOv2-L (blk11+17, 24x45, r=2) + WRN50-2 (Stage 2, 28x53, r=2)."""
    t_start = time.time()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # 1. DINOv2-L blk11+17 at 336x630 -> 24x45
    dino = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval()
    n_pref = dino.num_prefix_tokens
    feats_d = []
    for i in range(0, n_tot, 16):
        x = torch.from_numpy(Q_flat[i:i + 16]).to(device)
        x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        with torch.amp.autocast("cuda"):
            outs = dino.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        f11 = F.normalize(outs[0].float(), dim=1)
        f17 = F.normalize(outs[1].float(), dim=1)
        fc = F.normalize(0.5 * (f11 + f17), dim=1).half().cpu()
        feats_d.append(fc)
    feats_d = torch.cat(feats_d, dim=0)  # (1790, 1024, 24, 45)
    del dino
    torch.cuda.empty_cache()

    # 2. WRN50-2 Stage 2 at 224x420 -> 28x53
    wrn = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).to(device).eval()
    feats_w = []
    for i in range(0, n_tot, 32):
        x = torch.from_numpy(Q_flat[i:i + 32]).to(device)
        x = (x - mean) / std
        with torch.amp.autocast("cuda"):
            o = wrn(x)[0].float()
        feats_w.append(F.normalize(o, dim=1).half().cpu())
    feats_w = torch.cat(feats_w, dim=0)  # (1790, 512, 28, 53)
    del wrn
    torch.cuda.empty_cache()

    def score_bank(feats, r=2):
        _, C, H, W = feats.shape
        sc_top1 = np.zeros(n_tot, dtype=np.float64)
        sc_top3 = np.zeros(n_tot, dtype=np.float64)
        for s in range(R):
            s_idx = np.where(S_flat == s)[0]
            sf = feats[s_idx].to(device)  # (179, C, H, W)
            sf_f = F_flat[s_idx]
            sf_y = Ya_f[s_idx]
            for f in range(5):
                bank_m = (sf_f != f) & (sf_y < 0.5)
                va_m = sf_f == f
                B_gpu = sf[bank_m]  # (Ms, C, H, W)
                Q_gpu = sf[va_m]    # (Nv, C, H, W)
                best_sim = torch.full((Q_gpu.shape[0], B_gpu.shape[0], H, W), -2.0, device=device, dtype=torch.float16)
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        Bs = torch.roll(B_gpu, shifts=(dy, dx), dims=(2, 3))
                        sim = torch.einsum("nchw,mchw->nmhw", Q_gpu, Bs)
                        best_sim = torch.maximum(best_sim, sim)
                top3_sim = best_sim.topk(3, dim=1).values.mean(dim=1).float()  # (Nv, H, W)
                dist = (1.0 - top3_sim)[:, 1:-1, 1:-1].flatten(1)
                k1 = max(1, int(round(0.01 * dist.shape[1])))
                sc_top1[s_idx[va_m]] = dist.topk(k1, dim=1).values.mean(dim=1).cpu().numpy()
                sc_top3[s_idx[va_m]] = dist.topk(3, dim=1).values.mean(dim=1).cpu().numpy()
        return sc_top1, sc_top3

    d_t1, d_t3 = score_bank(feats_d, r=2)
    w_t1, w_t3 = score_bank(feats_w, r=2)
    print(f"  [Fresh Local-Shift DINOv2-L + WRN50-2] {time.time()-t_start:.1f}s -> DINO PR={eval_full(d_t1)['pr']} WRN PR={eval_full(w_t1)['pr']}")
    return d_t1, d_t3, w_t1, w_t3

sod128_a, _, _ = train_branch1_family("sod128", 128, 256, is_17ch=False, epochs=28, lr=1.2e-3, seed=42)
sod192_a, _, _ = train_branch1_family("sod192", 192, 384, is_17ch=False, epochs=28, lr=1.0e-3, seed=77)
hr224_a, _, _  = train_branch1_family("hr224",  224, 420, is_17ch=True,  epochs=28, lr=1.0e-3, seed=123)
fdss_a         = train_fdss_fresh(epochs=30, lr=1.2e-3, seed=101)
d_t1, d_t3, w_t1, w_t3 = compute_fresh_local_shift_scores()

# Strict nested 5x4-fold CV fusion on the 100% FRESHLY RETRAINED models
X_fresh_b1 = np.stack([lg(sod128_a), lg(sod192_a), lg(hr224_a)], axis=1)
X_fresh_lite = np.stack([lg(sod128_a), lg(sod192_a), lg(hr224_a), d_t1, d_t3, w_t1, w_t3], axis=1)
X_fresh_lf = np.stack([lg(sod128_a), lg(sod192_a), lg(hr224_a), d_t1, d_t3, w_t1, w_t3, lg(fdss_a)], axis=1)

fresh_b1_nest, fi_fb1 = nested_5x4_fuse(X_fresh_b1)
fresh_lite_nest, fi_flite = nested_5x4_fuse(X_fresh_lite)
fresh_lf_nest, fi_flf = nested_5x4_fuse(X_fresh_lf)

# Standardize logits strictly per-fold for unfitted equal-weight control
def eq_z_perfold(X):
    out = np.zeros(n_tot, dtype=np.float64)
    for f in range(5):
        tr, va = F_flat != f, F_flat == f
        mu, sd = X[tr].mean(axis=0, keepdims=True), np.maximum(X[tr].std(axis=0, keepdims=True), 1e-4)
        out[va] = sig(((X[va] - mu) / sd).mean(axis=1))
    return out

fresh_b1_eq = eq_z_perfold(X_fresh_b1)
fresh_lf_eq = eq_z_perfold(X_fresh_lf)

part_b = {
    "Fresh_SOD128": eval_full(sod128_a),
    "Fresh_SOD192": eval_full(sod192_a),
    "Fresh_HR224": eval_full(hr224_a),
    "Fresh_FDSS": eval_full(fdss_a),
    "Fresh_DINOv2L_r2": eval_full(d_t1),
    "Fresh_WRN50_r2": eval_full(w_t1),
    "Fresh_Branch1_Nested": eval_full(fresh_b1_nest),
    "Fresh_Lite_Nested": eval_full(fresh_lite_nest),
    "Fresh_Lite_FDSS_Nested": eval_full(fresh_lf_nest),
    "Fresh_Branch1_EqualWt": eval_full(fresh_b1_eq),
    "Fresh_Lite_FDSS_EqualWt": eval_full(fresh_lf_eq),
    "bootstrap_FreshLite_vs_FreshB1": paired_bootstrap_vs(fresh_lite_nest, fresh_b1_nest),
    "bootstrap_FreshLiteFDSS_vs_FreshB1": paired_bootstrap_vs(fresh_lf_nest, fresh_b1_nest),
    "fold_details_Fresh_Lite_FDSS": fi_flf,
}

out = {
    "gpu": torch.cuda.get_device_name(0),
    "total_seconds": round(time.time() - t0, 1),
    "part_a_strict_nested_on_paper_oofs": part_a,
    "part_b_fresh_e2e_zero_leakage_retrain": part_b,
}
with open(OUT_JSON, "w", encoding="utf-8") as fp:
    json.dump(out, fp, indent=2)

print("\n=== SUMMARY PART B (100% FRESH ZERO-LEAKAGE E2E RETRAIN ON RTX A5000) ===")
for k in ["Fresh_Branch1_Nested", "Fresh_Lite_Nested", "Fresh_Lite_FDSS_Nested"]:
    r = part_b[k]
    print(f"  {k:24s}: ROC={r['roc']} PR={r['pr']} R@30={r['pooled_fp30']['recall']} (Brds={r['pooled_fp30']['correct_slot_brds']}/144, FA={r['pooled_fp30']['nrm_brds_fa']}/35, Glare={r['pooled_fp30']['glare_fp']}/22) | Locked165={r['locked_165']['recall']} (FPR={r['locked_165']['actual_fpr']}%)")
print(f"  Bootstrap Fresh Lite+FDSS vs Fresh B1: {part_b['bootstrap_FreshLiteFDSS_vs_FreshB1']}")
print(f"=== COMPLETE in {time.time()-t0:.1f}s -> {OUT_JSON} ===")
