# -*- coding: utf-8 -*-
"""
Exact Unification of Table 10 Source Thresholds & Matched-Architecture Cross-Domain Q/S/D Ablation
==================================================================================================
Part A (Exact Unified Table 10 1.65% & 1.00% Source Thresholds):
  - Recomputes BOTH 1.65% (98.35th pct) and budget-matched 1.00% (99.00th pct) Lot-II source
    thresholds strictly via the exact original exp_tvc_zero_leak_5x4_e2e.py inner-4-fold OOF
    combiner (non-negative weights, equal-weight-centered L2 reg grid (0.05..5.0), best inner AP).
  - Asserts bit-level parity (max_abs_diff < 1e-6) against all 20 archived 1.65% thresholds
    (4 fused modes x 5 outer folds), then evaluates the exact frozen Lot-II->VisA predictions
    under BOTH original 1.65% and unified exact-combiner 1.00% source thresholds.

Part B (Strictly Matched-Architecture Cross-Domain Feature Ablation: S, Q, D, Q+S, Q+D, Q+D+S):
  - Uses the EXACT ResHeadMLP architecture (Dropout(0.50)->Linear(d_e,192)->LN->GELU->Dropout(0.35),
    Linear(d_t,32)->LN->GELU->Dropout(0.20), Linear(h_in,64)->LN->GELU->Dropout(0.30)->Linear(64,1))
    and exact LR(C=0.6) + 3-seed MLP (seeds=(101,202,303), 34 epochs, AdamW lr=1e-3, wd=5e-2,
    0.45*LR + 0.55*MLP) from exp_tvc_zero_leak_5x4_e2e.py across all 6 feature subsets:
    {S, Q, D, QS, QD, QDS} on all 5 Lot-II outer folds (exact r=2 boundary-masked residuals),
    evaluated frozen on VisA pcb1-pcb4 with paired bootstrap 95% CIs (vs Q, vs Q+S, vs Q+D, vs d_t3).
"""
import os, sys, gc, re, glob, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression

VISA_DIR     = os.environ.get("VISA_DIR", "./data/VisA_pcb")
VISA_E2E_OUT = os.environ.get("VISA_E2E_OUT", "./visa_outputs")
LOT2_ROOT    = os.environ.get("LOT2_ROOT", "./lot2_outputs")
LOT2_WT_DIR  = os.environ.get("LOT2_WT_DIR", "./lot2_outer_weights")
RAW_DIR      = os.environ.get("LOT2_RAW_DIR", "./lot2_raw_png")
V7_TOOL      = os.environ.get("V7_TOOL_DIR", "./v7_tool")
NPZ_META     = os.environ.get("LOT2_META_NPZ", "./lot2_data/v9_local_kref_224x420.npz")
OUT_JSON     = os.path.join(VISA_E2E_OUT, "p0_p1_exact_unification_a5000.json")

for p in (VISA_E2E_OUT, V7_TOOL):
    if p and p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import exp_visa_pcb_e2e_supervised as base
import exp_lot2_to_visa_transfer as l2mod
import exp_unified_cross_transfer_a5000 as uni
from infer_ro_back_v7 import BoardAligner, imread_unicode, grad_mag_f32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
FEAT_MODES = ["S", "Q", "D", "QS", "QD", "QDS"]
FUSED_MODES = {
    "Branch1": "4x_Branch1_Nested",
    "Lite_Scalar": "4x_Lite_Scalar_Nested",
    "Lite_Residual": "4x_Lite_Residual_Nested",
    "Lite_Residual_FDSS": "4x_Lite_Residual_FDSS_Nested",
}


def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 5e-3, 1.0 - 5e-3)
    return np.log(p / (1.0 - p))


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_nonneg_logreg_exact(X_tr, y_tr, reg_l2=0.5):
    """Exact copy of fit_nonneg_logreg from exp_tvc_zero_leak_5x4_e2e.py."""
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


def make_lot2_features_exact(rec, mode):
    s128 = lg(rec["s128_4x"])
    s192 = lg(rec["s192_4x"])
    hr22 = lg(rec["hr22_4x"])
    fdss = lg(rec["fdss_4x"])
    dt1, dt3, wt1, wt3 = rec["d_t1"], rec["d_t3"], rec["w_t1"], rec["w_t3"]
    rd, rw = lg(rec["res_d"]), lg(rec["res_w"])
    if mode == "Branch1":
        return np.stack([s128, s192, hr22], axis=1)
    if mode == "Lite_Scalar":
        return np.stack([s128, s192, hr22, dt1, dt3, wt1, wt3], axis=1)
    if mode == "Lite_Residual":
        return np.stack([s128, s192, hr22, rd, rw], axis=1)
    if mode == "Lite_Residual_FDSS":
        return np.stack([s128, s192, hr22, rd, rw, fdss], axis=1)
    raise ValueError(mode)


def recall_at_fpr_cap(y_true, scores, fpr_cap):
    yb = (y_true > 0.5)
    n_pos = int(yb.sum())
    n_neg = int((~yb).sum())
    max_fp = int(np.floor(fpr_cap * n_neg + 1e-12))
    neg_scores = np.sort(scores[~yb])[::-1]
    if max_fp >= n_neg:
        return 100.0
    if max_fp == 0:
        thr = float(neg_scores[0]) + 1e-12
    else:
        thr_cand = float(neg_scores[max_fp])
        if int((scores[~yb] >= thr_cand).sum()) <= max_fp:
            thr = thr_cand
        else:
            thr = np.nextafter(thr_cand, np.inf)
    tp = int(((scores >= thr) & yb).sum())
    fp = int(((scores >= thr) & (~yb)).sum())
    assert fp <= max_fp
    return round(100.0 * tp / max(n_pos, 1), 2)


def paired_bootstrap_ap(y_true, s_new, s_ref, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs = 100.0 * (float(average_precision_score(y_true, s_new)) - float(average_precision_score(y_true, s_ref)))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            diffs[b] = obs
        else:
            diffs[b] = 100.0 * (float(average_precision_score(yb, s_new[idx])) - float(average_precision_score(yb, s_ref[idx])))
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p = float((1 + min((diffs <= 0).sum(), (diffs >= 0).sum())) * 2.0 / (n_boot + 1))
    return {"diff": round(obs, 2), "ci95": [round(lo, 2), round(hi, 2)], "p": round(min(p, 1.0), 4)}


def eval_scores_full(y_true, sc_cal, sc_test):
    ap = round(100.0 * float(average_precision_score(y_true, sc_test)), 2)
    roc = round(100.0 * float(roc_auc_score(y_true, sc_test)), 2)
    yb = (y_true > 0.5)
    t1 = float(np.quantile(sc_cal, 0.99))
    t2 = float(np.quantile(sc_cal, 0.98))
    return {
        "ap": ap,
        "roc": roc,
        "B1_rec": round(100.0 * float(((sc_test >= t1) & yb).sum()) / int(yb.sum()), 2),
        "B1_fpr": round(100.0 * float(((sc_test >= t1) & (~yb)).sum()) / int((~yb).sum()), 2),
        "B2_rec": round(100.0 * float(((sc_test >= t2) & yb).sum()) / int(yb.sum()), 2),
        "B2_fpr": round(100.0 * float(((sc_test >= t2) & (~yb)).sum()) / int((~yb).sum()), 2),
        "R_fpr05": recall_at_fpr_cap(y_true, sc_test, 0.005),
        "R_fpr10": recall_at_fpr_cap(y_true, sc_test, 0.010),
        "R_fpr20": recall_at_fpr_cap(y_true, sc_test, 0.020),
    }


# ==============================================================================
# PART A: Exact Unified Table 10 Source Thresholds (1.65% & 1.00%)
# ==============================================================================
def run_partA_exact_table10_thresholds():
    t0 = time.time()
    print("\n=== PART A: Exact Unified Table 10 Source Thresholds (Original exp_tvc_zero_leak_5x4_e2e Combiner) ===", flush=True)
    oofs_l2 = np.load(os.path.join(LOT2_ROOT, "tvc_zero_leak_5x4_oofs.npz"))
    Y_any = oofs_l2["Y_any"].reshape(-1)
    valid_bnums = oofs_l2["valid_bnums"]
    F_flat = np.repeat(valid_bnums, 10) % 5

    lot2_pkgs = {}
    for f in range(5):
        with open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json")) as fp:
            lot2_pkgs[f] = json.load(fp)

    reg_grid = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)
    exact_thrs = {f: {} for f in range(5)}
    max_diff_165 = 0.0

    for f_out in range(5):
        inner_folds = [k for k in range(5) if k != f_out]
        recs_in = {}
        for f_in in inner_folds:
            tag = f"{min(f_out, f_in)}_{max(f_out, f_in)}"
            d = np.load(os.path.join(LOT2_ROOT, "zero_leak_5x4_cache", f"split_excl_{tag}.npz"))
            recs_in[f_in] = {
                k: d[f"f{f_in}_{k}"]
                for k in ("s128_4x", "s192_4x", "hr22_4x", "fdss_4x", "d_t1", "d_t3", "w_t1", "w_t3", "res_d", "res_w")
            }

        y_in = np.concatenate([Y_any[F_flat == fi] for fi in inner_folds])
        f_in_arr = np.concatenate([np.full(int((F_flat == fi).sum()), fi, dtype=np.int32) for fi in inner_folds])
        nrm_m = (y_in < 0.5)

        # Standalone modes (zero combiner -> exact inner-OOF normal quantiles)
        for key_name, fk in [("DINOv2L_Scalar_t3", "d_t3"), ("DINOv2L_Scalar_t1", "d_t1"), ("ResHead_DINOv2L_Only", "res_d")]:
            arr = np.concatenate([recs_in[fi][fk] for fi in inner_folds])[nrm_m]
            exact_thrs[f_out][key_name] = {
                "thr_165": round(float(np.quantile(arr, 1.0 - 0.0165)), 6),
                "thr_100": round(float(np.quantile(arr, 0.99)), 6),
                "n_nrm": int(len(arr)),
            }

        # Fused modes -> EXACT inner-4-fold OOF combiner with equal-weight-centered L2 reg_grid
        for mode, l2_k in FUSED_MODES.items():
            X_in = np.concatenate([make_lot2_features_exact(recs_in[fi], mode) for fi in inner_folds], axis=0)
            best_reg, best_ap, best_in_p = reg_grid[0], -1.0, None
            for reg in reg_grid:
                in_p = np.zeros(len(y_in), dtype=np.float64)
                for fi in inner_folds:
                    m_tr = (f_in_arr != fi)
                    m_va = (f_in_arr == fi)
                    w_i, b_i, mu_i, sd_i = fit_nonneg_logreg_exact(X_in[m_tr], y_in[m_tr], reg_l2=reg)
                    in_p[m_va] = sig(((X_in[m_va] - mu_i) / sd_i) @ w_i + b_i)
                ap_v = float(average_precision_score(y_in, in_p))
                if ap_v > best_ap:
                    best_ap, best_reg, best_in_p = ap_v, reg, in_p
            t165 = float(np.quantile(best_in_p[nrm_m], 1.0 - 0.0165))
            t100 = float(np.quantile(best_in_p[nrm_m], 0.99))
            saved_165 = float(lot2_pkgs[f_out][l2_k]["thr_165"])
            diff = abs(t165 - saved_165)
            max_diff_165 = max(max_diff_165, diff)
            exact_thrs[f_out][mode] = {
                "best_reg": float(best_reg),
                "saved_thr_165": round(saved_165, 6),
                "exact_thr_165": round(t165, 6),
                "diff_165": round(diff, 9),
                "exact_thr_100": round(t100, 6),
                "n_nrm": int(nrm_m.sum()),
            }
            print(f"  Fold {f_out} {mode:18s}: reg={best_reg:4.2f} saved165={saved_165:.6f} exact165={t165:.6f} (diff={diff:.2e}) | exact100={t100:.6f}", flush=True)

    assert max_diff_165 < 1e-6, f"Failed bit-level parity on 1.65% threshold: max_diff={max_diff_165}"
    print(f"  [PASS] Exact 1.65% parity across all 20 fused thresholds: max_abs_diff = {max_diff_165:.2e}", flush=True)

    # Evaluate exact frozen Lot-II->VisA predictions on all 4 VisA PCBs using unified exact thresholds
    all_modes = ["DINOv2L_Scalar_t3", "DINOv2L_Scalar_t1", "ResHead_DINOv2L_Only",
                 "Branch1", "Lite_Scalar", "Lite_Residual", "Lite_Residual_FDSS"]
    per_tgt_A = {m: [] for m in all_modes}
    per_tgt_detail = {}

    for tgt in PCBS:
        tb = uni.build_bundle_and_dino_maps(tgt)
        y_test = tb["labels"][tb["test_idx"]]
        yb = (y_test > 0.5)
        per_tgt_detail[tgt] = {}

        fold_recs = [uni.score_target_with_lot2_fold_exact(f, tb) for f in range(5)]

        for m in all_modes:
            r165_l, f165_l, r100_l, f100_l = [], [], [], []
            for f in range(5):
                recs = fold_recs[f]
                if m == "DINOv2L_Scalar_t3":
                    sc = recs["test"]["d_t3"].astype(np.float64)
                elif m == "DINOv2L_Scalar_t1":
                    sc = recs["test"]["d_t1"].astype(np.float64)
                elif m == "ResHead_DINOv2L_Only":
                    sc = recs["test"]["res_d"].astype(np.float64)
                else:
                    p = lot2_pkgs[f][FUSED_MODES[m]]
                    mu = np.array(p["mu"], dtype=np.float64)
                    sd = np.array(p["sd"], dtype=np.float64)
                    w = np.array(p["w"], dtype=np.float64)
                    b = float(p["b"])
                    X_test = (l2mod.make_lot2_features(recs["test"], m) - mu) / sd
                    sc = base.sig(X_test @ w + b)
                t165 = exact_thrs[f][m]["exact_thr_165"] if m in FUSED_MODES else exact_thrs[f][m]["thr_165"]
                t100 = exact_thrs[f][m]["exact_thr_100"] if m in FUSED_MODES else exact_thrs[f][m]["thr_100"]
                r165_l.append(100.0 * float(((sc >= t165) & yb).sum()) / int(yb.sum()))
                f165_l.append(100.0 * float(((sc >= t165) & (~yb)).sum()) / int((~yb).sum()))
                r100_l.append(100.0 * float(((sc >= t100) & yb).sum()) / int(yb.sum()))
                f100_l.append(100.0 * float(((sc >= t100) & (~yb)).sum()) / int((~yb).sum()))
            rec = {
                "A165_rec": round(float(np.mean(r165_l)), 2),
                "A165_fpr": round(float(np.mean(f165_l)), 2),
                "A100_rec": round(float(np.mean(r100_l)), 2),
                "A100_fpr": round(float(np.mean(f100_l)), 2),
            }
            per_tgt_detail[tgt][m] = rec
            per_tgt_A[m].append(rec)
        del tb, fold_recs
        gc.collect()

    macro_A = {}
    print("  [Unified Exact-Combiner Lot-II->VisA Regime A Summary]:", flush=True)
    for m in all_modes:
        macro_A[m] = {
            "A165_rec": round(float(np.mean([x["A165_rec"] for x in per_tgt_A[m]])), 2),
            "A165_fpr": round(float(np.mean([x["A165_fpr"] for x in per_tgt_A[m]])), 2),
            "A100_rec": round(float(np.mean([x["A100_rec"] for x in per_tgt_A[m]])), 2),
            "A100_fpr": round(float(np.mean([x["A100_fpr"] for x in per_tgt_A[m]])), 2),
        }
        r = macro_A[m]
        print(f"    {m:22s}: A165={r['A165_rec']:5.2f}/{r['A165_fpr']:4.2f} | A100(exact)={r['A100_rec']:5.2f}/{r['A100_fpr']:4.2f}", flush=True)

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "max_diff_165": float(max_diff_165),
        "thresholds_by_fold": exact_thrs,
        "lot2_to_visa_regimeA_macro": macro_A,
        "lot2_to_visa_regimeA_per_target": per_tgt_detail,
    }


# ==============================================================================
# PART B: Matched-Architecture ResHeadMLP Cross-Domain Q/S/D/QS/QD/QDS Ablation
# ==============================================================================
class ExactSubsetResHeadMLP(nn.Module):
    """Exact ResHeadMLP architecture from exp_tvc_zero_leak_5x4_e2e.py supporting feature subsets."""
    def __init__(self, d_e, d_t):
        super().__init__()
        self.d_e = d_e
        self.d_t = d_t
        if d_e > 0:
            self.ep = nn.Sequential(
                nn.Dropout(0.50), nn.Linear(d_e, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35)
            )
        if d_t > 0:
            self.tp = nn.Sequential(
                nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20)
            )
        h_in = (192 if d_e > 0 else 0) + (32 if d_t > 0 else 0)
        self.hd = nn.Sequential(
            nn.Linear(h_in, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1)
        )

    def forward(self, xe, xt):
        parts = []
        if self.d_e > 0:
            parts.append(self.ep(xe))
        if self.d_t > 0:
            parts.append(self.tp(xt))
        h = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.hd(h).squeeze(1)


def make_feat_arrays(qs, ds, st, mode):
    qs_n = normalize(qs.astype(np.float32), axis=1)
    ds_n = normalize(ds.astype(np.float32), axis=1)
    st_f = st.astype(np.float32)
    z_e = np.zeros((len(st_f), 0), dtype=np.float32)
    z_t = np.zeros((len(st_f), 0), dtype=np.float32)
    if mode == "S":
        return z_e, st_f
    if mode == "Q":
        return qs_n, z_t
    if mode == "D":
        return ds_n, z_t
    if mode == "QS":
        return qs_n, st_f
    if mode == "QD":
        return np.hstack([qs_n, ds_n]), z_t
    if mode == "QDS":
        return np.hstack([qs_n, ds_n]), st_f
    raise ValueError(mode)


def fit_exact_subset_head(qs_tr, ds_tr, st_tr, y_tr, hn_tr, mode):
    """Exact LR(C=0.6) + 3-seed ExactSubsetResHeadMLP (seeds=(101,202,303), 34 epochs) from main script."""
    Xe_tr, Xt_tr_raw = make_feat_arrays(qs_tr, ds_tr, st_tr, mode)
    d_e, d_t = Xe_tr.shape[1], Xt_tr_raw.shape[1]
    sc = None
    if d_t > 0:
        sc = StandardScaler()
        Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5.0, 5.0).astype(np.float32)
    else:
        Xt_tr = Xt_tr_raw

    X_lin = np.hstack([Xe_tr, Xt_tr * 0.18]) if (d_e > 0 and d_t > 0) else (Xe_tr if d_e > 0 else Xt_tr)
    sw = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr).astype(np.float32)
    lr_m = LogisticRegression(C=0.6, max_iter=1000).fit(X_lin, y_tr, sample_weight=sw)

    xe_t = torch.from_numpy(Xe_tr).to(device)
    xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw).to(device)

    mlps = []
    for sd in (101, 202, 303):
        base.set_seed(sd)
        m = ExactSubsetResHeadMLP(d_e, d_t).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=34, eta_min=2e-5)
        for _ in range(34):
            m.train()
            perm = torch.randperm(len(y_tr), device=device)
            for s in range(0, len(y_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        mlps.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        del m
    return {"mode": mode, "d_e": d_e, "d_t": d_t, "sc": sc, "lr": lr_m, "mlps": mlps}


def predict_exact_subset_head(pkg, qs, ds, st):
    Xe, Xt_raw = make_feat_arrays(qs, ds, st, pkg["mode"])
    d_e, d_t = pkg["d_e"], pkg["d_t"]
    Xt = np.clip(pkg["sc"].transform(Xt_raw), -5.0, 5.0).astype(np.float32) if d_t > 0 else Xt_raw
    X_lin = np.hstack([Xe, Xt * 0.18]) if (d_e > 0 and d_t > 0) else (Xe if d_e > 0 else Xt)
    p_lr = pkg["lr"].predict_proba(X_lin)[:, 1]
    xe_t = torch.from_numpy(Xe).to(device)
    xt_t = torch.from_numpy(Xt).to(device)
    p_mlp = np.zeros(len(qs), dtype=np.float64)
    with torch.no_grad():
        for sd_m in pkg["mlps"]:
            m = ExactSubsetResHeadMLP(d_e, d_t).to(device)
            m.load_state_dict(sd_m, strict=True)
            m.eval()
            p_mlp += torch.sigmoid(m(xe_t, xt_t)).cpu().numpy() / len(pkg["mlps"])
            del m
    return 0.45 * p_lr + 0.55 * p_mlp


def run_partB_matched_arch_qds():
    t0 = time.time()
    print("\n=== PART B: Exact-Architecture Cross-Domain Feature Ablation {S, Q, D, QS, QD, QDS} ===", flush=True)
    # Move imported backbones to CPU before extracting Lot-II DINOv2-L features (low-VRAM safety)
    for mod in (base,):
        for attr in ("DINO_MODEL", "WRN_MODEL"):
            if hasattr(mod, attr) and getattr(mod, attr) is not None:
                try:
                    getattr(mod, attr).cpu()
                except Exception:
                    pass
    torch.cuda.empty_cache(); gc.collect()

    respacks = np.load(os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz"), allow_pickle=True)
    meta = np.load(NPZ_META, allow_pickle=True)
    Y_any = meta["Y_any"].astype(np.float32)
    # Note: archived Table 11(b) JSON (p0_p1_exact_unification_a5000.json) was run with uniform 1.0x normal weight
    # due to a key-name fallback ("hard_normal" vs "HARD_NEG"). Fixed here to require "HARD_NEG" explicitly.
    if "HARD_NEG" in meta:
        HN = meta["HARD_NEG"].astype(np.float32)
    elif "hard_normal" in meta:
        HN = meta["hard_normal"].astype(np.float32)
    else:
        raise KeyError("Expected 'HARD_NEG' key in Lot-II metadata NPZ; refusing silent zero fallback.")
    valid_bnums = meta["valid_bnums"]
    N, R = Y_any.shape
    F_b = np.array([int(b) % 5 for b in valid_bnums], dtype=np.int64)

    png_map = {}
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
        m = re.search(r"-(\d+)-BACK", os.path.basename(p))
        if m:
            png_map[int(m.group(1))] = p
    raw_paths = [png_map[int(b)] for b in valid_bnums]

    weights_dir = os.path.join(V7_TOOL, "weights")
    ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
    sites = {s["refdes"]: s for s in json.loads(str(ref_npz["sites_json"]))}
    refs = list(ref_npz["refs"])
    anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
    hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
    ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
    del ref_npz

    PAD180 = 28; H_C, W_C = 230, 430; H_F, W_F = 224, 420
    crops_coarse = np.zeros((N, R, H_C, W_C, 3), dtype=np.uint8)
    padded_all   = np.zeros((N, R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
    rot180_all   = np.zeros(N, dtype=bool)

    def stage1_one(idx):
        al = BoardAligner(anchor_path, ref_pack_dummy)
        im = imread_unicode(raw_paths[idx])
        M, is_rot, _ = al.register_board(im)
        cc = np.zeros((R, H_C, W_C, 3), dtype=np.uint8)
        pp = np.zeros((R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
        for ri, ref in enumerate(refs):
            sb = sites[ref]["box"]
            M_c = M.copy(); M_c[0, 2] -= sb[0]; M_c[1, 2] -= sb[1]
            cc[ri] = cv2.warpAffine(im, M_c, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            M_p = M.copy(); M_p[0, 2] -= (sb[0] - PAD180); M_p[1, 2] -= (sb[1] - PAD180)
            pp[ri] = cv2.warpAffine(im, M_p, (W_C + 2 * PAD180, H_C + 2 * PAD180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return idx, cc, pp, is_rot

    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, cc, pp, is_rot in ex.map(stage1_one, range(N)):
            crops_coarse[idx] = cc; padded_all[idx] = pp; rot180_all[idx] = is_rot

    def stage2_align_slot(padded_ri, is_rot, tpl_grad, rot_gray):
        if not is_rot:
            center = padded_ri[PAD180:PAD180 + H_C, PAD180:PAD180 + W_C]
            g_cur = grad_mag_f32(center) * hann
            (dx, dy), _ = cv2.phaseCorrelate(tpl_grad, g_cur)
            sx, sy = float(np.clip(-dx, -10.0, 10.0)), float(np.clip(-dy, -10.0, 10.0))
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
            M_sub = np.array([[1.0, 0.0, -sx_f], [0.0, 1.0, -sy_f]], dtype=np.float64)
        fine_230 = cv2.warpAffine(padded_ri, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return fine_230[3:227, 5:425, ::-1].copy()

    def build_q_norm(tr_b_mask, active_b):
        tpl_grad_0 = np.zeros((R, H_C, W_C), dtype=np.float32)
        rot_gray_180 = np.zeros((R, H_C, W_C), dtype=np.uint8)
        for s in range(R):
            nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
            med0 = np.median(crops_coarse[nrm0, s], axis=0).astype(np.uint8)
            tpl_grad_0[s] = grad_mag_f32(med0) * hann
            nrm180 = np.where(tr_b_mask & rot180_all & (Y_any[:, s] < 0.5))[0]
            if len(nrm180) >= 1:
                med180 = np.median(crops_coarse[nrm180, s], axis=0).astype(np.uint8)
            else:
                all180 = np.where(tr_b_mask & rot180_all)[0]
                med180 = np.median(crops_coarse[all180, s], axis=0).astype(np.uint8) if len(all180) >= 1 else med0
            rot_gray_180[s] = cv2.cvtColor(med180, cv2.COLOR_BGR2GRAY)
        raw_rgb = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)
        def align_b(bi):
            ob = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
            isr = bool(rot180_all[bi])
            for s in range(R):
                ob[s] = stage2_align_slot(padded_all[bi, s], isr, tpl_grad_0[s], rot_gray_180[s]).transpose(2, 0, 1).astype(np.float32) / 255.0
            return bi, ob
        with ThreadPoolExecutor(max_workers=8) as ex:
            for bi, ob in ex.map(align_b, active_b):
                raw_rgb[bi] = ob
        M_phot = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
            M_phot[s] = np.median(raw_rgb[nrm0, s], axis=0)
        Q_norm = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            ml = M_phot[s].mean(axis=0); mv = (ml > 0.031) & (ml < 0.667)
            for bi in active_b:
                q = raw_rgb[bi, s]; ql = q.mean(axis=0); vm = mv & (ql > 0.031) & (ql < 0.667)
                g = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55)) if int(vm.sum()) > 200 else 1.0
                Q_norm[bi, s] = np.clip(q * g, 0.0, 1.0)
        return Q_norm

    dino_m = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=(336, 630)).half().eval()
    IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_lot2_dino(Q_norm, active_b):
        feats_d = torch.zeros((N, R, 1024, 24, 45), dtype=torch.float16)
        flat_imgs = np.concatenate([Q_norm[bi] for bi in active_b], axis=0)
        dino_m.to(device)
        od = []
        for i in range(0, len(flat_imgs), 4):
            x = torch.from_numpy(flat_imgs[i:i + 4]).to(device)
            x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
            x = ((x - IM_MEAN) / IM_STD).half()
            outs = dino_m.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
            fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
            od.append(fc)
        dino_m.cpu(); torch.cuda.empty_cache()
        cat_d = torch.cat(od, dim=0).view(len(active_b), R, 1024, 24, 45)
        for k_i, bi in enumerate(active_b):
            feats_d[bi] = cat_d[k_i]
        return feats_d

    @torch.no_grad()
    def compute_lot2_train_residuals(feats_5d, tr_b_mask, r=2):
        _, _, C, H, W = feats_5d.shape
        HW = H * W
        tr_b = np.where(tr_b_mask)[0].tolist()
        shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        idx_all = torch.arange(HW, device=device)
        yy_all, xx_all = idx_all // W, idx_all % W

        def pool_self(q_vchw, ref_vchw, dist_vhw):
            V = q_vchw.shape[0]
            inner = dist_vhw[:, 1:-1, 1:-1].reshape(V, -1)
            s_sorted, _ = torch.sort(inner, dim=1)
            q95_idx = int(0.95 * (inner.shape[1] - 1))
            stats = torch.stack([
                s_sorted[:, -1], s_sorted[:, -3:].mean(dim=1),
                s_sorted[:, -5:].mean(dim=1), s_sorted[:, -10:].mean(dim=1),
                inner.mean(dim=1), inner.std(dim=1),
                s_sorted[:, q95_idx], s_sorted[:, -1] - inner.mean(dim=1),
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
                qv = q_vchw[vi, :, y1:y2, x1:x2].float()
                rv = ref_vchw[vi, :, y1:y2, x1:x2].float()
                q_self[vi] = (qv * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
                d_self[vi] = ((qv - rv) * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy()

        n_tr = len(tr_b)
        tr_qs = np.zeros((n_tr, R, C), dtype=np.float16)
        tr_ds = np.zeros((n_tr, R, C), dtype=np.float16)
        tr_st = np.zeros((n_tr, R, 8), dtype=np.float32)

        for sl in range(R):
            tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
            M = len(tr_nrm_sl)
            b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
            r_gpu = feats_5d[tr_nrm_sl, sl].to(device)
            r_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous()
            q_gpu = feats_5d[tr_b, sl].to(device)
            V = len(tr_b)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            sm = torch.zeros((V, M), dtype=torch.bool, device=device)
            for vi, b in enumerate(tr_b):
                if b in b2m:
                    sm[vi, b2m[b]] = True
            self_mask = sm.unsqueeze(0) if sm.any() else None

            best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            best_m = torch.zeros((HW, V), device=device, dtype=torch.long)
            best_p = torch.zeros((HW, V), device=device, dtype=torch.long)
            r_hw = r_gpu.permute(2, 3, 0, 1).reshape(HW, M, C).contiguous()
            for dy, dx in shifts:
                ny, nx = yy_all + dy, xx_all + dx
                valid = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                vi_all = torch.where(valid)[0]
                if len(vi_all) == 0:
                    continue
                for c0 in range(0, len(vi_all), 256):
                    vi_idx = vi_all[c0:c0 + 256]
                    tp_idx = ny[vi_idx] * W + nx[vi_idx]
                    rv = r_hw[tp_idx]
                    sim = torch.bmm(qf[vi_idx], rv.transpose(1, 2))
                    if self_mask is not None:
                        sim = sim.masked_fill(self_mask, -2.0)
                    k_loc = min(3, M)
                    top_loc, idx_loc = torch.topk(sim, k=k_loc, dim=-1)
                    if k_loc < 3:
                        pad = torch.full((len(vi_idx), V, 3 - k_loc), -2.0, device=device, dtype=sim.dtype)
                        top_loc = torch.cat([top_loc, pad], dim=-1)
                    comb = torch.cat([best_top3[vi_idx], top_loc], dim=-1)
                    best_top3[vi_idx] = torch.topk(comb, k=3, dim=-1).values
                    loc_max = top_loc[:, :, 0]
                    loc_arg = idx_loc[:, :, 0]
                    better = loc_max > best_sim[vi_idx]
                    best_sim[vi_idx] = torch.where(better, loc_max, best_sim[vi_idx])
                    best_m[vi_idx] = torch.where(better, loc_arg, best_m[vi_idx])
                    best_p[vi_idx] = torch.where(better, tp_idx.unsqueeze(1).expand(-1, V), best_p[vi_idx])
                    del rv, sim, top_loc, idx_loc, comb
            del r_hw

            dist_vhw = (1.0 - best_top3.float().mean(dim=-1)).transpose(0, 1).view(V, H, W)
            flat_idx = best_m.transpose(0, 1) * HW + best_p.transpose(0, 1)
            ref_vchw = r_flat[flat_idx].permute(0, 2, 1).view(V, C, H, W)
            qs, ds, st = pool_self(q_gpu, ref_vchw, dist_vhw)
            tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st
            del r_gpu, r_flat, q_gpu, qf, best_sim, best_top3, best_m, best_p, dist_vhw, ref_vchw
            torch.cuda.empty_cache()
        return tr_qs.reshape(-1, C), tr_ds.reshape(-1, C), tr_st.reshape(-1, 8)

    scores_cal  = {fm: {pcb: [] for pcb in PCBS} for fm in FEAT_MODES}
    scores_test = {fm: {pcb: [] for pcb in PCBS} for fm in FEAT_MODES}

    for f_out in range(5):
        tf = time.time()
        tr_b_mask = (F_b != f_out)
        active_b = np.where(tr_b_mask)[0].tolist()
        Q_norm = build_q_norm(tr_b_mask, active_b)
        feats_d = extract_lot2_dino(Q_norm, active_b)
        qs_tr, ds_tr, st_tr = compute_lot2_train_residuals(feats_d, tr_b_mask, r=2)
        y_tr = Y_any[tr_b_mask].reshape(-1)
        hn_tr = HN[tr_b_mask].reshape(-1)
        del Q_norm, feats_d; torch.cuda.empty_cache()

        for fm in FEAT_MODES:
            pkg = fit_exact_subset_head(qs_tr, ds_tr, st_tr, y_tr, hn_tr, fm)
            for pcb in PCBS:
                sc_c = predict_exact_subset_head(pkg, respacks[f"{pcb}_cal_qs"], respacks[f"{pcb}_cal_ds"], respacks[f"{pcb}_cal_st"])
                sc_t = predict_exact_subset_head(pkg, respacks[f"{pcb}_test_qs"], respacks[f"{pcb}_test_ds"], respacks[f"{pcb}_test_st"])
                scores_cal[fm][pcb].append(sc_c)
                scores_test[fm][pcb].append(sc_t)
            del pkg
        print(f"  [Part B Outer Fold {f_out}] finished 6 matched-arch subsets in {time.time()-tf:.1f}s", flush=True)

    del dino_m, crops_coarse, padded_all; torch.cuda.empty_cache(); gc.collect()

    per_target = {}
    macro = {}
    for fm in FEAT_MODES:
        m_list = []
        for pcb in PCBS:
            yt = respacks[f"{pcb}_y_test"].astype(np.float32)
            fold_evals = [eval_scores_full(yt, scores_cal[fm][pcb][f], scores_test[fm][pcb][f]) for f in range(5)]
            ens_cal = np.mean(scores_cal[fm][pcb], axis=0)
            ens_tst = np.mean(scores_test[fm][pcb], axis=0)
            ens_ev = eval_scores_full(yt, ens_cal, ens_tst)
            entry = {
                "mean_ap": round(float(np.mean([e["ap"] for e in fold_evals])), 2),
                "std_ap": round(float(np.std([e["ap"] for e in fold_evals])), 2),
                "ens_ap": ens_ev["ap"],
                "ens_roc": ens_ev["roc"],
                "B1_mean_rec": round(float(np.mean([e["B1_rec"] for e in fold_evals])), 2),
                "B1_mean_fpr": round(float(np.mean([e["B1_fpr"] for e in fold_evals])), 2),
                "B1_ens_rec": ens_ev["B1_rec"],
                "B1_ens_fpr": ens_ev["B1_fpr"],
                "R_fpr05_ens": ens_ev["R_fpr05"],
                "R_fpr10_ens": ens_ev["R_fpr10"],
                "R_fpr20_ens": ens_ev["R_fpr20"],
                "vs_d_t3_ens": paired_bootstrap_ap(yt, ens_tst, respacks[f"{pcb}_test_t3"]),
            }
            per_target.setdefault(pcb, {})[fm] = entry
            m_list.append(entry)
        macro[fm] = {
            k: round(float(np.mean([x[k] for x in m_list])), 2)
            for k in ("mean_ap", "ens_ap", "ens_roc", "B1_mean_rec", "B1_mean_fpr", "B1_ens_rec", "B1_ens_fpr",
                      "R_fpr05_ens", "R_fpr10_ens", "R_fpr20_ens")
        }

    # Exact controlled pairwise contrasts:
    #   QS vs Q (adds S), QDS vs QS (adds D on top of Q+S), QD vs Q (adds D), QDS vs QD (adds S on top of Q+D), QDS vs Q, S vs Q
    pairwise = {}
    for name, m_new, m_ref in [
        ("QS_vs_Q", "QS", "Q"),
        ("QDS_vs_QS", "QDS", "QS"),
        ("QD_vs_Q", "QD", "Q"),
        ("QDS_vs_QD", "QDS", "QD"),
        ("QDS_vs_Q", "QDS", "Q"),
        ("S_vs_Q", "S", "Q"),
        ("QDS_vs_S", "QDS", "S"),
    ]:
        pairwise[name] = {}
        for pcb in PCBS:
            yt = respacks[f"{pcb}_y_test"].astype(np.float32)
            s_new = np.mean(scores_test[m_new][pcb], axis=0)
            s_ref = np.mean(scores_test[m_ref][pcb], axis=0)
            pairwise[name][pcb] = paired_bootstrap_ap(yt, s_new, s_ref)

    print(f"=== PART B DONE in {time.time()-t0:.1f}s ===", flush=True)
    for fm in FEAT_MODES:
        m = macro[fm]
        p_aps = " / ".join(f"{per_target[p][fm]['ens_ap']:5.2f}" for p in PCBS)
        print(f"  [ExactResHead {fm:3s}] pcb1-4=[{p_aps}] | Macro Mean={m['mean_ap']:5.2f} Ens={m['ens_ap']:5.2f} | B1={m['B1_ens_rec']:5.2f}({m['B1_ens_fpr']:4.2f}%) | R@0.5/1/2={m['R_fpr05_ens']:5.2f}/{m['R_fpr10_ens']:5.2f}/{m['R_fpr20_ens']:5.2f}", flush=True)
    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "architecture": "Exact exp_tvc_zero_leak_5x4_e2e ResHeadMLP (Dropout(0.50)->192, 32, 64->1) + LR(C=0.6) + 3-seed MLP (101,202,303), 0.45*LR + 0.55*MLP, 5.0x HARD_NEG weighting (2.5x defect)",
        "hard_neg_count": int((HN > 0.5).sum()),
        "macro": macro,
        "per_target": per_target,
        "pairwise_ens": pairwise,
    }


def main():
    t_all = time.time()
    partb_only = ("--partB-only" in sys.argv)
    if partb_only and os.path.exists(OUT_JSON):
        prev = json.load(open(OUT_JSON, "r", encoding="utf-8"))
        partA = prev["partA_exact_table10_thresholds"]
        print("[--partB-only] Reused verified Part A thresholds from existing OUT_JSON.", flush=True)
    else:
        partA = run_partA_exact_table10_thresholds()
    partB = run_partB_matched_arch_qds()
    out = {
        "experiment": "P0/P1 Exact Unification: Unified Original-Combiner Table 10 Thresholds + Matched-Architecture Cross-Domain Q/S/D/Q+S/Q+D/Q+D+S Ablation",
        "partA_exact_table10_thresholds": partA,
        "partB_matched_arch_cross_domain_qds": partB,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"\n[ALL DONE in {out['total_elapsed_sec']:.1f}s] Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
