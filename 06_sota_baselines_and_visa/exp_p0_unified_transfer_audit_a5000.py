# -*- coding: utf-8 -*-
"""
P0 Unified Cross-Layout & Cross-Domain Transfer Audit on RTX A5000
==================================================================
Directly resolves all cross-layout protocol & scoring audits:
  1. Unifies unlabeled DINOv2-L scoring to exact Section 3.3 d_t3 (top-3 inner grid mean)
     matching VisA source thresholds, while reporting d_t1 (top-1% inner grid mean) with
     matched d_t1 source thresholds as an explicit sensitivity control.
  2. Adds missing Regime A (frozen source threshold) results for factory Lot-II
     ResHead_DINOv2L_Only (and DINOv2L_Scalar_t3) computed from saved inner-fold OOF caches
     using the exact Lot-II board-fold formula (valid_bnums % 5), reporting BOTH the original
     Lot-II 1.65% FPR budget (98.35th pct) AND a budget-matched 1.00% FPR source threshold
     (99.00th pct) across all Lot-II modes.
  3. Reports full uncertainty & negative-transfer analysis:
     - All 12 VisA->VisA pairs and 4 Lot-II->VisA targets (5-fold mean +/- SD & ensemble)
     - Per-target paired bootstrap 95% CIs (2,000 resamples, seed=42) vs. DINOv2-L (d_t3)
       and vs. full Lite-Residual (quantifying pcb4 negative transfer honestly)
     - Direction win counts (X/12 and X/4)
     - Normal calibration sample-size & random-split sensitivity (N_cal in {50, 100, 200, 300},
       100 disjoint random draws from ~603 unseen non-bank normals per target PCB)
  4. Caches compact target DINOv2-L residual feature packs for downstream Q/D/S ablation.
"""
import os, sys, gc, json, time, argparse
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")

VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
LOT2_WT_DIR  = os.environ.get("LOT2_WT_DIR", "./lot2_outer_weights")
LOT2_ROOT    = os.environ.get("LOT2_ROOT", "./lot2_outputs")
V7_TOOL_DIR  = os.environ.get("V7_TOOL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "01_lot1_and_registration"))

for p in (VISA_E2E_OUT, V7_TOOL_DIR):
    if p and p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
import exp_lot2_to_visa_transfer as l2mod
import exp_unified_cross_transfer_a5000 as uni

OUT_JSON = os.path.join(VISA_E2E_OUT, "p0_unified_transfer_audit_a5000.json")
RESPACK_CACHE = os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
MODES = [
    "DINOv2L_Scalar_t3",
    "DINOv2L_Scalar_t1",
    "ResHead_DINOv2L_Only",
    "Branch1",
    "Lite_Scalar",
    "Lite_Residual",
    "Lite_Scalar_FDSS",
    "Lite_Residual_FDSS",
]
MODE_TO_LOT2_KEY = {
    "Branch1": "4x_Branch1_Nested",
    "Lite_Scalar": "4x_Lite_Scalar_Nested",
    "Lite_Residual": "4x_Lite_Residual_Nested",
    "Lite_Scalar_FDSS": "4x_Lite_Scalar_FDSS_Nested",
    "Lite_Residual_FDSS": "4x_Lite_Residual_FDSS_Nested",
}
MODE_TO_VISA_OOF = {
    "DINOv2L_Scalar_t3": "4x_DINOv2L_Scalar_Unlabeled",
    "Branch1": "4x_Branch1_Nested",
    "Lite_Scalar": "4x_Lite_Scalar_Nested",
    "Lite_Residual": "4x_Lite_Residual_Nested",
    "Lite_Scalar_FDSS": "4x_Lite_Scalar_FDSS_Nested",
    "Lite_Residual_FDSS": "4x_Lite_Residual_FDSS_Nested",
}


def compute_visa_extra_source_thresholds():
    """Compute exact VisA inner-OOF normal thresholds (1% & 2% FPR) for res_d, d_t3, and d_t1."""
    out = {p: {} for p in PCBS}
    for pcb in PCBS:
        oofs = np.load(os.path.join(VISA_E2E_OUT, f"visa_e2e_{pcb}_oofs.npz"))
        labels = oofs["labels"]
        folds = oofs["fold_ids"]
        for f_out in range(5):
            vals = {"res_d": [], "d_t3": [], "d_t1": []}
            for f_in in range(5):
                if f_in == f_out:
                    continue
                tag = f"{min(f_out, f_in)}_{max(f_out, f_in)}"
                cp = os.path.join(VISA_E2E_OUT, "cache", pcb, f"split_excl_{tag}.npz")
                d = np.load(cp)
                mask_nrm = (labels[folds == f_in] < 0.5)
                for k in ("res_d", "d_t3", "d_t1"):
                    vals[k].append(d[f"f{f_in}_{k}"][mask_nrm])
            out[pcb][f_out] = {}
            for k in ("res_d", "d_t3", "d_t1"):
                arr = np.concatenate(vals[k])
                out[pcb][f_out][k] = {
                    "thr_1pct": float(np.quantile(arr, 0.99)),
                    "thr_2pct": float(np.quantile(arr, 0.98)),
                    "n_nrm": int(len(arr)),
                }
    return out


def _fit_nonneg_logreg_exact(X_tr, y_tr, reg_l2=0.5):
    """Exact inner-fold equal-weight-centered L2 non-negative combiner matching exp_tvc_zero_leak_5x4_e2e.py."""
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


def compute_lot2_all_source_thresholds(lot2_pkgs):
    """Compute unified exact Lot-II inner-OOF normal thresholds at BOTH 1.65% FPR (98.35th pct)
    and budget-matched 1.00% FPR (99.00th pct) for all modes using the EXACT inner-4-fold
    equal-weight-centered L2 combiner from exp_tvc_zero_leak_5x4_e2e.py (identical to
    exp_p0_p1_exact_unification_a5000.py). If proprietary Lot-II inner caches are absent
    (public --visa-only reproduction), loads the archived exact thresholds from
    08_results_json/p0_p1_exact_unification_a5000.json. Never substitutes 1.65% thresholds
    into 1.00% fields (marks unavailable modes explicitly as None)."""
    repo_arch = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "08_results_json", "p0_p1_exact_unification_a5000.json")
    arch = None
    if os.path.exists(repo_arch):
        arch = json.load(open(repo_arch, "r", encoding="utf-8"))["partA_exact_table10_thresholds"]["thresholds_by_fold"]

    l2_oof_path = os.path.join(LOT2_ROOT, "tvc_zero_leak_5x4_oofs.npz")
    if not os.path.exists(l2_oof_path):
        assert arch is not None, f"Missing both proprietary Lot-II OOF cache ({l2_oof_path}) and archived thresholds ({repo_arch})"
        out = {f: {} for f in range(5)}
        for f_out in range(5):
            af = arch[str(f_out)]
            for key_name in ("DINOv2L_Scalar_t3", "DINOv2L_Scalar_t1", "ResHead_DINOv2L_Only"):
                out[f_out][key_name] = {
                    "thr_165pct": float(af[key_name]["thr_165"]),
                    "thr_100pct": float(af[key_name]["thr_100"]),
                    "n_nrm": int(af[key_name]["n_nrm"]),
                }
            for mode, l2_k in MODE_TO_LOT2_KEY.items():
                if mode in af:
                    out[f_out][mode] = {
                        "thr_165pct": float(af[mode]["saved_thr_165"]),
                        "thr_165pct_recomp": float(af[mode]["exact_thr_165"]),
                        "thr_100pct": float(af[mode]["exact_thr_100"]),
                        "n_nrm": int(af[mode]["n_nrm"]),
                    }
                else:
                    # Do NOT substitute a 1.65% threshold into a nominal 1.00% field
                    out[f_out][mode] = {
                        "thr_165pct": float(lot2_pkgs[f_out][l2_k]["thr_165"]),
                        "thr_165pct_recomp": None,
                        "thr_100pct": None,
                        "n_nrm": 0,
                    }
        print("  [Public VisA mode] Loaded exact unified Lot-II source thresholds from 08_results_json/p0_p1_exact_unification_a5000.json", flush=True)
        return out

    oofs_l2 = np.load(l2_oof_path)
    Y_any = oofs_l2["Y_any"].reshape(-1)
    valid_bnums = oofs_l2["valid_bnums"]
    B_flat = np.repeat(valid_bnums, 10)
    F_flat = B_flat % 5  # Exact Lot-II board-grouped 5-fold assignment
    reg_grid = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)

    out = {f: {} for f in range(5)}
    max_diff_165 = 0.0
    max_diff_arch = 0.0
    for f_out in range(5):
        inner_folds = [k for k in range(5) if k != f_out]
        recs_in = {}
        for f_in in inner_folds:
            tag = f"{min(f_out, f_in)}_{max(f_out, f_in)}"
            cp = os.path.join(LOT2_ROOT, "zero_leak_5x4_cache", f"split_excl_{tag}.npz")
            d = np.load(cp)
            recs_in[f_in] = {
                k: d[f"f{f_in}_{k}"]
                for k in ("s128_4x", "s192_4x", "hr22_4x", "fdss_4x", "d_t1", "d_t3", "w_t1", "w_t3", "res_d", "res_w")
            }

        cat_y = np.concatenate([Y_any[F_flat == fi] for fi in inner_folds])
        f_in_arr = np.concatenate([np.full(int((F_flat == fi).sum()), fi, dtype=np.int32) for fi in inner_folds])
        nrm_m = (cat_y < 0.5)

        for key_name, fk in [
            ("DINOv2L_Scalar_t3", "d_t3"),
            ("DINOv2L_Scalar_t1", "d_t1"),
            ("ResHead_DINOv2L_Only", "res_d"),
        ]:
            arr = np.concatenate([recs_in[fi][fk] for fi in inner_folds])[nrm_m]
            out[f_out][key_name] = {
                "thr_165pct": float(np.quantile(arr, 1.0 - 0.0165)),
                "thr_100pct": float(np.quantile(arr, 0.99)),
                "n_nrm": int(len(arr)),
            }

        for mode, l2_k in MODE_TO_LOT2_KEY.items():
            X_in = np.concatenate([l2mod.make_lot2_features(recs_in[fi], mode) for fi in inner_folds], axis=0)
            best_ap, best_in_p = -1.0, None
            for reg in reg_grid:
                in_p = np.zeros(len(cat_y), dtype=np.float64)
                for fi in inner_folds:
                    m_tr = (f_in_arr != fi)
                    m_va = (f_in_arr == fi)
                    w_i, b_i, mu_i, sd_i = _fit_nonneg_logreg_exact(X_in[m_tr], cat_y[m_tr], reg_l2=reg)
                    in_p[m_va] = base.sig(((X_in[m_va] - mu_i) / sd_i) @ w_i + b_i)
                ap_v = float(average_precision_score(cat_y, in_p))
                if ap_v > best_ap:
                    best_ap, best_in_p = ap_v, in_p
            t165 = float(np.quantile(best_in_p[nrm_m], 1.0 - 0.0165))
            t100 = float(np.quantile(best_in_p[nrm_m], 0.99))
            saved_165 = float(lot2_pkgs[f_out][l2_k]["thr_165"])
            max_diff_165 = max(max_diff_165, abs(t165 - saved_165))
            if arch is not None and mode in arch[str(f_out)]:
                max_diff_arch = max(max_diff_arch, abs(t100 - float(arch[str(f_out)][mode]["exact_thr_100"])))
            out[f_out][mode] = {
                "thr_165pct": saved_165,
                "thr_165pct_recomp": t165,
                "thr_100pct": t100,
                "n_nrm": int(nrm_m.sum()),
            }
    assert max_diff_165 < 1e-6, f"Inner-OOF 1.65% threshold parity failed: max_diff={max_diff_165:.3e}"
    if arch is not None:
        assert max_diff_arch < 1e-5, f"Archived 1.00% threshold parity failed: max_diff={max_diff_arch:.3e}"
    print(f"  [Cache mode] Verified exact inner-OOF threshold parity (max_diff_165={max_diff_165:.2e}, max_diff_arch100={max_diff_arch:.2e})", flush=True)
    return out


def paired_bootstrap_ap(y_true, s_new, s_ref, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs = 100.0 * (float(average_precision_score(y_true, s_new)) - float(average_precision_score(y_true, s_ref)))
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            diffs[i] = obs
        else:
            diffs[i] = 100.0 * (float(average_precision_score(yb, s_new[idx])) - float(average_precision_score(yb, s_ref[idx])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Finite-sample two-sided bootstrap p-value around 0
    p_two = float((min((diffs <= 0).sum(), (diffs >= 0).sum()) * 2 + 1) / (n_boot + 1))
    return {
        "delta_ap": round(obs, 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "p_val": round(min(1.0, p_two), 4),
    }


def eval_cal_size_sensitivity(sc_nrm_pool, sc_anom, n_cal_list=(50, 100, 200, 300), n_trials=100, seed=42):
    """Zero-leakage disjoint normal-calibration sample-size & seed sensitivity on ~603 unseen non-bank normals."""
    rng = np.random.default_rng(seed)
    N_nrm = len(sc_nrm_pool)
    out = {}
    for nc in n_cal_list:
        recs, fprs = [], []
        for _ in range(n_trials):
            perm = rng.permutation(N_nrm)
            cal_sc = sc_nrm_pool[perm[:nc]]
            tst_nrm_sc = sc_nrm_pool[perm[nc:]]
            thr = float(np.quantile(cal_sc, 0.99))
            recs.append(100.0 * float((sc_anom >= thr).mean()))
            fprs.append(100.0 * float((tst_nrm_sc >= thr).mean()))
        exceed_1pct = 100.0 * float(np.mean([f > 1.0 for f in fprs]))
        out[str(nc)] = {
            "rec1_mean": round(float(np.mean(recs)), 2),
            "rec1_std": round(float(np.std(recs)), 2),
            "fpr1_mean": round(float(np.mean(fprs)), 2),
            "fpr1_std": round(float(np.std(fprs)), 2),
            "exceed_1pct_rate": round(exceed_1pct, 2),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="P0 Unified Cross-Layout & Cross-Domain Transfer Audit")
    parser.add_argument(
        "--lot2-only",
        action="store_true",
        help="Run standalone Lot-II -> VisA cross-domain transfer (Table 10, Table 11(a) Lot-II columns, Table S8a) "
             "using only Release v1.0-tvc-submission Lot-II checkpoints and public VisA data, without VisA training caches.",
    )
    args = parser.parse_args()
    t0 = time.time()
    mode_tag = "LOT-II -> VISA ONLY (STANDALONE TABLE 10)" if args.lot2_only else "FULL (VISA->VISA + LOT-II->VISA)"
    print(f"=== P0 UNIFIED CROSS-LAYOUT & CROSS-DOMAIN TRANSFER AUDIT [{mode_tag}] ===", flush=True)

    visa_pkgs = {}
    visa_extra = {}
    if not args.lot2_only:
        for pcb in PCBS:
            visa_pkgs[pcb] = {}
            for f in range(5):
                with open(os.path.join(VISA_E2E_OUT, "weights", pcb, f"outer_fold{f}_fusion_pkg.json")) as fp:
                    visa_pkgs[pcb][f] = json.load(fp)["tta_4x"]
        visa_extra = compute_visa_extra_source_thresholds()

    lot2_pkgs = {}
    for f in range(5):
        with open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json")) as fp:
            lot2_pkgs[f] = json.load(fp)
    lot2_thrs = compute_lot2_all_source_thresholds(lot2_pkgs)

    print("  Verified Lot-II ResHead_DINOv2L source thresholds (1.65% / 1.00% FPR):", flush=True)
    for f in range(5):
        t_r = lot2_thrs[f]["ResHead_DINOv2L_Only"]
        print(f"    Fold {f} (n_nrm={t_r['n_nrm']}): thr_1.65%={t_r['thr_165pct']:.6f} | thr_1.00%={t_r['thr_100pct']:.6f}", flush=True)

    visa_pairs = {}
    lot2_targets = {}
    regime_C_ref = {}
    respack_save = {}
    cal_sens_store = {"lot2_to_visa": {}, "visa_to_visa": {}}
    boot_store = {"lot2_to_visa": {}, "visa_to_visa": {}}

    for tgt in PCBS:
        tb = uni.build_bundle_and_dino_maps(tgt)
        y_test = tb["labels"][tb["test_idx"]]
        n_test_nrm = int((y_test < 0.5).sum())

        # Save compact DINOv2-L residual packs for downstream P1 Q/D/S ablation
        for split_k in ("cal", "test"):
            respack_save[f"{tgt}_{split_k}_qs"] = tb["d_ev"][split_k]["qs"]
            respack_save[f"{tgt}_{split_k}_ds"] = tb["d_ev"][split_k]["ds"]
            respack_save[f"{tgt}_{split_k}_st"] = tb["d_ev"][split_k]["st"]
            respack_save[f"{tgt}_{split_k}_t3"] = tb["d_ev"][split_k]["t3"]
            respack_save[f"{tgt}_{split_k}_t1"] = tb["d_ev"][split_k]["t1"]
        respack_save[f"{tgt}_y_test"] = y_test

        if not args.lot2_only:
            # Target-supervised 5-fold OOF reference on matched evaluation images (explicitly labeled as OOF reference)
            oofs_t = np.load(os.path.join(VISA_E2E_OUT, f"visa_e2e_{tgt}_oofs.npz"))
            regime_C_ref[tgt] = {}
            for mode in MODES:
                oof_k = MODE_TO_VISA_OOF.get(mode)
                if oof_k and oof_k in oofs_t:
                    sc_test_c = oofs_t[oof_k][tb["test_idx"]]
                    sc_cal_c = oofs_t[oof_k][tb["cal_nrm"]]
                    ev_c = uni.eval_scores(y_test, sc_cal_c, sc_test_c)
                    lk1 = f"{oof_k}_lock1"
                    if lk1 in oofs_t:
                        pred_lk = oofs_t[lk1][tb["test_idx"]] > 0.5
                        y_b = y_test > 0.5
                        ev_c["locked_1pct_exact"] = {
                            "tp": int((pred_lk & y_b).sum()),
                            "fp": int((pred_lk & (~y_b)).sum()),
                            "recall": round(100.0 * float((pred_lk & y_b).sum()) / int(y_b.sum()), 2),
                            "fpr": round(100.0 * float((pred_lk & (~y_b)).sum()) / int((~y_b).sum()), 2),
                        }
                    regime_C_ref[tgt][mode] = ev_c

        # ---- PART A: VisA -> VisA (3 unseen VisA sources x 5 folds) ----
        for src in ([] if args.lot2_only else PCBS):
            if src == tgt:
                continue
            pkey = f"{src}_to_{tgt}"
            fold_metrics = {m: [] for m in MODES}
            ens_cal = {m: np.zeros(len(tb["cal_nrm"]), dtype=np.float64) for m in MODES}
            ens_test = {m: np.zeros(len(tb["test_idx"]), dtype=np.float64) for m in MODES}

            for f_src in range(5):
                recs = xfer.score_target_with_source_fold(src, f_src, tb)
                pkg = visa_pkgs[src][f_src]
                for mode in MODES:
                    if mode == "DINOv2L_Scalar_t3":
                        sc_cal = recs["cal"]["d_t3"].astype(np.float64)
                        sc_test = recs["test"]["d_t3"].astype(np.float64)
                        t1_s = float(pkg["DINOv2L_Scalar"]["thr_1pct"])
                        t2_s = float(pkg["DINOv2L_Scalar"]["thr_2pct"])
                    elif mode == "DINOv2L_Scalar_t1":
                        sc_cal = recs["cal"]["d_t1"].astype(np.float64)
                        sc_test = recs["test"]["d_t1"].astype(np.float64)
                        t1_s = visa_extra[src][f_src]["d_t1"]["thr_1pct"]
                        t2_s = visa_extra[src][f_src]["d_t1"]["thr_2pct"]
                    elif mode == "ResHead_DINOv2L_Only":
                        sc_cal = recs["cal"]["res_d"].astype(np.float64)
                        sc_test = recs["test"]["res_d"].astype(np.float64)
                        t1_s = visa_extra[src][f_src]["res_d"]["thr_1pct"]
                        t2_s = visa_extra[src][f_src]["res_d"]["thr_2pct"]
                    else:
                        p = pkg[mode]
                        mu = np.array(p["mu"], dtype=np.float64)
                        sd = np.array(p["sd"], dtype=np.float64)
                        w = np.array(p["w"], dtype=np.float64)
                        b = float(p["b"])
                        X_cal = (base.make_features(recs["cal"], mode, "4x") - mu) / sd
                        X_test = (base.make_features(recs["test"], mode, "4x") - mu) / sd
                        sc_cal = base.sig(X_cal @ w + b)
                        sc_test = base.sig(X_test @ w + b)
                        t1_s = float(p["thr_1pct"])
                        t2_s = float(p["thr_2pct"])
                    fold_metrics[mode].append(uni.eval_scores(y_test, sc_cal, sc_test, t1_s, t2_s))
                    ens_cal[mode] += sc_cal / 5.0
                    ens_test[mode] += sc_test / 5.0

            pair_out = {}
            for mode in MODES:
                fms = fold_metrics[mode]
                if mode == "DINOv2L_Scalar_t3":
                    t1_ens = float(np.mean([visa_pkgs[src][f]["DINOv2L_Scalar"]["thr_1pct"] for f in range(5)]))
                    t2_ens = float(np.mean([visa_pkgs[src][f]["DINOv2L_Scalar"]["thr_2pct"] for f in range(5)]))
                elif mode == "DINOv2L_Scalar_t1":
                    t1_ens = float(np.mean([visa_extra[src][f]["d_t1"]["thr_1pct"] for f in range(5)]))
                    t2_ens = float(np.mean([visa_extra[src][f]["d_t1"]["thr_2pct"] for f in range(5)]))
                elif mode == "ResHead_DINOv2L_Only":
                    t1_ens = float(np.mean([visa_extra[src][f]["res_d"]["thr_1pct"] for f in range(5)]))
                    t2_ens = float(np.mean([visa_extra[src][f]["res_d"]["thr_2pct"] for f in range(5)]))
                else:
                    t1_ens = float(np.mean([visa_pkgs[src][f][mode]["thr_1pct"] for f in range(5)]))
                    t2_ens = float(np.mean([visa_pkgs[src][f][mode]["thr_2pct"] for f in range(5)]))

                pair_out[mode] = {
                    "mean_ap": round(float(np.mean([x["ap"] for x in fms])), 2),
                    "std_ap": round(float(np.std([x["ap"] for x in fms])), 2),
                    "mean_roc": round(float(np.mean([x["roc"] for x in fms])), 2),
                    "regime_A1_mean_recall": round(float(np.mean([x["regime_A_1pct"]["recall"] for x in fms])), 2),
                    "regime_A1_mean_fpr": round(float(np.mean([x["regime_A_1pct"]["fpr"] for x in fms])), 2),
                    "regime_B1_mean_recall": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in fms])), 2),
                    "regime_B1_mean_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in fms])), 2),
                    "regime_B2_mean_recall": round(float(np.mean([x["regime_B_2pct"]["recall"] for x in fms])), 2),
                    "regime_B2_mean_fpr": round(float(np.mean([x["regime_B_2pct"]["fpr"] for x in fms])), 2),
                    "ens": uni.eval_scores(y_test, ens_cal[mode], ens_test[mode], t1_ens, t2_ens),
                }
            visa_pairs[pkey] = pair_out
            boot_store["visa_to_visa"][pkey] = {
                "resd_vs_t3": paired_bootstrap_ap(y_test, ens_test["ResHead_DINOv2L_Only"], ens_test["DINOv2L_Scalar_t3"]),
                "resd_vs_lr": paired_bootstrap_ap(y_test, ens_test["ResHead_DINOv2L_Only"], ens_test["Lite_Residual"]),
            }
            cal_sens_store["visa_to_visa"][pkey] = eval_cal_size_sensitivity(
                np.concatenate([ens_cal["ResHead_DINOv2L_Only"], ens_test["ResHead_DINOv2L_Only"][y_test < 0.5]]),
                ens_test["ResHead_DINOv2L_Only"][y_test > 0.5],
            )
            print(
                f"  [VisA {pkey}] DINO(t3)={pair_out['DINOv2L_Scalar_t3']['mean_ap']:5.2f} (t1={pair_out['DINOv2L_Scalar_t1']['mean_ap']:5.2f}) | "
                f"B1={pair_out['Branch1']['mean_ap']:5.2f} | LR={pair_out['Lite_Residual']['mean_ap']:5.2f} | "
                f"ResD={pair_out['ResHead_DINOv2L_Only']['mean_ap']:5.2f} (ens={pair_out['ResHead_DINOv2L_Only']['ens']['ap']:5.2f}, "
                f"B1%={pair_out['ResHead_DINOv2L_Only']['ens']['regime_B_1pct']['recall']:4.1f}%/{pair_out['ResHead_DINOv2L_Only']['ens']['regime_B_1pct']['fpr']:4.2f}%)",
                flush=True,
            )

        # ---- PART B: Industrial Lot-II (5 outer folds) -> Public VisA tgt ----
        l2_folds = {m: [] for m in MODES}
        l2_folds_m1 = {m: [] for m in MODES}  # Matched 1.00% source budget Regime A!
        l2_ens_cal = {m: np.zeros(len(tb["cal_nrm"]), dtype=np.float64) for m in MODES}
        l2_ens_test = {m: np.zeros(len(tb["test_idx"]), dtype=np.float64) for m in MODES}

        for f_src in range(5):
            recs = uni.score_target_with_lot2_fold_exact(f_src, tb)
            pkg = lot2_pkgs[f_src]
            for mode in MODES:
                if mode == "DINOv2L_Scalar_t3":
                    sc_cal = recs["cal"]["d_t3"].astype(np.float64)
                    sc_test = recs["test"]["d_t3"].astype(np.float64)
                elif mode == "DINOv2L_Scalar_t1":
                    sc_cal = recs["cal"]["d_t1"].astype(np.float64)
                    sc_test = recs["test"]["d_t1"].astype(np.float64)
                elif mode == "ResHead_DINOv2L_Only":
                    sc_cal = recs["cal"]["res_d"].astype(np.float64)
                    sc_test = recs["test"]["res_d"].astype(np.float64)
                else:
                    p = pkg[MODE_TO_LOT2_KEY[mode]]
                    mu = np.array(p["mu"], dtype=np.float64)
                    sd = np.array(p["sd"], dtype=np.float64)
                    w = np.array(p["w"], dtype=np.float64)
                    b = float(p["b"])
                    X_cal = (l2mod.make_lot2_features(recs["cal"], mode) - mu) / sd
                    X_test = (l2mod.make_lot2_features(recs["test"], mode) - mu) / sd
                    sc_cal = base.sig(X_cal @ w + b)
                    sc_test = base.sig(X_test @ w + b)

                t_165 = lot2_thrs[f_src][mode]["thr_165pct"]
                t_100 = lot2_thrs[f_src][mode]["thr_100pct"]
                l2_folds[mode].append(uni.eval_scores(y_test, sc_cal, sc_test, t_165, None))
                l2_folds_m1[mode].append(uni.eval_threshold(y_test, sc_test, t_100) if t_100 is not None else None)
                l2_ens_cal[mode] += sc_cal / 5.0
                l2_ens_test[mode] += sc_test / 5.0

        tgt_l2 = {}
        for mode in MODES:
            fms = l2_folds[mode]
            fm1 = l2_folds_m1[mode]
            has_100 = all(x is not None for x in fm1)
            t_165_ens = float(np.mean([lot2_thrs[f][mode]["thr_165pct"] for f in range(5)]))
            ev_ens = uni.eval_scores(y_test, l2_ens_cal[mode], l2_ens_test[mode], t_165_ens, None)
            if has_100:
                t_100_ens = float(np.mean([lot2_thrs[f][mode]["thr_100pct"] for f in range(5)]))
                ev_ens["regime_A_matched1pct"] = uni.eval_threshold(y_test, l2_ens_test[mode], t_100_ens)
            else:
                ev_ens["regime_A_matched1pct"] = {"recall": None, "fpr": None, "status": "Not available"}
            tgt_l2[mode] = {
                "mean_ap": round(float(np.mean([x["ap"] for x in fms])), 2),
                "std_ap": round(float(np.std([x["ap"] for x in fms])), 2),
                "mean_roc": round(float(np.mean([x["roc"] for x in fms])), 2),
                "regime_A_165_mean_recall": round(float(np.mean([x["regime_A_1pct"]["recall"] for x in fms])), 2),
                "regime_A_165_mean_fpr": round(float(np.mean([x["regime_A_1pct"]["fpr"] for x in fms])), 2),
                "regime_A_100_mean_recall": round(float(np.mean([x["recall"] for x in fm1])), 2) if has_100 else None,
                "regime_A_100_mean_fpr": round(float(np.mean([x["fpr"] for x in fm1])), 2) if has_100 else None,
                "regime_B1_mean_recall": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in fms])), 2),
                "regime_B1_mean_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in fms])), 2),
                "regime_B2_mean_recall": round(float(np.mean([x["regime_B_2pct"]["recall"] for x in fms])), 2),
                "regime_B2_mean_fpr": round(float(np.mean([x["regime_B_2pct"]["fpr"] for x in fms])), 2),
                "ens": ev_ens,
            }
        lot2_targets[tgt] = tgt_l2
        boot_store["lot2_to_visa"][tgt] = {
            "resd_vs_t3": paired_bootstrap_ap(y_test, l2_ens_test["ResHead_DINOv2L_Only"], l2_ens_test["DINOv2L_Scalar_t3"]),
            "resd_vs_t1": paired_bootstrap_ap(y_test, l2_ens_test["ResHead_DINOv2L_Only"], l2_ens_test["DINOv2L_Scalar_t1"]),
            "resd_vs_lr": paired_bootstrap_ap(y_test, l2_ens_test["ResHead_DINOv2L_Only"], l2_ens_test["Lite_Residual"]),
        }
        cal_sens_store["lot2_to_visa"][tgt] = {
            m: eval_cal_size_sensitivity(
                np.concatenate([l2_ens_cal[m], l2_ens_test[m][y_test < 0.5]]),
                l2_ens_test[m][y_test > 0.5],
            )
            for m in ("DINOv2L_Scalar_t3", "ResHead_DINOv2L_Only", "Lite_Residual", "Lite_Residual_FDSS")
        }
        print(
            f"  [Lot-II -> {tgt}] DINO(t3)={tgt_l2['DINOv2L_Scalar_t3']['mean_ap']:5.2f} (B1%={tgt_l2['DINOv2L_Scalar_t3']['regime_B1_mean_recall']:4.1f}%) | "
            f"ResD={tgt_l2['ResHead_DINOv2L_Only']['mean_ap']:5.2f} (ens={tgt_l2['ResHead_DINOv2L_Only']['ens']['ap']:5.2f}) | "
            f"A(1.65%)={tgt_l2['ResHead_DINOv2L_Only']['regime_A_165_mean_recall']:4.1f}%/{tgt_l2['ResHead_DINOv2L_Only']['regime_A_165_mean_fpr']:4.2f}% | "
            f"A(1.00%)={tgt_l2['ResHead_DINOv2L_Only']['regime_A_100_mean_recall']:4.1f}%/{tgt_l2['ResHead_DINOv2L_Only']['regime_A_100_mean_fpr']:4.2f}% | "
            f"B1%={tgt_l2['ResHead_DINOv2L_Only']['ens']['regime_B_1pct']['recall']:4.1f}%/{tgt_l2['ResHead_DINOv2L_Only']['ens']['regime_B_1pct']['fpr']:4.2f}%",
            flush=True,
        )
        del tb
        torch.cuda.empty_cache(); gc.collect()

    os.makedirs(os.path.dirname(RESPACK_CACHE), exist_ok=True)
    np.savez_compressed(RESPACK_CACHE, **respack_save)

    # Aggregate 12-direction VisA->VisA & 4-target Lot-II->VisA summaries
    visa_agg = {}
    lot2_agg = {}
    for m in MODES:
        if not args.lot2_only:
            vs = [visa_pairs[k][m] for k in visa_pairs]
            visa_agg[m] = {
                "mean_ap": round(float(np.mean([x["mean_ap"] for x in vs])), 2),
                "std_ap_across_folds": round(float(np.mean([x["std_ap"] for x in vs])), 2),
                "ens_ap": round(float(np.mean([x["ens"]["ap"] for x in vs])), 2),
                "ens_roc": round(float(np.mean([x["ens"]["roc"] for x in vs])), 2),
                "A1_rec": round(float(np.mean([x["regime_A1_mean_recall"] for x in vs])), 2),
                "A1_fpr": round(float(np.mean([x["regime_A1_mean_fpr"] for x in vs])), 2),
                "A1_ens_rec": round(float(np.mean([x["ens"]["regime_A_1pct"]["recall"] for x in vs])), 2),
                "A1_ens_fpr": round(float(np.mean([x["ens"]["regime_A_1pct"]["fpr"] for x in vs])), 2),
                "B1_rec": round(float(np.mean([x["regime_B1_mean_recall"] for x in vs])), 2),
                "B1_fpr": round(float(np.mean([x["regime_B1_mean_fpr"] for x in vs])), 2),
                "B1_ens_rec": round(float(np.mean([x["ens"]["regime_B_1pct"]["recall"] for x in vs])), 2),
                "B1_ens_fpr": round(float(np.mean([x["ens"]["regime_B_1pct"]["fpr"] for x in vs])), 2),
                "B2_rec": round(float(np.mean([x["regime_B2_mean_recall"] for x in vs])), 2),
                "B2_fpr": round(float(np.mean([x["regime_B2_mean_fpr"] for x in vs])), 2),
                "B2_ens_rec": round(float(np.mean([x["ens"]["regime_B_2pct"]["recall"] for x in vs])), 2),
                "B2_ens_fpr": round(float(np.mean([x["ens"]["regime_B_2pct"]["fpr"] for x in vs])), 2),
            }
        ls = [lot2_targets[p][m] for p in PCBS]
        has_a100 = all(x["regime_A_100_mean_recall"] is not None for x in ls)
        lot2_agg[m] = {
            "mean_ap": round(float(np.mean([x["mean_ap"] for x in ls])), 2),
            "std_ap_across_folds": round(float(np.mean([x["std_ap"] for x in ls])), 2),
            "ens_ap": round(float(np.mean([x["ens"]["ap"] for x in ls])), 2),
            "ens_roc": round(float(np.mean([x["ens"]["roc"] for x in ls])), 2),
            "A165_rec": round(float(np.mean([x["regime_A_165_mean_recall"] for x in ls])), 2),
            "A165_fpr": round(float(np.mean([x["regime_A_165_mean_fpr"] for x in ls])), 2),
            "A165_ens_rec": round(float(np.mean([x["ens"]["regime_A_1pct"]["recall"] for x in ls])), 2),
            "A165_ens_fpr": round(float(np.mean([x["ens"]["regime_A_1pct"]["fpr"] for x in ls])), 2),
            "A100_rec": round(float(np.mean([x["regime_A_100_mean_recall"] for x in ls])), 2) if has_a100 else None,
            "A100_fpr": round(float(np.mean([x["regime_A_100_mean_fpr"] for x in ls])), 2) if has_a100 else None,
            "A100_ens_rec": round(float(np.mean([x["ens"]["regime_A_matched1pct"]["recall"] for x in ls])), 2) if has_a100 else None,
            "A100_ens_fpr": round(float(np.mean([x["ens"]["regime_A_matched1pct"]["fpr"] for x in ls])), 2) if has_a100 else None,
            "B1_rec": round(float(np.mean([x["regime_B1_mean_recall"] for x in ls])), 2),
            "B1_fpr": round(float(np.mean([x["regime_B1_mean_fpr"] for x in ls])), 2),
            "B1_ens_rec": round(float(np.mean([x["ens"]["regime_B_1pct"]["recall"] for x in ls])), 2),
            "B1_ens_fpr": round(float(np.mean([x["ens"]["regime_B_1pct"]["fpr"] for x in ls])), 2),
            "B2_rec": round(float(np.mean([x["regime_B2_mean_recall"] for x in ls])), 2),
            "B2_fpr": round(float(np.mean([x["regime_B2_mean_fpr"] for x in ls])), 2),
            "B2_ens_rec": round(float(np.mean([x["ens"]["regime_B_2pct"]["recall"] for x in ls])), 2),
            "B2_ens_fpr": round(float(np.mean([x["ens"]["regime_B_2pct"]["fpr"] for x in ls])), 2),
        }

    # Win counts
    win_counts = {
        "lot2_4tgt_resd_gt_t3": int(sum(lot2_targets[p]["ResHead_DINOv2L_Only"]["ens"]["ap"] > lot2_targets[p]["DINOv2L_Scalar_t3"]["ens"]["ap"] for p in PCBS)),
        "lot2_4tgt_resd_gt_t1": int(sum(lot2_targets[p]["ResHead_DINOv2L_Only"]["ens"]["ap"] > lot2_targets[p]["DINOv2L_Scalar_t1"]["ens"]["ap"] for p in PCBS)),
        "lot2_4tgt_resd_gt_lr": int(sum(lot2_targets[p]["ResHead_DINOv2L_Only"]["ens"]["ap"] > lot2_targets[p]["Lite_Residual"]["ens"]["ap"] for p in PCBS)),
    }
    if not args.lot2_only:
        win_counts.update({
            "visa_12dir_resd_gt_t3": int(sum(visa_pairs[k]["ResHead_DINOv2L_Only"]["ens"]["ap"] > visa_pairs[k]["DINOv2L_Scalar_t3"]["ens"]["ap"] for k in visa_pairs)),
            "visa_12dir_resd_gt_t1": int(sum(visa_pairs[k]["ResHead_DINOv2L_Only"]["ens"]["ap"] > visa_pairs[k]["DINOv2L_Scalar_t1"]["ens"]["ap"] for k in visa_pairs)),
            "visa_12dir_resd_gt_lr": int(sum(visa_pairs[k]["ResHead_DINOv2L_Only"]["ens"]["ap"] > visa_pairs[k]["Lite_Residual"]["ens"]["ap"] for k in visa_pairs)),
        })

    # Aggregate calibration sensitivity across 4 targets (Lot-II->VisA)
    cal_sens_macro = {}
    for m in ("DINOv2L_Scalar_t3", "ResHead_DINOv2L_Only", "Lite_Residual", "Lite_Residual_FDSS"):
        cal_sens_macro[m] = {}
        for nc in ("50", "100", "200", "300"):
            cal_sens_macro[m][nc] = {
                "rec1_mean": round(float(np.mean([cal_sens_store["lot2_to_visa"][p][m][nc]["rec1_mean"] for p in PCBS])), 2),
                "rec1_std": round(float(np.mean([cal_sens_store["lot2_to_visa"][p][m][nc]["rec1_std"] for p in PCBS])), 2),
                "fpr1_mean": round(float(np.mean([cal_sens_store["lot2_to_visa"][p][m][nc]["fpr1_mean"] for p in PCBS])), 2),
                "fpr1_std": round(float(np.mean([cal_sens_store["lot2_to_visa"][p][m][nc]["fpr1_std"] for p in PCBS])), 2),
                "exceed_1pct_rate": round(float(np.mean([cal_sens_store["lot2_to_visa"][p][m][nc]["exceed_1pct_rate"] for p in PCBS])), 2),
            }

    out = {
        "experiment": "P0 Unified Cross-Layout & Cross-Domain Transfer Audit (d_t3 primary, d_t1 control, Lot-II Regime A 1.65%/1.00%, CIs, Cal Sensitivity)",
        "elapsed_sec": round(time.time() - t0, 1),
        "lot2_source_thresholds": lot2_thrs,
        "win_counts": win_counts,
        "visa_12dir_agg": visa_agg,
        "lot2_to_visa_agg": lot2_agg,
        "visa_pairs": visa_pairs,
        "lot2_targets": lot2_targets,
        "regime_C_oof_reference": regime_C_ref,
        "paired_bootstrap": boot_store,
        "cal_size_sensitivity_macro_lot2": cal_sens_macro,
        "cal_size_sensitivity_detail": cal_sens_store,
    }
    out_path = os.path.join(VISA_E2E_OUT, "p0_lot2_only_transfer_audit_a5000.json") if args.lot2_only else OUT_JSON
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    print("\n" + "=" * 96, flush=True)
    print(f"=== P0 AUDIT DONE in {out['elapsed_sec']}s -> {out_path} ===", flush=True)
    print("WIN COUNTS:", win_counts, flush=True)
    if visa_agg:
        print("\n--- VisA 12-Dir Summary ---")
        for m, v in visa_agg.items():
            print(f"  {m:22s}: AP={v['mean_ap']:5.2f} (ens {v['ens_ap']:5.2f}) | A1%={v['A1_rec']:5.2f}/{v['A1_fpr']:5.2f} | B1%={v['B1_rec']:5.2f} (ens {v['B1_ens_rec']:5.2f})/{v['B1_fpr']:4.2f} | B2%={v['B2_ens_rec']:5.2f}/{v['B2_ens_fpr']:4.2f}")
    print("\n--- Lot-II -> VisA Summary ---")
    for m, v in lot2_agg.items():
        a100_s = f"{v['A100_rec']:5.2f}/{v['A100_fpr']:5.2f}" if v["A100_rec"] is not None else "  N/A/  N/A"
        print(f"  {m:22s}: AP={v['mean_ap']:5.2f} (ens {v['ens_ap']:5.2f}) | A1.65%={v['A165_rec']:5.2f}/{v['A165_fpr']:5.2f} | A1.00%={a100_s} | B1%={v['B1_rec']:5.2f} (ens {v['B1_ens_rec']:5.2f})/{v['B1_fpr']:4.2f}")
    print("\n--- Cal Sample-Size Sensitivity (Lot-II ResHead_DINOv2L vs DINOv2-L t3, 100 trials) ---")
    print(json.dumps(cal_sens_macro, indent=2))


if __name__ == "__main__":
    main()
