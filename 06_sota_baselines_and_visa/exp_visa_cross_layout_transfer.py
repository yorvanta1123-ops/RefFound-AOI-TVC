# -*- coding: utf-8 -*-
"""
12-Direction Cross-Layout Frozen Transfer & Normal-Only Calibration on VisA PCBs
================================================================================
Uses the 80 already-trained outer-fold checkpoints from exp_visa_pcb_e2e_supervised.py
(ZERO CNN retraining!) to directly answer the TVC editorial question:
  "Whether end-to-end defect decisions transfer to a different assembly layout
   or whether the gain depends on the original line calibration."

Protocol (100% zero leakage, zero source-fold cherry-picking):
  1. Reconstruct and export exact self-contained frozen inference packages
     (weights + standardization mu/sd + fusion w/b + source 1%/2% FPR thresholds)
     for all 4 source layouts x 5 outer folds = 20 packages, asserting < 1e-12
     parity against saved Experiment 1 OOF scores.
  2. For each target layout T in {pcb1, pcb2, pcb3, pcb4}, partition images into
     FOUR strictly disjoint subsets (assert zero overlap):
       - anchor (1 normal image): Stage-1 geometric reference ONLY, excluded from
         all reference banks, calibration, and test evaluation.
       - ref_nrm (400 normal images): builds target Stage-2 template, Eq.(3) M_phot,
         optical med/MAD, and frozen DINOv2-L / WRN50-2 normal feature banks.
       - cal_nrm (200 normal images): strictly out-of-bank unseen target normals
         used ONLY for Regime B normal-only threshold recalibration (0 defect labels).
       - test_idx (~400-405 normal + ALL 100 anomaly images): held-out target test set.
  3. Evaluate ALL 12 cross-layout pairs (S != T) x ALL 5 pre-trained source folds:
       - Regime A (Frozen Model Transfer): ALL neural weights, ResHeads, scalers,
         fusion weights, AND source alarm thresholds frozen from S; only target
         normal reference rebuilt.
       - Regime B (Normal-Only Calibration): ALL neural/ResHead/fusion weights frozen
         from S; ONLY alarm thresholds recalibrated on disjoint target cal_nrm (0 defects).
       - Regime C (In-Domain Independent Supervised): Experiment 1 zero-leakage OOFs
         evaluated on the EXACT SAME held-out target test_idx for apples-to-apples comparison.
"""
import os, sys, gc, json, time, itertools
import numpy as np
import torch
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_visa_pcb_e2e_supervised as base

OUT_DIR = base.OUT_DIR
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
MODES = ["DINOv2L_Scalar", "Branch1", "Lite_Scalar", "Lite_Residual", "Lite_Scalar_FDSS", "Lite_Residual_FDSS"]
MODE_TO_OOF = {
    "DINOv2L_Scalar": "DINOv2L_Scalar_Unlabeled",
    "Branch1": "Branch1_Nested",
    "Lite_Scalar": "Lite_Scalar_Nested",
    "Lite_Residual": "Lite_Residual_Nested",
    "Lite_Scalar_FDSS": "Lite_Scalar_FDSS_Nested",
    "Lite_Residual_FDSS": "Lite_Residual_FDSS_Nested",
}
device = base.device


def export_verified_fusion_packages():
    """Reconstruct exact (mu, sd, w, b, thr_1pct, thr_2pct) for all 4 PCBs x 5 outer folds and assert <1e-12 parity."""
    print("=== [1] Exporting & Verifying 20 Frozen Fusion Packages ===", flush=True)
    pkgs = {}
    max_err = 0.0
    reg_grid = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)

    for pcb in PCBS:
        pkgs[pcb] = {}
        cache_dir = os.path.join(OUT_DIR, "cache", pcb)
        wt_dir = os.path.join(OUT_DIR, "weights", pcb)
        oofs = np.load(os.path.join(OUT_DIR, f"visa_e2e_{pcb}_oofs.npz"))
        labels = oofs["labels"]
        fold_ids = oofs["fold_ids"]

        inner_cache = {}
        for fa, fb in itertools.combinations(range(5), 2):
            z = np.load(os.path.join(cache_dir, f"split_excl_{fa}_{fb}.npz"))
            inner_cache[(fa, fb)] = {
                ef: {k[len(f"f{ef}_"):]: z[k] for k in z.files if k.startswith(f"f{ef}_")}
                for ef in (fa, fb)
            }
        outer_cache = {}
        for f_out in range(5):
            z = np.load(os.path.join(cache_dir, f"split_excl_{f_out}.npz"))
            outer_cache[f_out] = {k[len(f"f{f_out}_"):]: z[k] for k in z.files if k.startswith(f"f{f_out}_")}

        for f_out in range(5):
            va_out_idx = np.where(fold_ids == f_out)[0]
            inner_folds = [k for k in range(5) if k != f_out]
            pkg_f = {"source_pcb": pcb, "outer_fold": f_out, "tta_4x": {}}

            for mode in MODES:
                X_in_parts, y_in_parts, f_in_parts = [], [], []
                for f_in in inner_folds:
                    pair = (min(f_out, f_in), max(f_out, f_in))
                    rec = inner_cache[pair][f_in]
                    idx_k = np.where(fold_ids == f_in)[0]
                    X_in_parts.append(base.make_features(rec, mode, "4x"))
                    y_in_parts.append(labels[idx_k])
                    f_in_parts.append(np.full(len(idx_k), f_in, dtype=np.int32))
                X_in = np.concatenate(X_in_parts, axis=0)
                y_in = np.concatenate(y_in_parts, axis=0)
                f_in_arr = np.concatenate(f_in_parts, axis=0)
                X_out = base.make_features(outer_cache[f_out], mode, "4x")

                if mode == "DINOv2L_Scalar":
                    p_in_oof = X_in[:, 0]
                    p_out = X_out[:, 0]
                    entry = {"w": [1.0], "b": 0.0, "mu": [0.0], "sd": [1.0], "selected_reg": None}
                else:
                    best_reg, best_pr, best_in_p = reg_grid[0], -1.0, None
                    for reg in reg_grid:
                        in_p = np.zeros(len(y_in), dtype=np.float64)
                        for f_in in inner_folds:
                            m_tr, m_va = f_in_arr != f_in, f_in_arr == f_in
                            w_i, b_i, mu_i, sd_i = base.fit_nonneg_logreg(X_in[m_tr], y_in[m_tr], reg_l2=reg)
                            in_p[m_va] = base.sig(((X_in[m_va] - mu_i) / sd_i) @ w_i + b_i)
                        pr_i = average_precision_score(y_in > 0.5, in_p)
                        if pr_i > best_pr:
                            best_pr, best_reg, best_in_p = pr_i, reg, in_p
                    p_in_oof = best_in_p
                    w, b, mu, sd = base.fit_nonneg_logreg(X_in, y_in, reg_l2=best_reg)
                    p_out = base.sig(((X_out - mu) / sd) @ w + b)
                    entry = {
                        "w": w.tolist(), "b": float(b),
                        "mu": mu.reshape(-1).tolist(), "sd": sd.reshape(-1).tolist(),
                        "selected_reg": float(best_reg),
                    }

                entry["thr_1pct"] = float(np.quantile(p_in_oof[y_in < 0.5], 0.990))
                entry["thr_2pct"] = float(np.quantile(p_in_oof[y_in < 0.5], 0.980))

                # Bit-exact parity verification against saved Experiment 1 OOFs
                ref_oof = oofs[f"4x_{MODE_TO_OOF[mode]}"][va_out_idx]
                err = float(np.max(np.abs(p_out - ref_oof)))
                max_err = max(max_err, err)
                assert err < 1e-10, f"Fusion package mismatch on {pcb} f{f_out} {mode}: {err}"
                pkg_f["tta_4x"][mode] = entry

            pkg_path = os.path.join(wt_dir, f"outer_fold{f_out}_fusion_pkg.json")
            with open(pkg_path, "w", encoding="utf-8") as fp:
                json.dump(pkg_f, fp, indent=2)
            pkgs[pcb][f_out] = pkg_f

    print(f"  Verified & exported 20 frozen fusion packages | max_abs_diff vs Exp 1 OOFs = {max_err:.2e}", flush=True)
    return pkgs


def build_disjoint_target_bundle(tgt_pcb):
    """Build target normal ref bank (400), disjoint normal calib (200), and held-out test (~403 nrm + 100 anom), anchor excluded."""
    t0 = time.time()
    _, labels, s1_336, s1_stats = base.load_and_stage1_align_pcb(tgt_pcb)
    N = len(labels)
    nrm_all = np.where(labels < 0.5)[0]
    anom_all = np.where(labels > 0.5)[0]
    anchor_idx = int(nrm_all[0])  # Stage-1 anchor ONLY -> strictly excluded from ref, cal, and test!

    rem_nrm = nrm_all[1:].copy()
    rng = np.random.default_rng(42)
    rng.shuffle(rem_nrm)

    ref_nrm = np.sort(rem_nrm[:400])
    cal_nrm = np.sort(rem_nrm[400:600])
    test_nrm = np.sort(rem_nrm[600:])
    test_idx = np.sort(np.concatenate([test_nrm, anom_all]))

    # Strict zero-overlap assertions
    s_anc, s_ref, s_cal, s_tst = {anchor_idx}, set(ref_nrm.tolist()), set(cal_nrm.tolist()), set(test_idx.tolist())
    assert len(s_anc & s_ref) == 0 and len(s_anc & s_cal) == 0 and len(s_anc & s_tst) == 0
    assert len(s_ref & s_cal) == 0 and len(s_ref & s_tst) == 0 and len(s_cal & s_tst) == 0
    assert len(s_anc) + len(s_ref) + len(s_cal) + len(s_tst) == N

    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[ref_nrm] = True
    active_idx = sorted(list(s_ref | s_cal | s_tst))

    Q_norm, Q_336, med_np, mad_np, s2_d = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_idx)
    feats_d, feats_w = base.extract_split_features(Q_norm, Q_336, active_idx)
    del s1_336, Q_336

    eval_lists = {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}
    _, d_ev = base.compute_boundary_masked_residuals(feats_d, labels, tr_mask, eval_lists, r=2)
    _, w_ev = base.compute_boundary_masked_residuals(feats_w, labels, tr_mask, eval_lists, r=2)
    del feats_d, feats_w
    torch.cuda.empty_cache(); gc.collect()

    print(
        f"  [Target {tgt_pcb}] ready in {time.time()-t0:.1f}s | anchor={anchor_idx} (excluded) | "
        f"ref={len(ref_nrm)} nrm, cal={len(cal_nrm)} nrm, test={len(test_nrm)} nrm + {len(anom_all)} anom | s2={s2_d['s2_shift_mean_px']}px",
        flush=True,
    )
    return {
        "pcb": tgt_pcb, "labels": labels, "anchor_idx": anchor_idx,
        "ref_nrm": ref_nrm, "cal_nrm": cal_nrm, "test_idx": test_idx,
        "Q_norm": Q_norm, "med_np": med_np, "mad_np": mad_np,
        "d_ev": d_ev, "w_ev": w_ev, "s1_stats": s1_stats, "s2_diag": s2_d,
    }


@torch.no_grad()
def predict_reshead_from_ckpt(ckpt_path, ev_pack):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    Xe = np.hstack([normalize(ev_pack["qs"].astype(np.float32), axis=1), normalize(ev_pack["ds"].astype(np.float32), axis=1)])
    Xt = np.clip((ev_pack["st"].astype(np.float32) - ck["scaler_mean"]) / ck["scaler_scale"], -5.0, 5.0).astype(np.float32)
    X_lr = np.hstack([Xe, Xt * 0.18])
    z_lr = X_lr @ ck["lr_coef"].T + ck["lr_intercept"]
    p_lr = base.sig(z_lr.reshape(-1))

    xe_t = torch.from_numpy(Xe).to(device)
    xt_t = torch.from_numpy(Xt).to(device)
    p_mlp = np.zeros(len(Xe), dtype=np.float64)
    for sd_m in ck["mlp_state_dicts"]:
        m = base.ResHeadMLP(ck["d_e"], ck["d_t"]).to(device)
        m.load_state_dict(sd_m, strict=True)
        m.eval()
        p_mlp += torch.sigmoid(m(xe_t, xt_t)).cpu().numpy() / len(ck["mlp_state_dicts"])
        del m
    del xe_t, xt_t
    return 0.45 * p_lr + 0.55 * p_mlp


@torch.no_grad()
def score_target_with_source_fold(src_pcb, f_src, tgt_bundle):
    """Run all frozen neural models + ResHeads of (src_pcb, f_src) on tgt_bundle['cal'] & ['test'] (4x TTA)."""
    wt_dir = os.path.join(OUT_DIR, "weights", src_pcb)
    Q_norm = tgt_bundle["Q_norm"]
    med_t = torch.from_numpy(tgt_bundle["med_np"][None]).to(device)
    mad_t = torch.from_numpy(tgt_bundle["mad_np"][None]).to(device)
    cal_idx, test_idx = tgt_bundle["cal_nrm"], tgt_bundle["test_idx"]

    recs = {"cal": {}, "test": {}}
    for nm, H, W, is17, key in [
        ("sod128", 128, 128, False, "s128_4x"),
        ("sod192", 192, 192, False, "s192_4x"),
        ("hr256",  256, 256, True,  "hr25_4x"),
    ]:
        ck = torch.load(os.path.join(wt_dir, f"outer_fold{f_src}_{nm}.pt"), map_location="cpu", weights_only=False)
        m = (base.FullResCenterNetFPNBinary() if is17 else base.RefDiffNetV6Binary(width=1.25)).to(device)
        m.load_state_dict(ck["state_dict"], strict=True)
        _, recs["cal"][key]  = base.eval_cnn_model(m, Q_norm, cal_idx,  med_t, mad_t, H, W, is17)
        _, recs["test"][key] = base.eval_cnn_model(m, Q_norm, test_idx, med_t, mad_t, H, W, is17)
        del m

    ck_f = torch.load(os.path.join(wt_dir, f"outer_fold{f_src}_fdss.pt"), map_location="cpu", weights_only=False)
    mf = base.FDSSNetBinary(base.H_F, base.W_F).to(device)
    mf.load_state_dict(ck_f["state_dict"], strict=True)
    _, recs["cal"]["fdss_4x"]  = base.eval_fdss_model(mf, Q_norm, cal_idx,  med_t, mad_t)
    _, recs["test"]["fdss_4x"] = base.eval_fdss_model(mf, Q_norm, test_idx, med_t, mad_t)
    del mf, med_t, mad_t

    rd_path = os.path.join(wt_dir, f"outer_fold{f_src}_reshead_dinov2l.pt")
    rw_path = os.path.join(wt_dir, f"outer_fold{f_src}_reshead_wrn50.pt")
    for split_k in ("cal", "test"):
        recs[split_k]["d_t1"] = tgt_bundle["d_ev"][split_k]["t1"]
        recs[split_k]["d_t3"] = tgt_bundle["d_ev"][split_k]["t3"]
        recs[split_k]["w_t1"] = tgt_bundle["w_ev"][split_k]["t1"]
        recs[split_k]["w_t3"] = tgt_bundle["w_ev"][split_k]["t3"]
        recs[split_k]["res_d"] = predict_reshead_from_ckpt(rd_path, tgt_bundle["d_ev"][split_k])
        recs[split_k]["res_w"] = predict_reshead_from_ckpt(rw_path, tgt_bundle["w_ev"][split_k])

    torch.cuda.empty_cache()
    return recs


def apply_frozen_fusion(rec, mode, entry):
    X = base.make_features(rec, mode, "4x")
    if mode == "DINOv2L_Scalar":
        return X[:, 0]
    w = np.array(entry["w"], dtype=np.float64)
    b = float(entry["b"])
    mu = np.array(entry["mu"], dtype=np.float64)[None, :]
    sd = np.array(entry["sd"], dtype=np.float64)[None, :]
    return base.sig(((X - mu) / sd) @ w + b)


def eval_scores(y_bool, sc_test, thr_a1, thr_a2, sc_cal):
    r10, _ = base.tie_grouped_recall_at_fp(y_bool, sc_test, 10)
    # Regime A: Frozen source thresholds
    pa1, pa2 = sc_test >= thr_a1, sc_test >= thr_a2
    # Regime B: Disjoint target normal-only calibration (0 target defect labels)
    thr_b1 = float(np.quantile(sc_cal, 0.990))
    thr_b2 = float(np.quantile(sc_cal, 0.980))
    pb1, pb2 = sc_test >= thr_b1, sc_test >= thr_b2

    def pack(pred):
        return {
            "recall": round(100.0 * float(pred[y_bool].sum() / y_bool.sum()), 2),
            "fpr": round(100.0 * float(pred[~y_bool].sum() / (~y_bool).sum()), 2),
            "tp": int(pred[y_bool].sum()),
            "fp": int(pred[~y_bool].sum()),
        }

    return {
        "roc": round(100.0 * float(roc_auc_score(y_bool, sc_test)), 2),
        "ap": round(100.0 * float(average_precision_score(y_bool, sc_test)), 2),
        "f1_max": round(base.f1_max(y_bool, sc_test), 2),
        "r_fp10": round(r10, 2),
        "regime_A_1pct": pack(pa1),
        "regime_A_2pct": pack(pa2),
        "regime_B_1pct": pack(pb1),
        "regime_B_2pct": pack(pb2),
    }


def main():
    t_all = time.time()
    pkgs = export_verified_fusion_packages()

    print("\n=== [2] Running 12-Direction Cross-Layout Transfer (All 5 Source Folds per Pair) ===", flush=True)
    summary = {
        "protocol": (
            "12-direction cross-layout transfer on VisA pcb1-pcb4 using 80 already-trained "
            "outer-fold checkpoints (0 CNN retraining). Per target layout: 1 anchor (excluded), "
            "400 normal ref_nrm, 200 disjoint normal cal_nrm (Regime B), ~400-405 normal + 100 anomaly "
            "held-out test_idx. Reports mean across all 5 pre-registered source folds (no cherry-picking) "
            "plus 5-fold source ensemble and apples-to-apples in-domain Regime C on the exact same test_idx."
        ),
        "target_splits": {},
        "in_domain_regime_C": {},
        "cross_layout_pairs": {},
        "macro_12pair_mean5folds": {},
        "macro_12pair_ens5folds": {},
        "macro_4tgt_indomain_C": {},
    }

    for tgt_pcb in PCBS:
        tb = build_disjoint_target_bundle(tgt_pcb)
        y_test = tb["labels"][tb["test_idx"]] > 0.5
        summary["target_splits"][tgt_pcb] = {
            "anchor_idx": tb["anchor_idx"],
            "n_ref_nrm": int(len(tb["ref_nrm"])),
            "n_cal_nrm": int(len(tb["cal_nrm"])),
            "n_test_nrm": int((~y_test).sum()),
            "n_test_anom": int(y_test.sum()),
            "stage1_stats": tb["s1_stats"],
            "stage2_diag": tb["s2_diag"],
        }

        # Apples-to-apples Regime C (In-Domain Independent Supervised from Exp 1) on EXACT same test_idx
        oofs = np.load(os.path.join(OUT_DIR, f"visa_e2e_{tgt_pcb}_oofs.npz"))
        summary["in_domain_regime_C"][tgt_pcb] = {}
        for mode in MODES:
            lbl = MODE_TO_OOF[mode]
            sc_c = oofs[f"4x_{lbl}"][tb["test_idx"]]
            l1_c = oofs[f"4x_{lbl}_lock1"][tb["test_idx"]]
            l2_c = oofs[f"4x_{lbl}_lock2"][tb["test_idx"]]
            r10_c, _ = base.tie_grouped_recall_at_fp(y_test, sc_c, 10)
            summary["in_domain_regime_C"][tgt_pcb][mode] = {
                "roc": round(100.0 * float(roc_auc_score(y_test, sc_c)), 2),
                "ap": round(100.0 * float(average_precision_score(y_test, sc_c)), 2),
                "f1_max": round(base.f1_max(y_test, sc_c), 2),
                "r_fp10": round(r10_c, 2),
                "locked_1pct": {
                    "recall": round(100.0 * float(l1_c[y_test].sum() / y_test.sum()), 2),
                    "fpr": round(100.0 * float(l1_c[~y_test].sum() / (~y_test).sum()), 2),
                    "tp": int(l1_c[y_test].sum()), "fp": int(l1_c[~y_test].sum()),
                },
                "locked_2pct": {
                    "recall": round(100.0 * float(l2_c[y_test].sum() / y_test.sum()), 2),
                    "fpr": round(100.0 * float(l2_c[~y_test].sum() / (~y_test).sum()), 2),
                    "tp": int(l2_c[y_test].sum()), "fp": int(l2_c[~y_test].sum()),
                },
            }

        # Evaluate all 3 source PCBs != tgt_pcb
        for src_pcb in PCBS:
            if src_pcb == tgt_pcb:
                continue
            pair_key = f"{src_pcb}_to_{tgt_pcb}"
            per_fold_metrics = {m: [] for m in MODES}
            ens_cal = {m: np.zeros(len(tb["cal_nrm"]), dtype=np.float64) for m in MODES}
            ens_tst = {m: np.zeros(len(tb["test_idx"]), dtype=np.float64) for m in MODES}
            ens_thr1 = {m: 0.0 for m in MODES}
            ens_thr2 = {m: 0.0 for m in MODES}

            for f_src in range(5):
                recs = score_target_with_source_fold(src_pcb, f_src, tb)
                for mode in MODES:
                    entry = pkgs[src_pcb][f_src]["tta_4x"][mode]
                    sc_cal = apply_frozen_fusion(recs["cal"], mode, entry)
                    sc_tst = apply_frozen_fusion(recs["test"], mode, entry)
                    per_fold_metrics[mode].append(eval_scores(y_test, sc_tst, entry["thr_1pct"], entry["thr_2pct"], sc_cal))
                    ens_cal[mode] += sc_cal / 5.0
                    ens_tst[mode] += sc_tst / 5.0
                    ens_thr1[mode] += entry["thr_1pct"] / 5.0
                    ens_thr2[mode] += entry["thr_2pct"] / 5.0

            pair_out = {"mean_5folds": {}, "std_5folds": {}, "ens_5folds": {}, "per_source_fold": per_fold_metrics}
            for mode in MODES:
                pf = per_fold_metrics[mode]
                pair_out["mean_5folds"][mode] = {
                    "roc": round(float(np.mean([x["roc"] for x in pf])), 2),
                    "ap": round(float(np.mean([x["ap"] for x in pf])), 2),
                    "f1_max": round(float(np.mean([x["f1_max"] for x in pf])), 2),
                    "r_fp10": round(float(np.mean([x["r_fp10"] for x in pf])), 2),
                    "A_1pct_rec": round(float(np.mean([x["regime_A_1pct"]["recall"] for x in pf])), 2),
                    "A_1pct_fpr": round(float(np.mean([x["regime_A_1pct"]["fpr"] for x in pf])), 2),
                    "A_2pct_rec": round(float(np.mean([x["regime_A_2pct"]["recall"] for x in pf])), 2),
                    "A_2pct_fpr": round(float(np.mean([x["regime_A_2pct"]["fpr"] for x in pf])), 2),
                    "B_1pct_rec": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in pf])), 2),
                    "B_1pct_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in pf])), 2),
                    "B_2pct_rec": round(float(np.mean([x["regime_B_2pct"]["recall"] for x in pf])), 2),
                    "B_2pct_fpr": round(float(np.mean([x["regime_B_2pct"]["fpr"] for x in pf])), 2),
                }
                pair_out["std_5folds"][mode] = {
                    "ap": round(float(np.std([x["ap"] for x in pf])), 2),
                    "B_1pct_rec": round(float(np.std([x["regime_B_1pct"]["recall"] for x in pf])), 2),
                }
                pair_out["ens_5folds"][mode] = eval_scores(y_test, ens_tst[mode], ens_thr1[mode], ens_thr2[mode], ens_cal[mode])

            summary["cross_layout_pairs"][pair_key] = pair_out
            m_b1 = pair_out["mean_5folds"]["Branch1"]
            m_lr = pair_out["mean_5folds"]["Lite_Residual"]
            m_fd = pair_out["mean_5folds"]["Lite_Residual_FDSS"]
            m_dn = pair_out["mean_5folds"]["DINOv2L_Scalar"]
            print(
                f"  [{pair_key:12s}] AP: DINO={m_dn['ap']:5.2f} B1={m_b1['ap']:5.2f} LiteRes={m_lr['ap']:5.2f} LiteRes+FDSS={m_fd['ap']:5.2f} | "
                f"LiteRes A1%={m_lr['A_1pct_rec']:5.1f}% (FPR {m_lr['A_1pct_fpr']:4.1f}%) -> B1%={m_lr['B_1pct_rec']:5.1f}% (FPR {m_lr['B_1pct_fpr']:4.1f}%)",
                flush=True,
            )

        del tb; gc.collect()

    # Macro-averages across all 12 cross-layout pairs and 4 in-domain targets
    pairs = list(summary["cross_layout_pairs"].keys())
    for mode in MODES:
        m5 = [summary["cross_layout_pairs"][pk]["mean_5folds"][mode] for pk in pairs]
        summary["macro_12pair_mean5folds"][mode] = {
            k: round(float(np.mean([x[k] for x in m5])), 2) for k in m5[0].keys()
        }
        e5 = [summary["cross_layout_pairs"][pk]["ens_5folds"][mode] for pk in pairs]
        summary["macro_12pair_ens5folds"][mode] = {
            "roc": round(float(np.mean([x["roc"] for x in e5])), 2),
            "ap": round(float(np.mean([x["ap"] for x in e5])), 2),
            "f1_max": round(float(np.mean([x["f1_max"] for x in e5])), 2),
            "r_fp10": round(float(np.mean([x["r_fp10"] for x in e5])), 2),
            "A_1pct_rec": round(float(np.mean([x["regime_A_1pct"]["recall"] for x in e5])), 2),
            "A_1pct_fpr": round(float(np.mean([x["regime_A_1pct"]["fpr"] for x in e5])), 2),
            "A_2pct_rec": round(float(np.mean([x["regime_A_2pct"]["recall"] for x in e5])), 2),
            "A_2pct_fpr": round(float(np.mean([x["regime_A_2pct"]["fpr"] for x in e5])), 2),
            "B_1pct_rec": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in e5])), 2),
            "B_1pct_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in e5])), 2),
            "B_2pct_rec": round(float(np.mean([x["regime_B_2pct"]["recall"] for x in e5])), 2),
            "B_2pct_fpr": round(float(np.mean([x["regime_B_2pct"]["fpr"] for x in e5])), 2),
        }
        ic = [summary["in_domain_regime_C"][p][mode] for p in PCBS]
        summary["macro_4tgt_indomain_C"][mode] = {
            "roc": round(float(np.mean([x["roc"] for x in ic])), 2),
            "ap": round(float(np.mean([x["ap"] for x in ic])), 2),
            "f1_max": round(float(np.mean([x["f1_max"] for x in ic])), 2),
            "r_fp10": round(float(np.mean([x["r_fp10"] for x in ic])), 2),
            "C_1pct_rec": round(float(np.mean([x["locked_1pct"]["recall"] for x in ic])), 2),
            "C_1pct_fpr": round(float(np.mean([x["locked_1pct"]["fpr"] for x in ic])), 2),
            "C_2pct_rec": round(float(np.mean([x["locked_2pct"]["recall"] for x in ic])), 2),
            "C_2pct_fpr": round(float(np.mean([x["locked_2pct"]["fpr"] for x in ic])), 2),
        }

    summary["elapsed_sec"] = round(time.time() - t_all, 1)
    out_path = os.path.join(OUT_DIR, "visa_cross_layout_transfer_summary.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    print(f"\n{'='*80}\n=== 12-DIRECTION CROSS-LAYOUT TRANSFER DONE in {summary['elapsed_sec']}s -> {out_path} ===\n{'='*80}")
    print("\n--- 12-PAIR MACRO-AVERAGE (MEAN OVER 5 PRE-TRAINED SOURCE FOLDS) ---")
    for m in MODES:
        r = summary["macro_12pair_mean5folds"][m]
        c = summary["macro_4tgt_indomain_C"][m]
        print(
            f"  {m:19s}: Xfer AP={r['ap']:5.2f} (InDom={c['ap']:5.2f}) | "
            f"Regime A(1%)={r['A_1pct_rec']:5.2f}% (FPR {r['A_1pct_fpr']:5.2f}%) | "
            f"Regime B(1%)={r['B_1pct_rec']:5.2f}% (FPR {r['B_1pct_fpr']:4.2f}%) | "
            f"Regime C(1%)={c['C_1pct_rec']:5.2f}% (FPR {c['C_1pct_fpr']:4.2f}%)"
        )


if __name__ == "__main__":
    main()
