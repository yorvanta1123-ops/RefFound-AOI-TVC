# -*- coding: utf-8 -*-
"""
P1 Matched-400-Bank Controlled Transfer Decomposition on RTX A5000 (<2 GiB VRAM)
================================================================================
Separates reference-bank size/composition shift from supervised weight-transfer gap
on VisA pcb1-pcb4 using the EXACT SAME 4-way disjoint target bundles as
p0_unified_transfer_audit_a5000.json:
  - 1 excluded Stage-1 anchor
  - 400 target normal reference bank images (bank_400)
  - 200 disjoint unseen calibration normals (cal_200)
  - 400-405 disjoint unseen test normals + 100 anomalies (test_500)

Part A (Matched-400-Bank Target-Supervised OOF Evaluation, Ref. C-400):
  Evaluates the exact archived target-trained outer-fold checkpoints (weights/pcb{1..4})
  on bank_400, selecting per-sample out-of-fold predictions (f_out == fold_ids[idx]) for
  every test and calibration image (each image is unseen by the fold model that scores it,
  though other folds' training splits saw other subsets of cal_200/test_nrm).
  Compares Ref. C, matched-bank Ref. C-400, and frozen cross-layout transfer on the same
  400-image inference reference bank.

Part B (Strictly bank_400-Trained Standalone Verifier Control, Ref. C-400-Train):
  Trains fresh 5-fold ResHead_DINOv2L (Q+D+S) strictly using ONLY bank_400 normals
  (400 images, self-match masked) + 80 training anomalies per fold (zero exposure to
  cal_200 or test_nrm in ANY fold). Every test and calibration image (both normal and
  anomalous) is scored uniformly by its pre-assigned single outer-fold model
  (f_out == fold_ids[idx]), with zero label-dependent aggregation.
"""
import os, sys, gc, csv, json, time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")

VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (SCRIPT_DIR, VISA_E2E_OUT):
    if p and p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
import exp_unified_cross_transfer_a5000 as uni
import exp_p0_unified_transfer_audit_a5000 as p0
import exp_p2_final_controls_a5000 as p2c

device = base.device
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
MODES = [
    "DINOv2L_Scalar_t3",
    "Branch1",
    "Lite_Scalar",
    "Lite_Residual",
    "Lite_Residual_FDSS",
    "ResHead_DINOv2L_Only",
]
OUT_JSON = os.path.join(VISA_E2E_OUT, "p1_matched_bank_transfer_control_a5000.json")


@torch.no_grad()
def compute_self_masked_ref_chunked(feats_4d, ref_nrm, r=2, chunk_v=24):
    """Exact self-match-masked r=2 residuals for ref_nrm, chunked for <1.1 GiB VRAM."""
    _, C, H, W = feats_4d.shape
    HW = H * W
    M = len(ref_nrm)
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W
    r_hwmc = feats_4d[ref_nrm].permute(2, 3, 0, 1).reshape(HW, M, C).contiguous().to(device)

    qs_all = np.zeros((M, C), dtype=np.float16)
    ds_all = np.zeros((M, C), dtype=np.float16)
    st_all = np.zeros((M, 8), dtype=np.float32)

    for b0 in range(0, M, chunk_v):
        b1 = min(M, b0 + chunk_v)
        sub = ref_nrm[b0:b1]
        V = len(sub)
        q_gpu = feats_4d[sub].to(device)
        qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
        best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
        best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
        best_m = torch.zeros((HW, V), device=device, dtype=torch.long)
        best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)
        self_rows = torch.arange(V, device=device)
        self_cols = torch.arange(b0, b1, device=device)
        for si, (dy, dx) in enumerate(shifts):
            if dy == 0 and dx == 0:
                rf = r_hwmc
                bad_hw = None
            else:
                sy_i = (yy_all - dy).clamp(0, H - 1)
                sx_i = (xx_all - dx).clamp(0, W - 1)
                rf = r_hwmc[sy_i * W + sx_i]
                bad_hw = ((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)
            sims = torch.bmm(qf, rf.transpose(1, 2))
            sims[:, self_rows, self_cols] = -2.0
            if bad_hw is not None and bad_hw.any():
                sims[bad_hw] = -2.0
            ms, am = sims.max(dim=2)
            better = ms > best_sim
            best_sim = torch.where(better, ms, best_sim)
            best_m = torch.where(better, am, best_m)
            best_sh = torch.where(better, torch.full_like(am, si), best_sh)
            ts3 = torch.topk(sims, k=3, dim=2).values
            best_top3 = torch.topk(torch.cat([best_top3, ts3], dim=2), k=3, dim=2).values

        sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
        sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
        ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
        rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
        best_ref = r_hwmc[(ry * W + rx).reshape(-1), best_m.reshape(-1)].reshape(H, W, V, C).permute(2, 3, 0, 1)
        dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)

        delta = q_gpu.float() - best_ref.float()
        qf32 = q_gpu.float()
        inner = dist_top3[:, 1:-1, 1:-1].reshape(V, -1)
        s_sorted, _ = torch.sort(inner, dim=1)
        q95_idx = int(0.95 * (inner.shape[1] - 1))
        stats = torch.stack([
            inner.max(dim=1).values,
            s_sorted[:, -3:].mean(dim=1),
            s_sorted[:, -5:].mean(dim=1),
            s_sorted[:, -10:].mean(dim=1),
            inner.mean(dim=1),
            inner.std(dim=1),
            s_sorted[:, q95_idx],
            inner.max(dim=1).values - inner.mean(dim=1),
        ], dim=1)
        peak_flat = inner.argmax(dim=1)
        py = peak_flat // (W - 2) + 1
        px = peak_flat % (W - 2) + 1
        q_out = torch.empty((V, C), device=device, dtype=torch.float32)
        d_out = torch.empty((V, C), device=device, dtype=torch.float32)
        for vi in range(V):
            y0, y1 = max(0, int(py[vi]) - 1), min(H, int(py[vi]) + 2)
            x0, x1 = max(0, int(px[vi]) - 1), min(W, int(px[vi]) + 2)
            loc = dist_top3[vi, y0:y1, x0:x1].reshape(-1)
            wt = torch.softmax(loc * 8.0, dim=0)
            q_out[vi] = (qf32[vi, :, y0:y1, x0:x1].reshape(C, -1) * wt[None]).sum(dim=1)
            d_out[vi] = (delta[vi, :, y0:y1, x0:x1].reshape(C, -1) * wt[None]).sum(dim=1)
        qs_all[b0:b1] = q_out.half().cpu().numpy()
        ds_all[b0:b1] = d_out.half().cpu().numpy()
        st_all[b0:b1] = stats.cpu().numpy()
        del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref, dist_top3, delta, qf32, q_out, d_out, stats
    del r_hwmc
    torch.cuda.empty_cache()
    return (qs_all, ds_all, st_all)


def build_target_bundle_lowvram(tgt_pcb):
    """Exact same 4-way disjoint target bundle as p0_unified_transfer_audit_a5000, <1.3 GiB VRAM."""
    t0 = time.time()
    _, labels, s1_336, s1_stats = base.load_and_stage1_align_pcb(tgt_pcb)
    N = len(labels)
    nrm_all = np.where(labels < 0.5)[0]
    anom_all = np.where(labels > 0.5)[0]
    anchor_idx = int(nrm_all[0])

    rem_nrm = nrm_all[1:].copy()
    rng = np.random.default_rng(42)
    rng.shuffle(rem_nrm)

    ref_nrm = np.sort(rem_nrm[:400])
    cal_nrm = np.sort(rem_nrm[400:600])
    test_nrm = np.sort(rem_nrm[600:])
    test_idx = np.sort(np.concatenate([test_nrm, anom_all]))

    s_anc, s_ref, s_cal, s_tst = {anchor_idx}, set(ref_nrm.tolist()), set(cal_nrm.tolist()), set(test_idx.tolist())
    assert len(s_anc & s_ref) == 0 and len(s_anc & s_cal) == 0 and len(s_anc & s_tst) == 0
    assert len(s_ref & s_cal) == 0 and len(s_ref & s_tst) == 0 and len(s_cal & s_tst) == 0
    assert len(s_anc) + len(s_ref) + len(s_cal) + len(s_tst) == N

    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[ref_nrm] = True
    active_idx = sorted(list(s_ref | s_cal | s_tst))

    Q_norm, Q_336, med_np, mad_np, s2_d = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_idx)
    del s1_336; gc.collect()

    feats_d = p2c.extract_visa_dino_lowvram(Q_336, active_idx)
    del Q_336; torch.cuda.empty_cache(); gc.collect()

    eval_lists = {"cal": cal_nrm.tolist(), "test": test_idx.tolist(), "anom": anom_all.tolist()}
    d_ev, _ = uni.compute_eval_residuals_chunked(feats_d, ref_nrm, eval_lists, r=2, chunk_v=24)
    d_ref_tr = compute_self_masked_ref_chunked(feats_d, ref_nrm, r=2, chunk_v=24)
    del feats_d; torch.cuda.empty_cache(); gc.collect()

    feats_w = p2c.extract_wrn_only(Q_norm, active_idx)
    w_ev, _ = uni.compute_eval_residuals_chunked(feats_w, ref_nrm, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2, chunk_v=24)
    del feats_w; torch.cuda.empty_cache(); gc.collect()

    print(f"  [{tgt_pcb}] low-VRAM bundle built in {time.time()-t0:.1f}s | ref={len(ref_nrm)} cal={len(cal_nrm)} test={len(test_idx)}", flush=True)
    return {
        "pcb": tgt_pcb, "labels": labels, "anchor_idx": anchor_idx,
        "ref_nrm": ref_nrm, "cal_nrm": cal_nrm, "test_nrm": test_nrm,
        "anom_all": anom_all, "test_idx": test_idx,
        "Q_norm": Q_norm, "med_np": med_np, "mad_np": mad_np,
        "d_ev": d_ev, "w_ev": w_ev, "d_ref_tr": d_ref_tr,
        "s1_stats": s1_stats, "s2_diag": s2_d,
    }


def main():
    t0 = time.time()
    print("=== P1 MATCHED-400-BANK CONTROLLED TRANSFER DECOMPOSITION ===", flush=True)
    p0_audit = json.load(open(os.path.join(VISA_E2E_OUT, "p0_unified_transfer_audit_a5000.json")))

    visa_pkgs = {}
    for pcb in PCBS:
        visa_pkgs[pcb] = {}
        for f in range(5):
            with open(os.path.join(VISA_E2E_OUT, "weights", pcb, f"outer_fold{f}_fusion_pkg.json")) as fp:
                visa_pkgs[pcb][f] = json.load(fp)["tta_4x"]

    per_target = {}
    for tgt in PCBS:
        tb = build_target_bundle_lowvram(tgt)
        y_test = tb["labels"][tb["test_idx"]]
        oofs_t = np.load(os.path.join(VISA_E2E_OUT, f"visa_e2e_{tgt}_oofs.npz"))
        fold_ids = oofs_t["fold_ids"]

        # Verify exact d_t3 parity with p0_unified_transfer_audit_a5000.json
        dt3_ap = round(100.0 * float(average_precision_score(y_test, tb["d_ev"]["test"]["t3"])), 2)
        ref_dt3_ap = p0_audit["lot2_targets"][tgt]["DINOv2L_Scalar_t3"]["ens"]["ap"]
        assert abs(dt3_ap - ref_dt3_ap) <= 0.02, f"d_t3 mismatch on {tgt}: {dt3_ap} vs {ref_dt3_ap}"
        print(f"  [{tgt}] d_t3 matched-bank parity OK: {dt3_ap:.2f}% (ref {ref_dt3_ap:.2f}%)", flush=True)

        # ---- PART A: Strictly Out-of-Fold Matched-400-Bank Scoring of Archived Target Checkpoints ----
        oof_cal = {m: np.zeros(len(tb["cal_nrm"]), dtype=np.float64) for m in MODES}
        oof_tst = {m: np.zeros(len(tb["test_idx"]), dtype=np.float64) for m in MODES}
        cal_folds = fold_ids[tb["cal_nrm"]]
        tst_folds = fold_ids[tb["test_idx"]]

        for f_out in range(5):
            recs = xfer.score_target_with_source_fold(tgt, f_out, tb)
            pkg = visa_pkgs[tgt][f_out]
            m_cal = (cal_folds == f_out)
            m_tst = (tst_folds == f_out)
            for mode in MODES:
                if mode == "DINOv2L_Scalar_t3":
                    sc_c = recs["cal"]["d_t3"].astype(np.float64)
                    sc_t = recs["test"]["d_t3"].astype(np.float64)
                elif mode == "ResHead_DINOv2L_Only":
                    sc_c = recs["cal"]["res_d"].astype(np.float64)
                    sc_t = recs["test"]["res_d"].astype(np.float64)
                else:
                    pk = pkg[mode]
                    mu = np.array(pk["mu"], dtype=np.float64)
                    sd = np.array(pk["sd"], dtype=np.float64)
                    w  = np.array(pk["w"], dtype=np.float64)
                    b  = float(pk["b"])
                    Xc = (base.make_features(recs["cal"], mode, "4x") - mu) / sd
                    Xt = (base.make_features(recs["test"], mode, "4x") - mu) / sd
                    sc_c = base.sig(Xc @ w + b)
                    sc_t = base.sig(Xt @ w + b)
                oof_cal[mode][m_cal] = sc_c[m_cal]
                oof_tst[mode][m_tst] = sc_t[m_tst]

        # ---- PART B: Strictly bank_400-Trained 5-Fold Standalone ResHead_DINOv2L Control ----
        # Uses ONLY bank_400 normals (400, self-match masked) + 80 training anomalies/fold;
        # 0 exposure to cal_200 or test_nrm across ALL five folds.
        # Uniform label-independent scoring: EVERY calibration and test sample (normal or anomalous)
        # is scored identically by its pre-assigned single outer-fold model (fold_ids[idx]).
        anom_folds = fold_ids[tb["anom_all"]]
        tr_qs_ref, tr_ds_ref, tr_st_ref = tb["d_ref_tr"]
        an_ev  = tb["d_ev"]["anom"]
        b400_cal_oof = np.zeros(len(tb["cal_nrm"]), dtype=np.float64)
        b400_tst_oof = np.zeros(len(tb["test_idx"]), dtype=np.float64)
        b400_cal_hit = np.zeros(len(tb["cal_nrm"]), dtype=np.int32)
        b400_tst_hit = np.zeros(len(tb["test_idx"]), dtype=np.int32)
        per_fold_b400 = []

        for f_out in range(5):
            tr_an_mask = (anom_folds != f_out)
            tr_pack = (
                np.concatenate([tr_qs_ref, an_ev["qs"][tr_an_mask]], axis=0),
                np.concatenate([tr_ds_ref, an_ev["ds"][tr_an_mask]], axis=0),
                np.concatenate([tr_st_ref, an_ev["st"][tr_an_mask]], axis=0),
            )
            y_tr = np.concatenate([np.zeros(len(tr_qs_ref), dtype=np.float32), np.ones(int(tr_an_mask.sum()), dtype=np.float32)])
            ev_packs = {"cal": tb["d_ev"]["cal"], "test": tb["d_ev"]["test"]}
            preds = base.fit_predict_residual_head(tr_pack, y_tr, ev_packs, seeds=(101, 202, 303), epochs=34)
            m_cal = (cal_folds == f_out)
            m_tst = (tst_folds == f_out)
            b400_cal_oof[m_cal] = preds["cal"].astype(np.float64)[m_cal]
            b400_tst_oof[m_tst] = preds["test"].astype(np.float64)[m_tst]
            b400_cal_hit[m_cal] += 1
            b400_tst_hit[m_tst] += 1
            # Also record this single outer fold's evaluation on its own held-out test fold (using full cal_200 scored by this fold)
            ev_f = uni.eval_scores(y_test[m_tst], preds["cal"].astype(np.float64), preds["test"].astype(np.float64)[m_tst])
            per_fold_b400.append(ev_f)

        assert np.all(b400_cal_hit == 1) and np.all(b400_tst_hit == 1), "Non-uniform fold assignment in Part B"
        ev_b400_train = uni.eval_scores(y_test, b400_cal_oof, b400_tst_oof)
        ev_b400_train["scoring_rule"] = "uniform_single_fold_oof_all_samples_label_independent"
        ev_b400_train["per_fold_mean_ap"] = round(float(np.mean([e["ap"] for e in per_fold_b400])), 2)
        ev_b400_train["per_fold_mean_rec1"] = round(float(np.mean([e["regime_B_1pct"]["recall"] for e in per_fold_b400])), 2)
        ev_b400_train["per_fold_mean_fpr1"] = round(float(np.mean([e["regime_B_1pct"]["fpr"] for e in per_fold_b400])), 2)

        # Assemble per-mode comparison + paired bootstrap (Ref. C vs Ref. C-400)
        res_tgt = {"RefC_orig_800bank": {}, "RefC_matched_400bank": {}, "bank_shift_boot": {}, "v2v_frozen_ens_mean": {}, "l2v_frozen_ens": {}}
        for mode in MODES:
            ev_m400 = uni.eval_scores(y_test, oof_cal[mode], oof_tst[mode])
            res_tgt["RefC_matched_400bank"][mode] = ev_m400
            if mode in p0_audit["regime_C_oof_reference"][tgt]:
                res_tgt["RefC_orig_800bank"][mode] = p0_audit["regime_C_oof_reference"][tgt][mode]
                oof_k = p0.MODE_TO_VISA_OOF.get(mode)
                if oof_k and oof_k in oofs_t:
                    sc_orig = oofs_t[oof_k][tb["test_idx"]].astype(np.float64)
                    res_tgt["bank_shift_boot"][mode] = p0.paired_bootstrap_ap(y_test, oof_tst[mode], sc_orig, n_boot=2000, seed=42)
            # Average frozen VisA->VisA 3-source ensemble AP & Reg B 1% recall onto this target
            src_aps = [p0_audit["visa_pairs"][f"{s}_to_{tgt}"][mode]["ens"]["ap"] for s in PCBS if s != tgt]
            src_rec = [p0_audit["visa_pairs"][f"{s}_to_{tgt}"][mode]["ens"]["regime_B_1pct"]["recall"] for s in PCBS if s != tgt]
            src_fpr = [p0_audit["visa_pairs"][f"{s}_to_{tgt}"][mode]["ens"]["regime_B_1pct"]["fpr"] for s in PCBS if s != tgt]
            res_tgt["v2v_frozen_ens_mean"][mode] = {
                "ap": round(float(np.mean(src_aps)), 2),
                "regB_1pct_rec": round(float(np.mean(src_rec)), 2),
                "regB_1pct_fpr": round(float(np.mean(src_fpr)), 2),
            }
            res_tgt["l2v_frozen_ens"][mode] = {
                "ap": p0_audit["lot2_targets"][tgt][mode]["ens"]["ap"],
                "regB_1pct_rec": p0_audit["lot2_targets"][tgt][mode]["ens"]["regime_B_1pct"]["recall"],
                "regB_1pct_fpr": p0_audit["lot2_targets"][tgt][mode]["ens"]["regime_B_1pct"]["fpr"],
            }

        res_tgt["RefC_strict_400bank_trained_ResD"] = ev_b400_train
        per_target[tgt] = res_tgt
        print(
            f"  [{tgt}] Lite-Residual: OrigRefC={res_tgt['RefC_orig_800bank']['Lite_Residual']['ap']:.2f}% -> "
            f"Matched400={res_tgt['RefC_matched_400bank']['Lite_Residual']['ap']:.2f}% (Rec1%={res_tgt['RefC_matched_400bank']['Lite_Residual']['regime_B_1pct']['recall']:.1f}%) | "
            f"V->V={res_tgt['v2v_frozen_ens_mean']['Lite_Residual']['ap']:.2f}% | L2->V={res_tgt['l2v_frozen_ens']['Lite_Residual']['ap']:.2f}% | "
            f"ResD_400Inf={res_tgt['RefC_matched_400bank']['ResHead_DINOv2L_Only']['ap']:.2f}% vs ResD_400Train={ev_b400_train['ap']:.2f}%",
            flush=True,
        )
        del tb; torch.cuda.empty_cache(); gc.collect()

    # Macro summary across all 4 VisA targets (standard decimal half-up rounding; FPR/recall from exact raw counts)
    from decimal import Decimal, ROUND_HALF_UP
    N_NEG = {"pcb1": 403, "pcb2": 400, "pcb3": 405, "pcb4": 404}
    N_POS = 100
    def r2(val):
        return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    def exact_rate(num, den):
        return Decimal(100) * Decimal(int(num)) / Decimal(int(den))

    macro = {}
    for mode in MODES:
        m_c400_ap  = sum(Decimal(str(per_target[t]["RefC_matched_400bank"][mode]["ap"])) for t in PCBS) / Decimal(4)
        m_c400_rec = sum(exact_rate(per_target[t]["RefC_matched_400bank"][mode]["regime_B_1pct"]["tp"], N_POS) for t in PCBS) / Decimal(4)
        m_c400_fpr = sum(exact_rate(per_target[t]["RefC_matched_400bank"][mode]["regime_B_1pct"]["fp"], N_NEG[t]) for t in PCBS) / Decimal(4)
        m_v2v_ap   = sum(Decimal(str(per_target[t]["v2v_frozen_ens_mean"][mode]["ap"])) for t in PCBS) / Decimal(4)
        m_l2v_ap   = sum(Decimal(str(per_target[t]["l2v_frozen_ens"][mode]["ap"])) for t in PCBS) / Decimal(4)
        entry = {
            "RefC_matched_400bank_ap": r2(m_c400_ap),
            "RefC_matched_400bank_rec1": r2(m_c400_rec),
            "RefC_matched_400bank_fpr1": r2(m_c400_fpr),
            "v2v_frozen_ens_ap": r2(m_v2v_ap),
            "l2v_frozen_ens_ap": r2(m_l2v_ap),
            "matched_bank_gap_v2v_pp": r2(m_v2v_ap - m_c400_ap),
            "matched_bank_gap_l2v_pp": r2(m_l2v_ap - m_c400_ap),
        }
        if all(mode in per_target[t]["RefC_orig_800bank"] for t in PCBS):
            m_orig_ap = sum(Decimal(str(per_target[t]["RefC_orig_800bank"][mode]["ap"])) for t in PCBS) / Decimal(4)
            entry["RefC_orig_800bank_ap"] = r2(m_orig_ap)
            entry["bank_shift_pp"] = r2(m_c400_ap - m_orig_ap)
            entry["total_gap_v2v_pp"] = r2(m_v2v_ap - m_orig_ap)
            entry["total_gap_l2v_pp"] = r2(m_l2v_ap - m_orig_ap)
        macro[mode] = entry

    b_ap = sum(Decimal(str(per_target[t]["RefC_strict_400bank_trained_ResD"]["ap"])) for t in PCBS) / Decimal(4)
    v_resd_ap = sum(Decimal(str(per_target[t]["v2v_frozen_ens_mean"]["ResHead_DINOv2L_Only"]["ap"])) for t in PCBS) / Decimal(4)
    l_resd_ap = sum(Decimal(str(per_target[t]["l2v_frozen_ens"]["ResHead_DINOv2L_Only"]["ap"])) for t in PCBS) / Decimal(4)
    macro["RefC_strict_400bank_trained_ResD"] = {
        "scoring_rule": "uniform_single_fold_oof_all_samples_label_independent",
        "ap": r2(b_ap),
        "rec1": r2(sum(exact_rate(per_target[t]["RefC_strict_400bank_trained_ResD"]["regime_B_1pct"]["tp"], N_POS) for t in PCBS) / Decimal(4)),
        "fpr1": r2(sum(exact_rate(per_target[t]["RefC_strict_400bank_trained_ResD"]["regime_B_1pct"]["fp"], N_NEG[t]) for t in PCBS) / Decimal(4)),
        "matched_bank_gap_v2v_pp": r2(v_resd_ap - b_ap),
        "matched_bank_gap_l2v_pp": r2(l_resd_ap - b_ap),
        "per_fold_mean_ap": r2(sum(Decimal(str(per_target[t]["RefC_strict_400bank_trained_ResD"]["per_fold_mean_ap"])) for t in PCBS) / Decimal(4)),
        "per_fold_mean_rec1": r2(sum(Decimal(str(per_target[t]["RefC_strict_400bank_trained_ResD"]["per_fold_mean_rec1"])) for t in PCBS) / Decimal(4)),
        "per_fold_mean_fpr1": r2(sum(Decimal(str(per_target[t]["RefC_strict_400bank_trained_ResD"]["per_fold_mean_fpr1"])) for t in PCBS) / Decimal(4)),
    }

    out = {
        "protocol": "Matched-400-Bank Target-Supervised vs. Frozen-Transfer Controlled Decomposition (VisA pcb1-pcb4)",
        "elapsed_sec": round(time.time() - t0, 1),
        "per_target": per_target,
        "macro_4pcb": macro,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== DONE in {out['elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == "__main__":
    main()
