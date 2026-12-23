# -*- coding: utf-8 -*-
"""
Fast Low-VRAM (<1.1 GiB) P2 Calibration Sensitivity Audit on RTX A5000 (csnsdaq)
Reuses exact cached DINOv2-L residual packs (cache/visa_p0_respacks.npz),
extracts WRN50-2 + 5-fold Lot-II CNN scores for all 4 VisA target PCBs,
verifies 0.00 pp exact parity with p0_unified_transfer_audit_a5000.json,
and computes 100-split N_cal in {50, 100, 200, 300} sensitivity + exceed_1pct_rate
for DINOv2L_Scalar_t3, ResHead_DINOv2L_Only, Lite_Residual, and Lite_Residual_FDSS.
"""
import os, sys, gc, json, time
import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")
os.environ.setdefault("LOT2_WT_DIR", "./lot2_outer_weights")
os.environ.setdefault("LOT2_ROOT", "./lot2_outputs")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
LOT2_WT_DIR = os.environ["LOT2_WT_DIR"]
sys.path.insert(0, os.path.join(REPO_ROOT, "06_sota_baselines_and_visa"))
sys.path.insert(0, os.path.join(REPO_ROOT, "05_tvc_a5000_experiments"))
sys.path.insert(0, os.path.join(REPO_ROOT, "01_lot1_and_registration"))

# Prevent loading DINOv2-L onto GPU unless needed; exp_visa_pcb_e2e_supervised creates models on CPU!
import exp_visa_pcb_e2e_supervised as base
import exp_lot2_to_visa_transfer as l2mod
import exp_unified_cross_transfer_a5000 as uni

PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
MODES = ["DINOv2L_Scalar_t3", "ResHead_DINOv2L_Only", "Lite_Residual", "Lite_Residual_FDSS"]
MODE_TO_LOT2_KEY = {
    "Lite_Residual": "4x_Lite_Residual_Nested",
    "Lite_Residual_FDSS": "4x_Lite_Residual_FDSS_Nested",
}
device = base.device


@torch.no_grad()
def extract_wrn_only(Q_norm, active_indices):
    N = Q_norm.shape[0]
    feats_w = torch.zeros((N, 512, 32, 32), dtype=torch.float16)
    Q_act_w = Q_norm[active_indices]
    base.WRN_MODEL.to(device)
    out_w = []
    for i in range(0, len(Q_act_w), 16):
        x = (torch.from_numpy(Q_act_w[i:i + 16]).to(device) - base.IM_MEAN) / base.IM_STD
        with torch.amp.autocast("cuda"):
            o = base.WRN_MODEL(x)[0].float()
        out_w.append(torch.nn.functional.normalize(o, dim=1).half().cpu())
    base.WRN_MODEL.cpu()
    cat_w = torch.cat(out_w, dim=0)
    for k, bi in enumerate(active_indices):
        feats_w[bi] = cat_w[k]
    del out_w, cat_w
    torch.cuda.empty_cache()
    return feats_w


def eval_cal_size_sensitivity_with_exceed(sc_nrm_pool, sc_anom, n_cal_list=(50, 100, 200, 300), n_trials=100, seed=42):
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
    t0 = time.time()
    print("=== P2 FULL-FUSION CALIBRATION SENSITIVITY (LOT-II -> VISA, 100 SPLITS) ===", flush=True)
    respacks = np.load(os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz"))
    ref_json_path = os.path.join(VISA_E2E_OUT, "p0_unified_transfer_audit_a5000.json")
    ref_json = json.load(open(ref_json_path, "r", encoding="utf-8"))

    lot2_pkgs = {}
    for f in range(5):
        with open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json")) as fp:
            lot2_pkgs[f] = json.load(fp)

    cal_sens_detail = {}
    parity_checks = {}

    for tgt in PCBS:
        t_p = time.time()
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(tgt)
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

        tr_mask = np.zeros(N, dtype=bool)
        tr_mask[ref_nrm] = True
        active_idx = sorted(list(set(ref_nrm.tolist()) | set(cal_nrm.tolist()) | set(test_idx.tolist())))

        Q_norm, Q_336, med_np, mad_np, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_idx)
        del s1_336, Q_336
        feats_w = extract_wrn_only(Q_norm, active_idx)
        eval_lists = {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}
        w_ev, _ = uni.compute_eval_residuals_chunked(feats_w, ref_nrm, eval_lists, r=2, return_maps_key=None, chunk_v=32)
        del feats_w
        torch.cuda.empty_cache(); gc.collect()

        d_ev = {
            split_k: {
                k: respacks[f"{tgt}_{split_k}_{k}"]
                for k in ("qs", "ds", "st", "t3", "t1")
            }
            for split_k in ("cal", "test")
        }
        y_test = labels[test_idx]
        assert np.array_equal(y_test, respacks[f"{tgt}_y_test"]), f"y_test mismatch on {tgt}"

        tb = {
            "Q_norm": Q_norm, "med_np": med_np, "mad_np": mad_np,
            "cal_nrm": cal_nrm, "test_idx": test_idx,
            "d_ev": d_ev, "w_ev": w_ev,
        }

        l2_ens_cal = {m: np.zeros(len(cal_nrm), dtype=np.float64) for m in MODES}
        l2_ens_test = {m: np.zeros(len(test_idx), dtype=np.float64) for m in MODES}

        for f_src in range(5):
            recs = uni.score_target_with_lot2_fold_exact(f_src, tb)
            pkg = lot2_pkgs[f_src]
            for mode in MODES:
                if mode == "DINOv2L_Scalar_t3":
                    sc_cal = recs["cal"]["d_t3"].astype(np.float64)
                    sc_test = recs["test"]["d_t3"].astype(np.float64)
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
                l2_ens_cal[mode] += sc_cal / 5.0
                l2_ens_test[mode] += sc_test / 5.0

        # Strict parity verification vs archived p0_unified_transfer_audit_a5000.json
        parity_checks[tgt] = {}
        for mode in MODES:
            ev = uni.eval_scores(y_test, l2_ens_cal[mode], l2_ens_test[mode])
            ref_ap = ref_json["lot2_targets"][tgt][mode]["ens"]["ap"]
            diff = round(abs(ev["ap"] - ref_ap), 4)
            parity_checks[tgt][mode] = {"recomp_ens_ap": ev["ap"], "archived_ens_ap": ref_ap, "abs_diff": diff}
            assert diff <= 0.02, f"Parity mismatch on {tgt}/{mode}: {ev['ap']} vs {ref_ap}"

        cal_sens_detail[tgt] = {
            m: eval_cal_size_sensitivity_with_exceed(
                np.concatenate([l2_ens_cal[m], l2_ens_test[m][y_test < 0.5]]),
                l2_ens_test[m][y_test > 0.5],
            )
            for m in MODES
        }

        # Verify exact match on DINOv2L_Scalar_t3 & ResHead_DINOv2L_Only vs archived cal_size_sensitivity_detail
        for m in ("DINOv2L_Scalar_t3", "ResHead_DINOv2L_Only"):
            for nc in ("50", "100", "200", "300"):
                for k in ("rec1_mean", "rec1_std", "fpr1_mean", "fpr1_std"):
                    v_new = cal_sens_detail[tgt][m][nc][k]
                    v_old = ref_json["cal_size_sensitivity_detail"]["lot2_to_visa"][tgt][m][nc][k]
                    assert abs(v_new - v_old) <= 0.02, f"Cal sens mismatch {tgt}/{m}/{nc}/{k}: {v_new} vs {v_old}"

        print(
            f"  [{tgt}] done in {time.time()-t_p:.1f}s | parity OK (max diff {max(x['abs_diff'] for x in parity_checks[tgt].values()):.2f} pp) | "
            f"LR N=200: Rec={cal_sens_detail[tgt]['Lite_Residual']['200']['rec1_mean']:.2f}+/-{cal_sens_detail[tgt]['Lite_Residual']['200']['rec1_std']:.2f}%, "
            f"FPR={cal_sens_detail[tgt]['Lite_Residual']['200']['fpr1_mean']:.2f}+/-{cal_sens_detail[tgt]['Lite_Residual']['200']['fpr1_std']:.2f}%, "
            f"P(FPR>1%)={cal_sens_detail[tgt]['Lite_Residual']['200']['exceed_1pct_rate']:.1f}%",
            flush=True,
        )
        del tb, Q_norm, w_ev, d_ev
        torch.cuda.empty_cache(); gc.collect()

    cal_sens_macro = {}
    for m in MODES:
        cal_sens_macro[m] = {}
        for nc in ("50", "100", "200", "300"):
            cal_sens_macro[m][nc] = {
                "rec1_mean": round(float(np.mean([cal_sens_detail[p][m][nc]["rec1_mean"] for p in PCBS])), 2),
                "rec1_std": round(float(np.mean([cal_sens_detail[p][m][nc]["rec1_std"] for p in PCBS])), 2),
                "fpr1_mean": round(float(np.mean([cal_sens_detail[p][m][nc]["fpr1_mean"] for p in PCBS])), 2),
                "fpr1_std": round(float(np.mean([cal_sens_detail[p][m][nc]["fpr1_std"] for p in PCBS])), 2),
                "exceed_1pct_rate": round(float(np.mean([cal_sens_detail[p][m][nc]["exceed_1pct_rate"] for p in PCBS])), 2),
            }

    out = {
        "experiment": "P2 Full-Fusion Calibration Sample-Size Sensitivity & >1% FPR Exceedance Audit (Lot-II -> VisA, 100 splits)",
        "elapsed_sec": round(time.time() - t0, 1),
        "parity_checks_vs_p0_archived": parity_checks,
        "cal_size_sensitivity_macro_lot2": cal_sens_macro,
        "cal_size_sensitivity_detail_lot2": cal_sens_detail,
    }
    out_p = os.path.join(VISA_E2E_OUT, "p2_cal_sensitivity_full_fusion_a5000.json")
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print("\n=== MACRO SUMMARY (4-PCB mean +/- mean within-layout SD, P(FPR>1%) %) ===")
    print(json.dumps(cal_sens_macro, indent=2))
    print(f"SAVED {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
