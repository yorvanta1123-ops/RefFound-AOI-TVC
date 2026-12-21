# -*- coding: utf-8 -*-
"""Recompute exact unrounded macro-averaged FPRs and recalls directly from raw
per-layout counts (fp / n_neg, tp / n_pos) in p0_unified_transfer_audit_a5000.json,
eliminating 0.01 pp differences caused by averaging pre-rounded two-decimal JSON
summary fields. Also verifies Table S8h macro AP and gap arithmetic from
p1_matched_bank_transfer_control_a5000.json."""
import json
import os
import numpy as np

JSON_DIR = os.path.dirname(os.path.abspath(__file__))
P0_PATH = os.path.join(JSON_DIR, "p0_unified_transfer_audit_a5000.json")
S8H_PATH = os.path.join(JSON_DIR, "p1_matched_bank_transfer_control_a5000.json")
OUT_PATH = os.path.join(JSON_DIR, "p0_unified_transfer_exact_macro_summary.json")

PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
N_NEG = {"pcb1": 403, "pcb2": 400, "pcb3": 405, "pcb4": 404}
N_POS = 100
MODES = [
    "DINOv2L_Scalar_t3",
    "DINOv2L_Scalar_t1",
    "Branch1",
    "Lite_Scalar",
    "Lite_Residual",
    "Lite_Residual_FDSS",
    "ResHead_DINOv2L_Only",
]


def exact_rate(num, den):
    return 100.0 * float(num) / float(den)


def main():
    p0 = json.load(open(P0_PATH, encoding="utf-8"))
    s8h = json.load(open(S8H_PATH, encoding="utf-8"))

    # 1. Exact VisA->VisA 12-direction ensemble & fold macro FPR / recall from raw fp/tp counts
    v2v = {}
    for m in MODES:
        fpr1_ens, rec1_ens, fpr2_ens, rec2_ens = [], [], [], []
        for s in PCBS:
            for t in PCBS:
                if s == t:
                    continue
                ent = p0["visa_pairs"][f"{s}_to_{t}"][m]["ens"]
                b1 = ent["regime_B_1pct"]
                b2 = ent["regime_B_2pct"]
                fpr1_ens.append(exact_rate(b1["fp"], N_NEG[t]))
                rec1_ens.append(exact_rate(b1["tp"], N_POS))
                fpr2_ens.append(exact_rate(b2["fp"], N_NEG[t]))
                rec2_ens.append(exact_rate(b2["tp"], N_POS))
        v2v[m] = {
            "ens_regB_1pct_rec_exact": round(float(np.mean(rec1_ens)), 2),
            "ens_regB_1pct_fpr_exact": round(float(np.mean(fpr1_ens)), 2),
            "ens_regB_1pct_fpr_unrounded": round(float(np.mean(fpr1_ens)), 6),
            "ens_regB_2pct_rec_exact": round(float(np.mean(rec2_ens)), 2),
            "ens_regB_2pct_fpr_exact": round(float(np.mean(fpr2_ens)), 2),
            "ens_regB_2pct_fpr_unrounded": round(float(np.mean(fpr2_ens)), 6),
        }

    # 2. Exact Lot-II->VisA 4-layout ensemble macro FPR / recall from raw fp/tp counts
    l2v = {}
    for m in MODES:
        fpr1_ens, rec1_ens, fpr2_ens, rec2_ens = [], [], [], []
        for t in PCBS:
            ent = p0["lot2_targets"][t][m]["ens"]
            b1 = ent["regime_B_1pct"]
            b2 = ent["regime_B_2pct"]
            fpr1_ens.append(exact_rate(b1["fp"], N_NEG[t]))
            rec1_ens.append(exact_rate(b1["tp"], N_POS))
            fpr2_ens.append(exact_rate(b2["fp"], N_NEG[t]))
            rec2_ens.append(exact_rate(b2["tp"], N_POS))
        l2v[m] = {
            "ens_regB_1pct_rec_exact": round(float(np.mean(rec1_ens)), 2),
            "ens_regB_1pct_fpr_exact": round(float(np.mean(fpr1_ens)), 2),
            "ens_regB_1pct_fpr_unrounded": round(float(np.mean(fpr1_ens)), 6),
            "ens_regB_2pct_rec_exact": round(float(np.mean(rec2_ens)), 2),
            "ens_regB_2pct_fpr_exact": round(float(np.mean(fpr2_ens)), 2),
            "ens_regB_2pct_fpr_unrounded": round(float(np.mean(fpr2_ens)), 6),
        }

    # 3. Verify Table S8h Part B macro AP & matched-reference gaps from archived per-layout 2-dec APs
    b_aps = [s8h["per_target"][t]["RefC_strict_400bank_trained_ResD"]["ap"] for t in PCBS]
    v_aps = [s8h["per_target"][t]["v2v_frozen_ens_mean"]["ResHead_DINOv2L_Only"]["ap"] for t in PCBS]
    l_aps = [s8h["per_target"][t]["l2v_frozen_ens"]["ResHead_DINOv2L_Only"]["ap"] for t in PCBS]
    s8h_check = {
        "note": "Macro APs and gaps computed from archived 2-decimal per-layout APs in p1_matched_bank_transfer_control_a5000.json before final 2-decimal display rounding.",
        "strict_400bank_per_layout_ap": dict(zip(PCBS, b_aps)),
        "strict_400bank_macro_ap_exact": round(float(np.mean(b_aps)), 6),
        "strict_400bank_macro_ap_disp": round(float(np.mean(b_aps)), 2),
        "v2v_resd_macro_ap_exact": round(float(np.mean(v_aps)), 6),
        "l2v_resd_macro_ap_exact": round(float(np.mean(l_aps)), 6),
        "gap_v2v_exact": round(float(np.mean(v_aps) - np.mean(b_aps)), 6),
        "gap_v2v_disp": round(float(np.mean(v_aps) - np.mean(b_aps)), 2),
        "gap_l2v_exact": round(float(np.mean(l_aps) - np.mean(b_aps)), 6),
        "gap_l2v_disp": round(float(np.mean(l_aps) - np.mean(b_aps)), 2),
    }

    out = {
        "source": "p0_unified_transfer_audit_a5000.json & p1_matched_bank_transfer_control_a5000.json",
        "method": "Exact unweighted macro mean of raw per-layout counts (100 * fp / n_neg, 100 * tp / n_pos) prior to final two-decimal rounding.",
        "visa_to_visa_12dir_exact": v2v,
        "lot2_to_visa_4tgt_exact": l2v,
        "table_s8h_partB_arithmetic": s8h_check,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Wrote", OUT_PATH)
    for k in ("DINOv2L_Scalar_t3", "DINOv2L_Scalar_t1", "Branch1", "Lite_Residual", "Lite_Residual_FDSS"):
        print(f"  L2->V {k:20s}: 1% FPR={l2v[k]['ens_regB_1pct_fpr_exact']:.2f}% ({l2v[k]['ens_regB_1pct_fpr_unrounded']:.4f}) | 2% FPR={l2v[k]['ens_regB_2pct_fpr_exact']:.2f}% ({l2v[k]['ens_regB_2pct_fpr_unrounded']:.4f})")
    print(f"  Table S8h Part B: AP={s8h_check['strict_400bank_macro_ap_disp']:.2f}% ({s8h_check['strict_400bank_macro_ap_exact']}) | gap V->V={s8h_check['gap_v2v_disp']:.2f} ({s8h_check['gap_v2v_exact']}) | gap L2->V={s8h_check['gap_l2v_disp']:.2f} ({s8h_check['gap_l2v_exact']})")


if __name__ == "__main__":
    main()
