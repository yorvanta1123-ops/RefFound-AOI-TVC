# -*- coding: utf-8 -*-
"""Recompute exact macro-averaged Regime B 5-fold ensemble FPRs and recalls
directly from raw per-direction counts (fp / n_neg, tp / n_pos) in
p0_unified_transfer_audit_a5000.json for Main Tables 7(a) and 8(a), and
harmonize all Table S8h macro APs, shifts, and gaps in
p1_matched_bank_transfer_control_a5000.json using standard decimal half-up
rounding (Decimal ROUND_HALF_UP) from the archived per-layout APs."""
import json
import os
from decimal import Decimal, ROUND_HALF_UP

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
S8H_MODES = [
    "DINOv2L_Scalar_t3",
    "Branch1",
    "Lite_Scalar",
    "Lite_Residual",
    "Lite_Residual_FDSS",
    "ResHead_DINOv2L_Only",
]


def r2(dec_val):
    return float(dec_val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def exact_rate(num, den):
    return Decimal(100) * Decimal(int(num)) / Decimal(int(den))


def main():
    p0 = json.load(open(P0_PATH, encoding="utf-8"))
    s8h = json.load(open(S8H_PATH, encoding="utf-8"))

    # 1. Main Table 7(a): exact 12-direction VisA->VisA Regime B ensemble recall & FPR
    v2v = {}
    for m in MODES:
        fpr1, rec1, fpr2, rec2 = [], [], [], []
        for s in PCBS:
            for t in PCBS:
                if s == t:
                    continue
                ent = p0["visa_pairs"][f"{s}_to_{t}"][m]["ens"]
                b1, b2 = ent["regime_B_1pct"], ent["regime_B_2pct"]
                fpr1.append(exact_rate(b1["fp"], N_NEG[t]))
                rec1.append(exact_rate(b1["tp"], N_POS))
                fpr2.append(exact_rate(b2["fp"], N_NEG[t]))
                rec2.append(exact_rate(b2["tp"], N_POS))
        m_fpr1 = sum(fpr1) / Decimal(len(fpr1))
        m_rec1 = sum(rec1) / Decimal(len(rec1))
        m_fpr2 = sum(fpr2) / Decimal(len(fpr2))
        m_rec2 = sum(rec2) / Decimal(len(rec2))
        v2v[m] = {
            "ens_regB_1pct_rec_exact": r2(m_rec1),
            "ens_regB_1pct_fpr_exact": r2(m_fpr1),
            "ens_regB_1pct_fpr_unrounded": float(m_fpr1.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)),
            "ens_regB_2pct_rec_exact": r2(m_rec2),
            "ens_regB_2pct_fpr_exact": r2(m_fpr2),
            "ens_regB_2pct_fpr_unrounded": float(m_fpr2.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)),
        }

    # 2. Main Table 8(a): exact 4-layout Lot-II->VisA Regime B ensemble recall & FPR
    l2v = {}
    for m in MODES:
        fpr1, rec1, fpr2, rec2 = [], [], [], []
        for t in PCBS:
            ent = p0["lot2_targets"][t][m]["ens"]
            b1, b2 = ent["regime_B_1pct"], ent["regime_B_2pct"]
            fpr1.append(exact_rate(b1["fp"], N_NEG[t]))
            rec1.append(exact_rate(b1["tp"], N_POS))
            fpr2.append(exact_rate(b2["fp"], N_NEG[t]))
            rec2.append(exact_rate(b2["tp"], N_POS))
        m_fpr1 = sum(fpr1) / Decimal(len(fpr1))
        m_rec1 = sum(rec1) / Decimal(len(rec1))
        m_fpr2 = sum(fpr2) / Decimal(len(fpr2))
        m_rec2 = sum(rec2) / Decimal(len(rec2))
        l2v[m] = {
            "ens_regB_1pct_rec_exact": r2(m_rec1),
            "ens_regB_1pct_fpr_exact": r2(m_fpr1),
            "ens_regB_1pct_fpr_unrounded": float(m_fpr1.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)),
            "ens_regB_2pct_rec_exact": r2(m_rec2),
            "ens_regB_2pct_fpr_exact": r2(m_fpr2),
            "ens_regB_2pct_fpr_unrounded": float(m_fpr2.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)),
        }

    # 3. Harmonize ALL Table S8h macro_4pcb rows with exact Decimal ROUND_HALF_UP
    #    (FPRs and recalls computed from raw per-layout fp / N_NEG[t] and tp / N_POS counts)
    pt = s8h["per_target"]
    macro_new = {}
    for m in S8H_MODES:
        m_c400 = sum(Decimal(str(pt[t]["RefC_matched_400bank"][m]["ap"])) for t in PCBS) / Decimal(4)
        m_rec1 = sum(exact_rate(pt[t]["RefC_matched_400bank"][m]["regime_B_1pct"]["tp"], N_POS) for t in PCBS) / Decimal(4)
        m_fpr1 = sum(exact_rate(pt[t]["RefC_matched_400bank"][m]["regime_B_1pct"]["fp"], N_NEG[t]) for t in PCBS) / Decimal(4)
        m_v2v  = sum(Decimal(str(pt[t]["v2v_frozen_ens_mean"][m]["ap"])) for t in PCBS) / Decimal(4)
        m_l2v  = sum(Decimal(str(pt[t]["l2v_frozen_ens"][m]["ap"])) for t in PCBS) / Decimal(4)
        ent = {
            "RefC_matched_400bank_ap": r2(m_c400),
            "RefC_matched_400bank_rec1": r2(m_rec1),
            "RefC_matched_400bank_fpr1": r2(m_fpr1),
            "v2v_frozen_ens_ap": r2(m_v2v),
            "l2v_frozen_ens_ap": r2(m_l2v),
            "matched_bank_gap_v2v_pp": r2(m_v2v - m_c400),
            "matched_bank_gap_l2v_pp": r2(m_l2v - m_c400),
        }
        if all(m in pt[t]["RefC_orig_800bank"] for t in PCBS):
            m_orig = sum(Decimal(str(pt[t]["RefC_orig_800bank"][m]["ap"])) for t in PCBS) / Decimal(4)
            ent["RefC_orig_800bank_ap"] = r2(m_orig)
            ent["bank_shift_pp"] = r2(m_c400 - m_orig)
            ent["total_gap_v2v_pp"] = r2(m_v2v - m_orig)
            ent["total_gap_l2v_pp"] = r2(m_l2v - m_orig)
        macro_new[m] = ent

    b_ap = sum(Decimal(str(pt[t]["RefC_strict_400bank_trained_ResD"]["ap"])) for t in PCBS) / Decimal(4)
    v_resd = sum(Decimal(str(pt[t]["v2v_frozen_ens_mean"]["ResHead_DINOv2L_Only"]["ap"])) for t in PCBS) / Decimal(4)
    l_resd = sum(Decimal(str(pt[t]["l2v_frozen_ens"]["ResHead_DINOv2L_Only"]["ap"])) for t in PCBS) / Decimal(4)
    macro_new["RefC_strict_400bank_trained_ResD"] = {
        "scoring_rule": "uniform_single_fold_oof_all_samples_label_independent",
        "ap": r2(b_ap),
        "rec1": r2(sum(exact_rate(pt[t]["RefC_strict_400bank_trained_ResD"]["regime_B_1pct"]["tp"], N_POS) for t in PCBS) / Decimal(4)),
        "fpr1": r2(sum(exact_rate(pt[t]["RefC_strict_400bank_trained_ResD"]["regime_B_1pct"]["fp"], N_NEG[t]) for t in PCBS) / Decimal(4)),
        "matched_bank_gap_v2v_pp": r2(v_resd - b_ap),
        "matched_bank_gap_l2v_pp": r2(l_resd - b_ap),
        "per_fold_mean_ap": r2(sum(Decimal(str(pt[t]["RefC_strict_400bank_trained_ResD"]["per_fold_mean_ap"])) for t in PCBS) / Decimal(4)),
        "per_fold_mean_rec1": r2(sum(Decimal(str(pt[t]["RefC_strict_400bank_trained_ResD"]["per_fold_mean_rec1"])) for t in PCBS) / Decimal(4)),
        "per_fold_mean_fpr1": r2(sum(Decimal(str(pt[t]["RefC_strict_400bank_trained_ResD"]["per_fold_mean_fpr1"])) for t in PCBS) / Decimal(4)),
    }

    s8h["rounding_rule"] = "Decimal ROUND_HALF_UP (FPR/recall from exact per-layout raw counts; macro AP/gaps from archived two-decimal per-layout APs)"
    s8h["macro_4pcb"] = macro_new
    with open(S8H_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(s8h, f, indent=2)

    out = {
        "scope": "Main Tables 7(a) & 8(a) Regime B 5-fold ensemble recalls/FPRs from raw per-direction counts, plus all Table S8h macro rows under Decimal ROUND_HALF_UP (Table 10 few-shot macro summaries are archived in p1_final_reviewer_controls_a5000.json).",
        "visa_to_visa_12dir_exact": v2v,
        "lot2_to_visa_4tgt_exact": l2v,
        "table_s8h_macro_round_half_up": macro_new,
    }
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)

    print("Updated", S8H_PATH, "and", OUT_PATH)
    for k, v in macro_new.items():
        print(f"  S8h {k:34s}: m400={v.get('RefC_matched_400bank_ap', v.get('ap'))} | gapV={v['matched_bank_gap_v2v_pp']} | gapL={v['matched_bank_gap_l2v_pp']}")


if __name__ == "__main__":
    main()
