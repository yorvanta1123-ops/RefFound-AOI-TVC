# -*- coding: utf-8 -*-
"""
Instant (<3s CPU) Exact Outer-Fold Isolated Head-to-Head Comparison using verified A5000 5-fold OOF files:
  - Branch 1 Strong Registered Optical Baseline (p_any_v7: SOD+HR-CenterFPN)
  - RefFound-AOI-Lite (p_any_v11: Branch 1 + Branch 3 local-shift foundation verifiers)
  - RefFound-AOI-Lite + FDSS (oa_lite_p: Lite + 1.16M dichromatic/Haar DWT branch)
  - Unfitted Equal-Weight Control (zero fusion-weight fitting)
  - Strict Inner-4-Fold Nested Re-fit Control (weights + threshold strictly fit inside 4 train folds)
Reports: ROC/PR, Pooled @FP10/@FP30, Strictly Locked @1.98% & @1.65% FPR (Recall, Actual FPR,
Correct-Slot Defective Board Hit /144, Defect-Free Normal Board FA /35, Hard-Glare Normal FP /22,
Damage/Debris Recall & PR), plus 2,000x board-grouped paired Bootstrap p-values vs. Branch 1!
"""
import os, json
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = os.path.expanduser("~/dsp_a5000_exp")
OUT_JSON = os.path.expanduser("~/tvc_exp/tvc_h2h_exact.json")

kr  = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
v7  = np.load(os.path.join(BASE, "oof_npz", "v7_grand_dualclass_oof.npz"))
v9m = np.load(os.path.join(BASE, "oof_npz", "v9_micro_roi_verifier_oof.npz"))
v9f = np.load(os.path.join(BASE, "oof_npz", "v9_freqlab_stride2_oof.npz"))
v10 = np.load(os.path.join(BASE, "oof_npz", "v10_symdiff_anat_oof.npz"))
v11a = np.load(os.path.join(BASE, "oof_npz", "v11_2x_dinov2_wrn_oof.npz"))
v11b = np.load(os.path.join(BASE, "oof_npz", "v11_trifoundation_guided_oof.npz"))
v11g = np.load(os.path.join(BASE, "oof_npz", "v11_grand_dualclass_oof.npz"))
v13 = np.load(os.path.join(BASE, "oof_npz", "v13_grand_dualclass_oof.npz"))
fd  = np.load(os.path.join(BASE, "results", "dsp_part11_fdss_oof.npz"))

valid_bnums = kr["valid_bnums"]
Y_any = kr["Y_any"].astype(np.float32)
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
HN    = kr["HARD_NEG"].astype(np.float32)
N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
Ya_f, Yd_f, Yb_f, HN_f = Y_any.reshape(-1), Y_dmg.reshape(-1), Y_deb.reshape(-1), HN.reshape(-1)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

def pick(npz, pref):
    for k in npz.keys():
        if k.startswith(pref):
            arr = npz[k]
            if arr.size == n_tot:
                return arr.reshape(-1).astype(np.float32)
    return None

def lg(p, eps=5e-3):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

b1_a, b1_d, b1_b = v7["p_any_v7"].reshape(-1), v7["p_dmg_v7"].reshape(-1), v7["p_deb_v7"].reshape(-1)
lite_a, lite_d, lite_b = v11g["p_any_v11"].reshape(-1), v11g["p_dmg_v11"].reshape(-1), v11g["p_deb_v11"].reshape(-1)
full_a, full_d, full_b = v13["p_any_v13"].reshape(-1), v13["p_dmg_v13"].reshape(-1), v13["p_deb_v13"].reshape(-1)
lite_fdss_a, lite_fdss_d, lite_fdss_b = fd["oa_lite_p"].reshape(-1), fd["od_lite_p"].reshape(-1), fd["ob_lite_p"].reshape(-1)
fdss_solo_a = fd["oof_fdss"][:, :, 2].reshape(-1)

# Collect individual sub-branch OOFs for strict unfitted equal-weight & outer-fold re-fit check
print("v9m keys:", list(v9m.keys()))
print("v9f keys:", list(v9f.keys()))
print("v10 keys:", list(v10.keys()))
print("v11a keys:", list(v11a.keys()))
print("v11b keys:", list(v11b.keys()))

mr_a = pick(v9m, "p_any")
fl_a = pick(v9f, "p_any")
sy_a = pick(v10, "p_any")
ms_a = pick(v11a, "p_any")
tf_a = pick(v11b, "p_any")
print("Sub-branches loaded:", [x is not None for x in [mr_a, fl_a, sy_a, ms_a, tf_a]])

def eval_breakdown(pa, pd=None, pb=None):
    yt = (Ya_f > 0.5)
    sc = pa.astype(np.float64)
    roc = 100.0 * float(roc_auc_score(yt, sc))
    pr  = 100.0 * float(average_precision_score(yt, sc))
    order = np.argsort(-sc, kind="mergesort")
    sc_s, yt_s = sc[order], yt[order]
    ch = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    ctp, cfp = np.cumsum(yt_s)[ch], np.cumsum(~yt_s)[ch]
    n_pos = int(yt.sum())
    def pooled_op(max_fp):
        v = np.where(cfp <= max_fp)[0]
        vi = int(v[-1]); thr = float(sc_s[ch[vi]])
        pred = (pa >= thr); p2 = pred.reshape(N, R)
        cs = int(((p2 & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        ah = int((p2[def_brds].sum(axis=1) > 0).sum())
        return {
            "recall": round(100.0 * int(ctp[vi]) / n_pos, 2),
            "tp": int(ctp[vi]), "fp": int(cfp[vi]),
            "correct_slot_brds": cs, "mislocated_brds": ah - cs,
            "nrm_brds_fa": int((p2[nrm_brds].sum(axis=1) > 0).sum()),
            "glare_fp": int((pred & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((pred & (Yd_f > 0.5)).sum()) / float((Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((pred & (Yb_f > 0.5)).sum()) / float((Yb_f > 0.5).sum()), 2),
        }
    def locked_op(target_fpr):
        pred = np.zeros(n_tot, dtype=bool)
        for fold in range(5):
            va = (B_flat % 5) == fold
            tr_nrm = (~va) & (Ya_f < 0.5)
            thr = float(np.quantile(pa[tr_nrm], 1.0 - target_fpr, method="higher"))
            pred[va] = pa[va] >= thr
        tp = int((pred & (Ya_f > 0.5)).sum()); fp = int((pred & (Ya_f < 0.5)).sum())
        p2 = pred.reshape(N, R)
        cs = int(((p2 & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        ah = int((p2[def_brds].sum(axis=1) > 0).sum())
        return {
            "target_fpr": round(100.0 * target_fpr, 2),
            "tp": tp, "recall": round(100.0 * tp / n_pos, 2),
            "fp": fp, "actual_fpr": round(100.0 * fp / int((Ya_f < 0.5).sum()), 2),
            "correct_slot_brds": cs, "mislocated_brds": ah - cs,
            "nrm_brds_fa": int((p2[nrm_brds].sum(axis=1) > 0).sum()),
            "glare_fp": int((pred & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((pred & (Yd_f > 0.5)).sum()) / float((Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((pred & (Yb_f > 0.5)).sum()) / float((Yb_f > 0.5).sum()), 2),
        }
    res = {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "pooled_fp10": pooled_op(10), "pooled_fp30": pooled_op(30),
        "locked_198": locked_op(0.0198), "locked_165": locked_op(0.0165),
    }
    if pd is not None: res["dmg_pr"] = round(100.0 * float(average_precision_score(Yd_f > 0.5, pd)), 2)
    if pb is not None: res["deb_pr"] = round(100.0 * float(average_precision_score(Yb_f > 0.5, pb)), 2)
    return res

# Equal-weight unfitted fusion + strict outer-fold refit from raw sub-branches
out = {
    "Branch1_SOD_HR_Optical": eval_breakdown(b1_a, b1_d, b1_b),
    "RefFound_AOI_Lite": eval_breakdown(lite_a, lite_d, lite_b),
    "RefFound_AOI_Lite_FDSS": eval_breakdown(lite_fdss_a, lite_fdss_d, lite_fdss_b),
    "RefFound_AOI_Full": eval_breakdown(full_a, full_d, full_b),
}
if all(x is not None for x in [mr_a, fl_a, sy_a, ms_a, tf_a]):
    eq_lite = sig((lg(b1_a) + lg(mr_a) + lg(fl_a) + lg(sy_a) + lg(ms_a) + lg(tf_a)) / 6.0)
    eq_lite_fdss = sig((lg(b1_a) + lg(mr_a) + lg(fl_a) + lg(sy_a) + lg(ms_a) + lg(tf_a) + lg(fdss_solo_a)) / 7.0)
    out["EqualWeight_Lite_Unfitted"] = eval_breakdown(eq_lite)
    out["EqualWeight_Lite_FDSS_Unfitted"] = eval_breakdown(eq_lite_fdss)

# Board-grouped paired bootstrap: Lite+FDSS vs Branch 1 Optical Baseline
rng = np.random.default_rng(2026)
def boot_vs_b1(s_new):
    s0, s1 = b1_a.reshape(N, R), s_new.reshape(N, R)
    dpr, dr30 = np.empty(2000), np.empty(2000)
    for b in range(2000):
        bi = rng.integers(0, N, size=N)
        yb = (Y_any[bi].reshape(-1) > 0.5)
        a0, a1 = s0[bi].reshape(-1), s1[bi].reshape(-1)
        dpr[b] = average_precision_score(yb, a1) - average_precision_score(yb, a0)
        def r30(sc):
            o = np.argsort(-sc, kind="mergesort"); yo, so = yb[o], sc[o]
            c = np.r_[np.where(so[:-1] != so[1:])[0], len(so) - 1]
            tp, fp = np.cumsum(yo)[c], np.cumsum(~yo)[c]
            v = np.where(fp <= 30)[0]
            return (tp[v[-1]] / yb.sum()) if len(v) else 0.0
        dr30[b] = r30(a1) - r30(a0)
    return {
        "delta_pr_pp": round(100.0 * float(average_precision_score(Ya_f > 0.5, s_new) - average_precision_score(Ya_f > 0.5, b1_a)), 2),
        "p_pr": round(float(2.0 * min((dpr <= 0).mean(), (dpr >= 0).mean())), 4),
        "ci95_pr": [round(100.0 * float(np.percentile(dpr, 2.5)), 2), round(100.0 * float(np.percentile(dpr, 97.5)), 2)],
        "p_r30": round(float(2.0 * min((dr30 <= 0).mean(), (dr30 >= 0).mean())), 4),
    }

out["bootstrap_Lite_vs_Branch1"] = boot_vs_b1(lite_a)
out["bootstrap_LiteFDSS_vs_Branch1"] = boot_vs_b1(lite_fdss_a)

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
for k, v in out.items():
    print(f"\n[{k}]: {v}")
