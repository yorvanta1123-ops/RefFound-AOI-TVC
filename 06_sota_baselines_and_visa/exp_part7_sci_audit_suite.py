# -*- coding: utf-8 -*-
"""
Part 7 (SCI Reviewer Audit Suite — Closing Major 1, Major 4, Major 5):
  C1. Downstream 5-fold ablation of Eq. (2) Shrunk Mahalanobis features in Branch 4 (v12 + v13) & Full RefFound-AOI.
  C2. Zero-leakage fixed-prior / equal-weight logit fusion (0 learned meta-weights) vs. learned 5-fold fusion
      under BOTH pooled FP<=30 and locked training-fold ~2% FPR thresholds (Row 4 Lite & Row 6 Full).
  D1. Real-line SMT prevalence engineering analysis (1%, 2%, 5%, 10%, 20% defective-board rate):
      board-level PPV, alarms/1,000 boards, false-call reduction (FCR) vs. direct Lot-I YOLO transfer.
  D2. Risk-asymmetric co-occurring triage (damage-priority override threshold) to prevent structural-damage escape.
  D3. Quantitative audit of registration failure board B005 vs. all 180 Lot-II back boards.
"""
import os, json, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
BASE = r"D:\pcba_b4_inference_20261123"
V6_DIR  = os.path.join(BASE, "improved_model_v6")
V7_DIR  = os.path.join(BASE, "improved_model_v7")
V9_DIR  = os.path.join(BASE, "improved_model_v9")
V10_DIR = os.path.join(BASE, "improved_model_v10")
V11_DIR = os.path.join(BASE, "improved_model_v11")
V12_DIR = os.path.join(BASE, "improved_model_v12")
V13_DIR = os.path.join(BASE, "improved_model_v13")
OUT_JSON = os.path.join(V13_DIR, "reviewer_experiments", "sci_audit_part7_results.json")

v6   = np.load(os.path.join(V6_DIR,  "v6_final_dualclass_oof.npz"))
v7   = np.load(os.path.join(V7_DIR,  "v7_grand_dualclass_oof.npz"))
v9m1 = np.load(os.path.join(V9_DIR,  "v9_micro_roi_verifier_oof.npz"))
v9m2 = np.load(os.path.join(V9_DIR,  "v9_freqlab_stride2_oof.npz"))
v10s = np.load(os.path.join(V10_DIR, "v10_symdiff_anat_oof.npz"))
v11m = np.load(os.path.join(V11_DIR, "v11_2x_dinov2_wrn_oof.npz"))
v11t = np.load(os.path.join(V11_DIR, "v11_trifoundation_guided_oof.npz"))
v11g = np.load(os.path.join(V11_DIR, "v11_grand_dualclass_oof.npz"))
v12p = np.load(os.path.join(V12_DIR, "v12_patchcore_mahalanobis_oof.npz"))
v12z = np.load(os.path.join(V12_DIR, "v12_dinov2large_macrozoom_oof.npz"))
v12g = np.load(os.path.join(V12_DIR, "v12_grand_dualclass_oof.npz"))
v13s = np.load(os.path.join(V13_DIR, "v13_superres_specular_patchcore_oof.npz"))
v13q = np.load(os.path.join(V13_DIR, "v13_quadpeak_ultramacro_oof.npz"))
v13f = np.load(os.path.join(V13_DIR, "v13_finetuned_siamese_fpn_oof.npz"))
v13g = np.load(os.path.join(V13_DIR, "v13_grand_dualclass_oof.npz"))

valid_bnums = v6["valid_bnums"]
N, R = v6["Y_any"].shape
Y_any = v6["Y_any"].astype(np.float32)
Y_dmg = v6["Y_dmg"].astype(np.float32)
Y_deb = v6["Y_deb"].astype(np.float32)
HN    = v6["HARD_NEG"].astype(np.float32)
Ya_f, Yd_f, Yb_f, HN_f = Y_any.reshape(-1), Y_dmg.reshape(-1), Y_deb.reshape(-1), HN.reshape(-1)
B_flat = np.repeat(valid_bnums, R)
folds_b = valid_bnums % 5
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

def lg(p, eps=5e-3):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def strict_eval(scores_1d, y_1d=None):
    if y_1d is None:
        y_1d = Ya_f
    sc = scores_1d.reshape(-1).astype(np.float64)
    yt = y_1d > 0.5
    roc = 100.0 * float(roc_auc_score(yt, sc))
    pr  = 100.0 * float(average_precision_score(yt, sc))
    order = np.argsort(-sc, kind="mergesort")
    sc_s, yt_s = sc[order], yt[order]
    change = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cum_tp = np.cumsum(yt_s)[change]
    cum_fp = np.cumsum(~yt_s)[change]
    n_pos = int(yt.sum())
    s2d = sc.reshape(N, R)
    def op(max_fp):
        v = np.where(cum_fp <= max_fp)[0]
        if not len(v):
            return 0.0, 0, 0, 0, 1.0
        vi = int(v[-1])
        thr = float(sc_s[change[vi]])
        pred = s2d >= thr
        dh = int(((pred & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        na = int((pred[nrm_brds].sum(axis=1) > 0).sum())
        return round(100.0 * int(cum_tp[vi]) / n_pos, 2), int(cum_tp[vi]), dh, na, round(thr, 4)
    r10, tp10, dh10, na10, t10 = op(10)
    r30, tp30, dh30, na30, t30 = op(30)
    r60, tp60, dh60, na60, t60 = op(60)
    hn50 = int((sc[HN_f > 0.5] >= 0.50).sum())
    return {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "r10": r10, "r30": r30, "r60": r60,
        "tp30": tp30, "def_hit30": dh30, "nrm_fa30": na30, "thr30": t30,
        "def_hit10": dh10, "nrm_fa10": na10, "thr10": t10,
        "def_hit60": dh60, "nrm_fa60": na60, "thr60": t60,
        "hn50": hn50,
    }

def locked_fpr_eval(scores_1d, target_fpr=30.0 / 1519.0):
    sc2 = scores_1d.reshape(N, R).astype(np.float64)
    pred = np.zeros((N, R), dtype=bool)
    thrs = []
    for f in range(5):
        va = folds_b == f
        tr = ~va
        tr_neg = sc2[tr][Y_any[tr] < 0.5]
        # threshold yielding <= target_fpr on training negatives
        thr = float(np.quantile(tr_neg, 1.0 - target_fpr, method="higher"))
        thrs.append(round(thr, 4))
        pred[va] = sc2[va] >= thr
    tp = int((pred & (Y_any > 0.5)).sum())
    fp = int((pred & (Y_any < 0.5)).sum())
    dh = int(((pred & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
    na = int((pred[nrm_brds].sum(axis=1) > 0).sum())
    return {
        "tp": tp, "recall": round(100.0 * tp / 271.0, 2),
        "fp": fp, "fpr": round(100.0 * fp / 1519.0, 2),
        "def_hit": dh, "def_hit_pct": round(100.0 * dh / 144.0, 2),
        "nrm_fa": na, "nrm_fa_pct": round(100.0 * na / 35.0, 2),
        "fold_thrs": thrs,
    }

results = {}

# ==============================================================================
# C1. DOWNSTREAM ABLATION OF EQ. (2) SHRUNK MAHALANOBIS FEATURES
# ==============================================================================
print("=== C1: Downstream Ablation of Eq. (2) Shrunk Mahalanobis Features ===")
# v12 X_pc_feat (179, 10, 59): cols 11:15, 19:23, 31:35, 43:47 are the 4 Mahalanobis streams
X12 = v12p["X_pc_feat"].reshape(N * R, -1)
mahal_cols_12 = list(range(11, 15)) + list(range(19, 23)) + list(range(31, 35)) + list(range(43, 47))
keep_cols_12  = [i for i in range(X12.shape[1]) if i not in mahal_cols_12]

# v13 X_v13_sr (179, 10, 86): cols 4:8, 12:16, 20:24 are the 3 DINOv2-L 24x45 Mahalanobis streams
X13 = v13s["X_v13_sr"].reshape(N * R, -1)
mahal_cols_13 = list(range(4, 8)) + list(range(12, 16)) + list(range(20, 24))
keep_cols_13  = [i for i in range(X13.shape[1]) if i not in mahal_cols_13]
cn_oh = np.eye(R, dtype=np.float32)[np.tile(np.arange(R), N)]

def train_branch4_head(X_in, use_cn_oh=True):
    Xf = np.hstack([X_in, cn_oh]) if use_cn_oh else X_in
    p_a, p_d, p_b = np.zeros(N * R), np.zeros(N * R), np.zeros(N * R)
    for f in range(5):
        va = (B_flat % 5) == f; tr = ~va
        sc = StandardScaler().fit(Xf[tr])
        Xtr, Xva = sc.transform(Xf[tr]), sc.transform(Xf[va])
        sw = np.where(HN_f[tr] > 0.5, 2.5, 1.0)
        for y_arr, out_arr in [(Ya_f, p_a), (Yd_f, p_d), (Yb_f, p_b)]:
            lr = LogisticRegression(C=0.06, max_iter=1000, class_weight="balanced")
            lr.fit(Xtr, y_arr[tr], sample_weight=sw)
            et = ExtraTreesClassifier(n_estimators=500, max_depth=10, min_samples_leaf=3,
                                      max_features="sqrt", class_weight="balanced", random_state=42 + f, n_jobs=1)
            et.fit(Xtr, y_arr[tr], sample_weight=sw)
            gb = HistGradientBoostingClassifier(max_iter=180, max_depth=3, learning_rate=0.04,
                                                min_samples_leaf=12, l2_regularization=3.0, random_state=42 + f)
            gb.fit(Xtr, y_arr[tr], sample_weight=sw)
            out_arr[va] = 0.40 * lr.predict_proba(Xva)[:, 1] + 0.30 * et.predict_proba(Xva)[:, 1] + 0.30 * gb.predict_proba(Xva)[:, 1]
    print(f"    head done (X={X_in.shape}, elapsed={time.time()-t0:.1f}s)", flush=True)
    return p_a, p_d, p_b

p12_with_a, p12_with_d, p12_with_b = train_branch4_head(X12, use_cn_oh=True)
p12_nomh_a, p12_nomh_d, p12_nomh_b = train_branch4_head(X12[:, keep_cols_12], use_cn_oh=True)
p13_with_a, p13_with_d, p13_with_b = train_branch4_head(X13, use_cn_oh=True)
p13_nomh_a, p13_nomh_d, p13_nomh_b = train_branch4_head(X13[:, keep_cols_13], use_cn_oh=True)

results["C1_mahalanobis_downstream_ablation"] = {
    "v12_pc_with_mahal": {"any": strict_eval(p12_with_a), "dmg_pr": round(100*average_precision_score(Yd_f, p12_with_d), 2), "deb_pr": round(100*average_precision_score(Yb_f, p12_with_b), 2)},
    "v12_pc_no_mahal":   {"any": strict_eval(p12_nomh_a), "dmg_pr": round(100*average_precision_score(Yd_f, p12_nomh_d), 2), "deb_pr": round(100*average_precision_score(Yb_f, p12_nomh_b), 2)},
    "v13_sr_with_mahal": {"any": strict_eval(p13_with_a), "dmg_pr": round(100*average_precision_score(Yd_f, p13_with_d), 2), "deb_pr": round(100*average_precision_score(Yb_f, p13_with_b), 2)},
    "v13_sr_no_mahal":   {"any": strict_eval(p13_nomh_a), "dmg_pr": round(100*average_precision_score(Yd_f, p13_nomh_d), 2), "deb_pr": round(100*average_precision_score(Yb_f, p13_nomh_b), 2)},
}
for k, v in results["C1_mahalanobis_downstream_ablation"].items():
    print(f"  {k:20s} | ROC={v['any']['roc']} PR={v['any']['pr']} R@FP30={v['any']['r30']} HN={v['any']['hn50']}/22 | DmgPR={v['dmg_pr']} DebPR={v['deb_pr']}")

# ==============================================================================
# C2. ZERO-LEAKAGE FIXED-PRIOR LOGIT FUSION (0 LEARNED META-WEIGHTS!)
# ==============================================================================
print("\n=== C2: Zero-Leakage Fixed-Prior Logit Fusion vs. Learned 5-Fold Fusion ===")
p7a = v7["p_any_v7"].reshape(-1)
m1a = np.maximum(v9m1["oof_p"].reshape(-1, 2)[:, 0], v9m1["oof_p"].reshape(-1, 2)[:, 1])
m2a = np.maximum(v9m2["oof_p"].reshape(-1, 2)[:, 0], v9m2["oof_p"].reshape(-1, 2)[:, 1])
s10a = np.maximum(v10s["oof_p"].reshape(-1, 2)[:, 0], v10s["oof_p"].reshape(-1, 2)[:, 1])
d11a = np.maximum(v11m["oof_p"].reshape(-1, 2)[:, 0], v11m["oof_p"].reshape(-1, 2)[:, 1])
t11a = v11t["p_any_tri"].reshape(-1)
pc12a = v12p["p_any_pc"].reshape(-1)
zm12a = v12z["p_any_zoom"].reshape(-1)
sr13a = v13s["p_any_sr"].reshape(-1)
q4a   = v13q["p_any_q4"].reshape(-1)
siam_a = v13g["p_any_siam_v13"].reshape(-1)

# Row 4 (Lite) components: Branch 1 (p7a + local refine m1a/m2a/s10a) + Branch 3 (d11a + t11a)
row4_learned = v11g["p_any_v11"].reshape(-1)
row4_equal   = sig((lg(p7a) + lg(m1a) + lg(m2a) + lg(s10a) + lg(d11a) + lg(t11a)) / 6.0)
# Simple 2-group equal average: 50% Branch 1 (mean of 4) + 50% Branch 3 (mean of 2) — ZERO tuned parameters!
b1_eq = (lg(p7a) + (lg(m1a) + lg(m2a) + lg(s10a)) / 3.0) / 2.0
b3_eq = (lg(d11a) + lg(t11a)) / 2.0
row4_2grp_eq = sig(0.5 * b1_eq + 0.5 * b3_eq)

# Row 6 (Full) components: 4 branches equal average — ZERO tuned parameters!
b2_eq = lg(siam_a)
b4_eq = (lg(pc12a) + lg(zm12a) + lg(sr13a) + lg(q4a)) / 4.0
row6_learned = v13g["p_any_v13"].reshape(-1)
row6_4br_eq  = sig(0.25 * b1_eq + 0.25 * b2_eq + 0.25 * b3_eq + 0.25 * b4_eq)
# Also Full WITHOUT Mahalanobis (replacing pc12a, sr13a with p12_nomh_a, p13_nomh_a inside 4-branch equal fusion!)
b4_eq_nomh   = (lg(p12_nomh_a) + lg(zm12a) + lg(p13_nomh_a) + lg(q4a)) / 4.0
row6_4br_eq_nomh = sig(0.25 * b1_eq + 0.25 * b2_eq + 0.25 * b3_eq + 0.25 * b4_eq_nomh)

c2_map = {
    "Row2_SOD_HR_FPN":     p7a,
    "Row4_Learned_5Fold":  row4_learned,
    "Row4_Equal6_ZeroTune": row4_equal,
    "Row4_2Branch_50_50":  row4_2grp_eq,
    "Row6_Learned_5Fold":  row6_learned,
    "Row6_4Branch_Equal":  row6_4br_eq,
    "Row6_4Br_Eq_NoMahal": row6_4br_eq_nomh,
}
results["C2_zero_leakage_fusion"] = {}
for name, sc in c2_map.items():
    ev = strict_eval(sc)
    lk = locked_fpr_eval(sc)
    results["C2_zero_leakage_fusion"][name] = {"pooled": ev, "locked_2pct": lk}
    print(f"  {name:22s} | Pooled: ROC={ev['roc']} PR={ev['pr']} R@10/30={ev['r10']}/{ev['r30']} Brd={ev['def_hit30']}/144(FA={ev['nrm_fa30']}/35) HN={ev['hn50']} | Locked: {lk['tp']}/271({lk['recall']}%) FP={lk['fp']} Brd={lk['def_hit']}/144(FA={lk['nrm_fa']}/35)")

# ==============================================================================
# D1. REAL-LINE SMT PREVALENCE ENGINEERING ANALYSIS
# ==============================================================================
print("\n=== D1: Real-Line Prevalence Engineering Analysis (per 1,000 boards) ===")
# Using observed board-level TPR (def_hit/144) and FPR (nrm_fa/35) for locked Row 4, pooled FP<=10 & FP<=30, and direct Lot-I YOLO (91.4%-100% FPR, 39.6%-47.9% TPR)
ops = {
    "LotI_YOLO_direct_0.25":     {"tpr": 0.90, "fpr": 32/35},  # conservative connector-body 91.4% FPR
    "Row4_Lite_FP10_pooled":     {"tpr": results["C2_zero_leakage_fusion"]["Row4_Learned_5Fold"]["pooled"]["def_hit10"]/144,
                                  "fpr": results["C2_zero_leakage_fusion"]["Row4_Learned_5Fold"]["pooled"]["nrm_fa10"]/35},
    "Row4_Lite_FP30_pooled":     {"tpr": results["C2_zero_leakage_fusion"]["Row4_Learned_5Fold"]["pooled"]["def_hit30"]/144,
                                  "fpr": results["C2_zero_leakage_fusion"]["Row4_Learned_5Fold"]["pooled"]["nrm_fa30"]/35},
    "Row4_Lite_Locked_2pct":     {"tpr": results["C2_zero_leakage_fusion"]["Row4_Learned_5Fold"]["locked_2pct"]["def_hit"]/144,
                                  "fpr": results["C2_zero_leakage_fusion"]["Row4_Learned_5Fold"]["locked_2pct"]["nrm_fa"]/35},
    "Row6_Full_FP10_pooled":     {"tpr": results["C2_zero_leakage_fusion"]["Row6_Learned_5Fold"]["pooled"]["def_hit10"]/144,
                                  "fpr": results["C2_zero_leakage_fusion"]["Row6_Learned_5Fold"]["pooled"]["nrm_fa10"]/35},
    "Row6_Full_FP30_pooled":     {"tpr": results["C2_zero_leakage_fusion"]["Row6_Learned_5Fold"]["pooled"]["def_hit30"]/144,
                                  "fpr": results["C2_zero_leakage_fusion"]["Row6_Learned_5Fold"]["pooled"]["nrm_fa30"]/35},
}
prev_table = {}
for op_name, m in ops.items():
    prev_table[op_name] = {"board_tpr": round(100*m["tpr"], 1), "board_fpr": round(100*m["fpr"], 1), "by_prevalence": {}}
    for pi in [0.01, 0.02, 0.05, 0.10, 0.20]:
        tp_k = 1000.0 * pi * m["tpr"]
        fp_k = 1000.0 * (1.0 - pi) * m["fpr"]
        fn_k = 1000.0 * pi * (1.0 - m["tpr"])
        ppv  = 100.0 * tp_k / max(1e-9, tp_k + fp_k)
        fcr  = 100.0 * (1.0 - m["fpr"] / (32.0 / 35.0))
        prev_table[op_name]["by_prevalence"][f"{int(pi*100)}pct"] = {
            "alarms_per_1000": round(tp_k + fp_k, 1),
            "false_alarms_per_1000": round(fp_k, 1),
            "missed_def_per_1000": round(fn_k, 2),
            "board_ppv_pct": round(ppv, 1),
            "fcr_vs_direct_transfer_pct": round(fcr, 1),
        }
results["D1_prevalence_engineering"] = prev_table
for op_name in ["Row4_Lite_FP10_pooled", "Row6_Full_FP10_pooled", "Row4_Lite_FP30_pooled", "Row4_Lite_Locked_2pct"]:
    p5 = prev_table[op_name]["by_prevalence"]["5pct"]
    p2 = prev_table[op_name]["by_prevalence"]["2pct"]
    print(f"  {op_name:24s} | TPR={prev_table[op_name]['board_tpr']}% FPR={prev_table[op_name]['board_fpr']}% | @2%prev: FA={p2['false_alarms_per_1000']}/1k PPV={p2['board_ppv_pct']}% | @5%prev: FA={p5['false_alarms_per_1000']}/1k PPV={p5['board_ppv_pct']}% FCR={p5['fcr_vs_direct_transfer_pct']}%")

# ==============================================================================
# D2. RISK-ASYMMETRIC CO-OCCURRING TRIAGE (DAMAGE-PRIORITY POLICY)
# ==============================================================================
print("\n=== D2: Risk-Asymmetric Co-Occurring Defect Triage (at FP<=30 thr=0.375) ===")
pa13 = v13g["p_any_v13"].reshape(-1)
pd13 = v13g["p_dmg_v13"].reshape(-1)
pb13 = v13g["p_deb_v13"].reshape(-1)
p_bay = v13g["p_sext_bayesian"].reshape(-1)  # P(Debris | Defect)
thr_any = results["C2_zero_leakage_fusion"]["Row6_Learned_5Fold"]["pooled"]["thr30"]

co_mask = (Yd_f > 0.5) & (Yb_f > 0.5)
pure_d  = (Yd_f > 0.5) & (Yb_f < 0.5)
pure_b  = (Yb_f > 0.5) & (Yd_f < 0.5)
det     = pa13 >= thr_any

triage_rows = {}
# Baseline symmetric: route to Damage if pd13 >= pb13 (or p_bay <= 0.5)
for mode, tau in [("symmetric_pbay0.50", 0.50), ("dmg_priority_pbay0.65", 0.65), ("dmg_priority_pbay0.75", 0.75), ("dmg_priority_pbay0.80", 0.80), ("dmg_priority_pdmg0.15", -0.15), ("dmg_priority_pdmg0.10", -0.10)]:
    if tau > 0:
        route_dmg = det & (p_bay < tau)
        route_deb = det & (p_bay >= tau)
    else:
        t_d = -tau
        route_dmg = det & ((pd13 >= t_d) | (p_bay < 0.50))
        route_deb = det & (~route_dmg)
    # Co-occurring (14): MUST go to Damage/Scrap! If sent to Debris-only -> CRITICAL ESCAPE!
    co_det = int((det & co_mask).sum())
    co_safe_dmg = int((route_dmg & co_mask).sum())
    co_escape_deb = int((route_deb & co_mask).sum())
    # Pure damage (163): routed to damage vs escaped to debris-only
    pd_det = int((det & pure_d).sum())
    pd_ok  = int((route_dmg & pure_d).sum())
    pd_esc = int((route_deb & pure_d).sum())
    # Pure debris (94): correctly routed to clean vs over-routed to scrap/inspect
    pb_det = int((det & pure_b).sum())
    pb_clean_ok = int((route_deb & pure_b).sum())
    pb_over_dmg = int((route_dmg & pure_b).sum())
    triage_rows[mode] = {
        "co_occurring_det": co_det, "co_safe_to_dmg": co_safe_dmg, "co_critical_escape_to_clean": co_escape_deb,
        "pure_dmg_det": pd_det, "pure_dmg_ok": pd_ok, "pure_dmg_escape_to_clean": pd_esc,
        "total_dmg_escape_of_177": co_escape_deb + pd_esc,
        "pure_deb_det": pb_det, "pure_deb_routed_clean": pb_clean_ok, "pure_deb_over_routed_dmg": pb_over_dmg,
    }
    print(f"  {mode:24s} | CoOcc(14): safe={co_safe_dmg}/14 escape={co_escape_deb}/14 | PureDmg(163): ok={pd_ok} esc={pd_esc} | PureDeb(94): clean={pb_clean_ok} over_dmg={pb_over_dmg}")
results["D2_asymmetric_triage"] = triage_rows

# ==============================================================================
# D3. B005 REGISTRATION FAILURE AUDIT
# ==============================================================================
print("\n=== D3: B005 Registration Failure Audit ===")
with open(os.path.join(BASE, "stage1_register_and_ref.json"), encoding="utf-8") as f:
    s1 = json.load(f)
back_inliers = []
b005_info = None
for k, v in s1["registrations"].items():
    if v.get("side") == "BACK":
        ir = float(v["inlier_ratio"])
        back_inliers.append((ir, k, v))
        if "005" in k:
            b005_info = (k, v)
back_inliers.sort(key=lambda x: x[0])
irs = np.array([x[0] for x in back_inliers])
other_irs = np.array([x[0] for x in back_inliers if "005" not in x[1]])
results["D3_b005_audit"] = {
    "total_back_boards": len(back_inliers),
    "b005_key": b005_info[0] if b005_info else None,
    "b005_record": b005_info[1] if b005_info else None,
    "lowest_5_back_inliers": [(k, round(ir, 4), v.get("mean_rgb")) for ir, k, v in back_inliers[:5]],
    "valid_179_inlier_min": round(float(other_irs.min()), 4),
    "valid_179_inlier_median": round(float(np.median(other_irs)), 4),
    "valid_179_inlier_p05": round(float(np.percentile(other_irs, 5)), 4),
}
print("  Lowest 5 BACK inlier ratios:", results["D3_b005_audit"]["lowest_5_back_inliers"])
print(f"  Valid 179 BACK boards inlier_ratio: min={other_irs.min():.4f}, p05={np.percentile(other_irs,5):.4f}, median={np.median(other_irs):.4f}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nSaved {OUT_JSON} in {time.time()-t0:.1f}s!")
