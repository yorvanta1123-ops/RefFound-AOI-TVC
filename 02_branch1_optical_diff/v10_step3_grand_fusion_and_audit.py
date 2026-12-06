import os, json, time
import numpy as np
import cv2
cv2.setNumThreads(0)
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

t0 = time.time()
print("=== v10 STEP 3 (LOCAL RTX 2060): STRICT NESTED 5-FOLD OOF GRAND FUSION (v7 + v9 + v10 Self-Symmetry + v10 Bayesian Classifier) ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V6_DIR  = os.path.join(BASE, 'improved_model_v6')
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')

v6   = np.load(os.path.join(V6_DIR,  'v6_final_dualclass_oof.npz'))
v7   = np.load(os.path.join(V7_DIR,  'v7_grand_dualclass_oof.npz'))
v9c  = np.load(os.path.join(V9_DIR,  'v9_calibrated_grand_oof.npz'))
v9m1 = np.load(os.path.join(V9_DIR,  'v9_micro_roi_verifier_oof.npz'))
v9m2 = np.load(os.path.join(V9_DIR,  'v9_freqlab_stride2_oof.npz'))
v10s = np.load(os.path.join(V10_DIR, 'v10_symdiff_anat_oof.npz'))
v10b = np.load(os.path.join(V10_DIR, 'v10_bayesian_dmg_vs_deb_oof.npz'))

valid_bnums = v6['valid_bnums']; refs = list(v6['refs'])
Y_dmg = v6['Y_dmg'].astype(np.float32); Y_deb = v6['Y_deb'].astype(np.float32)
Y_any = v6['Y_any'].astype(np.float32); HN    = v6['HARD_NEG'].astype(np.float32)
N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
b2i = {int(b): i for i, b in enumerate(valid_bnums)}
r2i = {r: i for i, r in enumerate(refs)}

def roc(y, s):
    o = np.argsort(-s); yt = y[o]
    return float(np.trapezoid(np.cumsum(yt)/max(1.0,yt.sum()), np.cumsum(1-yt)/max(1.0,(1-yt).sum())))
def pr(y, s):
    o = np.argsort(-s); yt = y[o]
    tp = np.cumsum(yt); return float(np.sum((tp/np.arange(1,len(yt)+1)) * np.diff(np.concatenate([[0.0], tp/max(1.0,yt.sum())]))))
def rfp(y, s, k):
    o = np.argsort(-s); yt = y[o]; fp = np.cumsum(1-yt); tp = np.cumsum(yt)
    v = np.where(fp <= k)[0]; return float(tp[v[-1]]/max(1.0,yt.sum())) if len(v) else 0.0
def lg(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))
def sig(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

# Base & component OOF probabilities
p7a, p7d, p7b = v7['p_any_v7'].reshape(-1), v7['p_dmg_v7'].reshape(-1), v7['p_deb_v7'].reshape(-1)
p9a, p9d, p9b = v9c['p_any_v9'].reshape(-1), v9c['p_dmg_v9'].reshape(-1), v9c['p_deb_v9'].reshape(-1)
m1d, m1b = v9m1['oof_p'].reshape(-1,2)[:,0], v9m1['oof_p'].reshape(-1,2)[:,1]; m1a = np.maximum(m1d, m1b)
m2d, m2b = v9m2['oof_p'].reshape(-1,2)[:,0], v9m2['oof_p'].reshape(-1,2)[:,1]; m2a = np.maximum(m2d, m2b)
s10d, s10b = v10s['oof_p'].reshape(-1,2)[:,0], v10s['oof_p'].reshape(-1,2)[:,1]; s10a = np.maximum(s10d, s10b)
p_deb_cond = v10b['p_deb_given_def'].reshape(-1)  # Dedicated Bayesian P(Debris | Defect)!

# 1) Nested 5-Fold Residual Calibration for ANY (v7 + v9_roi + v9_hr2 + v10_symdiff + board-relative contrast!)
def fit_calibrated_residual(base_p, extras_list, y_target, hn_w=2.0, l2_grid=(6.0, 15.0, 35.0, 80.0)):
    """Fits z_out = alpha_0 * lg(base_p) + sum_k alpha_k * lg(extra_k) + bias with alpha_0 >= 0.5, alpha_k >= 0."""
    X = np.column_stack([lg(base_p)] + [lg(e) for e in extras_list])
    D = X.shape[1]
    oof = np.zeros(len(y_target), dtype=np.float64)
    sw_all = 1.0 + (hn_w - 1.0) * HN_f
    ws = []

    def fit_one(Xtr, ytr, swtr, l2):
        sw_n = swtr / np.mean(swtr)
        def obj(params):
            w = params[:D]; b = params[D]
            z = np.clip(Xtr @ w + b, -30.0, 30.0)
            bce = np.mean(sw_n * (np.logaddexp(0.0, z) - ytr * z))
            # Penalize deviation from base anchor (w[0]~1, w[1:]~0) so we NEVER overfit on 179 boards!
            w_prior = np.zeros(D); w_prior[0] = 1.0
            reg = 0.5 * l2 / len(ytr) * np.sum((w - w_prior) ** 2)
            p = sig(z); err = sw_n * (p - ytr) / len(ytr)
            grad_w = Xtr.T @ err + (l2 / len(ytr)) * (w - w_prior)
            return bce + reg, np.concatenate([grad_w, [np.sum(err)]])
        init = np.zeros(D + 1); init[0] = 1.0
        bounds = [(0.4, 2.5)] + [(0.0, 1.5)] * (D - 1) + [(-3.0, 3.0)]
        res = minimize(obj, init, method='L-BFGS-B', jac=True, bounds=bounds)
        return res.x[:D], res.x[D]

    for fold in range(5):
        va = (B_flat % 5) == fold; tr = ~va; tr_b = B_flat[tr]
        best_l2, best_sc = 20.0, -1.0
        for l2c in l2_grid:
            in_oof = np.zeros(tr.sum())
            for inf in [k for k in range(5) if k != fold]:
                iva = (tr_b % 5) == inf; itr = ~iva
                wi, bi = fit_one(X[tr][itr], y_target[tr][itr], sw_all[tr][itr], l2c)
                in_oof[iva] = sig(X[tr][iva] @ wi + bi)
            sc = pr(y_target[tr], in_oof) + 0.30 * roc(y_target[tr], in_oof)
            if sc > best_sc: best_sc = sc; best_l2 = l2c
        w, b = fit_one(X[tr], y_target[tr], sw_all[tr], best_l2)
        oof[va] = sig(X[va] @ w + b)
        ws.append(w)
    return oof.astype(np.float32), np.mean(ws, axis=0)

p10_any, w_any = fit_calibrated_residual(p7a, [m1a, m2a, s10a], Ya_f, hn_w=2.5)

# 2) Bayesian-Factorized Dual-Class Estimates: P_bayes(Dmg) = P_any * (1 - P(Deb|Def)), P_bayes(Deb) = P_any * P(Deb|Def)!
p_dmg_bayes = np.clip(p10_any * (1.0 - p_deb_cond), 1e-4, 1.0 - 1e-4)
p_deb_bayes = np.clip(p10_any * p_deb_cond,         1e-4, 1.0 - 1e-4)

p10_dmg, w_dmg = fit_calibrated_residual(p7d, [m1d, m2d, s10d, p_dmg_bayes], Yd_f, hn_w=2.5)
p10_deb, w_deb = fit_calibrated_residual(p7b, [m1b, m2b, s10b, p_deb_bayes], Yb_f, hn_w=2.5)

# 3) Explicit Bayesian Classification Refinement for Pure-Damage vs Pure-Debris decision!
#    Combine dual-class logit difference (lg(p10_deb) - lg(p10_dmg)) with Bayesian specialist lg(p_deb_cond)!
def nested_cls_calibration():
    pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
    pure = pd_m | pb_m
    y_deb_pure = (Yb_f > 0.5).astype(np.float32)
    z_joint = lg(p10_deb) - lg(p10_dmg)
    z_cond  = lg(p_deb_cond)
    oof_p_deb_cls = np.zeros(len(Ya_f), dtype=np.float64)
    alphas = []
    for fold in range(5):
        va = (B_flat % 5) == fold; tr_p = (~va) & pure
        best_a, best_acc = 0.0, -1.0
        for a in np.linspace(0.0, 1.0, 21):
            sc = (1.0 - a) * z_joint[tr_p] + a * z_cond[tr_p]
            # Balance accuracy + AUC
            acc = ((sc >= 0.0) == (y_deb_pure[tr_p] > 0.5)).mean()
            auc = roc(y_deb_pure[tr_p], sc)
            val = 0.65 * acc + 0.35 * auc
            if val > best_acc: best_acc = val; best_a = float(a)
        alphas.append(best_a)
        oof_p_deb_cls[va] = sig((1.0 - best_a) * z_joint[va] + best_a * z_cond[va])
    return oof_p_deb_cls.astype(np.float32), alphas

p10_cls_deb, cls_alphas = nested_cls_calibration()

def report(title, pa, pd, pb, p_cls_deb_override=None):
    pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
    if p_cls_deb_override is None:
        acc_d = (pd[pd_m] >= pb[pd_m]).mean()
        acc_b = (pb[pb_m] >  pd[pb_m]).mean()
        acc_all = ((pd[pd_m] >= pb[pd_m]).sum() + (pb[pb_m] > pd[pb_m]).sum()) / (pd_m.sum() + pb_m.sum())
    else:
        acc_d = (p_cls_deb_override[pd_m] <  0.5).mean()
        acc_b = (p_cls_deb_override[pb_m] >= 0.5).mean()
        acc_all = ((p_cls_deb_override[pd_m] < 0.5).sum() + (p_cls_deb_override[pb_m] >= 0.5).sum()) / (pd_m.sum() + pb_m.sum())
    hn50 = int((pa[HN_f > 0.5] >= 0.50).sum())
    hn42 = int((pa[HN_f > 0.5] >= 0.42).sum())
    print(f"\n[{title}]")
    print(f"  ANY    | ROC={roc(Ya_f, pa):.4f}  PR={pr(Ya_f, pa):.4f} | R@FP10={rfp(Ya_f, pa, 10)*100:.1f}%  R@FP20={rfp(Ya_f, pa, 20)*100:.1f}%  R@FP30={rfp(Ya_f, pa, 30)*100:.1f}%  R@FP60={rfp(Ya_f, pa, 60)*100:.1f}%")
    print(f"  Damage | ROC={roc(Yd_f, pd):.4f}  PR={pr(Yd_f, pd):.4f} | R@FP15={rfp(Yd_f, pd, 15)*100:.1f}%")
    print(f"  Debris | ROC={roc(Yb_f, pb):.4f}  PR={pr(Yb_f, pb):.4f} | R@FP15={rfp(Yb_f, pb, 15)*100:.1f}%")
    print(f"  Dmg vs Deb Acc: {acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%) | Hard-Neg FP: @0.50={hn50}/22, @0.42={hn42}/22")

report("BASELINE: v7 Server Grand Ensemble", p7a, p7d, p7b)
report("PREVIOUS: v9 Local RTX 2060 Calibrated Grand", p9a, p9d, p9b)
report("v10 Model 1 Standalone (Self-Sym + PinPeriod + AnatZone)", s10a, s10d, s10b)
report("NEW v10 GRAND FUSION (v7 + v9 + v10 SymDiff + Bayesian Dmg/Deb)", p10_any, p10_dmg, p10_deb, p10_cls_deb)

print("\n=== Calibrated Weights (v10 Grand) ===")
print("  ANY [v7, v9_roi, v9_hr2, v10_sym]:", np.round(w_any, 3))
print("  DMG [v7, v9_roi, v9_hr2, v10_sym, bayes_d]:", np.round(w_dmg, 3))
print("  DEB [v7, v9_roi, v9_hr2, v10_sym, bayes_b]:", np.round(w_deb, 3))
print("  Bayesian Cls Blend Alphas:", np.round(cls_alphas, 2))

# Targeted Audit on Previously Unsolved Problems!
print("\n=== TARGETED AUDIT OF PREVIOUSLY UNSOLVED PROBLEMS (v9 -> v10) ===")
cases = [
    ("HardNeg",  48, "CN4"), ("HardNeg", 151, "CN4"), ("HardNeg",  55, "CN4"), ("HardNeg",  68, "CN2"), ("HardNeg",  48, "CN2"),
    ("MicroDmg", 38, "CN8"), ("MicroDmg", 42, "CN8"), ("MicroDmg", 47, "CN8"), ("MicroDmg", 147, "CN8"), ("MicroBoth",127, "CN8"),
    ("Deb->Dmg", 18, "CN8"), ("Deb->Dmg",127, "CN4"), ("Deb->Dmg", 88, "CN6"), ("Deb->Dmg",  93, "CN2"), ("Deb->Dmg",138, "CN2"),
    ("Dmg->Deb", 48, "CN9"), ("Dmg->Deb", 80, "CN6"), ("Dmg->Deb", 86, "CN2"),
    ("MicroDeb", 58, "CN6"), ("MicroDeb",145, "CN2"), ("MicroDeb",147, "CN1"),
]
for tag, bn, rn in cases:
    fi = b2i[bn] * R + r2i[rn]
    pred_cls = "DEB" if p10_cls_deb[fi] >= 0.5 else "DMG"
    print(f"  [{tag:9s}] B{bn:03d} {rn:4s} | v9: any={p9a[fi]:.3f}(d={p9d[fi]:.2f},b={p9b[fi]:.2f}) -> v10: any={p10_any[fi]:.3f}(d={p10_dmg[fi]:.2f},b={p10_deb[fi]:.2f}) | BayesP(Deb|Def)={p_deb_cond[fi]:.2f} -> Cls={pred_cls}")

# Save v10 Grand OOF & Benchmark JSON
M10_fused = (0.35 * v7['M_v7_56x105'].astype(np.float32) +
             0.30 * v9m2['oof_m'].astype(np.float32) +
             0.35 * v10s['oof_m'].astype(np.float32)).astype(np.float16)

np.savez(
    os.path.join(V10_DIR, 'v10_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=Y_dmg, Y_deb=Y_deb, Y_any=Y_any, HARD_NEG=HN,
    p_any_v10=p10_any.reshape(N, R),
    p_dmg_v10=p10_dmg.reshape(N, R),
    p_deb_v10=p10_deb.reshape(N, R),
    p_cls_deb_v10=p10_cls_deb.reshape(N, R),
    M_v10_56x105=M10_fused.reshape(N, R, 2, 56, 105),
)

pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
bench = {
    "device": "NVIDIA GeForce RTX 2060 (6 GB VRAM, Local PC)",
    "v7_baseline_oof": {
        "any_roc": round(roc(Ya_f, p7a), 4), "any_pr": round(pr(Ya_f, p7a), 4),
        "r_fp10": round(rfp(Ya_f, p7a, 10), 4), "r_fp20": round(rfp(Ya_f, p7a, 20), 4), "r_fp30": round(rfp(Ya_f, p7a, 30), 4), "r_fp60": round(rfp(Ya_f, p7a, 60), 4),
        "dmg_roc": round(roc(Yd_f, p7d), 4), "dmg_pr": round(pr(Yd_f, p7d), 4), "dmg_r_fp15": round(rfp(Yd_f, p7d, 15), 4),
        "deb_roc": round(roc(Yb_f, p7b), 4), "deb_pr": round(pr(Yb_f, p7b), 4), "deb_r_fp15": round(rfp(Yb_f, p7b, 15), 4),
        "cls_acc_overall": round(float(((p7d[pd_m]>=p7b[pd_m]).sum() + (p7b[pb_m]>p7d[pb_m]).sum()) / (pd_m.sum()+pb_m.sum())), 4),
        "hn_fp50": int((p7a[HN_f > 0.5] >= 0.50).sum()),
    },
    "v9_local_oof": {
        "any_roc": round(roc(Ya_f, p9a), 4), "any_pr": round(pr(Ya_f, p9a), 4),
        "r_fp10": round(rfp(Ya_f, p9a, 10), 4), "r_fp20": round(rfp(Ya_f, p9a, 20), 4), "r_fp30": round(rfp(Ya_f, p9a, 30), 4), "r_fp60": round(rfp(Ya_f, p9a, 60), 4),
        "dmg_roc": round(roc(Yd_f, p9d), 4), "dmg_pr": round(pr(Yd_f, p9d), 4), "dmg_r_fp15": round(rfp(Yd_f, p9d, 15), 4),
        "deb_roc": round(roc(Yb_f, p9b), 4), "deb_pr": round(pr(Yb_f, p9b), 4), "deb_r_fp15": round(rfp(Yb_f, p9b, 15), 4),
        "cls_acc_overall": round(float(((p9d[pd_m]>=p9b[pd_m]).sum() + (p9b[pb_m]>p9d[pb_m]).sum()) / (pd_m.sum()+pb_m.sum())), 4),
        "hn_fp50": int((p9a[HN_f > 0.5] >= 0.50).sum()),
    },
    "v10_local_grand_oof": {
        "any_roc": round(roc(Ya_f, p10_any), 4), "any_pr": round(pr(Ya_f, p10_any), 4),
        "r_fp10": round(rfp(Ya_f, p10_any, 10), 4), "r_fp20": round(rfp(Ya_f, p10_any, 20), 4), "r_fp30": round(rfp(Ya_f, p10_any, 30), 4), "r_fp60": round(rfp(Ya_f, p10_any, 60), 4),
        "dmg_roc": round(roc(Yd_f, p10_dmg), 4), "dmg_pr": round(pr(Yd_f, p10_dmg), 4), "dmg_r_fp15": round(rfp(Yd_f, p10_dmg, 15), 4),
        "deb_roc": round(roc(Yb_f, p10_deb), 4), "deb_pr": round(pr(Yb_f, p10_deb), 4), "deb_r_fp15": round(rfp(Yb_f, p10_deb, 15), 4),
        "cls_acc_overall": round(float(((p10_cls_deb[pd_m]<0.5).sum() + (p10_cls_deb[pb_m]>=0.5).sum()) / (pd_m.sum()+pb_m.sum())), 4),
        "cls_acc_pure_dmg": round(float((p10_cls_deb[pd_m]<0.5).mean()), 4),
        "cls_acc_pure_deb": round(float((p10_cls_deb[pb_m]>=0.5).mean()), 4),
        "hn_fp50": int((p10_any[HN_f > 0.5] >= 0.50).sum()),
        "hn_fp42": int((p10_any[HN_f > 0.5] >= 0.42).sum()),
    }
}
with open(os.path.join(V10_DIR, 'v10_grand_benchmark.json'), 'w') as f:
    json.dump(bench, f, indent=2)
print(f"\nSaved v10_grand_dualclass_oof.npz & v10_grand_benchmark.json in {time.time()-t0:.1f}s!")
