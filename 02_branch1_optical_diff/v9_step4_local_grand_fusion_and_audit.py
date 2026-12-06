import os, json, time
import numpy as np
import cv2
cv2.setNumThreads(0)
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

t0 = time.time()
print("=== v9 STEP 4 (LOCAL RTX 2060): STRICT NESTED 5-FOLD OOF GRAND FUSION (v6 + v7 + v9 Micro-ROI + v9 Stride-2 HRNet) ===")

BASE   = r'D:\pcba_b4_inference_20261123'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V7_DIR = os.path.join(BASE, 'improved_model_v7')
V8_DIR = os.path.join(BASE, 'improved_model_v8')
V9_DIR = os.path.join(BASE, 'improved_model_v9')

v6  = np.load(os.path.join(V6_DIR, 'v6_final_dualclass_oof.npz'))
v7  = np.load(os.path.join(V7_DIR, 'v7_grand_dualclass_oof.npz'))
y4  = np.load(os.path.join(V2_DIR, 'yolo4_aligned_1790.npz'))
rd2 = np.load(os.path.join(V2_DIR, 'refdiffnet_v2_oof.npz'))
kr  = np.load(os.path.join(V9_DIR, 'v9_local_kref_224x420.npz'))
m1  = np.load(os.path.join(V9_DIR, 'v9_micro_roi_verifier_oof.npz'))
m2  = np.load(os.path.join(V9_DIR, 'v9_freqlab_stride2_oof.npz'))

valid_bnums = v6['valid_bnums']
refs = list(v6['refs'])
Y_dmg = v6['Y_dmg'].astype(np.float32)
Y_deb = v6['Y_deb'].astype(np.float32)
Y_any = v6['Y_any'].astype(np.float32)
HN    = v6['HARD_NEG'].astype(np.float32)
N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
b2i = {int(b): i for i, b in enumerate(valid_bnums)}
r2i = {r: i for i, r in enumerate(refs)}

def roc_auc_np(y_true, y_score):
    order = np.argsort(-y_score); yt = y_true[order]
    return float(np.trapezoid(np.cumsum(yt)/max(1.0,yt.sum()), np.cumsum(1.0-yt)/max(1.0,(1-yt).sum())))
def pr_auc_np(y_true, y_score):
    order = np.argsort(-y_score); yt = y_true[order]
    tps = np.cumsum(yt); prec = tps / np.arange(1, len(yt)+1); rec = tps / max(1.0, yt.sum())
    return float(np.sum(prec * np.diff(np.concatenate([[0.0], rec]))))
def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0
def logit_safe(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))

# Zero-shot Shift-Tol MinDiff_K peak feature
MD_all = kr['MinDiff_K']
s_mink = np.zeros(N * R, dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        d = cv2.GaussianBlur(MD_all[bi, ri, 0].astype(np.float32) / 2.5, (5, 5), 1.0)[10:-10, 10:-10]
        s_mink[bi * R + ri] = np.percentile(d, 99.8)

p6_a, p6_d, p6_b = v6['p_any_v6'].reshape(-1), v6['p_dmg_v6'].reshape(-1), v6['p_deb_v6'].reshape(-1)
p7_a, p7_d, p7_b = v7['p_any_v7'].reshape(-1), v7['p_dmg_v7'].reshape(-1), v7['p_deb_v7'].reshape(-1)
M7 = v7['M_v7_56x105'].reshape(N * R, 2, 56, 105).astype(np.float32)
m7_t1_d, m7_t1_b = M7[:, 0].reshape(N * R, -1).max(1), M7[:, 1].reshape(N * R, -1).max(1)

p9_m1 = m1['oof_p'].reshape(-1, 2)
p9_m1_3 = m1['oof_p3'].reshape(-1, 3)  # [Norm, Dmg, Deb]
p9_m2 = m2['oof_p'].reshape(-1, 2)
M9_m2 = m2['oof_m'].reshape(N * R, 2, 56, 105).astype(np.float32)
m9_t1_d, m9_t1_b = M9_m2[:, 0].reshape(N * R, -1).max(1), M9_m2[:, 1].reshape(N * R, -1).max(1)

y4max = np.maximum.reduce([y4['y222_body'], y4['y220_body'], y4['y219_body'], y4['y218_body']]).reshape(-1)
p_v2_old = rd2['oof_probs'].reshape(-1)

# Strict Nested 5-Fold Non-Negative Logistic Stacker
def fit_nn_logreg(Xtr, ytr, l2=12.0, sw=None):
    D = Xtr.shape[1]
    if sw is None: sw = np.ones(len(ytr), dtype=np.float64)
    sw_n = sw / np.mean(sw)
    def obj(params):
        w = params[:D]; b = params[D]
        z = np.clip(Xtr @ w + b, -30.0, 30.0)
        bce = np.mean(sw_n * (np.logaddexp(0.0, z) - ytr * z))
        reg = 0.5 * l2 / len(ytr) * np.sum(w ** 2)
        p = 1.0 / (1.0 + np.exp(-z))
        err = sw_n * (p - ytr) / len(ytr)
        return bce + reg, np.concatenate([Xtr.T @ err + (l2 / len(ytr)) * w, [np.sum(err)]])
    init = np.zeros(D + 1); init[:D] = 0.15
    bounds = [(0.0, 6.0)] * D + [(-10.0, 10.0)]
    res = minimize(obj, init, method='L-BFGS-B', jac=True, bounds=bounds)
    return res.x[:D], res.x[D]

def nested_oof_stack(X, y_target, hn_weight=2.0):
    oof = np.zeros(len(y_target), dtype=np.float64)
    ws = []
    sw_all = 1.0 + (hn_weight - 1.0) * HN_f
    for fold in range(5):
        va_m = (B_flat % 5) == fold; tr_m = ~va_m; tr_b = B_flat[tr_m]
        best_l2, best_pr = 16.0, -1.0
        for l2c in (4.0, 10.0, 20.0, 40.0, 80.0):
            in_oof = np.zeros(tr_m.sum())
            for inf in [k for k in range(5) if k != fold]:
                iva = (tr_b % 5) == inf; itr = ~iva
                sci = StandardScaler()
                wi, bi = fit_nn_logreg(sci.fit_transform(X[tr_m][itr]), y_target[tr_m][itr], l2=l2c, sw=sw_all[tr_m][itr])
                in_oof[iva] = 1.0 / (1.0 + np.exp(-np.clip(sci.transform(X[tr_m][iva]) @ wi + bi, -30, 30)))
            pr = pr_auc_np(y_target[tr_m], in_oof)
            if pr > best_pr: best_pr = pr; best_l2 = l2c
        sc = StandardScaler()
        w, b = fit_nn_logreg(sc.fit_transform(X[tr_m]), y_target[tr_m], l2=best_l2, sw=sw_all[tr_m])
        oof[va_m] = 1.0 / (1.0 + np.exp(-np.clip(sc.transform(X[va_m]) @ w + b, -30, 30)))
        ws.append(w)
    return oof.astype(np.float32), np.mean(ws, axis=0)

names_d = ['v7_dmg', 'v6_dmg', 'v7_t1d', 'v9_roi_d', 'v9_roi_3d', 'v9_hr2_d', 'v9_hr2_t1d', 'y4max', 'mink']
X_d = np.column_stack([
    logit_safe(p7_d), logit_safe(p6_d), logit_safe(m7_t1_d),
    logit_safe(p9_m1[:, 0]), logit_safe(p9_m1_3[:, 1]),
    logit_safe(p9_m2[:, 0]), logit_safe(m9_t1_d),
    y4max, s_mink,
])

names_b = ['v7_deb', 'v6_deb', 'v7_t1b', 'v9_roi_b', 'v9_roi_3b', 'v9_hr2_b', 'v9_hr2_t1b', 'mink']
X_b = np.column_stack([
    logit_safe(p7_b), logit_safe(p6_b), logit_safe(m7_t1_b),
    logit_safe(p9_m1[:, 1]), logit_safe(p9_m1_3[:, 2]),
    logit_safe(p9_m2[:, 1]), logit_safe(m9_t1_b),
    s_mink,
])

p9_dmg, wd = nested_oof_stack(X_d, Yd_f, hn_weight=2.0)
p9_deb, wb = nested_oof_stack(X_b, Yb_f, hn_weight=2.0)

names_a = ['p9_dmg', 'p9_deb', 'v7_any', 'v6_any', 'v9_roi_a', 'v9_roi_1mnorm', 'v9_hr2_a', 'v2_old', 'y4max', 'mink']
X_a = np.column_stack([
    logit_safe(p9_dmg), logit_safe(p9_deb),
    logit_safe(p7_a), logit_safe(p6_a),
    logit_safe(np.maximum(p9_m1[:,0], p9_m1[:,1])),
    logit_safe(1.0 - p9_m1_3[:, 0]),
    logit_safe(np.maximum(p9_m2[:,0], p9_m2[:,1])),
    logit_safe(p_v2_old), y4max, s_mink,
])
p9_any, wa = nested_oof_stack(X_a, Ya_f, hn_weight=2.0)

def report(title, pa, pd, pb):
    pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
    acc_d = (pd[pd_m] >= pb[pd_m]).mean()
    acc_b = (pb[pb_m] >  pd[pb_m]).mean()
    acc_all = ((pd[pd_m] >= pb[pd_m]).sum() + (pb[pb_m] > pd[pb_m]).sum()) / (pd_m.sum() + pb_m.sum())
    hn50 = int((pa[HN_f > 0.5] >= 0.50).sum())
    hn42 = int((pa[HN_f > 0.5] >= 0.42).sum())
    print(f"\n[{title}]")
    print(f"  ANY    | ROC={roc_auc_np(Ya_f, pa):.4f}  PR={pr_auc_np(Ya_f, pa):.4f} | R@FP10={recall_at_fp(Ya_f, pa, 10)*100:.1f}%  R@FP20={recall_at_fp(Ya_f, pa, 20)*100:.1f}%  R@FP30={recall_at_fp(Ya_f, pa, 30)*100:.1f}%  R@FP60={recall_at_fp(Ya_f, pa, 60)*100:.1f}%")
    print(f"  Damage | ROC={roc_auc_np(Yd_f, pd):.4f}  PR={pr_auc_np(Yd_f, pd):.4f} | R@FP15={recall_at_fp(Yd_f, pd, 15)*100:.1f}%")
    print(f"  Debris | ROC={roc_auc_np(Yb_f, pb):.4f}  PR={pr_auc_np(Yb_f, pb):.4f} | R@FP15={recall_at_fp(Yb_f, pb, 15)*100:.1f}%")
    print(f"  Dmg vs Deb Acc: {acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%) | Hard-Neg FP: @0.50={hn50}/22, @0.42={hn42}/22")

report("BASELINE: v6 Final Grand Ensemble", p6_a, p6_d, p6_b)
report("BASELINE: v7 Final Grand Ensemble", p7_a, p7_d, p7_b)
report("LOCAL RTX 2060 v9 Model 1 (Two-Stage 64x64 Micro-ROI Verifier)", np.maximum(p9_m1[:,0], p9_m1[:,1]), p9_m1[:,0], p9_m1[:,1])
report("LOCAL RTX 2060 v9 Model 2 (CIE-Lab + 4-Ori Stride-2 HRNet)", np.maximum(p9_m2[:,0], p9_m2[:,1]), p9_m2[:,0], p9_m2[:,1])
report("NEW v9 GRAND FUSION (v6 + v7 + Local RTX 2060 v9 Models)", p9_any, p9_dmg, p9_deb)

print("\n=== Top Feature Weights in v9 Local Grand Stacker ===")
print("  Damage:", sorted(zip(names_d, wd.round(3)), key=lambda x: -x[1]))
print("  Debris:", sorted(zip(names_b, wb.round(3)), key=lambda x: -x[1]))
print("  ANY   :", sorted(zip(names_a, wa.round(3)), key=lambda x: -x[1]))

# Save fused v9 OOF & benchmark JSON
M9_fused = (0.50 * M7 + 0.50 * M9_m2).astype(np.float16)
np.savez(
    os.path.join(V9_DIR, 'v9_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=Y_dmg, Y_deb=Y_deb, Y_any=Y_any, HARD_NEG=HN,
    p_any_v9=p9_any.reshape(N, R), p_dmg_v9=p9_dmg.reshape(N, R), p_deb_v9=p9_deb.reshape(N, R),
    M_v9_56x105=M9_fused.reshape(N, R, 2, 56, 105),
)
pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
bench = {
    "v9_local_rtx2060_grand_oof": {
        "any_roc": round(roc_auc_np(Ya_f, p9_any), 4),
        "any_pr": round(pr_auc_np(Ya_f, p9_any), 4),
        "r_fp10": round(recall_at_fp(Ya_f, p9_any, 10), 4),
        "r_fp20": round(recall_at_fp(Ya_f, p9_any, 20), 4),
        "r_fp30": round(recall_at_fp(Ya_f, p9_any, 30), 4),
        "r_fp60": round(recall_at_fp(Ya_f, p9_any, 60), 4),
        "dmg_roc": round(roc_auc_np(Yd_f, p9_dmg), 4),
        "dmg_pr": round(pr_auc_np(Yd_f, p9_dmg), 4),
        "dmg_r_fp15": round(recall_at_fp(Yd_f, p9_dmg, 15), 4),
        "deb_roc": round(roc_auc_np(Yb_f, p9_deb), 4),
        "deb_pr": round(pr_auc_np(Yb_f, p9_deb), 4),
        "deb_r_fp15": round(recall_at_fp(Yb_f, p9_deb, 15), 4),
        "cls_acc_overall": round(float(((p9_dmg[pd_m] >= p9_deb[pd_m]).sum() + (p9_deb[pb_m] > p9_dmg[pb_m]).sum()) / (pd_m.sum() + pb_m.sum())), 4),
        "hn_fp50": int((p9_any[HN_f > 0.5] >= 0.50).sum()),
    }
}
with open(os.path.join(V9_DIR, 'v9_grand_benchmark.json'), 'w') as f:
    json.dump(bench, f, indent=2)
print(f"\nSaved v9_grand_dualclass_oof.npz & v9_grand_benchmark.json in {time.time()-t0:.1f}s!")
