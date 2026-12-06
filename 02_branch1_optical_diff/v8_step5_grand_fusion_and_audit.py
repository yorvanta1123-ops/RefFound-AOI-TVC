import os, json, math, time
import numpy as np
import cv2
cv2.setNumThreads(0)
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

t0 = time.time()
print("=== v8 STEP 5: STRICT NESTED-OOF GRAND FUSION (v6 + v7 + v8 Multi-Paradigm Adaptive-KRef) & HEAD-TO-HEAD AUDIT ===", flush=True)

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V4_DIR = os.path.join(BASE, 'improved_model_v4')
V5_DIR = os.path.join(BASE, 'improved_model_v5')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V7_DIR = os.path.join(BASE, 'improved_model_v7')
V8_DIR = os.path.join(BASE, 'improved_model_v8')

y4  = np.load(os.path.join(V2_DIR, 'yolo4_aligned_1790.npz'))
rd2 = np.load(os.path.join(V2_DIR, 'refdiffnet_v2_oof.npz'))
gl4 = np.load(os.path.join(V4_DIR, 'v4_glass_resnet34_oof.npz'))
v5h = np.load(os.path.join(V5_DIR, 'v5_hierarchical_7paradigm_oof.npz'))

gd  = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
s2  = np.load(os.path.join(V6_DIR, 'refdiff_v6dual_oof.npz'))
s3  = np.load(os.path.join(V6_DIR, 'v6_step3_three_families_oof.npz'))
v6f = np.load(os.path.join(V6_DIR, 'v6_final_dualclass_oof.npz'))
v7c = np.load(os.path.join(V7_DIR, 'fullres_centernet_v7_oof.npz'))
v7g = np.load(os.path.join(V7_DIR, 'v7_grand_dualclass_oof.npz'))

v8_cn = np.load(os.path.join(V8_DIR, 'v8_siamese_convnext_oof.npz'))
v8_mf = np.load(os.path.join(V8_DIR, 'v8_multifound_crossdiff_oof.npz'))
v8_ct = np.load(os.path.join(V8_DIR, 'v8_kref_centernet_oof.npz'))
kr    = np.load(os.path.join(V8_DIR, 'v8_adaptive_kref_224x420.npz'))

valid_bnums = gd['valid_bnums']
refs = list(gd['refs'])
Y_dmg = gd['Y_dmg'].astype(np.float32)
Y_deb = gd['Y_deb'].astype(np.float32)
Y_any = gd['Y_any'].astype(np.float32)
HARD_NEG = gd['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HARD_NEG.reshape(-1)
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

# Gather ALL OOF predictions
p128 = s2['p128'].reshape(-1, 2); p192 = s2['p192'].reshape(-1, 2)
pwrn = s3['wrn_p'].reshape(-1, 2); pdno = s3['dino_p'].reshape(-1, 2); prf = s3['rf_p'].reshape(-1, 2)
p_v7 = v7c['oof_p'].reshape(-1, 2)
M_v7 = v7c['oof_m'].reshape(N * R, 2, 56, 105).astype(np.float32)
v7_t1_d, v7_t1_b = M_v7[:, 0].reshape(N * R, -1).max(1), M_v7[:, 1].reshape(N * R, -1).max(1)

p_v8_cn = v8_cn['oof_p'].reshape(-1, 2)
p_v8_mf = v8_mf['oof_p'].reshape(-1, 2)
M_v8_mf = v8_mf['oof_m'].reshape(N * R, 2, 16, 30).astype(np.float32)
mf_t1_d, mf_t1_b = M_v8_mf[:, 0].reshape(N * R, -1).max(1), M_v8_mf[:, 1].reshape(N * R, -1).max(1)

p_v8_ct = v8_ct['oof_p'].reshape(-1, 2)
M_v8_ct = v8_ct['oof_m'].reshape(N * R, 2, 56, 105).astype(np.float32)
ct_t1_d, ct_t1_b = M_v8_ct[:, 0].reshape(N * R, -1).max(1), M_v8_ct[:, 1].reshape(N * R, -1).max(1)

y4max = np.maximum.reduce([y4['y222_body'], y4['y220_body'], y4['y219_body'], y4['y218_body']]).reshape(-1)
y4mean = 0.25 * (y4['y222_body'] + y4['y220_body'] + y4['y219_body'] + y4['y218_body']).reshape(-1)
p_v2_old = rd2['oof_probs'].reshape(-1)
p_v4_old = gl4['v4_grand_ens'].reshape(-1)
p_v5_old = v5h['v5_hier_prob'].reshape(-1)

# Non-negative L2 logistic regression + strict nested 5-fold OOF stacker (exact v7 protocol!)
def fit_nn_logreg(Xtr, ytr, l2=6.0, sw=None):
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

def nested_oof_stack(X, y_target, hn_weight=1.0):
    oof = np.zeros(len(y_target), dtype=np.float64)
    ws = []
    sw_all = 1.0 + (hn_weight - 1.0) * HN_f
    for fold in range(5):
        va_m = (B_flat % 5) == fold; tr_m = ~va_m; tr_b = B_flat[tr_m]
        best_l2, best_pr = 12.0, -1.0
        for l2c in (3.0, 8.0, 16.0, 32.0, 64.0):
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

# Build Full v8 Feature Matrices (strictly per-target!)
names_dmg = ['v6_128_d','v6_192_d','v6_wrn_d','v6_dino_d','v6_rf_d','v7_ct_d','v7_t1_d',
             'v8_cn_d','v8_mf_d','v8_mf_t1d','v8_ct_d','v8_ct_t1d','v5_old','v4_old','y4max','mink']
X_dmg = np.column_stack([
    logit_safe(p128[:,0]), logit_safe(p192[:,0]), logit_safe(pwrn[:,0]), logit_safe(pdno[:,0]), logit_safe(prf[:,0]),
    logit_safe(p_v7[:,0]), logit_safe(v7_t1_d),
    logit_safe(p_v8_cn[:,0]), logit_safe(p_v8_mf[:,0]), logit_safe(mf_t1_d),
    logit_safe(p_v8_ct[:,0]), logit_safe(ct_t1_d),
    logit_safe(p_v5_old), logit_safe(p_v4_old), y4max, s_mink,
])

names_deb = ['v6_128_b','v6_192_b','v6_wrn_b','v6_dino_b','v6_rf_b','v7_ct_b','v7_t1_b',
             'v8_cn_b','v8_mf_b','v8_mf_t1b','v8_ct_b','v8_ct_t1b','v5_old','mink']
X_deb = np.column_stack([
    logit_safe(p128[:,1]), logit_safe(p192[:,1]), logit_safe(pwrn[:,1]), logit_safe(pdno[:,1]), logit_safe(prf[:,1]),
    logit_safe(p_v7[:,1]), logit_safe(v7_t1_b),
    logit_safe(p_v8_cn[:,1]), logit_safe(p_v8_mf[:,1]), logit_safe(mf_t1_b),
    logit_safe(p_v8_ct[:,1]), logit_safe(ct_t1_b),
    logit_safe(p_v5_old), s_mink,
])

p_dmg_v8, w_dmg = nested_oof_stack(X_dmg, Yd_f, hn_weight=2.0)
p_deb_v8, w_deb = nested_oof_stack(X_deb, Yb_f, hn_weight=2.0)

names_any = ['p_dmg_v8','p_deb_v8','v6_128_a','v6_192_a','v6_wrn_a','v6_dino_a','v6_rf_a',
             'v7_ct_a','v8_cn_a','v8_mf_a','v8_ct_a','v5_old','v4_old','v2_old','y4max','y4mean','mink']
X_any = np.column_stack([
    logit_safe(p_dmg_v8), logit_safe(p_deb_v8),
    logit_safe(np.maximum(p128[:,0], p128[:,1])), logit_safe(np.maximum(p192[:,0], p192[:,1])),
    logit_safe(np.maximum(pwrn[:,0], pwrn[:,1])), logit_safe(np.maximum(pdno[:,0], pdno[:,1])),
    logit_safe(np.maximum(prf[:,0], prf[:,1])), logit_safe(np.maximum(p_v7[:,0], p_v7[:,1])),
    logit_safe(np.maximum(p_v8_cn[:,0], p_v8_cn[:,1])), logit_safe(np.maximum(p_v8_mf[:,0], p_v8_mf[:,1])),
    logit_safe(np.maximum(p_v8_ct[:,0], p_v8_ct[:,1])),
    logit_safe(p_v5_old), logit_safe(p_v4_old), logit_safe(p_v2_old), y4max, y4mean, s_mink,
])
p_any_v8, w_any = nested_oof_stack(X_any, Ya_f, hn_weight=2.0)

# ALSO evaluate Deployable Lightweight Offline Ensemble (v6_128 + v6_192 + v7_ct + v8_ct -> only 20 compact checkpoints!)
X_dep_d = np.column_stack([logit_safe(p128[:,0]), logit_safe(p192[:,0]), logit_safe(p_v7[:,0]), logit_safe(p_v8_ct[:,0]), s_mink])
X_dep_b = np.column_stack([logit_safe(p128[:,1]), logit_safe(p192[:,1]), logit_safe(p_v7[:,1]), logit_safe(p_v8_ct[:,1]), s_mink])
p_dep_d, wd_dep = nested_oof_stack(X_dep_d, Yd_f, hn_weight=2.0)
p_dep_b, wb_dep = nested_oof_stack(X_dep_b, Yb_f, hn_weight=2.0)
p_dep_a = np.maximum(p_dep_d, p_dep_b)

# Compare against current deployed offline tool (v6_128 + v6_192 + v7_ct simple average!)
p_old_tool_d = 0.36 * p128[:,0] + 0.32 * p192[:,0] + 0.32 * p_v7[:,0]
p_old_tool_b = 0.36 * p128[:,1] + 0.32 * p192[:,1] + 0.32 * p_v7[:,1]
p_old_tool_a = np.maximum(p_old_tool_d, p_old_tool_b)

# ALSO evaluate Clean Fixed-Weight Offline Upgrade (v6_128 + v6_192 + v7_ct + v8_ct + v8_mf)
p_v8_tool_d = 0.25 * p128[:,0] + 0.22 * p192[:,0] + 0.18 * p_v7[:,0] + 0.18 * p_v8_ct[:,0] + 0.17 * p_v8_mf[:,0]
p_v8_tool_b = 0.18 * p128[:,1] + 0.18 * p192[:,1] + 0.16 * p_v7[:,1] + 0.24 * p_v8_ct[:,1] + 0.24 * p_v8_mf[:,1]
p_v8_tool_a = np.maximum(p_v8_tool_d, p_v8_tool_b)

# ALSO evaluate Clean Fixed-Weight Offline 4-CNN (zero foundation model needed in CPU offline tool!)
p_v8_4cnn_d = 0.28 * p128[:,0] + 0.26 * p192[:,0] + 0.22 * p_v7[:,0] + 0.24 * p_v8_ct[:,0]
p_v8_4cnn_b = 0.22 * p128[:,1] + 0.22 * p192[:,1] + 0.22 * p_v7[:,1] + 0.34 * p_v8_ct[:,1]
p_v8_4cnn_a = np.maximum(p_v8_4cnn_d, p_v8_4cnn_b)

def report(title, pa, pd, pb):
    pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
    acc_d = (pd[pd_m] >= pb[pd_m]).mean()
    acc_b = (pb[pb_m] >  pd[pb_m]).mean()
    acc_all = ((pd[pd_m] >= pb[pd_m]).sum() + (pb[pb_m] > pd[pb_m]).sum()) / (pd_m.sum() + pb_m.sum())
    hn_fp50 = int((pa[HN_f > 0.5] >= 0.50).sum())
    hn_fp42 = int((pa[HN_f > 0.5] >= 0.42).sum())
    print(f"\n[{title}]")
    print(f"  ANY    | ROC={roc_auc_np(Ya_f, pa):.4f}  PR={pr_auc_np(Ya_f, pa):.4f} | R@FP10={recall_at_fp(Ya_f, pa, 10)*100:.1f}%  R@FP20={recall_at_fp(Ya_f, pa, 20)*100:.1f}%  R@FP30={recall_at_fp(Ya_f, pa, 30)*100:.1f}%  R@FP60={recall_at_fp(Ya_f, pa, 60)*100:.1f}%")
    print(f"  Damage | ROC={roc_auc_np(Yd_f, pd):.4f}  PR={pr_auc_np(Yd_f, pd):.4f} | R@FP15={recall_at_fp(Yd_f, pd, 15)*100:.1f}%")
    print(f"  Debris | ROC={roc_auc_np(Yb_f, pb):.4f}  PR={pr_auc_np(Yb_f, pb):.4f} | R@FP15={recall_at_fp(Yb_f, pb, 15)*100:.1f}%")
    print(f"  Dmg vs Deb Acc: {acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%) | Hard-Neg FP: @0.50={hn_fp50}/22, @0.42={hn_fp42}/22")

report("BASELINE: v6 Final Grand Ensemble", v6f['p_any_v6'].reshape(-1), v6f['p_dmg_v6'].reshape(-1), v6f['p_deb_v6'].reshape(-1))
report("BASELINE: v7 Final Grand Ensemble", v7g['p_any_v7'].reshape(-1), v7g['p_dmg_v7'].reshape(-1), v7g['p_deb_v7'].reshape(-1))
report("NEW v8 FULL GRAND ENSEMBLE (Nested OOF: v6+v7+v8 All Paradigms)", p_any_v8, p_dmg_v8, p_deb_v8)
report("DEPLOYABLE COMPARISON: Current v7 Offline Tool (v6_128+192+v7)", p_old_tool_a, p_old_tool_d, p_old_tool_b)
report("DEPLOYABLE COMPARISON: New v8 4-CNN Offline Tool (+v8_kref_ct)", p_v8_4cnn_a, p_v8_4cnn_d, p_v8_4cnn_b)
report("DEPLOYABLE COMPARISON: New v8 5-Model Tool (+v8_ct +v8_mf)", p_v8_tool_a, p_v8_tool_d, p_v8_tool_b)

print("\n=== Top Feature Weights in v8 Full Grand Stacker ===")
print("  Damage:", sorted(zip(names_dmg, w_dmg.round(3)), key=lambda x: -x[1])[:8])
print("  Debris:", sorted(zip(names_deb, w_deb.round(3)), key=lambda x: -x[1])[:8])
print("  ANY   :", sorted(zip(names_any, w_any.round(3)), key=lambda x: -x[1])[:8])

# Specific hard-case audit: missed micro-corners, confused debris, and hard-negatives!
print("\n=== TARGETED HARD-CASE AUDIT (v7 Grand -> v8 Grand) ===")
p_any_7, p_dmg_7, p_deb_7 = v7g['p_any_v7'].reshape(-1), v7g['p_dmg_v7'].reshape(-1), v7g['p_deb_v7'].reshape(-1)
cases = [
    ("HardNeg", 151, "CN4"), ("HardNeg", 48, "CN4"), ("HardNeg", 55, "CN4"), ("HardNeg", 48, "CN2"),
    ("MicroDmg", 38, "CN8"), ("MicroDmg", 42, "CN8"), ("MicroDmg", 47, "CN8"), ("MicroDmg", 147, "CN8"),
    ("ConfDeb", 18, "CN8"), ("ConfDeb", 127, "CN4"), ("ConfDeb", 88, "CN6"), ("ConfDeb", 138, "CN2"),
    ("MicroDeb", 58, "CN6"), ("MicroDeb", 145, "CN2"), ("MicroDeb", 147, "CN1"),
]
for tag, bn, rn in cases:
    fi = b2i[bn] * R + r2i[rn]
    print(f"  [{tag:8s}] B{bn:03d} {rn:4s} | v7: any={p_any_7[fi]:.3f} (d={p_dmg_7[fi]:.2f},b={p_deb_7[fi]:.2f}) -> v8: any={p_any_v8[fi]:.3f} (d={p_dmg_v8[fi]:.2f},b={p_deb_v8[fi]:.2f}) | v8_mf=(d={p_v8_mf[fi,0]:.2f},b={p_v8_mf[fi,1]:.2f}) v8_ct=(d={p_v8_ct[fi,0]:.2f},b={p_v8_ct[fi,1]:.2f})")

# Fuse high-res 56x105 spatial heatmap (v7 + v8_ct + upsampled v8_mf)
M_v8_fused = np.zeros((N * R, 2, 56, 105), dtype=np.float32)
for i in range(N * R):
    for c in (0, 1):
        mf_up = cv2.resize(M_v8_mf[i, c], (105, 56), interpolation=cv2.INTER_LINEAR)
        M_v8_fused[i, c] = 0.42 * M_v8_ct[i, c] + 0.33 * M_v7[i, c] + 0.25 * mf_up

np.savez(
    os.path.join(V8_DIR, 'v8_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=Y_dmg, Y_deb=Y_deb, Y_any=Y_any,
    p_any_v8=p_any_v8.reshape(N, R),
    p_dmg_v8=p_dmg_v8.reshape(N, R),
    p_deb_v8=p_deb_v8.reshape(N, R),
    M_v8_56x105=M_v8_fused.reshape(N, R, 2, 56, 105).astype(np.float16),
)
print(f"\nSaved v8_grand_dualclass_oof.npz in {time.time()-t0:.1f}s!")
