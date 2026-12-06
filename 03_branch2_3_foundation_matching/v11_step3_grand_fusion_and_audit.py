import os, json, time
import numpy as np

t0 = time.time()
print("=== v11 STEP 3 (LOCAL RTX 2060): STRICT NESTED 5-FOLD SOFT-CLIPPED RESIDUAL LOGIT GRAND FUSION (v7 + v9 + v10 + v11 Multi-Scale DINOv2-Reg4 + HR WRN50 + 244M OOF-Guided Tri-Foundation Verifier) ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V6_DIR  = os.path.join(BASE, 'improved_model_v6')
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')
V11_DIR = os.path.join(BASE, 'improved_model_v11')

v6    = np.load(os.path.join(V6_DIR,  'v6_final_dualclass_oof.npz'))
v7    = np.load(os.path.join(V7_DIR,  'v7_grand_dualclass_oof.npz'))
v9m1  = np.load(os.path.join(V9_DIR,  'v9_micro_roi_verifier_oof.npz'))
v9m2  = np.load(os.path.join(V9_DIR,  'v9_freqlab_stride2_oof.npz'))
v10s  = np.load(os.path.join(V10_DIR, 'v10_symdiff_anat_oof.npz'))
v10b  = np.load(os.path.join(V10_DIR, 'v10_bayesian_dmg_vs_deb_oof.npz'))
v11m  = np.load(os.path.join(V11_DIR, 'v11_2x_dinov2_wrn_oof.npz'))
v11f  = np.load(os.path.join(V11_DIR, 'v11_foundation_bayesian_and_veto_oof.npz'))
v11t  = np.load(os.path.join(V11_DIR, 'v11_trifoundation_guided_oof.npz'))

valid_bnums = v6['valid_bnums']; refs = list(v6['refs'])
Yd = v6['Y_dmg'].reshape(-1).astype(np.float32)
Yb = v6['Y_deb'].reshape(-1).astype(np.float32)
Ya = v6['Y_any'].reshape(-1).astype(np.float32)
HN = v6['HARD_NEG'].reshape(-1).astype(np.float32)
N, R = v6['Y_any'].shape
B_flat = np.repeat(valid_bnums, R)
b2i = {int(b): i for i, b in enumerate(valid_bnums)}
r2i = {r: i for i, r in enumerate(refs)}
pd_m = (Yd > 0.5) & (Yb < 0.5); pb_m = (Yb > 0.5) & (Yd < 0.5); pure = pd_m | pb_m

def roc(y, s):
    o = np.argsort(-s); yt = y[o]
    return float(np.trapezoid(np.cumsum(yt)/max(1.0,yt.sum()), np.cumsum(1-yt)/max(1.0,(1-yt).sum())))
def pr(y, s):
    o = np.argsort(-s); yt = y[o]
    tp = np.cumsum(yt); return float(np.sum((tp/np.arange(1,len(yt)+1)) * np.diff(np.concatenate([[0.0], tp/max(1.0,yt.sum())]))))
def rfp(y, s, k):
    o = np.argsort(-s); yt = y[o]; fp = np.cumsum(1-yt); tp = np.cumsum(yt)
    v = np.where(fp <= k)[0]; return float(tp[v[-1]]/max(1.0,yt.sum())) if len(v) else 0.0
def lg(p, eps=1e-4): p = np.clip(p, eps, 1-eps); return np.log(p/(1-p))
def sig(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

p7a, p7d, p7b          = v7['p_any_v7'].reshape(-1), v7['p_dmg_v7'].reshape(-1), v7['p_deb_v7'].reshape(-1)
m1d, m1b               = v9m1['oof_p'].reshape(-1,2)[:,0], v9m1['oof_p'].reshape(-1,2)[:,1]; m1a = np.maximum(m1d, m1b)
m2d, m2b               = v9m2['oof_p'].reshape(-1,2)[:,0], v9m2['oof_p'].reshape(-1,2)[:,1]; m2a = np.maximum(m2d, m2b)
s10d, s10b             = v10s['oof_p'].reshape(-1,2)[:,0], v10s['oof_p'].reshape(-1,2)[:,1]; s10a = np.maximum(s10d, s10b)
d11d, d11b             = v11m['oof_p'].reshape(-1,2)[:,0], v11m['oof_p'].reshape(-1,2)[:,1]; d11a = np.maximum(d11d, d11b)
v11_va, v11_vd, v11_vb = v11f['p_any_veto_v11'].reshape(-1), v11f['p_dmg_veto_v11'].reshape(-1), v11f['p_deb_veto_v11'].reshape(-1)
t11_a, t11_d, t11_b    = v11t['p_any_tri'].reshape(-1), v11t['p_dmg_tri'].reshape(-1), v11t['p_deb_tri'].reshape(-1)

# Combined Bayesian P(Debris | Defect): Zero-Shot Dual-Found + OOF-Guided Tri-Found + Patch-CNN
pb_c10 = v10b['p_deb_given_def'].reshape(-1)
pb_c11 = v11f['p_deb_given_def_v11'].reshape(-1)
pb_tri = v11t['p_deb_given_def_tri'].reshape(-1)
pb_cond = 0.25 * pb_c10 + 0.45 * pb_c11 + 0.30 * pb_tri

# Strict Nested 5-Fold Soft-Clipped (eps=5e-3 -> [-5.3, +5.3]) Residual Logit Coordinate-Ascent Blend
def nested_pr_blend(base_p, comps, y, w_grid=(0.0, 0.08, 0.16, 0.25, 0.38, 0.55), eps=5e-3):
    zb = lg(base_p, 1e-4); zcs = [lg(c, eps) for c in comps]
    oof = np.zeros_like(base_p, dtype=np.float64)
    chosen = []
    for fold in range(5):
        va = (B_flat % 5) == fold; tr = ~va
        ws = [0.0] * len(zcs)
        for _pass in range(2):
            for ci in range(len(zcs)):
                best_sc, best_v = -1.0, ws[ci]
                for v in w_grid:
                    wt = ws.copy(); wt[ci] = v
                    s_tr = zb[tr] + sum(wt[k] * zcs[k][tr] for k in range(len(zcs)))
                    sc = pr(y[tr], s_tr) + 0.30 * roc(y[tr], s_tr) + 0.15 * rfp(y[tr], s_tr, 15)
                    if sc > best_sc: best_sc = sc; best_v = v
                ws[ci] = best_v
        chosen.append(ws)
        oof[va] = sig((zb[va] + sum(ws[k] * zcs[k][va] for k in range(len(zcs)))) / (1.0 + sum(ws)))
    return oof.astype(np.float32), chosen

oa, ca = nested_pr_blend(p7a, [m1a, m2a, s10a, d11a, v11_va, t11_a], Ya)
p_d_bay = np.clip(oa * (1.0 - pb_cond), 1e-4, 1-1e-4)
p_b_bay = np.clip(oa * pb_cond,         1e-4, 1-1e-4)
od, cd = nested_pr_blend(p7d, [m1d, m2d, s10d, d11d, v11_vd, t11_d, p_d_bay], Yd)
ob, cb = nested_pr_blend(p7b, [m1b, m2b, s10b, d11b, v11_vb, t11_b, p_b_bay], Yb)

# Strict Nested 5-Fold Pure Damage-vs-Debris Classification with Prior-Calibrated Threshold
z_cls_raw = (0.40 * (lg(ob, 1e-4) - lg(od, 1e-4))
           + 0.15 * (lg(d11b, 5e-3) - lg(d11d, 5e-3))
           + 0.25 * lg(pb_c11, 5e-3)
           + 0.12 * lg(pb_tri, 5e-3)
           + 0.08 * lg(pb_c10, 5e-3))
p_cls_deb = np.zeros(len(Ya), dtype=np.float32)
ths = []
for fold in range(5):
    va = (B_flat % 5) == fold; tr_p = (~va) & pure
    best_a, best_th = -1.0, 0.0
    for th in np.linspace(-1.2, 1.2, 49):
        acc = ((z_cls_raw[tr_p] >= th) == (Yb[tr_p] > 0.5)).mean()
        if acc > best_a: best_a = acc; best_th = th
    ths.append(best_th)
    p_cls_deb[va] = sig(z_cls_raw[va] - best_th)

def rep(t, pa, pd, pb, pcd=None):
    if pcd is None:
        ad = (pd[pd_m]>=pb[pd_m]).mean(); ab = (pb[pb_m]>pd[pb_m]).mean()
        aa = ((pd[pd_m]>=pb[pd_m]).sum() + (pb[pb_m]>pd[pb_m]).sum()) / (pd_m.sum()+pb_m.sum())
    else:
        ad = (pcd[pd_m]<0.5).mean(); ab = (pcd[pb_m]>=0.5).mean()
        aa = ((pcd[pd_m]<0.5).sum() + (pcd[pb_m]>=0.5).sum()) / (pd_m.sum()+pb_m.sum())
    cls_auc = roc(Yb[pure], pcd[pure] if pcd is not None else (lg(pb)-lg(pd))[pure])
    print(f"\n[{t}]")
    print(f"  ANY    | ROC={roc(Ya,pa):.4f}  PR={pr(Ya,pa):.4f} | R@FP10={rfp(Ya,pa,10)*100:.1f}%  R@FP20={rfp(Ya,pa,20)*100:.1f}%  R@FP30={rfp(Ya,pa,30)*100:.1f}%  R@FP60={rfp(Ya,pa,60)*100:.1f}%")
    print(f"  Damage | ROC={roc(Yd,pd):.4f}  PR={pr(Yd,pd):.4f} | R@FP15={rfp(Yd,pd,15)*100:.1f}%")
    print(f"  Debris | ROC={roc(Yb,pb):.4f}  PR={pr(Yb,pb):.4f} | R@FP15={rfp(Yb,pb,15)*100:.1f}%")
    print(f"  Dmg vs Deb: AUC={cls_auc:.4f} Acc={aa*100:.1f}% (PureDmg={ad*100:.1f}%, PureDeb={ab*100:.1f}%) | Hard-Neg FP: @0.50={(pa[HN>0.5]>=0.50).sum()}/22, @0.42={(pa[HN>0.5]>=0.42).sum()}/22")

rep("BASELINE: v7 Server Grand Ensemble", p7a, p7d, p7b)
rep("v11 Model 1 Standalone (Multi-Scale DINOv2-Reg4 + HR WRN50-L2)", d11a, d11d, d11b)
rep("v11 Model 2 Standalone (Foundation Hotspot Veto + Bayesian P(Deb|Def))", v11_va, v11_vd, v11_vb, pb_c11)
rep("v11 Model 3 Standalone (244M OOF-Guided Tri-Foundation Verifier)", t11_a, t11_d, t11_b, pb_tri)
rep("NEW v11 GRAND FUSION (v7 + v9 + v10 + v11 Multi-Scale DINOv2 + WRN50 + 244M Tri-Foundation)", oa, od, ob, p_cls_deb)

print("\n=== Mean Nested Weights ===")
print("  ANY [v9_roi, v9_hr2, v10_sym, v11_2xDino, v11_veto, v11_triGuided]:", np.mean(ca, axis=0).round(3))
print("  DMG [v9_roi, v9_hr2, v10_sym, v11_2xDino, v11_veto, v11_triGuided, bayes_d]:", np.mean(cd, axis=0).round(3))
print("  DEB [v9_roi, v9_hr2, v10_sym, v11_2xDino, v11_veto, v11_triGuided, bayes_b]:", np.mean(cb, axis=0).round(3))
print("  CLS Threshold mean:", round(float(np.mean(ths)), 3))

print("\n=== TARGETED HARD-CASE AUDIT (v7 -> v11 Grand + v11 Foundation Models) ===")
cases = [
    ("HardNeg",  48, "CN4"), ("HardNeg", 151, "CN4"), ("HardNeg",  55, "CN4"), ("HardNeg",  68, "CN2"), ("HardNeg",  48, "CN2"),
    ("MicroDmg", 38, "CN8"), ("MicroDmg", 42, "CN8"), ("MicroDmg", 47, "CN8"), ("MicroDmg", 147, "CN8"), ("MicroBoth",127, "CN8"),
    ("Deb->Dmg", 18, "CN8"), ("Deb->Dmg",127, "CN4"), ("Deb->Dmg", 88, "CN6"), ("Deb->Dmg",  93, "CN2"), ("Deb->Dmg",138, "CN2"),
    ("Dmg->Deb", 48, "CN9"), ("Dmg->Deb", 80, "CN6"), ("Dmg->Deb", 86, "CN2"),
    ("MicroDeb", 58, "CN6"), ("MicroDeb",145, "CN2"), ("MicroDeb",147, "CN1"),
]
for tag, bn, rn in cases:
    fi = b2i[bn] * R + r2i[rn]
    pred_cls = "DEB" if p_cls_deb[fi] >= 0.5 else "DMG"
    print(f"  [{tag:9s}] B{bn:03d} {rn:4s} | v7={p7a[fi]:.3f}(d={p7d[fi]:.2f},b={p7b[fi]:.2f}) -> v11={oa[fi]:.3f}(d={od[fi]:.2f},b={ob[fi]:.2f}) | 2xDino=({d11d[fi]:.2f},{d11b[fi]:.2f}) Tri={t11_a[fi]:.2f} -> Cls={pred_cls}({p_cls_deb[fi]:.2f})")

np.savez(
    os.path.join(V11_DIR, 'v11_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=v6['Y_dmg'], Y_deb=v6['Y_deb'], Y_any=v6['Y_any'], HARD_NEG=v6['HARD_NEG'],
    p_any_v11=oa.reshape(N, R), p_dmg_v11=od.reshape(N, R), p_deb_v11=ob.reshape(N, R),
    p_cls_deb_v11=p_cls_deb.reshape(N, R),
)

bench = {
    'device': 'NVIDIA GeForce RTX 2060 (6 GB VRAM, Local PC)',
    'foundation_backbones': [
        'vit_base_patch14_reg4_dinov2.lvd142m (86M)',
        'convnext_base.fb_in22k_ft_in1k (89M)',
        'wide_resnet50_2 (69M)',
    ],
    'v11_grand_oof': {
        'any_roc': round(roc(Ya,oa),4), 'any_pr': round(pr(Ya,oa),4),
        'r_fp10': round(rfp(Ya,oa,10),4), 'r_fp20': round(rfp(Ya,oa,20),4), 'r_fp30': round(rfp(Ya,oa,30),4), 'r_fp60': round(rfp(Ya,oa,60),4),
        'dmg_roc': round(roc(Yd,od),4), 'dmg_pr': round(pr(Yd,od),4), 'dmg_r_fp15': round(rfp(Yd,od,15),4),
        'deb_roc': round(roc(Yb,ob),4), 'deb_pr': round(pr(Yb,ob),4), 'deb_r_fp15': round(rfp(Yb,ob,15),4),
        'cls_auc': round(roc(Yb[pure], p_cls_deb[pure]), 4),
        'cls_acc_overall': round(float(((p_cls_deb[pd_m]<0.5).sum()+(p_cls_deb[pb_m]>=0.5).sum())/(pd_m.sum()+pb_m.sum())),4),
        'cls_acc_pure_dmg': round(float((p_cls_deb[pd_m]<0.5).mean()),4),
        'cls_acc_pure_deb': round(float((p_cls_deb[pb_m]>=0.5).mean()),4),
        'hn_fp50': int((oa[HN>0.5]>=0.50).sum()),
        'hn_fp42': int((oa[HN>0.5]>=0.42).sum()),
    },
    'v11_2x_dinov2_standalone_oof': {
        'any_roc': round(roc(Ya,d11a),4), 'any_pr': round(pr(Ya,d11a),4),
        'r_fp10': round(rfp(Ya,d11a,10),4), 'r_fp20': round(rfp(Ya,d11a,20),4), 'r_fp30': round(rfp(Ya,d11a,30),4),
        'dmg_roc': round(roc(Yd,d11d),4), 'dmg_pr': round(pr(Yd,d11d),4),
        'deb_roc': round(roc(Yb,d11b),4), 'deb_pr': round(pr(Yb,d11b),4),
        'cls_acc_overall': round(float(((d11d[pd_m]>=d11b[pd_m]).sum()+(d11b[pb_m]>d11d[pb_m]).sum())/(pd_m.sum()+pb_m.sum())),4),
        'cls_acc_pure_deb': round(float((d11b[pb_m]>d11d[pb_m]).mean()),4),
        'hn_fp50': int((d11a[HN>0.5]>=0.50).sum()),
    },
    'v11_foundation_bayesian_oof': {
        'any_roc': round(roc(Ya,v11_va),4), 'any_pr': round(pr(Ya,v11_va),4),
        'dmg_vs_deb_auc': round(roc(Yb[pure], pb_c11[pure]), 4),
        'dmg_vs_deb_acc': round(float(((pb_c11[pure]>=0.5)==(Yb[pure]>0.5)).mean()), 4),
        'hn_fp50': int((v11_va[HN>0.5]>=0.50).sum()),
    },
    'v11_trifoundation_guided_oof': {
        'any_roc': round(roc(Ya,t11_a),4), 'any_pr': round(pr(Ya,t11_a),4),
        'dmg_roc': round(roc(Yd,t11_d),4), 'dmg_pr': round(pr(Yd,t11_d),4),
        'deb_roc': round(roc(Yb,t11_b),4), 'deb_pr': round(pr(Yb,t11_b),4),
        'dmg_vs_deb_auc': round(roc(Yb[pure], pb_tri[pure]), 4),
        'dmg_vs_deb_acc': round(float(((pb_tri[pure]>=0.5)==(Yb[pure]>0.5)).mean()), 4),
        'hn_fp50': int((t11_a[HN>0.5]>=0.50).sum()),
    },
}
with open(os.path.join(V11_DIR, 'v11_grand_benchmark.json'), 'w') as f:
    json.dump(bench, f, indent=2)
print(f"\nSaved v11_grand_dualclass_oof.npz & v11_grand_benchmark.json in {time.time()-t0:.1f}s!")
