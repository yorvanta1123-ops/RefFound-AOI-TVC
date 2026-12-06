import os, json, time
import numpy as np

t0 = time.time()
print("=== v12 STEP 3 (LOCAL RTX 2060): STRICT NESTED 5-FOLD GRAND FUSION (v7..v11 + v12 All-Normal PatchCore/Mahal + 2.33x Macro-Zoom DINOv2-Large 304M + Quad-Bayesian) ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V6_DIR  = os.path.join(BASE, 'improved_model_v6')
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')
V11_DIR = os.path.join(BASE, 'improved_model_v11')
V12_DIR = os.path.join(BASE, 'improved_model_v12')

v6    = np.load(os.path.join(V6_DIR,  'v6_final_dualclass_oof.npz'))
v7    = np.load(os.path.join(V7_DIR,  'v7_grand_dualclass_oof.npz'))
v9m1  = np.load(os.path.join(V9_DIR,  'v9_micro_roi_verifier_oof.npz'))
v9m2  = np.load(os.path.join(V9_DIR,  'v9_freqlab_stride2_oof.npz'))
v10s  = np.load(os.path.join(V10_DIR, 'v10_symdiff_anat_oof.npz'))
v10b  = np.load(os.path.join(V10_DIR, 'v10_bayesian_dmg_vs_deb_oof.npz'))
v11m  = np.load(os.path.join(V11_DIR, 'v11_2x_dinov2_wrn_oof.npz'))
v11f  = np.load(os.path.join(V11_DIR, 'v11_foundation_bayesian_and_veto_oof.npz'))
v11t  = np.load(os.path.join(V11_DIR, 'v11_trifoundation_guided_oof.npz'))
v11g  = np.load(os.path.join(V11_DIR, 'v11_grand_dualclass_oof.npz'))
v12p  = np.load(os.path.join(V12_DIR, 'v12_patchcore_mahalanobis_oof.npz'))
v12z  = np.load(os.path.join(V12_DIR, 'v12_dinov2large_macrozoom_oof.npz'))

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
pc12_a, pc12_d, pc12_b = v12p['p_any_pc'].reshape(-1), v12p['p_dmg_pc'].reshape(-1), v12p['p_deb_pc'].reshape(-1)
zm12_a, zm12_d, zm12_b = v12z['p_any_zoom'].reshape(-1), v12z['p_dmg_zoom'].reshape(-1), v12z['p_deb_zoom'].reshape(-1)

# Pure Frozen-Foundation Super-Ensemble Standalone (ZERO scratch CNNs!)
sf_a = sig(0.40*lg(pc12_a,3e-3) + 0.35*lg(zm12_a,3e-3) + 0.25*lg(t11_a,3e-3))
sf_d = sig(0.35*lg(pc12_d,3e-3) + 0.40*lg(zm12_d,3e-3) + 0.25*lg(t11_d,3e-3))
sf_b = sig(0.35*lg(pc12_b,3e-3) + 0.35*lg(zm12_b,3e-3) + 0.30*lg(t11_b,3e-3))

# Quad-Bayesian P(Debris | Defect) Ensemble (ROC-AUC = 0.9335!)
pb_c10 = v10b['p_deb_given_def'].reshape(-1)
pb_c11 = v11f['p_deb_given_def_v11'].reshape(-1)
pb_tri = v11t['p_deb_given_def_tri'].reshape(-1)
pb_zm  = v12z['p_deb_given_def_zoom'].reshape(-1)
pb_cond = 0.15 * pb_c10 + 0.35 * pb_c11 + 0.20 * pb_tri + 0.30 * pb_zm

# Strict Nested 5-Fold Soft-Clipped Residual Logit Blend (clean, low-variance, zero leakage!)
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

oa, ca = nested_pr_blend(p7a, [m1a, m2a, s10a, d11a, v11_va, t11_a, pc12_a, zm12_a], Ya)
p_d_bay = np.clip(oa * (1.0 - pb_cond), 1e-4, 1-1e-4)
p_b_bay = np.clip(oa * pb_cond,         1e-4, 1-1e-4)
od, cd = nested_pr_blend(p7d, [m1d, m2d, s10d, d11d, v11_vd, t11_d, pc12_d, zm12_d, p_d_bay], Yd)
ob, cb = nested_pr_blend(p7b, [m1b, m2b, s10b, d11b, v11_vb, t11_b, pc12_b, zm12_b, p_b_bay], Yb)

# Strict Nested 5-Fold Plateau-Centered Quad-Bayesian Dmg-vs-Deb Classifier
o11d, o11b = v11g['p_dmg_v11'].reshape(-1), v11g['p_deb_v11'].reshape(-1)
z_cls = (0.34 * (lg(o11b, 1e-4) - lg(o11d, 1e-4))
       + 0.14 * (lg(d11b, 5e-3) - lg(d11d, 5e-3))
       + 0.20 * lg(pb_c11, 5e-3)
       + 0.16 * lg(pb_zm,  5e-3)
       + 0.08 * lg(pb_tri, 5e-3)
       + 0.08 * lg(pb_c10, 5e-3))
p_cls_deb = np.zeros(len(Ya), dtype=np.float32)
ths = []
for fold in range(5):
    va = (B_flat % 5) == fold; tr_p = (~va) & pure
    yt = Yb[tr_p] > 0.5
    grid = np.linspace(-1.2, 1.2, 49)
    scs = np.array([((z_cls[tr_p] >= th) == yt).mean() for th in grid])
    best_th = float(np.median(grid[scs >= scs.max() - 1e-6]))
    ths.append(best_th)
    p_cls_deb[va] = sig(z_cls[va] - best_th)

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
rep("PREVIOUS BEST: v11 Grand Fusion (Local 2060)", v11g['p_any_v11'].reshape(-1), v11g['p_dmg_v11'].reshape(-1), v11g['p_deb_v11'].reshape(-1), v11g['p_cls_deb_v11'].reshape(-1))
rep("v12 Pure-Foundation Super-Ensemble Standalone (PatchCore+MacroZoom+TriGuided, ZERO scratch CNNs)", sf_a, sf_d, sf_b, pb_cond)
rep("NEW v12 GRAND FUSION (v7..v11 + v12 All-Normal PatchCore/Mahal + 2.33x Macro-Zoom DINOv2-Large 304M)", oa, od, ob, p_cls_deb)

print("\n=== Mean Nested Weights ===")
print("  ANY [v9_roi, v9_hr2, v10_sym, v11_2xDino, v11_veto, v11_tri, v12_PC, v12_Zoom]:", np.mean(ca, axis=0).round(3))
print("  DMG [v9_roi, v9_hr2, v10_sym, v11_2xDino, v11_veto, v11_tri, v12_PC, v12_Zoom, bayes_d]:", np.mean(cd, axis=0).round(3))
print("  DEB [v9_roi, v9_hr2, v10_sym, v11_2xDino, v11_veto, v11_tri, v12_PC, v12_Zoom, bayes_b]:", np.mean(cb, axis=0).round(3))
print("  Quad-Bayesian P(Deb|Def) AUC:", round(roc(Yb[pure], pb_cond[pure]), 4), "| CLS Threshold mean:", round(float(np.mean(ths)), 3))

print("\n=== TARGETED HARD-CASE AUDIT (v7 -> v11 -> v12 Grand) ===")
p11a = v11g['p_any_v11'].reshape(-1)
cases = [
    ("HardNeg",  48, "CN4"), ("HardNeg", 151, "CN4"), ("HardNeg",  55, "CN4"), ("HardNeg",  68, "CN2"), ("HardNeg",  48, "CN2"),
    ("MicroFN",  42, "CN8"), ("MicroFN",  38, "CN8"), ("MicroFN",  47, "CN8"), ("MicroFN", 133, "CN4"), ("MicroFN",  52, "CN1"),
    ("Deb->Dmg", 18, "CN8"), ("Deb->Dmg",127, "CN4"), ("Deb->Dmg", 88, "CN6"), ("Dmg->Deb",  79, "CN1"), ("Dmg->Deb",  86, "CN2"),
]
for tag, bn, rn in cases:
    fi = b2i[bn] * R + r2i[rn]
    pred_cls = "DEB" if p_cls_deb[fi] >= 0.5 else "DMG"
    print(f"  [{tag:8s}] B{bn:03d} {rn:4s} | v7={p7a[fi]:.3f} -> v11={p11a[fi]:.3f} -> v12={oa[fi]:.3f} | PC={pc12_a[fi]:.2f} Zoom={zm12_a[fi]:.2f} ZmBay={pb_zm[fi]:.2f} -> Cls={pred_cls}({p_cls_deb[fi]:.2f})")

np.savez(
    os.path.join(V12_DIR, 'v12_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=v6['Y_dmg'], Y_deb=v6['Y_deb'], Y_any=v6['Y_any'], HARD_NEG=v6['HARD_NEG'],
    p_any_v12=oa.reshape(N, R), p_dmg_v12=od.reshape(N, R), p_deb_v12=ob.reshape(N, R),
    p_cls_deb_v12=p_cls_deb.reshape(N, R),
    p_any_superfound=sf_a.reshape(N, R), p_dmg_superfound=sf_d.reshape(N, R), p_deb_superfound=sf_b.reshape(N, R),
    p_quad_bayesian=pb_cond.reshape(N, R),
)

bench = {
    'device': 'NVIDIA GeForce RTX 2060 (6 GB VRAM, Local PC)',
    'foundation_backbones': [
        'vit_large_patch14_reg4_dinov2.lvd142m (304M)',
        'vit_base_patch14_reg4_dinov2.lvd142m (86M)',
        'convnext_base.fb_in22k_ft_in1k (89M)',
        'wide_resnet50_2 (69M)',
    ],
    'v12_grand_oof': {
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
    'v12_super_foundation_standalone_oof': {
        'any_roc': round(roc(Ya,sf_a),4), 'any_pr': round(pr(Ya,sf_a),4),
        'dmg_roc': round(roc(Yd,sf_d),4), 'dmg_pr': round(pr(Yd,sf_d),4),
        'deb_roc': round(roc(Yb,sf_b),4), 'deb_pr': round(pr(Yb,sf_b),4),
        'hn_fp50': int((sf_a[HN>0.5]>=0.50).sum()),
    },
    'v12_quad_bayesian_oof': {
        'dmg_vs_deb_auc': round(roc(Yb[pure], pb_cond[pure]), 4),
        'dmg_vs_deb_acc': round(float(((pb_cond[pure]>=0.5)==(Yb[pure]>0.5)).mean()), 4),
    },
    'v12_patchcore_mahal_standalone_oof': {
        'any_roc': round(roc(Ya,pc12_a),4), 'any_pr': round(pr(Ya,pc12_a),4),
        'dmg_roc': round(roc(Yd,pc12_d),4), 'dmg_pr': round(pr(Yd,pc12_d),4),
        'deb_roc': round(roc(Yb,pc12_b),4), 'deb_pr': round(pr(Yb,pc12_b),4),
        'hn_fp50': int((pc12_a[HN>0.5]>=0.50).sum()),
    },
    'v12_macrozoom_dinov2large_standalone_oof': {
        'any_roc': round(roc(Ya,zm12_a),4), 'any_pr': round(pr(Ya,zm12_a),4),
        'dmg_roc': round(roc(Yd,zm12_d),4), 'dmg_pr': round(pr(Yd,zm12_d),4),
        'deb_roc': round(roc(Yb,zm12_b),4), 'deb_pr': round(pr(Yb,zm12_b),4),
        'dmg_vs_deb_auc': round(roc(Yb[pure], pb_zm[pure]), 4),
        'dmg_vs_deb_acc': round(float(((pb_zm[pure]>=0.5)==(Yb[pure]>0.5)).mean()), 4),
        'hn_fp50': int((zm12_a[HN>0.5]>=0.50).sum()),
    },
}
with open(os.path.join(V12_DIR, 'v12_grand_benchmark.json'), 'w') as f:
    json.dump(bench, f, indent=2)
print(f"\nSaved v12_grand_dualclass_oof.npz & v12_grand_benchmark.json in {time.time()-t0:.1f}s!")
