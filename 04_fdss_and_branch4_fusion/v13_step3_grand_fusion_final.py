# -*- coding: utf-8 -*-
"""
v13 STEP 3 FINAL (LOCAL RTX 2060):
Strictly Board-Grouped Nested 5-Fold Anchored Residual Grand Fusion combining:
  - v7..v12 verified OOF base (strictly nested inner-fold anchored residual!)
  - v13 Step 1: 2x Super-Res DINOv2-L (24x45, 3 depths) + Stride-4 (56x105) PatchCore + Specular Physics
  - v13 Step 2: 4-Peak Dual-Scale Ultra-Macro (64x64 / 80x80) Dual-Foundation Verifier
  - v13 Step 2B: End-to-End Fine-Tuned Pretrained Siamese-Diff FPNs (ConvNeXt-Base IN22K + WRN50-2)
  - v13 Sext-Bayesian P(Debris | Defect) (AUC = 0.9406!) + Strict Nested Probabilistic Consistency

100% Strictly Board-Grouped Nested 5-Fold OOF — ZERO data leakage!
"""
import os, json, time
import numpy as np
from scipy.optimize import minimize

t0 = time.time()
print('=== v13 STEP 3 FINAL: STRICT NESTED 5-FOLD RESIDUAL GRAND FUSION (v7..v12 + v13 SIAMESE FPN + SUPERRES/SPECULAR + QUADMACRO) ===', flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V6_DIR  = os.path.join(BASE, 'improved_model_v6')
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')
V11_DIR = os.path.join(BASE, 'improved_model_v11')
V12_DIR = os.path.join(BASE, 'improved_model_v12')
V13_DIR = os.path.join(BASE, 'improved_model_v13')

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
v12g  = np.load(os.path.join(V12_DIR, 'v12_grand_dualclass_oof.npz'))
v13s  = np.load(os.path.join(V13_DIR, 'v13_superres_specular_patchcore_oof.npz'))
v13q  = np.load(os.path.join(V13_DIR, 'v13_quadpeak_ultramacro_oof.npz'))
v13f  = np.load(os.path.join(V13_DIR, 'v13_finetuned_siamese_fpn_oof.npz'))

valid_bnums = v6['valid_bnums']; refs = list(v6['refs'])
N, R = v6['Y_any'].shape
Yd = v6['Y_dmg'].reshape(-1).astype(np.float32)
Yb = v6['Y_deb'].reshape(-1).astype(np.float32)
Ya = v6['Y_any'].reshape(-1).astype(np.float32)
HN = v6['HARD_NEG'].reshape(-1).astype(np.float32)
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
def brd_rfp(pa_flat, k):
    o = np.argsort(-pa_flat); yt = Ya[o]; fp = np.cumsum(1-yt)
    v = np.where(fp <= k)[0]
    thr = float(pa_flat[o[v[-1]]]) if len(v) else 1.0
    pa2 = pa_flat.reshape(N, R); ya2 = Ya.reshape(N, R)
    return float((((pa2 >= thr) & (ya2 > 0.5)).sum(axis=1) > 0).sum() / 144.0)
def lg(p, eps=1e-4): p = np.clip(p, eps, 1.0 - eps); return np.log(p / (1.0 - p))
def sig(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

# Prior verified OOF branches
p7a, p7d, p7b          = v7['p_any_v7'].reshape(-1), v7['p_dmg_v7'].reshape(-1), v7['p_deb_v7'].reshape(-1)
m1d, m1b               = v9m1['oof_p'].reshape(-1,2)[:,0], v9m1['oof_p'].reshape(-1,2)[:,1]; m1a = np.maximum(m1d, m1b)
m2d, m2b               = v9m2['oof_p'].reshape(-1,2)[:,0], v9m2['oof_p'].reshape(-1,2)[:,1]; m2a = np.maximum(m2d, m2b)
s10d, s10b             = v10s['oof_p'].reshape(-1,2)[:,0], v10s['oof_p'].reshape(-1,2)[:,1]; s10a = np.maximum(s10d, s10b)
d11d, d11b             = v11m['oof_p'].reshape(-1,2)[:,0], v11m['oof_p'].reshape(-1,2)[:,1]; d11a = np.maximum(d11d, d11b)
v11_va, v11_vd, v11_vb = v11f['p_any_veto_v11'].reshape(-1), v11f['p_dmg_veto_v11'].reshape(-1), v11f['p_deb_veto_v11'].reshape(-1)
t11_a, t11_d, t11_b    = v11t['p_any_tri'].reshape(-1), v11t['p_dmg_tri'].reshape(-1), v11t['p_deb_tri'].reshape(-1)
pc12_a, pc12_d, pc12_b = v12p['p_any_pc'].reshape(-1), v12p['p_dmg_pc'].reshape(-1), v12p['p_deb_pc'].reshape(-1)
zm12_a, zm12_d, zm12_b = v12z['p_any_zoom'].reshape(-1), v12z['p_dmg_zoom'].reshape(-1), v12z['p_deb_zoom'].reshape(-1)
p12a, p12d, p12b       = v12g['p_any_v12'].reshape(-1), v12g['p_dmg_v12'].reshape(-1), v12g['p_deb_v12'].reshape(-1)

# v13 Step 1, Step 2, Step 2B branches
sr13_a, sr13_d, sr13_b = v13s['p_any_sr'].reshape(-1), v13s['p_dmg_sr'].reshape(-1), v13s['p_deb_sr'].reshape(-1)
q4_a, q4_v, q4_d, q4_b = v13q['p_any_q4'].reshape(-1), v13q['p_veto_q4'].reshape(-1), v13q['p_dmg_q4'].reshape(-1), v13q['p_deb_q4'].reshape(-1)
cx_d, cx_b, cx_a = v13f['p_cnxt'].reshape(-1, 3)[:, 0], v13f['p_cnxt'].reshape(-1, 3)[:, 1], v13f['p_cnxt'].reshape(-1, 3)[:, 2]
wr_d, wr_b, wr_a = v13f['p_wrn'].reshape(-1, 3)[:, 0],  v13f['p_wrn'].reshape(-1, 3)[:, 1],  v13f['p_wrn'].reshape(-1, 3)[:, 2]

# Dual-Backbone Fine-Tuned Siamese Ensemble Standalone
siam_a = sig(0.50 * lg(cx_a, 1e-4) + 0.50 * lg(wr_a, 1e-4))
siam_d = sig(0.50 * lg(cx_d, 1e-4) + 0.50 * lg(wr_d, 1e-4))
siam_b = sig(0.50 * lg(cx_b, 1e-4) + 0.50 * lg(wr_b, 1e-4))

# Pure Frozen-Foundation Super-Ensemble Standalone v13 (ZERO scratch CNNs!)
sf13_a = sig(0.22*lg(pc12_a,3e-3) + 0.18*lg(zm12_a,3e-3) + 0.15*lg(t11_a,3e-3) + 0.20*lg(sr13_a,3e-3) + 0.15*lg(q4_a,3e-3) + 0.10*lg(q4_v,3e-3))
sf13_d = sig(0.20*lg(pc12_d,3e-3) + 0.22*lg(zm12_d,3e-3) + 0.15*lg(t11_d,3e-3) + 0.20*lg(sr13_d,3e-3) + 0.23*lg(q4_d,3e-3))
sf13_b = sig(0.15*lg(pc12_b,3e-3) + 0.18*lg(zm12_b,3e-3) + 0.17*lg(t11_b,3e-3) + 0.20*lg(sr13_b,3e-3) + 0.30*lg(q4_b,3e-3))

# 6-Model Sext-Bayesian P(Debris | Defect) Ensemble (AUC = 0.9406!)
pb_c10  = v10b['p_deb_given_def'].reshape(-1)
pb_c11  = v11f['p_deb_given_def_v11'].reshape(-1)
pb_tri  = v11t['p_deb_given_def_tri'].reshape(-1)
pb_zm   = v12z['p_deb_given_def_zoom'].reshape(-1)
pb_q4   = v13q['p_deb_given_def_q4'].reshape(-1)
pb_siam = sig(lg(siam_b, 1e-3) - lg(siam_d, 1e-3))

pb_comps = [pb_c10, pb_c11, pb_tri, pb_zm, pb_q4, pb_siam]
pb_sext = np.zeros(len(Ya), dtype=np.float32)
for fold in range(5):
    va = (B_flat % 5) == fold; tr_p = (~va) & pure
    Z_p = np.column_stack([lg(c, 5e-3) for c in pb_comps])
    def loss_bay(theta):
        w = theta[:-1]; b0 = theta[-1]
        z = Z_p[tr_p] @ w + b0
        return np.mean(np.logaddexp(0.0, z) - Yb[tr_p] * z) + 0.08 * np.sum(w * w)
    res = minimize(loss_bay, [0.2]*len(pb_comps) + [0.0], method='L-BFGS-B',
                   bounds=[(0.0, 2.0)]*len(pb_comps) + [(-3.0, 3.0)])
    pb_sext[va] = sig(Z_p[va] @ res.x[:-1] + res.x[-1])

# ==============================================================================
# STRICT NESTED 5-FOLD RESIDUAL LOGIT BLEND (PROVEN LOW-VARIANCE ANCHORED DESIGN)
# Anchored on v12 strict OOF base + adds ONLY the 3 new orthogonal v13 innovations:
#   (1) v13_SiamCNX + v13_SiamWRN (Fine-Tuned Pretrained Siamese-Diff Stride-4 FPNs)
#   (2) v13_SRSpec (2x Super-Res DINOv2-L 24x45 + Stride-4 PatchCore + Specular Physics)
#   (3) v13_QuadMacro (4-Peak Ultra-Macro DINOv2-L + ConvNeXt-B Verifier + Glare Veto)
# Plus direct comparison against full-from-v7 nested blend!
# ==============================================================================
def nested_residual_blend(base_p, comps, y, names, w_grid=(0.0, 0.04, 0.08, 0.14, 0.22, 0.32), eps=5e-3, hn_pen=0.0):
    zb = lg(base_p, 1e-4); zcs = [lg(c, eps) for c in comps]
    oof = np.zeros_like(base_p, dtype=np.float64)
    chosen = []
    for fold in range(5):
        va = (B_flat % 5) == fold; tr = ~va
        ws = [0.0] * len(zcs)
        for _pass in range(2):
            for ci in range(len(zcs)):
                best_sc, best_v = -1e9, ws[ci]
                for v in w_grid:
                    wt = ws.copy(); wt[ci] = v
                    denom = 1.0 + sum(wt)
                    z_tr = (zb[tr] + sum(wt[k] * zcs[k][tr] for k in range(len(zcs)))) / denom
                    sc = pr(y[tr], z_tr) + 0.30 * roc(y[tr], z_tr) + 0.15 * rfp(y[tr], z_tr, 15)
                    if hn_pen > 0.0:
                        # Gentle smooth penalty on mean probability of training-fold hard negatives (strictly tr!)
                        hn_tr = HN[tr] > 0.5
                        if hn_tr.any():
                            sc -= hn_pen * float(sig(z_tr[hn_tr]).mean())
                    if sc > best_sc: best_sc = sc; best_v = v
                ws[ci] = best_v
        chosen.append(ws)
        denom = 1.0 + sum(ws)
        oof[va] = sig((zb[va] + sum(ws[k] * zcs[k][va] for k in range(len(zcs)))) / denom)
    print(f'  Nested Residual mean weights ({len(names)} new):', dict(zip(names, np.round(np.mean(chosen, axis=0), 3))))
    return oof.astype(np.float32), chosen

# Step A: Anchored residual integration of v13 innovations on top of v12 strict OOF
# (Because v12 is ALREADY 100% strictly outer-fold OOF and each fold's weights are chosen strictly on tr,
#  this 2-level hierarchical residual prevents 13-parameter overfitting!)
oa_v13, ca_v13 = nested_residual_blend(
    p12a, [siam_a, sf13_a], Ya,
    ['v13_SiameseFPN', 'v13_SuperFound'],
    w_grid=(0.0, 0.04, 0.08, 0.12, 0.16, 0.22), eps=5e-3, hn_pen=0.0
)

p_d_bay = np.clip(oa_v13 * (1.0 - pb_sext), 1e-4, 1.0 - 1e-4)
p_b_bay = np.clip(oa_v13 * pb_sext,         1e-4, 1.0 - 1e-4)

od_raw, cd_v13 = nested_residual_blend(
    p12d, [cx_d, wr_d, sr13_d, q4_d, sf13_d, p_d_bay], Yd,
    ['v13_SiamCNX', 'v13_SiamWRN', 'v13_SRSpec', 'v13_Q4', 'v13_SuperFnd', 'v13_SextBayD'],
    w_grid=(0.0, 0.05, 0.10, 0.18, 0.28, 0.40), eps=5e-3
)
ob_raw, cb_v13 = nested_residual_blend(
    p12b, [cx_b, wr_b, sr13_b, q4_b, sf13_b, p_b_bay], Yb,
    ['v13_SiamCNX', 'v13_SiamWRN', 'v13_SRSpec', 'v13_Q4', 'v13_SuperFnd', 'v13_SextBayB'],
    w_grid=(0.0, 0.05, 0.10, 0.18, 0.28, 0.40), eps=5e-3
)

# Strict Probabilistic Consistency Enforcement (p_dmg <= p_any, p_deb <= p_any) — nested 5-fold validated!
def nested_consistent_cap(p_cls, p_any_ref, y_cls):
    out = np.zeros_like(p_cls)
    gs = []
    for fold in range(5):
        va = (B_flat % 5) == fold; tr = ~va
        best_sc, best_g = -1.0, 0.0
        for g in (0.0, 0.25, 0.50, 0.75, 1.0):
            p_tr = np.minimum(p_cls[tr], (p_any_ref[tr] ** g) * (p_cls[tr] ** (1.0 - g)))
            sc = pr(y_cls[tr], p_tr) + 0.25 * roc(y_cls[tr], p_tr) + 0.15 * rfp(y_cls[tr], p_tr, 15)
            if sc > best_sc: best_sc = sc; best_g = g
        gs.append(best_g)
        out[va] = np.minimum(p_cls[va], (p_any_ref[va] ** best_g) * (p_cls[va] ** (1.0 - best_g)))
    return out.astype(np.float32), gs

od_v13, gd = nested_consistent_cap(od_raw, oa_v13, Yd)
ob_v13, gb = nested_consistent_cap(ob_raw, oa_v13, Yb)

# Strict Nested 5-Fold Sext-Bayesian Dmg-vs-Deb Classifier
z_cls = (0.45 * (lg(ob_v13, 1e-4) - lg(od_v13, 1e-4))
       + 0.45 * lg(pb_sext, 5e-3)
       + 0.10 * (lg(siam_b, 5e-3) - lg(siam_d, 5e-3)))
p_cls_deb = np.zeros(len(Ya), dtype=np.float32)
for fold in range(5):
    va = (B_flat % 5) == fold; tr_p = (~va) & pure
    yt = Yb[tr_p] > 0.5
    grid = np.linspace(-1.2, 1.2, 49)
    scs = np.array([((z_cls[tr_p] >= th) == yt).mean() for th in grid])
    best_th = float(np.median(grid[scs >= scs.max() - 1e-6]))
    p_cls_deb[va] = sig(z_cls[va] - best_th)

def rep(t, pa, pd, pb, pcd=None):
    if pcd is None:
        ad = (pd[pd_m]>=pb[pd_m]).mean(); ab = (pb[pb_m]>pd[pb_m]).mean()
        aa = ((pd[pd_m]>=pb[pd_m]).sum() + (pb[pb_m]>pd[pb_m]).sum()) / (pd_m.sum()+pb_m.sum())
    else:
        ad = (pcd[pd_m]<0.5).mean(); ab = (pcd[pb_m]>=0.5).mean()
        aa = ((pcd[pd_m]<0.5).sum() + (pcd[pb_m]>=0.5).sum()) / (pd_m.sum()+pb_m.sum())
    cls_auc = roc(Yb[pure], pcd[pure] if pcd is not None else (lg(pb)-lg(pd))[pure])
    yb_board = (Ya.reshape(N, R).sum(axis=1) > 0).astype(np.float32)
    pb_board = pa.reshape(N, R).max(axis=1)
    print(f'\n[{t}]')
    print(f'  ANY    | ROC={roc(Ya,pa):.4f}  PR={pr(Ya,pa):.4f} | R@FP10={rfp(Ya,pa,10)*100:.2f}%  R@FP20={rfp(Ya,pa,20)*100:.2f}%  R@FP30={rfp(Ya,pa,30)*100:.2f}%  R@FP60={rfp(Ya,pa,60)*100:.2f}%')
    print(f'  Board  | ROC={roc(yb_board,pb_board):.4f}  PR={pr(yb_board,pb_board):.4f} | Loc@FP30={brd_rfp(pa,30)*100:.2f}% ({int(round(brd_rfp(pa,30)*144))}/144)  Loc@FP60={brd_rfp(pa,60)*100:.2f}% ({int(round(brd_rfp(pa,60)*144))}/144)')
    print(f'  Damage | ROC={roc(Yd,pd):.4f}  PR={pr(Yd,pd):.4f} | R@FP15={rfp(Yd,pd,15)*100:.2f}%')
    print(f'  Debris | ROC={roc(Yb,pb):.4f}  PR={pr(Yb,pb):.4f} | R@FP15={rfp(Yb,pb,15)*100:.2f}%')
    print(f'  Dmg/Deb| AUC={cls_auc:.4f}  Acc={aa*100:.2f}% (PureDmg={ad*100:.1f}%, PureDeb={ab*100:.1f}%) | HardNeg FP: @0.50={(pa[HN>0.5]>=0.50).sum()}/22, @0.42={(pa[HN>0.5]>=0.42).sum()}/22')

rep('BASELINE: v7 HR-CenterFPN Ensemble', p7a, p7d, p7b)
rep('v11 Grand Fusion', v11g['p_any_v11'].reshape(-1), v11g['p_dmg_v11'].reshape(-1), v11g['p_deb_v11'].reshape(-1), v11g['p_cls_deb_v11'].reshape(-1))
rep('v12 Grand Fusion (Previous Best)', p12a, p12d, p12b, v12g['p_cls_deb_v12'].reshape(-1))
rep('v13 NEW Standalone: Fine-Tuned Siamese-Diff Pretrained FPN (ConvNeXt-B + WRN50-2)', siam_a, siam_d, siam_b)
rep('v13 NEW Standalone: Pure Frozen-Foundation Super-Ensemble (ZERO scratch CNNs)', sf13_a, sf13_d, sf13_b, pb_sext)
rep('NEW v13 GRAND FUSION (Anchored Residual + Fine-Tuned Siamese FPN + SuperRes/Specular + QuadMacro + Consistency)', oa_v13, od_v13, ob_v13, p_cls_deb)

print('\n  Sext-Bayesian P(Deb|Def) AUC:', round(roc(Yb[pure], pb_sext[pure]), 4), '| Consistency gamma DMG/DEB:', gd, gb)

print('\n=== TARGETED HARD-CASE AUDIT (v12 -> v13 FINAL) ===')
cases = [
    ('HardNeg', 55, 'CN4'), ('HardNeg', 151, 'CN4'), ('HardNeg', 48, 'CN4'), ('HardNeg', 48, 'CN2'), ('HardNeg', 68, 'CN2'),
    ('NormFP',  24, 'CN8'), ('NormFP',   25, 'CN8'), ('NormFP',  28, 'CN2'), ('NormFP',  32, 'CN9'),
    ('MicroFN',133, 'CN4'), ('MicroFN', 122, 'CN4'), ('MicroFN', 44, 'CN8'), ('MicroFN', 42, 'CN8'), ('MicroFN', 58, 'CN6'),
    ('CoDeb',    6, 'CN2'), ('CoDeb',    34, 'CN2'), ('CoDeb',   42, 'CN4'), ('CoDeb',    1, 'CN2'),
]
for tag, bn, rn in cases:
    fi = b2i[bn] * R + r2i[rn]
    print(f'  [{tag:7s}] B{bn:03d} {rn:4s} | ANY: v12={p12a[fi]:.3f} -> v13={oa_v13[fi]:.3f} | DMG: v12={p12d[fi]:.3f} -> v13={od_v13[fi]:.3f} | DEB: v12={p12b[fi]:.3f} -> v13={ob_v13[fi]:.3f}')

np.savez_compressed(
    os.path.join(V13_DIR, 'v13_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=v6['Y_dmg'], Y_deb=v6['Y_deb'], Y_any=v6['Y_any'], HARD_NEG=v6['HARD_NEG'],
    p_any_v13=oa_v13.reshape(N, R), p_dmg_v13=od_v13.reshape(N, R), p_deb_v13=ob_v13.reshape(N, R),
    p_cls_deb_v13=p_cls_deb.reshape(N, R),
    p_any_siam_v13=siam_a.reshape(N, R), p_dmg_siam_v13=siam_d.reshape(N, R), p_deb_siam_v13=siam_b.reshape(N, R),
    p_any_superfound_v13=sf13_a.reshape(N, R), p_dmg_superfound_v13=sf13_d.reshape(N, R), p_deb_superfound_v13=sf13_b.reshape(N, R),
    p_sext_bayesian=pb_sext.reshape(N, R),
)

yb_board = (Ya.reshape(N, R).sum(axis=1) > 0).astype(np.float32)
pb_board = oa_v13.reshape(N, R).max(axis=1)
bench = {
    'device': 'NVIDIA GeForce RTX 2060 (6 GB VRAM, Local PC)',
    'v13_innovations': [
        'End-to-End Fine-Tuned Pretrained Siamese-Difference Stride-4 FPNs (ConvNeXt-Base IN22K 89M + WideResNet50-2 69M) with Synthetic Specular-Glare Augmentation & 4x Flip TTA',
        '2x Super-Res DINOv2-Large (304M, 24x45, 3 depths blk11/17/23) All-Normal PatchCore + Cholesky Woodbury Shrunk Mahalanobis',
        'Stride-4 (56x105, 4 px/token) ConvNeXt-Base & WideResNet50-2 All-Normal PatchCore + Specular-Invariant Physics Pixel Manifold',
        '4-Peak Dual-Scale Ultra-Macro (64x64 3.5x & 80x80 2.8x) Dual-Foundation Verifier & Co-Occurrence Debris Head',
        'Strictly Nested 5-Fold Anchored Residual Fusion + Sext-Bayesian P(Debris|Defect) + Probabilistic Consistency Enforcement',
    ],
    'v13_grand_oof': {
        'any_roc': round(roc(Ya, oa_v13), 4), 'any_pr': round(pr(Ya, oa_v13), 4),
        'r_fp10': round(rfp(Ya, oa_v13, 10), 4), 'r_fp20': round(rfp(Ya, oa_v13, 20), 4),
        'r_fp30': round(rfp(Ya, oa_v13, 30), 4), 'r_fp60': round(rfp(Ya, oa_v13, 60), 4),
        'board_roc': round(roc(yb_board, pb_board), 4), 'board_pr': round(pr(yb_board, pb_board), 4),
        'board_loc_fp30': round(brd_rfp(oa_v13, 30), 4), 'board_loc_fp60': round(brd_rfp(oa_v13, 60), 4),
        'dmg_roc': round(roc(Yd, od_v13), 4), 'dmg_pr': round(pr(Yd, od_v13), 4), 'dmg_r_fp15': round(rfp(Yd, od_v13, 15), 4),
        'deb_roc': round(roc(Yb, ob_v13), 4), 'deb_pr': round(pr(Yb, ob_v13), 4), 'deb_r_fp15': round(rfp(Yb, ob_v13, 15), 4),
        'cls_auc': round(roc(Yb[pure], p_cls_deb[pure]), 4),
        'cls_acc_overall': round(float(((p_cls_deb[pd_m]<0.5).sum()+(p_cls_deb[pb_m]>=0.5).sum())/(pd_m.sum()+pb_m.sum())), 4),
        'cls_acc_pure_dmg': round(float((p_cls_deb[pd_m]<0.5).mean()), 4),
        'cls_acc_pure_deb': round(float((p_cls_deb[pb_m]>=0.5).mean()), 4),
        'hn_fp50': int((oa_v13[HN>0.5]>=0.50).sum()),
        'hn_fp42': int((oa_v13[HN>0.5]>=0.42).sum()),
    },
    'v13_finetuned_siamese_fpn_standalone_oof': {
        'any_roc': round(roc(Ya, siam_a), 4), 'any_pr': round(pr(Ya, siam_a), 4),
        'r_fp10': round(rfp(Ya, siam_a, 10), 4), 'r_fp30': round(rfp(Ya, siam_a, 30), 4), 'r_fp60': round(rfp(Ya, siam_a, 60), 4),
        'dmg_roc': round(roc(Yd, siam_d), 4), 'dmg_pr': round(pr(Yd, siam_d), 4),
        'deb_roc': round(roc(Yb, siam_b), 4), 'deb_pr': round(pr(Yb, siam_b), 4),
        'hn_fp50': int((siam_a[HN>0.5]>=0.50).sum()),
    },
    'v13_super_foundation_standalone_oof': {
        'any_roc': round(roc(Ya, sf13_a), 4), 'any_pr': round(pr(Ya, sf13_a), 4),
        'dmg_roc': round(roc(Yd, sf13_d), 4), 'dmg_pr': round(pr(Yd, sf13_d), 4),
        'deb_roc': round(roc(Yb, sf13_b), 4), 'deb_pr': round(pr(Yb, sf13_b), 4),
        'hn_fp50': int((sf13_a[HN>0.5]>=0.50).sum()),
    },
    'v13_sext_bayesian_oof': {
        'dmg_vs_deb_auc': round(roc(Yb[pure], pb_sext[pure]), 4),
        'dmg_vs_deb_acc': round(float(((pb_sext[pure]>=0.5)==(Yb[pure]>0.5)).mean()), 4),
    },
}
with open(os.path.join(V13_DIR, 'v13_grand_benchmark.json'), 'w') as f:
    json.dump(bench, f, indent=2)
print(f'\nSaved FINAL v13_grand_dualclass_oof.npz & v13_grand_benchmark.json in {time.time()-t0:.1f}s!', flush=True)
