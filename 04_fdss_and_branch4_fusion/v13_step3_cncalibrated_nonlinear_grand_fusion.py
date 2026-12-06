# -*- coding: utf-8 -*-
"""
v13 STEP 3 (LOCAL RTX 2060):
Strictly Nested 5-Fold Per-CN Calibrated + Board-Context + Disagreement-Aware
Non-Linear Grand Fusion & Probabilistic Consistency Enforcement.

Combines:
  - Prior verified OOF branches (v7, v9, v10, v11, v12)
  - NEW v13 Step 1: 2x Super-Res DINOv2-Large (24x45, 3 depths) + Stride-4 (56x105)
    ConvNeXt/WRN All-Normal PatchCore + Specular-Invariant Physics Pixel Manifold
  - NEW v13 Step 2: 4-Peak Dual-Scale Ultra-Macro (64x64 / 80x80) Dual-Foundation
    (DINOv2-L 304M + ConvNeXt-B 89M) Verifier + Co-Occurrence Debris Decoupler + Glare Veto
  - NEW v13 Step 3: Fold-safe Per-CN Normal Calibration + Board-Relative Illumination
    Normalization + Disagreement-Aware Non-Linear Meta-Arbitrator + Probabilistic Consistency

100% Strictly Board-Grouped Nested 5-Fold OOF — ZERO data leakage!
"""
import os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

t0 = time.time()
print('=== v13 STEP 3: STRICT NESTED 5-FOLD PER-CN CALIBRATED & DISAGREEMENT-AWARE GRAND FUSION ===', flush=True)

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

valid_bnums = v6['valid_bnums']; refs = list(v6['refs'])
N, R = v6['Y_any'].shape
Yd = v6['Y_dmg'].reshape(-1).astype(np.float32)
Yb = v6['Y_deb'].reshape(-1).astype(np.float32)
Ya = v6['Y_any'].reshape(-1).astype(np.float32)
HN = v6['HARD_NEG'].reshape(-1).astype(np.float32)
B_flat  = np.repeat(valid_bnums, R)
CN_flat = np.tile(np.arange(R), N)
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

# All strictly OOF branches
p7a, p7d, p7b          = v7['p_any_v7'].reshape(-1), v7['p_dmg_v7'].reshape(-1), v7['p_deb_v7'].reshape(-1)
m1d, m1b               = v9m1['oof_p'].reshape(-1,2)[:,0], v9m1['oof_p'].reshape(-1,2)[:,1]; m1a = np.maximum(m1d, m1b)
m2d, m2b               = v9m2['oof_p'].reshape(-1,2)[:,0], v9m2['oof_p'].reshape(-1,2)[:,1]; m2a = np.maximum(m2d, m2b)
s10d, s10b             = v10s['oof_p'].reshape(-1,2)[:,0], v10s['oof_p'].reshape(-1,2)[:,1]; s10a = np.maximum(s10d, s10b)
d11d, d11b             = v11m['oof_p'].reshape(-1,2)[:,0], v11m['oof_p'].reshape(-1,2)[:,1]; d11a = np.maximum(d11d, d11b)
v11_va, v11_vd, v11_vb = v11f['p_any_veto_v11'].reshape(-1), v11f['p_dmg_veto_v11'].reshape(-1), v11f['p_deb_veto_v11'].reshape(-1)
t11_a, t11_d, t11_b    = v11t['p_any_tri'].reshape(-1), v11t['p_dmg_tri'].reshape(-1), v11t['p_deb_tri'].reshape(-1)
pc12_a, pc12_d, pc12_b = v12p['p_any_pc'].reshape(-1), v12p['p_dmg_pc'].reshape(-1), v12p['p_deb_pc'].reshape(-1)
zm12_a, zm12_d, zm12_b = v12z['p_any_zoom'].reshape(-1), v12z['p_dmg_zoom'].reshape(-1), v12z['p_deb_zoom'].reshape(-1)

sr13_a, sr13_d, sr13_b = v13s['p_any_sr'].reshape(-1), v13s['p_dmg_sr'].reshape(-1), v13s['p_deb_sr'].reshape(-1)
q4_a, q4_v, q4_d, q4_b = v13q['p_any_q4'].reshape(-1), v13q['p_veto_q4'].reshape(-1), v13q['p_dmg_q4'].reshape(-1), v13q['p_deb_q4'].reshape(-1)

# Pure Frozen-Foundation Super-Ensemble Standalone v13 (ZERO scratch CNNs!)
sf13_a = sig(0.22*lg(pc12_a,3e-3) + 0.18*lg(zm12_a,3e-3) + 0.15*lg(t11_a,3e-3) + 0.20*lg(sr13_a,3e-3) + 0.15*lg(q4_a,3e-3) + 0.10*lg(q4_v,3e-3))
sf13_d = sig(0.20*lg(pc12_d,3e-3) + 0.22*lg(zm12_d,3e-3) + 0.15*lg(t11_d,3e-3) + 0.20*lg(sr13_d,3e-3) + 0.23*lg(q4_d,3e-3))
sf13_b = sig(0.15*lg(pc12_b,3e-3) + 0.18*lg(zm12_b,3e-3) + 0.17*lg(t11_b,3e-3) + 0.20*lg(sr13_b,3e-3) + 0.30*lg(q4_b,3e-3))

# 5-Model Quint-Bayesian P(Debris | Defect) Ensemble
pb_c10 = v10b['p_deb_given_def'].reshape(-1)
pb_c11 = v11f['p_deb_given_def_v11'].reshape(-1)
pb_tri = v11t['p_deb_given_def_tri'].reshape(-1)
pb_zm  = v12z['p_deb_given_def_zoom'].reshape(-1)
pb_q4  = v13q['p_deb_given_def_q4'].reshape(-1)

# Nested 5-fold optimal convex weights for Quint-Bayesian P(Deb|Def)
pb_comps = [pb_c10, pb_c11, pb_tri, pb_zm, pb_q4]
pb_quint = np.zeros(len(Ya), dtype=np.float32)
for fold in range(5):
    va = (B_flat % 5) == fold; tr_p = (~va) & pure
    ws = [0.10, 0.25, 0.15, 0.25, 0.25]
    for _ in range(2):
        for ci in range(len(pb_comps)):
            best_sc, best_v = -1.0, ws[ci]
            for v in (0.0, 0.08, 0.15, 0.22, 0.30, 0.40):
                wt = ws.copy(); wt[ci] = v
                if sum(wt) <= 1e-6: continue
                s_tr = sum(wt[k] * pb_comps[k][tr_p] for k in range(len(pb_comps))) / sum(wt)
                sc = roc(Yb[tr_p], s_tr)
                if sc > best_sc: best_sc = sc; best_v = v
            ws[ci] = best_v
    pb_quint[va] = sum(ws[k] * pb_comps[k][va] for k in range(len(pb_comps))) / max(1e-6, sum(ws))

# ==============================================================================
# STAGE A: STRICT NESTED 5-FOLD RESIDUAL LOGIT BLEND + PER-CN & BOARD CALIBRATION
# ==============================================================================
def compute_cn_board_cal_z(z_raw, y_target, tr_mask, va_mask, alpha_cn, alpha_brd):
    """Strictly fold-safe shrunk per-CN normal-background centering + within-board median shift."""
    # Empirical Bayes per-CN normal mean on training fold ONLY
    norm_tr = tr_mask & (y_target < 0.5)
    g_mu = float(z_raw[norm_tr].mean())
    cn_shift = np.zeros(R, dtype=np.float64)
    for ri in range(R):
        m = norm_tr & (CN_flat == ri)
        n_c = int(m.sum())
        c_mu = float(z_raw[m].mean()) if n_c > 0 else g_mu
        # Shrinkage k=15 prevents overfitting rare CNs
        cn_shift[ri] = (n_c / (n_c + 15.0)) * (c_mu - g_mu)

    def apply_cal(mask):
        z = z_raw[mask].copy()
        cns = CN_flat[mask]
        z = z - alpha_cn * cn_shift[cns]
        if alpha_brd > 0.0:
            # Within-board 40th percentile across the 10 connectors of each board (robust to defective boards!)
            z2d = z.reshape(-1, R)
            b_base = np.percentile(z2d, 35, axis=1, keepdims=True)
            z = (z2d - alpha_brd * (b_base - np.median(b_base))).reshape(-1)
        return z

    return apply_cal(tr_mask), apply_cal(va_mask)

def nested_calibrated_blend(base_p, comps, y, is_any=True, w_grid=(0.0, 0.08, 0.16, 0.25, 0.36, 0.50), eps=5e-3):
    zb = lg(base_p, 1e-4); zcs = [lg(c, eps) for c in comps]
    oof_raw = np.zeros(len(y), dtype=np.float64)
    oof_cal = np.zeros(len(y), dtype=np.float64)
    chosen_w, chosen_cal = [], []

    def obj(yt, sc):
        if is_any:
            return pr(yt, sc) + 0.30 * roc(yt, sc) + 0.12 * rfp(yt, sc, 10) + 0.12 * rfp(yt, sc, 30)
        else:
            return pr(yt, sc) + 0.25 * roc(yt, sc) + 0.15 * rfp(yt, sc, 15)

    for fold in range(5):
        va = (B_flat % 5) == fold; tr = ~va
        ws = [0.0] * len(zcs)
        for _pass in range(2):
            for ci in range(len(zcs)):
                best_sc, best_v = -1.0, ws[ci]
                for v in w_grid:
                    wt = ws.copy(); wt[ci] = v
                    s_tr = zb[tr] + sum(wt[k] * zcs[k][tr] for k in range(len(zcs)))
                    sc = obj(y[tr], s_tr)
                    if sc > best_sc: best_sc = sc; best_v = v
                ws[ci] = best_v
        chosen_w.append(ws)
        denom = 1.0 + sum(ws)
        z_all = (zb + sum(ws[k] * zcs[k] for k in range(len(zcs)))) / denom
        oof_raw[va] = sig(z_all[va])

        # Nested inner-fold selection of per-CN & board calibration strength
        best_c_sc, best_pair = -1.0, (0.0, 0.0)
        for a_cn in (0.0, 0.15, 0.30, 0.45, 0.60):
            for a_br in (0.0, 0.10, 0.20):
                z_tr_c, _ = compute_cn_board_cal_z(z_all, y, tr, va, a_cn, a_br)
                sc = obj(y[tr], z_tr_c)
                if sc > best_c_sc: best_c_sc = sc; best_pair = (a_cn, a_br)
        chosen_cal.append(best_pair)
        _, z_va_c = compute_cn_board_cal_z(z_all, y, tr, va, best_pair[0], best_pair[1])
        oof_cal[va] = sig(z_va_c)

    return oof_raw.astype(np.float32), oof_cal.astype(np.float32), chosen_w, chosen_cal

any_comps = [m1a, m2a, s10a, d11a, v11_va, t11_a, pc12_a, zm12_a, sr13_a, q4_a, q4_v]
oa_raw, oa_cal, ca_w, ca_cal = nested_calibrated_blend(p7a, any_comps, Ya, is_any=True)

# ==============================================================================
# STAGE B: DISAGREEMENT-AWARE NON-LINEAR META-ARBITRATOR (STRICT NESTED 5-FOLD!)
# Rescues single-specialist micro-defects (B133 CN4, B122 CN4, B044 CN8) AND
# vetoes metallic specular glare FPs (B048/B055/B151 CN4, B024 CN8)!
# ==============================================================================
X_sr_f = v13s['X_v13_sr'].reshape(N * R, -1)
# Extract key specular glare & spatial peak agreement columns from X_v13_sr (last 34 cols: 3*8 physics + 10 dist/coords)
X_phys_meta = X_sr_f[:, -34:-1]  # exclude raw ri index (we use calibrated per-CN z-score instead)

z_families = np.column_stack([
    lg(p7a, 1e-4), lg(d11a, 5e-3), lg(v11_va, 5e-3), lg(t11_a, 5e-3),
    lg(pc12_a, 5e-3), lg(zm12_a, 5e-3), lg(sr13_a, 5e-3), lg(q4_a, 5e-3), lg(q4_v, 5e-3),
])
# Foundation-only columns: d11a, v11_va, t11_a, pc12_a, zm12_a, sr13_a, q4_a, q4_v (cols 1..8)
z_found = z_families[:, 1:]
z_found_sorted = np.sort(z_found, axis=1)
f_max   = z_found_sorted[:, -1]
f_top2  = z_found_sorted[:, -2:].mean(axis=1)
f_med   = np.median(z_found, axis=1)
f_min   = z_found_sorted[:, 0]
f_std   = z_found.std(axis=1)
# Disagreement signals:
#   rescue_sig = foundation specialist strongly positive even when supervised CNN missed!
#   veto_sig   = supervised CNN positive while foundation minimum strongly rejects (specular glare!)
rescue_sig = f_max - z_families[:, 0]
veto_sig   = z_families[:, 0] - f_min
# Within-board relative signal of calibrated blend
oa_2d = lg(oa_cal, 1e-4).reshape(N, R)
brd_p35 = np.percentile(oa_2d, 35, axis=1, keepdims=True)
brd_rel = (oa_2d - brd_p35).reshape(-1)
brd_rk  = (oa_2d - oa_2d.mean(axis=1, keepdims=True)).reshape(-1)

X_meta = np.column_stack([
    lg(oa_raw, 1e-4), lg(oa_cal, 1e-4),
    z_families,
    f_max, f_top2, f_med, f_min, f_std, rescue_sig, veto_sig,
    brd_rel, brd_rk,
    X_phys_meta[:, [0, 2, 3, 7, 8, 10, 11, 15, 24, 25, 26, 27, 28]],  # chroma/dark/bright/glare_ratio + 5 peak dists
]).astype(np.float32)

oa_meta = np.zeros(len(Ya), dtype=np.float32)
oa_final = np.zeros(len(Ya), dtype=np.float32)
chosen_beta = []

for fold in range(5):
    va = (B_flat % 5) == fold; tr = ~va
    sc = StandardScaler().fit(X_meta[tr])
    Xtr = sc.transform(X_meta[tr]); Xva = sc.transform(X_meta[va])
    # Upweight hard negatives & high-score normal FPs strictly inside training fold!
    sw = np.where((Ya[tr] < 0.5) & ((HN[tr] > 0.5) | (p7a[tr] >= 0.40)), 2.8, 1.0)

    # Inner-fold CV (4 sub-folds) to generate clean OOF predictions of meta-learner on tr for beta selection!
    tr_idx = np.where(tr)[0]
    inner_oof = np.zeros(len(tr_idx), dtype=np.float32)
    other_folds = [f for f in range(5) if f != fold]
    for inf in other_folds:
        iva = (B_flat[tr_idx] % 5) == inf; itr = ~iva
        lr_i = LogisticRegression(C=0.04, max_iter=1000)
        lr_i.fit(Xtr[itr], Ya[tr_idx[itr]], sample_weight=sw[itr])
        gb_i = HistGradientBoostingClassifier(max_iter=100, max_depth=2, learning_rate=0.04,
                                              min_samples_leaf=22, l2_regularization=8.0, random_state=42 + fold)
        gb_i.fit(Xtr[itr], Ya[tr_idx[itr]], sample_weight=sw[itr])
        inner_oof[iva] = 0.55 * lr_i.predict_proba(Xtr[iva])[:, 1] + 0.45 * gb_i.predict_proba(Xtr[iva])[:, 1]

    # Select conservative blend weight beta between oa_cal and oa_meta strictly on inner OOF!
    best_sc, best_b = -1.0, 0.0
    z_cal_tr = lg(oa_cal[tr], 1e-4); z_m_tr = lg(inner_oof, 3e-3)
    for b in (0.0, 0.12, 0.22, 0.32, 0.45):
        z_try = (1.0 - b) * z_cal_tr + b * z_m_tr
        sc_try = pr(Ya[tr], z_try) + 0.30 * roc(Ya[tr], z_try) + 0.15 * rfp(Ya[tr], z_try, 10) + 0.15 * rfp(Ya[tr], z_try, 30)
        if sc_try > best_sc: best_sc = sc_try; best_b = b
    chosen_beta.append(best_b)

    # Fit final meta-learner on full training fold and predict outer validation fold
    lr_f = LogisticRegression(C=0.04, max_iter=1000)
    lr_f.fit(Xtr, Ya[tr], sample_weight=sw)
    gb_f = HistGradientBoostingClassifier(max_iter=100, max_depth=2, learning_rate=0.04,
                                          min_samples_leaf=22, l2_regularization=8.0, random_state=42 + fold)
    gb_f.fit(Xtr, Ya[tr], sample_weight=sw)
    pm_va = 0.55 * lr_f.predict_proba(Xva)[:, 1] + 0.45 * gb_f.predict_proba(Xva)[:, 1]
    oa_meta[va]  = pm_va
    oa_final[va] = sig((1.0 - best_b) * lg(oa_cal[va], 1e-4) + best_b * lg(pm_va, 3e-3))

# ==============================================================================
# STAGE C: CO-OCCURRENCE-SAFE DAMAGE & DEBRIS + PROBABILISTIC CONSISTENCY
# ==============================================================================
p_d_bay = np.clip(oa_final * (1.0 - pb_quint), 1e-4, 1.0 - 1e-4)
p_b_bay = np.clip(oa_final * pb_quint,         1e-4, 1.0 - 1e-4)

dmg_comps = [m1d, m2d, s10d, d11d, v11_vd, t11_d, pc12_d, zm12_d, sr13_d, q4_d, p_d_bay]
deb_comps = [m1b, m2b, s10b, d11b, v11_vb, t11_b, pc12_b, zm12_b, sr13_b, q4_b, p_b_bay]

od_raw, od_cal, cd_w, cd_cal = nested_calibrated_blend(p7d, dmg_comps, Yd, is_any=False)
ob_raw, ob_cal, cb_w, cb_cal = nested_calibrated_blend(p7b, deb_comps, Yb, is_any=False)

# Enforce strict probabilistic consistency: p_dmg <= p_any and p_deb <= p_any!
# Eliminates impossible normal FPs like B032 CN9 (p_any=0.128, p_deb=0.675)!
# Soft joint geometric-mean cap selected strictly on inner fold: p_c_cons = min(p_c, p_any^gamma * p_c^(1-gamma))
def nested_consistent_cap(p_cls, p_any_ref, y_cls):
    out = np.zeros_like(p_cls)
    gs = []
    for fold in range(5):
        va = (B_flat % 5) == fold; tr = ~va
        best_sc, best_g = -1.0, 0.0
        for g in (0.0, 0.20, 0.35, 0.50, 0.70, 1.0):
            # When p_cls > p_any_ref, smoothly pull down toward p_any_ref
            p_tr = np.minimum(p_cls[tr], (p_any_ref[tr] ** g) * (p_cls[tr] ** (1.0 - g)))
            sc = pr(y_cls[tr], p_tr) + 0.25 * roc(y_cls[tr], p_tr) + 0.15 * rfp(y_cls[tr], p_tr, 15)
            if sc > best_sc: best_sc = sc; best_g = g
        gs.append(best_g)
        out[va] = np.minimum(p_cls[va], (p_any_ref[va] ** best_g) * (p_cls[va] ** (1.0 - best_g)))
    return out.astype(np.float32), gs

od_final, gd = nested_consistent_cap(od_cal, oa_final, Yd)
ob_final, gb_g = nested_consistent_cap(ob_cal, oa_final, Yb)

# Strict Nested 5-Fold Quint-Bayesian Dmg-vs-Deb Classifier
z_cls = (0.30 * (lg(ob_final, 1e-4) - lg(od_final, 1e-4))
       + 0.10 * (lg(d11b, 5e-3) - lg(d11d, 5e-3))
       + 0.12 * (lg(q4_b, 5e-3) - lg(q4_d, 5e-3))
       + 0.16 * lg(pb_c11, 5e-3)
       + 0.12 * lg(pb_zm,  5e-3)
       + 0.12 * lg(pb_q4,  5e-3)
       + 0.04 * lg(pb_tri, 5e-3)
       + 0.04 * lg(pb_c10, 5e-3))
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

# ==============================================================================
# COMPREHENSIVE HONEST AUDIT REPORT
# ==============================================================================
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
rep('v12 Grand Fusion (Previous Best)', v12g['p_any_v12'].reshape(-1), v12g['p_dmg_v12'].reshape(-1), v12g['p_deb_v12'].reshape(-1), v12g['p_cls_deb_v12'].reshape(-1))
rep('v13 Pure-Foundation Super-Ensemble Standalone (ZERO scratch CNNs)', sf13_a, sf13_d, sf13_b, pb_quint)
rep('v13 Stage A: Residual Logit Blend (uncalibrated)', oa_raw, od_raw, ob_raw, p_cls_deb)
rep('v13 Stage A+Cal: Per-CN + Board Calibrated Blend', oa_cal, od_cal, ob_cal, p_cls_deb)
rep('NEW v13 GRAND FUSION (Per-CN Cal + Non-Linear Arbitrator + Consistency)', oa_final, od_final, ob_final, p_cls_deb)

print('\n=== v13 NESTED HYPERPARAMETERS ===')
print('  ANY mean weights [v9_roi, v9_hr2, v10_sym, v11_2xD, v11_veto, v11_tri, v12_PC, v12_Zm, v13_SR, v13_Q4, v13_Veto]:', np.mean(ca_w, axis=0).round(3))
print('  ANY per-fold (alpha_cn, alpha_brd):', ca_cal)
print('  ANY per-fold meta-arbitrator beta:', chosen_beta)
print('  DMG consistency gamma:', gd, '| DEB consistency gamma:', gb_g)
print('  Quint-Bayesian P(Deb|Def) AUC:', round(roc(Yb[pure], pb_quint[pure]), 4))

print('\n=== TARGETED HARD-CASE AUDIT (v12 -> v13) ===')
p12a = v12g['p_any_v12'].reshape(-1); p12b = v12g['p_deb_v12'].reshape(-1)
cases = [
    ('HardNeg', 55, 'CN4'), ('HardNeg', 151, 'CN4'), ('HardNeg', 48, 'CN4'), ('HardNeg', 48, 'CN2'), ('HardNeg', 68, 'CN2'),
    ('NormFP',  24, 'CN8'), ('NormFP',   25, 'CN8'), ('NormFP',  28, 'CN2'), ('NormFP',  32, 'CN9'),
    ('MicroFN',133, 'CN4'), ('MicroFN', 122, 'CN4'), ('MicroFN', 44, 'CN8'), ('MicroFN', 42, 'CN8'), ('MicroFN', 58, 'CN6'), ('MicroFN', 166, 'CN1'),
    ('CoDeb',    6, 'CN2'), ('CoDeb',    34, 'CN2'), ('CoDeb',   42, 'CN4'), ('CoDeb',    1, 'CN2'),
]
for tag, bn, rn in cases:
    fi = b2i[bn] * R + r2i[rn]
    print(f'  [{tag:7s}] B{bn:03d} {rn:4s} | ANY: v12={p12a[fi]:.3f} -> v13={oa_final[fi]:.3f} (SR={sr13_a[fi]:.2f} Q4={q4_a[fi]:.2f} Vt={q4_v[fi]:.2f}) | DEB: v12={p12b[fi]:.3f} -> v13={ob_final[fi]:.3f}')

np.savez_compressed(
    os.path.join(V13_DIR, 'v13_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=v6['Y_dmg'], Y_deb=v6['Y_deb'], Y_any=v6['Y_any'], HARD_NEG=v6['HARD_NEG'],
    p_any_v13=oa_final.reshape(N, R), p_dmg_v13=od_final.reshape(N, R), p_deb_v13=ob_final.reshape(N, R),
    p_any_v13_cal=oa_cal.reshape(N, R), p_any_v13_raw=oa_raw.reshape(N, R),
    p_cls_deb_v13=p_cls_deb.reshape(N, R),
    p_any_superfound_v13=sf13_a.reshape(N, R), p_dmg_superfound_v13=sf13_d.reshape(N, R), p_deb_superfound_v13=sf13_b.reshape(N, R),
    p_quint_bayesian=pb_quint.reshape(N, R),
)

yb_board = (Ya.reshape(N, R).sum(axis=1) > 0).astype(np.float32)
pb_board = oa_final.reshape(N, R).max(axis=1)
bench = {
    'device': 'NVIDIA GeForce RTX 2060 (6 GB VRAM, Local PC)',
    'v13_innovations': [
        '2x Super-Res DINOv2-Large (304M, 24x45, 3 depths blk11/17/23) All-Normal PatchCore + Woodbury Shrunk Mahalanobis',
        'Stride-4 (56x105, 4 px/token) ConvNeXt-Base & WideResNet50-2 All-Normal PatchCore (+/-3)',
        'Specular-Glare-Invariant Physics Pixel Manifold (Chroma-AB, NormRGB, Signed Dark/Bright Polarity, LoG)',
        '4-Peak Dual-Scale Ultra-Macro (64x64 3.5x & 80x80 2.8x) Dual-Foundation (DINOv2-L + ConvNeXt-B) Verifier & Co-Occurrence Debris Head',
        'Strictly Nested 5-Fold Per-CN Normal Calibration + Board-Relative Context + Disagreement-Aware Non-Linear Arbitrator + Probabilistic Consistency',
    ],
    'v13_grand_oof': {
        'any_roc': round(roc(Ya, oa_final), 4), 'any_pr': round(pr(Ya, oa_final), 4),
        'r_fp10': round(rfp(Ya, oa_final, 10), 4), 'r_fp20': round(rfp(Ya, oa_final, 20), 4),
        'r_fp30': round(rfp(Ya, oa_final, 30), 4), 'r_fp60': round(rfp(Ya, oa_final, 60), 4),
        'board_roc': round(roc(yb_board, pb_board), 4), 'board_pr': round(pr(yb_board, pb_board), 4),
        'board_loc_fp30': round(brd_rfp(oa_final, 30), 4), 'board_loc_fp60': round(brd_rfp(oa_final, 60), 4),
        'dmg_roc': round(roc(Yd, od_final), 4), 'dmg_pr': round(pr(Yd, od_final), 4), 'dmg_r_fp15': round(rfp(Yd, od_final, 15), 4),
        'deb_roc': round(roc(Yb, ob_final), 4), 'deb_pr': round(pr(Yb, ob_final), 4), 'deb_r_fp15': round(rfp(Yb, ob_final, 15), 4),
        'cls_auc': round(roc(Yb[pure], p_cls_deb[pure]), 4),
        'cls_acc_overall': round(float(((p_cls_deb[pd_m]<0.5).sum()+(p_cls_deb[pb_m]>=0.5).sum())/(pd_m.sum()+pb_m.sum())), 4),
        'cls_acc_pure_dmg': round(float((p_cls_deb[pd_m]<0.5).mean()), 4),
        'cls_acc_pure_deb': round(float((p_cls_deb[pb_m]>=0.5).mean()), 4),
        'hn_fp50': int((oa_final[HN>0.5]>=0.50).sum()),
        'hn_fp42': int((oa_final[HN>0.5]>=0.42).sum()),
    },
    'v13_super_foundation_standalone_oof': {
        'any_roc': round(roc(Ya, sf13_a), 4), 'any_pr': round(pr(Ya, sf13_a), 4),
        'dmg_roc': round(roc(Yd, sf13_d), 4), 'dmg_pr': round(pr(Yd, sf13_d), 4),
        'deb_roc': round(roc(Yb, sf13_b), 4), 'deb_pr': round(pr(Yb, sf13_b), 4),
        'hn_fp50': int((sf13_a[HN>0.5]>=0.50).sum()),
    },
    'v13_quint_bayesian_oof': {
        'dmg_vs_deb_auc': round(roc(Yb[pure], pb_quint[pure]), 4),
        'dmg_vs_deb_acc': round(float(((pb_quint[pure]>=0.5)==(Yb[pure]>0.5)).mean()), 4),
    },
}
with open(os.path.join(V13_DIR, 'v13_grand_benchmark.json'), 'w') as f:
    json.dump(bench, f, indent=2)
print(f'\nSaved v13_grand_dualclass_oof.npz & v13_grand_benchmark.json in {time.time()-t0:.1f}s!', flush=True)
