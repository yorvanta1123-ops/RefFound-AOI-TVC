import os, json, math, time
import numpy as np
import cv2
cv2.setNumThreads(0)
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter
from sklearn.preprocessing import StandardScaler

t0 = time.time()
print("=== v6 STEP 4: DUAL-TASK [Damage, Debris, Any] HIERARCHICAL STACKER + MULTI-PEAK NMS MULTI-BOX DECODER ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V4_DIR = os.path.join(BASE, 'improved_model_v4')
V5_DIR = os.path.join(BASE, 'improved_model_v5')
V6_DIR = os.path.join(BASE, 'improved_model_v6')

al  = np.load(os.path.join(V2_DIR, 'cn_crops_aligned_1790.npz'))
y4  = np.load(os.path.join(V2_DIR, 'yolo4_aligned_1790.npz'))
rd2 = np.load(os.path.join(V2_DIR, 'refdiffnet_v2_oof.npz'))
gl4 = np.load(os.path.join(V4_DIR, 'v4_glass_resnet34_oof.npz'))
v5h = np.load(os.path.join(V5_DIR, 'v5_hierarchical_7paradigm_oof.npz'))
m5  = np.load(os.path.join(V5_DIR, 'v5_step1_musc_priors.npz'))

gd  = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
s2  = np.load(os.path.join(V6_DIR, 'refdiff_v6dual_oof.npz'))
s3  = np.load(os.path.join(V6_DIR, 'v6_step3_three_families_oof.npz'))

valid_bnums = gd['valid_bnums']
refs = list(gd['refs'])
Y_dmg = gd['Y_dmg'].astype(np.float32)
Y_deb = gd['Y_deb'].astype(np.float32)
Y_any = gd['Y_any'].astype(np.float32)
HARD_NEG = gd['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f = Y_dmg.reshape(-1); Yb_f = Y_deb.reshape(-1); Ya_f = Y_any.reshape(-1); HN_f = HARD_NEG.reshape(-1)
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

def resize_2ch_maps(m_5d):
    """(N, R, 2, H, W) -> (N*R, 2, 24, 48)"""
    flat = m_5d.reshape(N * R, 2, m_5d.shape[3], m_5d.shape[4]).astype(np.float32)
    if flat.shape[2] == 24 and flat.shape[3] == 48:
        return flat
    out = np.zeros((N * R, 2, 24, 48), dtype=np.float32)
    for i in range(N * R):
        out[i, 0] = cv2.resize(flat[i, 0], (48, 24), interpolation=cv2.INTER_LINEAR)
        out[i, 1] = cv2.resize(flat[i, 1], (48, 24), interpolation=cv2.INTER_LINEAR)
    return out

# Unified 24x48 Dual-Channel [Damage, Debris] Spatial Consensus Maps across ALL 5 v6 models!
M128 = resize_2ch_maps(s2['m128'])
M192 = resize_2ch_maps(s2['m192'])
Mwrn = resize_2ch_maps(s3['wrn_m'])
Mdno = resize_2ch_maps(s3['dino_m'])
Mrf  = resize_2ch_maps(s3['rf_m'])

# Weighted spatial consensus heatmap per class (preserves razor-sharp multi-peak locations!)
H_dmg_cons = 0.28 * M192[:, 0] + 0.24 * M128[:, 0] + 0.22 * Mwrn[:, 0] + 0.14 * Mdno[:, 0] + 0.12 * Mrf[:, 0]
H_deb_cons = 0.28 * M192[:, 1] + 0.24 * M128[:, 1] + 0.22 * Mwrn[:, 1] + 0.14 * Mdno[:, 1] + 0.12 * Mrf[:, 1]

# Probabilities per model (N*R, 2)
p128 = s2['p128'].reshape(-1, 2)
p192 = s2['p192'].reshape(-1, 2)
pwrn = s3['wrn_p'].reshape(-1, 2)
pdno = s3['dino_p'].reshape(-1, 2)
prf  = s3['rf_p'].reshape(-1, 2)

y4max = np.maximum.reduce([y4['y222_body'], y4['y220_body'], y4['y219_body'], y4['y218_body']]).reshape(-1)
y4mean = 0.25 * (y4['y222_body'] + y4['y220_body'] + y4['y219_body'] + y4['y218_body']).reshape(-1)
p_v4_old = gl4['v4_grand_ens'].reshape(-1)
p_v5_old = v5h['v5_hier_prob'].reshape(-1)
p_v2_old = rd2['oof_probs'].reshape(-1)
musc_w   = np.clip(m5['wrn_musc_sc'].reshape(-1), -1, 15) / 5.0
musc_d   = np.clip(m5['dinob_musc_sc'].reshape(-1), -1, 15) / 5.0

def fit_nn_logreg(Xtr, ytr, l2=6.0):
    D = Xtr.shape[1]
    def obj(params):
        w = params[:D]; b = params[D]
        z = np.clip(Xtr @ w + b, -30.0, 30.0)
        bce = np.mean(np.logaddexp(0.0, z) - ytr * z)
        reg = 0.5 * l2 / len(ytr) * np.sum(w ** 2)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - ytr) / len(ytr)
        return bce + reg, np.concatenate([Xtr.T @ err + (l2 / len(ytr)) * w, [np.sum(err)]])
    init = np.zeros(D + 1); init[:D] = 0.2
    bounds = [(0.0, 6.0)] * D + [(-10.0, 10.0)]
    res = minimize(obj, init, method='L-BFGS-B', jac=True, bounds=bounds)
    return res.x[:D], res.x[D]

def nested_oof_stack(X, y_target, allow_neg_cols=None):
    oof = np.zeros(len(y_target), dtype=np.float64)
    ws = []
    for fold in range(5):
        va_m = (B_flat % 5) == fold; tr_m = ~va_m; tr_b = B_flat[tr_m]
        best_l2, best_pr = 6.0, -1.0
        for l2c in (1.0, 3.0, 6.0, 12.0, 24.0):
            in_oof = np.zeros(tr_m.sum())
            for inf in [k for k in range(5) if k != fold]:
                iva = (tr_b % 5) == inf; itr = ~iva
                sci = StandardScaler()
                wi, bi = fit_nn_logreg(sci.fit_transform(X[tr_m][itr]), y_target[tr_m][itr], l2=l2c)
                in_oof[iva] = 1.0 / (1.0 + np.exp(-np.clip(sci.transform(X[tr_m][iva]) @ wi + bi, -30, 30)))
            pr = pr_auc_np(y_target[tr_m], in_oof)
            if pr > best_pr: best_pr = pr; best_l2 = l2c
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr_m]); Xva = sc.transform(X[va_m])
        w, b = fit_nn_logreg(Xtr, y_target[tr_m], l2=best_l2)
        oof[va_m] = 1.0 / (1.0 + np.exp(-np.clip(Xva @ w + b, -30, 30)))
        ws.append(w)
    return oof.astype(np.float32), np.mean(ws, axis=0)

# Build clean orthogonal features for Task 1 (Damage), Task 2 (Debris), Task 3 (Any-Defect)
X_dmg = np.column_stack([
    0.50*logit_safe(p128[:,0]) + 0.50*logit_safe(p192[:,0]),  # RefDiff-v6 Dual-Scale Damage
    logit_safe(pwrn[:,0]),                                     # WRN50-PRNet-v6 Damage
    logit_safe(pdno[:,0]),                                     # Dinomaly-ViTB-v6 Damage
    logit_safe(prf[:,0]),                                      # RefFree-INP-v6 Damage
    logit_safe(H_dmg_cons.reshape(N*R, -1).max(1)),            # Multi-Arch Spatial Consensus Damage Peak
    0.70*y4max + 0.30*y4mean,                                  # 4-YOLO Object Detector
    musc_w,
]).astype(np.float64)

X_deb = np.column_stack([
    0.50*logit_safe(p128[:,1]) + 0.50*logit_safe(p192[:,1]),  # RefDiff-v6 Dual-Scale Debris
    logit_safe(pwrn[:,1]),                                     # WRN50-PRNet-v6 Debris
    logit_safe(pdno[:,1]),                                     # Dinomaly-ViTB-v6 Debris
    logit_safe(prf[:,1]),                                      # RefFree-INP-v6 Debris
    logit_safe(H_deb_cons.reshape(N*R, -1).max(1)),            # Multi-Arch Spatial Consensus Debris Peak
    0.70*y4max + 0.30*y4mean,                                  # 4-YOLO Object Detector
    musc_d,
]).astype(np.float64)

p_dmg_v6, w_dmg = nested_oof_stack(X_dmg, Yd_f)
p_deb_v6, w_deb = nested_oof_stack(X_deb, Yb_f)

X_any = np.column_stack([
    logit_safe(p_dmg_v6),
    logit_safe(p_deb_v6),
    logit_safe(1.0 - (1.0 - p_dmg_v6) * (1.0 - p_deb_v6)),
    logit_safe(p_v2_old),
    0.70*y4max + 0.30*y4mean,
    logit_safe(np.maximum(H_dmg_cons, H_deb_cons).reshape(N*R, -1).max(1)),
]).astype(np.float64)
p_any_v6, w_any = nested_oof_stack(X_any, Ya_f)

# ==============================================================================
# STRICT 5-FOLD OOF BENCHMARK ON USER-CORRECTED v6 GOLD STANDARD (271 DEFECTIVE CNs)
# ==============================================================================
print("\n====================================================================================================================")
print(f" v6 EXPERT-CORRECTED GOLD BENCHMARK (STRICT 5-FOLD BOARD-LEVEL OOF | 271 ANY = 177 DMG + 108 DEB | 22 HARD_NEG)")
print("====================================================================================================================")
print(" [TASK 1: ANY-DEFECT DETECTION (271 POS / 1,519 CLEAN)]")
for nm, sc in [
    ('v4 Grand Ensemble (Old Labels)', p_v4_old),
    ('v5 Grand 7-Paradigm (Old Labels)', p_v5_old),
    ('v6 RefDiff-v6-DualClass (Single Family)', 1-(1-0.5*(p128[:,0]+p192[:,0]))*(1-0.5*(p128[:,1]+p192[:,1]))),
    ('v6 WRN50-PRNet-v6-DualClass (Single)', 1-(1-pwrn[:,0])*(1-pwrn[:,1])),
    ('v6 Dinomaly-ViTB-v6-DualClass (Single)', 1-(1-pdno[:,0])*(1-pdno[:,1])),
    ('v6 RefFree-INP-v6-DualClass (ZERO Ref!)', 1-(1-prf[:,0])*(1-prf[:,1])),
    ('v6 GRAND DUAL-CLASS ENSEMBLE (NEW!)', p_any_v6),
]:
    print(f"  {nm:44s} | ROC={roc_auc_np(Ya_f, sc):.4f} | PR={pr_auc_np(Ya_f, sc):.4f} | R@10={recall_at_fp(Ya_f, sc, 10):.3f} | R@15={recall_at_fp(Ya_f, sc, 15):.3f} | R@30={recall_at_fp(Ya_f, sc, 30):.3f} | R@60={recall_at_fp(Ya_f, sc, 60):.3f}")

print("\n [TASK 2: 连接器损伤 (DAMAGE ONLY: 177 POS / 1,613 NON-DAMAGE)]")
print(f"  {'v6 GRAND DAMAGE HEAD (连接器损伤)':44s} | ROC={roc_auc_np(Yd_f, p_dmg_v6):.4f} | PR={pr_auc_np(Yd_f, p_dmg_v6):.4f} | R@10={recall_at_fp(Yd_f, p_dmg_v6, 10):.3f} | R@15={recall_at_fp(Yd_f, p_dmg_v6, 15):.3f} | R@30={recall_at_fp(Yd_f, p_dmg_v6, 30):.3f} | R@60={recall_at_fp(Yd_f, p_dmg_v6, 60):.3f}")

print("\n [TASK 3: 异物/白渍/锡珠 (DEBRIS ONLY: 108 POS / 1,682 NON-DEBRIS)]")
print(f"  {'v6 GRAND DEBRIS HEAD (异物/白渍/锡珠)':44s} | ROC={roc_auc_np(Yb_f, p_deb_v6):.4f} | PR={pr_auc_np(Yb_f, p_deb_v6):.4f} | R@10={recall_at_fp(Yb_f, p_deb_v6, 10):.3f} | R@15={recall_at_fp(Yb_f, p_deb_v6, 15):.3f} | R@30={recall_at_fp(Yb_f, p_deb_v6, 30):.3f} | R@60={recall_at_fp(Yb_f, p_deb_v6, 60):.3f}")

# Pure Damage vs Pure Debris Classification Accuracy (strictly OOF!)
pure_dmg = (Yd_f > 0.5) & (Yb_f < 0.5)
pure_deb = (Yb_f > 0.5) & (Yd_f < 0.5)
dmg_correct = int((p_dmg_v6[pure_dmg] >= p_deb_v6[pure_dmg]).sum())
deb_correct = int((p_deb_v6[pure_deb] >  p_dmg_v6[pure_deb]).sum())
print(f"\n=== DAMAGE vs DEBRIS SEPARATION ACCURACY (STRICT 5-FOLD OOF!) ===")
print(f"  Pure Damage correctly classified as 损伤: {dmg_correct}/{int(pure_dmg.sum())} ({100*dmg_correct/max(1,pure_dmg.sum()):.1f}%)")
print(f"  Pure Debris correctly classified as 异物: {deb_correct}/{int(pure_deb.sum())} ({100*deb_correct/max(1,pure_deb.sum()):.1f}%)")
print(f"  Overall 损伤 vs 异物 Accuracy:            {dmg_correct+deb_correct}/{int(pure_dmg.sum()+pure_deb.sum())} ({100*(dmg_correct+deb_correct)/max(1,pure_dmg.sum()+pure_deb.sum()):.1f}%)")

# False-Positive Reduction on User-Confirmed 22 Hard-Neg Normal Connectors!
p_v4_2d = p_v4_old.reshape(N, R); p_v5_2d = p_v5_old.reshape(N, R)
p_any_2d = p_any_v6.reshape(N, R); p_dmg_2d = p_dmg_v6.reshape(N, R); p_deb_2d = p_deb_v6.reshape(N, R)
hn_idx = np.where(HN_f > 0.5)[0]
print(f"\n=== USER-CONFIRMED NORMAL CONNECTORS (22 HARD_NEG): FALSE ALARM REDUCTION (STRICT OOF!) ===")
print(f"  Mean prob on 22 normal CNs:  v4={p_v4_old[hn_idx].mean():.3f} -> v5={p_v5_old[hn_idx].mean():.3f} -> v6={p_any_v6[hn_idx].mean():.3f}")
print(f"  False Alarms >= 0.50:        v4={int((p_v4_old[hn_idx]>=0.5).sum())}/22 -> v5={int((p_v5_old[hn_idx]>=0.5).sum())}/22 -> v6={int((p_any_v6[hn_idx]>=0.5).sum())}/22")
for bn, rf in [(9,'CN2'),(10,'CN2'),(21,'CN1'),(25,'CN2'),(35,'CN2'),(48,'CN2'),(48,'CN4'),(55,'CN4'),(68,'CN2'),(99,'CN2'),(109,'CN4'),(112,'CN2'),(118,'CN10'),(173,'CN2')]:
    bi, ri = b2i[bn], r2i[rf]
    print(f"    B{bn:03d} {rf:4s} (OK): v4={p_v4_2d[bi,ri]:.3f} -> v6_any={p_any_2d[bi,ri]:.3f} (dmg={p_dmg_2d[bi,ri]:.3f}, deb={p_deb_2d[bi,ri]:.3f})")

# Recall Check on User's Newly Flagged Missed CN8/CN6/CN7/CN1/CN2 Defects (STRICT OOF!)
print("\n=== STRICT OOF RECALL ON USER-FLAGGED PREVIOUSLY MISSED DEFECTS (v4 -> v6!) ===")
new_user_misses = [
    (9,'CN8','损伤'),(12,'CN8','损伤'),(30,'CN8','损伤'),(31,'CN8','损伤'),
    (34,'CN8','损伤'),(38,'CN8','损伤'),(42,'CN8','损伤'),(47,'CN8','损伤'),
    (56,'CN8','损伤+异物'),(58,'CN6','异物'),(61,'CN7','异物'),(83,'CN1','损伤'),
    (102,'CN7','异物'),(127,'CN8','损伤+异物'),(145,'CN2','异物'),(147,'CN1','异物'),
    (147,'CN8','损伤'),(156,'CN7','异物'),(165,'CN2','损伤'),(171,'CN6','损伤'),(171,'CN8','损伤'),
]
caught_v4, caught_v6 = 0, 0
for bn, rf, gt_str in new_user_misses:
    bi, ri = b2i[bn], r2i[rf]
    s4 = p_v4_2d[bi, ri]; s6 = p_any_2d[bi, ri]; sd = p_dmg_2d[bi, ri]; sb = p_deb_2d[bi, ri]
    if s4 >= 0.40: caught_v4 += 1
    if s6 >= 0.40: caught_v6 += 1
    pred_cls = "损伤+异物" if (sd>=0.35 and sb>=0.35) else ("损伤" if sd>=sb else "异物")
    print(f"  B{bn:03d} {rf:4s} [GT:{gt_str:5s}]: v4={s4:.3f} -> v6_any={s6:.3f} (dmg={sd:.3f}, deb={sb:.3f} => {pred_cls})")
print(f"  ==> Newly Flagged User Misses Caught (>=0.40 OOF): v4={caught_v4}/{len(new_user_misses)} -> v6={caught_v6}/{len(new_user_misses)}!")

# ==============================================================================
# MULTI-PEAK SPATIAL NMS MULTI-BOX DECODER (solves multi-defect per connector!)
# ==============================================================================
def extract_multipeak_boxes(hmap_24x48, p_cls, thr_abs=0.28, rel_ratio=0.45, min_dist=4, max_boxes=6):
    """Returns list of (cx_430, cy_230, score) for EVERY distinct defect peak on a single connector!"""
    if p_cls < 0.25:
        return []
    # Smooth slightly then find 2D local maxima in 3x3 neighborhood
    sm = cv2.GaussianBlur(hmap_24x48.astype(np.float32), (3, 3), 0.7)
    mx_filt = maximum_filter(sm, size=3)
    peak_val = float(sm.max())
    thr = max(thr_abs, peak_val * rel_ratio)
    ys, xs = np.where((sm == mx_filt) & (sm >= thr))
    cands = sorted([(float(sm[y, x]), int(x), int(y)) for y, x in zip(ys, xs)], reverse=True)
    kept = []
    for sc, x, y in cands:
        if all(math.hypot(x - kx, y - ky) >= min_dist for _, kx, ky in kept):
            kept.append((sc, x, y))
        if len(kept) >= max_boxes:
            break
    # Map 24x48 grid back to 230x430 crop coordinates (ROI [16:214, 15:415])
    boxes = []
    for sc, x, y in kept:
        cx = int(round(15.0 + (x + 0.5) * (400.0 / 48.0)))
        cy = int(round(16.0 + (y + 0.5) * (198.0 / 24.0)))
        boxes.append((cx, cy, round(sc, 3)))
    return boxes

# Run Multi-Peak NMS Decoder across ALL 1,790 CNs strictly OOF!
all_multibox = {}
H_dmg_2d = H_dmg_cons.reshape(N, R, 24, 48)
H_deb_2d = H_deb_cons.reshape(N, R, 24, 48)
for bi in range(N):
    for ri in range(R):
        bd = extract_multipeak_boxes(H_dmg_2d[bi, ri], float(p_dmg_2d[bi, ri]), thr_abs=0.26, rel_ratio=0.40, min_dist=4, max_boxes=6)
        bb = extract_multipeak_boxes(H_deb_2d[bi, ri], float(p_deb_2d[bi, ri]), thr_abs=0.26, rel_ratio=0.42, min_dist=4, max_boxes=5)
        if bd or bb:
            all_multibox[f"B{int(valid_bnums[bi]):03d}_{refs[ri]}"] = {
                'p_any': round(float(p_any_2d[bi, ri]), 4),
                'p_dmg': round(float(p_dmg_2d[bi, ri]), 4),
                'p_deb': round(float(p_deb_2d[bi, ri]), 4),
                'dmg_boxes': bd, 'deb_boxes': bb
            }

# Render Visual Proof Sheet (24 Key User-Audited Connectors with STRICT OOF Multi-Box Red=[Damage] & Cyan=[Debris]!)
crops = al['crops']
showcase = [
    (6,'CN2','GT:多处损伤'), (6,'CN4','GT:损伤'), (9,'CN2','GT:正常OK'), (9,'CN4','GT:损伤'),
    (9,'CN8','GT:损伤(原漏检)'), (10,'CN2','GT:正常OK'), (11,'CN6','GT:白渍异物'), (11,'CN8','GT:损伤'),
    (12,'CN8','GT:损伤(原漏检)'), (18,'CN4','GT:异物'), (25,'CN2','GT:正常OK'), (25,'CN4','GT:多处损伤'),
    (30,'CN8','GT:损伤(原漏检)'), (31,'CN8','GT:2处损伤'), (32,'CN2','GT:损伤'), (32,'CN8','GT:2处损伤'),
    (34,'CN8','GT:损伤(原漏检)'), (35,'CN2','GT:正常OK'), (38,'CN8','GT:损伤(原漏检)'), (42,'CN2','GT:2处损伤'),
    (42,'CN8','GT:损伤(原漏检)'), (47,'CN8','GT:损伤(原漏检)'), (49,'CN2','GT:3处损伤'), (56,'CN8','GT:损伤+异物'),
]
tiles = []
for bn, rf, gt_lbl in showcase:
    bi, ri = b2i[bn], r2i[rf]
    qv = np.clip(crops[bi, ri].astype(np.float32) * 1.85, 0, 255).astype(np.uint8)
    sd, sb, sa = float(p_dmg_2d[bi, ri]), float(p_deb_2d[bi, ri]), float(p_any_2d[bi, ri])
    bd = extract_multipeak_boxes(H_dmg_2d[bi, ri], sd, thr_abs=0.25, rel_ratio=0.38, min_dist=4, max_boxes=6)
    bb = extract_multipeak_boxes(H_deb_2d[bi, ri], sb, thr_abs=0.26, rel_ratio=0.42, min_dist=4, max_boxes=4)
    # Draw RED boxes for DAMAGE, CYAN-YELLOW boxes for DEBRIS!
    for (cx, cy, sc) in bd:
        cv2.rectangle(qv, (max(1, cx-22), max(1, cy-18)), (min(428, cx+22), min(228, cy+18)), (0, 0, 255), 2)
    for (cx, cy, sc) in bb:
        cv2.rectangle(qv, (max(1, cx-20), max(1, cy-16)), (min(428, cx+20), min(228, cy+16)), (0, 220, 255), 2)
    qr = cv2.resize(qv, (380, 204))
    hdr = np.zeros((28, 380, 3), dtype=np.uint8)
    hdr_col = (120, 255, 140) if ('OK' in gt_lbl and sa < 0.4) or ('OK' not in gt_lbl and sa >= 0.4) else (100, 160, 255)
    cv2.putText(hdr, f"B{bn:03d} {rf} D={sd:.2f}({len(bd)}b) B={sb:.2f}({len(bb)}b) | v4={p_v4_2d[bi,ri]:.2f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hdr_col, 1, cv2.LINE_AA)
    t = np.vstack([hdr, qr]); cv2.rectangle(t, (0, 0), (t.shape[1]-1, t.shape[0]-1), (85, 85, 85), 1)
    tiles.append(t)

th, tw = tiles[0].shape[:2]; ncols = 4; nrows = math.ceil(len(tiles) / ncols)
canvas = np.zeros((nrows * th, ncols * tw, 3), dtype=np.uint8)
for i, t in enumerate(tiles):
    canvas[(i // ncols) * th:(i // ncols + 1) * th, (i % ncols) * tw:(i % ncols + 1) * tw] = t
proof_path = os.path.join(V6_DIR, 'b4_v6_multipeak_and_3class_proof.png')
cv2.imwrite(proof_path, canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])

# Save all v6 final OOF arrays & JSON report
np.savez_compressed(
    os.path.join(V6_DIR, 'v6_final_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=Y_dmg, Y_deb=Y_deb, Y_any=Y_any, HARD_NEG=HARD_NEG,
    p_any_v6=p_any_2d, p_dmg_v6=p_dmg_2d, p_deb_v6=p_deb_2d,
    H_dmg_cons=H_dmg_2d, H_deb_cons=H_deb_2d,
)
with open(os.path.join(V6_DIR, 'v6_final_benchmark.json'), 'w', encoding='utf-8') as f:
    json.dump({
        'any_v4': dict(roc=round(roc_auc_np(Ya_f, p_v4_old),4), pr=round(pr_auc_np(Ya_f, p_v4_old),4), r15=round(recall_at_fp(Ya_f, p_v4_old, 15),4), r30=round(recall_at_fp(Ya_f, p_v4_old, 30),4), r60=round(recall_at_fp(Ya_f, p_v4_old, 60),4)),
        'any_v5': dict(roc=round(roc_auc_np(Ya_f, p_v5_old),4), pr=round(pr_auc_np(Ya_f, p_v5_old),4), r15=round(recall_at_fp(Ya_f, p_v5_old, 15),4), r30=round(recall_at_fp(Ya_f, p_v5_old, 30),4), r60=round(recall_at_fp(Ya_f, p_v5_old, 60),4)),
        'any_v6': dict(roc=round(roc_auc_np(Ya_f, p_any_v6),4), pr=round(pr_auc_np(Ya_f, p_any_v6),4), r10=round(recall_at_fp(Ya_f, p_any_v6, 10),4), r15=round(recall_at_fp(Ya_f, p_any_v6, 15),4), r30=round(recall_at_fp(Ya_f, p_any_v6, 30),4), r60=round(recall_at_fp(Ya_f, p_any_v6, 60),4)),
        'dmg_v6': dict(roc=round(roc_auc_np(Yd_f, p_dmg_v6),4), pr=round(pr_auc_np(Yd_f, p_dmg_v6),4), r15=round(recall_at_fp(Yd_f, p_dmg_v6, 15),4), r30=round(recall_at_fp(Yd_f, p_dmg_v6, 30),4)),
        'deb_v6': dict(roc=round(roc_auc_np(Yb_f, p_deb_v6),4), pr=round(pr_auc_np(Yb_f, p_deb_v6),4), r15=round(recall_at_fp(Yb_f, p_deb_v6, 15),4), r30=round(recall_at_fp(Yb_f, p_deb_v6, 30),4)),
        'dmg_vs_deb_acc': round(float((dmg_correct+deb_correct)/max(1, pure_dmg.sum()+pure_deb.sum())), 4),
        'hard_neg_fp50_v4_to_v6': [int((p_v4_old[hn_idx]>=0.5).sum()), int((p_any_v6[hn_idx]>=0.5).sum())],
        'new_misses_caught_v4_to_v6': [int(caught_v4), int(caught_v6), len(new_user_misses)],
        'multibox_count_total': int(sum(len(v['dmg_boxes'])+len(v['deb_boxes']) for v in all_multibox.values())),
    }, f, indent=2)
print(f"\nALL v6 STEP 4 STACKER + MULTI-PEAK NMS FINISHED IN {time.time()-t0:.1f}s! Proof sheet: {proof_path}")
