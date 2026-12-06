import os, json, math, time
import numpy as np
import cv2
cv2.setNumThreads(0)
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter
from sklearn.preprocessing import StandardScaler

t0 = time.time()
print("=== v7 STEP 2: GRAND FUSION (v7 Full-Res Stride-4 CenterNet-FPN + v6 Dual-Class Families) & MICRO-CORNER AUDIT ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V4_DIR = os.path.join(BASE, 'improved_model_v4')
V5_DIR = os.path.join(BASE, 'improved_model_v5')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V7_DIR = os.path.join(BASE, 'improved_model_v7')

al  = np.load(os.path.join(V2_DIR, 'cn_crops_aligned_1790.npz'))
y4  = np.load(os.path.join(V2_DIR, 'yolo4_aligned_1790.npz'))
rd2 = np.load(os.path.join(V2_DIR, 'refdiffnet_v2_oof.npz'))
gl4 = np.load(os.path.join(V4_DIR, 'v4_glass_resnet34_oof.npz'))
v5h = np.load(os.path.join(V5_DIR, 'v5_hierarchical_7paradigm_oof.npz'))
m5  = np.load(os.path.join(V5_DIR, 'v5_step1_musc_priors.npz'))

gd  = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
s2  = np.load(os.path.join(V6_DIR, 'refdiff_v6dual_oof.npz'))
s3  = np.load(os.path.join(V6_DIR, 'v6_step3_three_families_oof.npz'))
v6f = np.load(os.path.join(V6_DIR, 'v6_final_dualclass_oof.npz'))
v7c = np.load(os.path.join(V7_DIR, 'fullres_centernet_v7_oof.npz'))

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

# High-Res 56x105 Stride-4 Spatial Maps from v7 CenterNet-FPN!
M_v7 = v7c['oof_m'].reshape(N * R, 2, 56, 105).astype(np.float32)
p_v7 = v7c['oof_p'].reshape(-1, 2)
v7_top1_d = M_v7[:, 0].reshape(N * R, -1).max(1)
v7_top1_b = M_v7[:, 1].reshape(N * R, -1).max(1)

p128 = s2['p128'].reshape(-1, 2); p192 = s2['p192'].reshape(-1, 2)
pwrn = s3['wrn_p'].reshape(-1, 2); pdno = s3['dino_p'].reshape(-1, 2); prf = s3['rf_p'].reshape(-1, 2)
y4max = np.maximum.reduce([y4['y222_body'], y4['y220_body'], y4['y219_body'], y4['y218_body']]).reshape(-1)
y4mean = 0.25 * (y4['y222_body'] + y4['y220_body'] + y4['y219_body'] + y4['y218_body']).reshape(-1)
p_v2_old = rd2['oof_probs'].reshape(-1)
p_v4_old = gl4['v4_grand_ens'].reshape(-1)
p_v5_old = v5h['v5_hier_prob'].reshape(-1)
p_v6_any = v6f['p_any_v6'].reshape(-1)
p_v6_dmg = v6f['p_dmg_v6'].reshape(-1)
p_v6_deb = v6f['p_deb_v6'].reshape(-1)
H6_d = v6f['H_dmg_cons'].reshape(N * R, 24, 48)
H6_b = v6f['H_deb_cons'].reshape(N * R, 24, 48)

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

def nested_oof_stack(X, y_target):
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

X_dmg7 = np.column_stack([
    logit_safe(p_v7[:, 0]),                                     # NEW v7 Full-Res Stride-4 CenterNet-FPN!
    logit_safe(v7_top1_d),                                      # NEW v7 Stride-4 Corner Peak!
    0.50*logit_safe(p128[:,0]) + 0.50*logit_safe(p192[:,0]),    # v6 RefDiff Dual
    logit_safe(pwrn[:,0]),                                      # v6 WRN50 PRNet
    logit_safe(pdno[:,0]),                                      # v6 Dinomaly ViT-B
    logit_safe(prf[:,0]),                                       # v6 RefFree INP
    logit_safe(H6_d.reshape(N*R, -1).max(1)),
    0.70*y4max + 0.30*y4mean,
]).astype(np.float64)

X_deb7 = np.column_stack([
    logit_safe(p_v7[:, 1]),                                     # NEW v7 Full-Res Stride-4 CenterNet-FPN!
    logit_safe(v7_top1_b),                                      # NEW v7 Stride-4 Micro-Debris Peak!
    0.50*logit_safe(p128[:,1]) + 0.50*logit_safe(p192[:,1]),
    logit_safe(pwrn[:,1]),
    logit_safe(pdno[:,1]),
    logit_safe(prf[:,1]),
    logit_safe(H6_b.reshape(N*R, -1).max(1)),
    0.70*y4max + 0.30*y4mean,
]).astype(np.float64)

p_dmg_v7, w_d7 = nested_oof_stack(X_dmg7, Yd_f)
p_deb_v7, w_b7 = nested_oof_stack(X_deb7, Yb_f)

X_any7 = np.column_stack([
    logit_safe(p_dmg_v7),
    logit_safe(p_deb_v7),
    logit_safe(1.0 - (1.0 - p_dmg_v7) * (1.0 - p_deb_v7)),
    logit_safe(1.0 - (1.0 - p_v7[:,0]) * (1.0 - p_v7[:,1])),
    logit_safe(p_v2_old),
    0.70*y4max + 0.30*y4mean,
]).astype(np.float64)
p_any_v7, w_a7 = nested_oof_stack(X_any7, Ya_f)

print("\n====================================================================================================================")
print(f" v7 GRAND BENCHMARK vs v6 vs v5 vs v4 (STRICT 5-FOLD BOARD-LEVEL OOF | 271 POS = 177 DMG + 108 DEB)")
print("====================================================================================================================")
print(" [TASK 1: ANY-DEFECT (271 POS / 1,519 CLEAN)]")
for nm, sc in [
    ('v4 Grand Ensemble', p_v4_old),
    ('v5 Grand 7-Paradigm', p_v5_old),
    ('v6 Grand Dual-Class Ensemble', p_v6_any),
    ('v7 Single: FullRes-CenterNet-FPN (56x105)', 1-(1-p_v7[:,0])*(1-p_v7[:,1])),
    ('v7 GRAND ENSEMBLE (v7 CenterNet + v6 Dual!)', p_any_v7),
]:
    print(f"  {nm:45s} | ROC={roc_auc_np(Ya_f, sc):.4f} | PR={pr_auc_np(Ya_f, sc):.4f} | R@10={recall_at_fp(Ya_f, sc, 10):.3f} | R@15={recall_at_fp(Ya_f, sc, 15):.3f} | R@30={recall_at_fp(Ya_f, sc, 30):.3f} | R@60={recall_at_fp(Ya_f, sc, 60):.3f}")

print("\n [TASK 2: 连接器损伤 (DAMAGE: 177 POS)]")
for nm, sc in [('v6 Damage Head', p_v6_dmg), ('v7 Single CenterNet-56x105 Damage', p_v7[:,0]), ('v7 GRAND DAMAGE HEAD (NEW!)', p_dmg_v7)]:
    print(f"  {nm:45s} | ROC={roc_auc_np(Yd_f, sc):.4f} | PR={pr_auc_np(Yd_f, sc):.4f} | R@10={recall_at_fp(Yd_f, sc, 10):.3f} | R@15={recall_at_fp(Yd_f, sc, 15):.3f} | R@30={recall_at_fp(Yd_f, sc, 30):.3f} | R@60={recall_at_fp(Yd_f, sc, 60):.3f}")

print("\n [TASK 3: 异物/白渍/锡珠 (DEBRIS: 108 POS)]")
for nm, sc in [('v6 Debris Head', p_v6_deb), ('v7 Single CenterNet-56x105 Debris', p_v7[:,1]), ('v7 GRAND DEBRIS HEAD (NEW!)', p_deb_v7)]:
    print(f"  {nm:45s} | ROC={roc_auc_np(Yb_f, sc):.4f} | PR={pr_auc_np(Yb_f, sc):.4f} | R@10={recall_at_fp(Yb_f, sc, 10):.3f} | R@15={recall_at_fp(Yb_f, sc, 15):.3f} | R@30={recall_at_fp(Yb_f, sc, 30):.3f} | R@60={recall_at_fp(Yb_f, sc, 60):.3f}")

# Pure Damage vs Debris classification accuracy
pure_d = (Yd_f > 0.5) & (Yb_f < 0.5); pure_b = (Yb_f > 0.5) & (Yd_f < 0.5)
dc = int((p_dmg_v7[pure_d] >= p_deb_v7[pure_d]).sum())
bc = int((p_deb_v7[pure_b] >  p_dmg_v7[pure_b]).sum())
print(f"\n  v7 损伤 vs 异物 Accuracy: {dc+bc}/{int(pure_d.sum()+pure_b.sum())} ({100*(dc+bc)/(pure_d.sum()+pure_b.sum()):.1f}%) | Dmg={dc}/{int(pure_d.sum())} ({100*dc/pure_d.sum():.1f}%) | Deb={bc}/{int(pure_b.sum())} ({100*bc/pure_b.sum():.1f}%)")

# Hard negative check
hn_idx = np.where(HN_f > 0.5)[0]
print(f"  22 User-Confirmed Normal CNs: FP>=0.50: v4={int((p_v4_old[hn_idx]>=0.5).sum())}/22 -> v6={int((p_v6_any[hn_idx]>=0.5).sum())}/22 -> v7={int((p_any_v7[hn_idx]>=0.5).sum())}/22 | mean={p_any_v7[hn_idx].mean():.3f}")

# Detailed v6 -> v7 check on the 8 target extreme micro-corner / rotated cases + all CN8 misses!
p6d_2d, p6b_2d, p6a_2d = p_v6_dmg.reshape(N,R), p_v6_deb.reshape(N,R), p_v6_any.reshape(N,R)
p7d_2d, p7b_2d, p7a_2d = p_dmg_v7.reshape(N,R), p_deb_v7.reshape(N,R), p_any_v7.reshape(N,R)
print("\n=== TARGET EXTREME MICRO-CORNER & ROTATED-BOARD BREAKTHROUGH CHECK (v4 -> v6 -> v7 STRICT OOF!) ===")
targets = [
    (38,'CN8','损伤'),(42,'CN8','损伤'),(47,'CN8','损伤(180°旋转板)'),(58,'CN6','异物'),
    (127,'CN8','损伤+异物'),(147,'CN8','损伤'),(145,'CN2','异物'),(147,'CN1','异物'),
    (9,'CN8','损伤'),(12,'CN8','损伤'),(30,'CN8','损伤'),(31,'CN8','损伤'),(34,'CN8','损伤'),
]
for bn, rf, gt in targets:
    bi, ri = b2i[bn], r2i[rf]
    print(f"  B{bn:03d} {rf:4s} [{gt:11s}]: v6_any={p6a_2d[bi,ri]:.3f}(D={p6d_2d[bi,ri]:.2f},B={p6b_2d[bi,ri]:.2f}) -> "
          f"v7_any={p7a_2d[bi,ri]:.3f}(D={p7d_2d[bi,ri]:.2f},B={p7b_2d[bi,ri]:.2f}) | single_v7=(D={v7c['oof_p'][bi,ri,0]:.2f},B={v7c['oof_p'][bi,ri,1]:.2f})")

# Render Stride-4 56x105 Corner/Rot180 Proof Sheet!
crops = al['crops']
M7_2d = v7c['oof_m']  # (N, R, 2, 56, 105)
tiles = []
for bn, rf, gt in targets[:12]:
    bi, ri = b2i[bn], r2i[rf]
    qv = np.clip(crops[bi, ri].astype(np.float32) * 1.85, 0, 255).astype(np.uint8)
    # Draw Stride-4 peaks from v7 CenterNet-FPN!
    for ch, col in [(0, (0, 0, 255)), (1, (0, 220, 255))]:
        sm = cv2.GaussianBlur(M7_2d[bi, ri, ch].astype(np.float32), (3, 3), 0.7)
        p_ch = float(p7d_2d[bi, ri] if ch == 0 else p7b_2d[bi, ri])
        if p_ch >= 0.22:
            mx_f = maximum_filter(sm, size=5)
            thr = max(0.24, float(sm.max()) * 0.42)
            ys, xs = np.where((sm == mx_f) & (sm >= thr))
            cands = sorted([(float(sm[y,x]), int(x), int(y)) for y, x in zip(ys, xs)], reverse=True)
            kept = []
            for sc, x, y in cands:
                if all(math.hypot(x-kx, y-ky) >= 7 for _, kx, ky in kept): kept.append((sc, x, y))
                if len(kept) >= 4: break
            for _, x, y in kept:
                cx = int(round(5.0 + (x + 0.5) * (420.0 / 105.0)))
                cy = int(round(3.0 + (y + 0.5) * (224.0 / 56.0)))
                cv2.rectangle(qv, (max(1,cx-18), max(1,cy-15)), (min(428,cx+18), min(228,cy+15)), col, 2)
    qr = cv2.resize(qv, (380, 204))
    hdr = np.zeros((28, 380, 3), dtype=np.uint8)
    cv2.putText(hdr, f"B{bn:03d} {rf} v6={p6a_2d[bi,ri]:.2f}->v7={p7a_2d[bi,ri]:.2f} (D={p7d_2d[bi,ri]:.2f},B={p7b_2d[bi,ri]:.2f})", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1, cv2.LINE_AA)
    t = np.vstack([hdr, qr]); cv2.rectangle(t, (0,0), (t.shape[1]-1, t.shape[0]-1), (85,85,85), 1)
    tiles.append(t)

th, tw = tiles[0].shape[:2]; ncols = 4; nrows = math.ceil(len(tiles)/ncols)
canvas = np.zeros((nrows*th, ncols*tw, 3), dtype=np.uint8)
for i, t in enumerate(tiles): canvas[(i//ncols)*th:(i//ncols+1)*th, (i%ncols)*tw:(i%ncols+1)*tw] = t
proof7 = os.path.join(V7_DIR, 'b4_v7_microcorner_rot180_proof.png')
cv2.imwrite(proof7, canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])

np.savez_compressed(
    os.path.join(V7_DIR, 'v7_grand_dualclass_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs), Y_dmg=Y_dmg, Y_deb=Y_deb, Y_any=Y_any,
    p_any_v7=p7a_2d, p_dmg_v7=p7d_2d, p_deb_v7=p7b_2d, M_v7_56x105=M7_2d,
)
with open(os.path.join(V7_DIR, 'v7_grand_benchmark.json'), 'w', encoding='utf-8') as f:
    json.dump({
        'any_v6': dict(roc=round(roc_auc_np(Ya_f, p_v6_any),4), pr=round(pr_auc_np(Ya_f, p_v6_any),4), r15=round(recall_at_fp(Ya_f, p_v6_any, 15),4), r30=round(recall_at_fp(Ya_f, p_v6_any, 30),4), r60=round(recall_at_fp(Ya_f, p_v6_any, 60),4)),
        'any_v7': dict(roc=round(roc_auc_np(Ya_f, p_any_v7),4), pr=round(pr_auc_np(Ya_f, p_any_v7),4), r10=round(recall_at_fp(Ya_f, p_any_v7, 10),4), r15=round(recall_at_fp(Ya_f, p_any_v7, 15),4), r30=round(recall_at_fp(Ya_f, p_any_v7, 30),4), r60=round(recall_at_fp(Ya_f, p_any_v7, 60),4)),
        'dmg_v7': dict(roc=round(roc_auc_np(Yd_f, p_dmg_v7),4), pr=round(pr_auc_np(Yd_f, p_dmg_v7),4), r15=round(recall_at_fp(Yd_f, p_dmg_v7, 15),4), r30=round(recall_at_fp(Yd_f, p_dmg_v7, 30),4), r60=round(recall_at_fp(Yd_f, p_dmg_v7, 60),4)),
        'deb_v7': dict(roc=round(roc_auc_np(Yb_f, p_deb_v7),4), pr=round(pr_auc_np(Yb_f, p_deb_v7),4), r15=round(recall_at_fp(Yb_f, p_deb_v7, 15),4), r30=round(recall_at_fp(Yb_f, p_deb_v7, 30),4), r60=round(recall_at_fp(Yb_f, p_deb_v7, 60),4)),
        'dmg_vs_deb_acc': round(float((dc+bc)/(pure_d.sum()+pure_b.sum())), 4),
        'hard_neg_fp50': int((p_any_v7[hn_idx]>=0.5).sum()),
    }, f, indent=2)
print(f"ALL v7 STEP 2 GRAND FUSION FINISHED IN {time.time()-t0:.1f}s!")
