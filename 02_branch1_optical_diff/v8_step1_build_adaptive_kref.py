import os, time
import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=== v8 STEP 1: Fold-Safe Adaptive Top-K Nearest-Normal Reference Bank (Adaptive-KRef) on {torch.cuda.get_device_name(0)} ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V8_DIR = os.path.join(BASE, 'improved_model_v8')
os.makedirs(V8_DIR, exist_ok=True)

al = np.load(os.path.join(V2_DIR, 'cn_crops_aligned_1790.npz'))
gd = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))

valid_bnums = gd['valid_bnums']       # (179,)
refs = list(gd['refs'])               # 10
crops = al['crops']                   # (179, 10, 230, 430, 3) uint8 BGR
clean_meds_v6 = gd['clean_meds_v6']   # (10, 230, 430, 3) uint8 BGR
rot_set = set(int(i) for i in al['rot_indices'])

Y_dmg = gd['Y_dmg'].astype(np.float32)
Y_deb = gd['Y_deb'].astype(np.float32)
Y_any = gd['Y_any'].astype(np.float32)
HN    = gd['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
H_F, W_F = 224, 420
K_REF = 5

Q_rgb = np.zeros((N, R, 3, H_F, W_F), dtype=np.uint8)
M_static_rgb = np.zeros((R, 3, H_F, W_F), dtype=np.uint8)

for ri in range(R):
    m = clean_meds_v6[ri, 3:227, 5:425].astype(np.float32)
    M_static_rgb[ri] = m[:, :, ::-1].astype(np.uint8).transpose(2, 0, 1)
    mg = m.mean(axis=2)
    for bi in range(N):
        q = crops[bi, ri, 3:227, 5:425].astype(np.float32)
        qg = q.mean(axis=2)
        vm = (qg > 8) & (qg < 170) & (mg > 8) & (mg < 170)
        gain = float(np.clip(np.median(mg[vm] / np.maximum(qg[vm], 1.0)), 0.65, 1.55)) if vm.sum() > 200 else 1.0
        qn = np.clip(q * gain, 0, 255)
        Q_rgb[bi, ri] = qn[:, :, ::-1].astype(np.uint8).transpose(2, 0, 1)

M_adapt   = np.zeros((N, R, 3, H_F, W_F), dtype=np.uint8)
MinDiff_K = np.zeros((N, R, 1, H_F, W_F), dtype=np.uint8)
TopK_idx  = np.zeros((N, R, K_REF), dtype=np.int32)
MAD_adapt = np.zeros((R, 1, H_F, W_F), dtype=np.float32)

folds = valid_bnums % 5
shifts_9 = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,0), (0,1), (1,-1), (1,0), (1,1)]

for ri in range(R):
    q_all = torch.from_numpy(Q_rgb[:, ri]).to(device).float()  # (N, 3, 224, 420)
    desc = F.avg_pool2d(q_all, kernel_size=14, stride=14).flatten(1)
    dmat = torch.cdist(desc, desc, p=1) / desc.shape[1]

    for bi in range(N):
        fb = folds[bi]
        elig = np.where((folds != fb) & (Y_any[:, ri] < 0.5))[0]
        dists = dmat[bi, elig]
        topk_local = torch.topk(dists, k=K_REF, largest=False).indices.cpu().numpy()
        sel = elig[topk_local]
        TopK_idx[bi, ri] = sel

        refs_k = q_all[sel]  # (K, 3, 224, 420)
        med_k = refs_k.median(dim=0).values
        M_adapt[bi, ri] = med_k.clamp(0, 255).byte().cpu().numpy()

        qb = q_all[bi:bi+1]
        min_d = torch.full((H_F, W_F), 255.0, device=device, dtype=torch.float32)
        for dy, dx in shifts_9:
            r_sh = torch.roll(refs_k, shifts=(dy, dx), dims=(2, 3))
            d_k = torch.abs(qb - r_sh).mean(dim=1).min(dim=0).values
            min_d = torch.minimum(min_d, d_k)
        min_d[0, :] = min_d[1, :]; min_d[-1, :] = min_d[-2, :]
        min_d[:, 0] = min_d[:, 1]; min_d[:, -1] = min_d[:, -2]
        MinDiff_K[bi, ri, 0] = (min_d * 2.5).clamp(0, 255).byte().cpu().numpy()

    clean_mask = (Y_any[:, ri] < 0.5)
    diff_c = np.abs(Q_rgb[clean_mask, ri].astype(np.float32) - M_adapt[clean_mask, ri].astype(np.float32)).mean(axis=1)
    MAD_adapt[ri, 0] = np.clip(np.median(diff_c, axis=0) * 1.4826, 4.5, 32.0) / 255.0

def peak_diff_score(Q_arr, M_arr):
    out = np.zeros((N, R), dtype=np.float32)
    for bi in range(N):
        for ri in range(R):
            d = np.abs(Q_arr[bi, ri].astype(np.float32) - M_arr[bi, ri].astype(np.float32)).mean(axis=0)
            d = cv2.GaussianBlur(d, (5, 5), 1.0)[10:-10, 10:-10]
            out[bi, ri] = np.percentile(d, 99.8)
    return out

M_static_exp = np.broadcast_to(M_static_rgb[None], Q_rgb.shape)
s_stat = peak_diff_score(Q_rgb, M_static_exp)
s_adpt = peak_diff_score(Q_rgb, M_adapt)
s_mink = np.zeros((N, R), dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        d = cv2.GaussianBlur(MinDiff_K[bi, ri, 0].astype(np.float32) / 2.5, (5, 5), 1.0)[10:-10, 10:-10]
        s_mink[bi, ri] = np.percentile(d, 99.8)

from sklearn.metrics import roc_auc_score, average_precision_score
ya = Y_any.reshape(-1)
hn = HN.reshape(-1)
print("\n=== QUANTITATIVE PROOF (Zero-Shot Pixel Residual Before ANY Training!) ===")
for name, sc in [("Static Single Median", s_stat), ("Adaptive-KRef Median (K=5)", s_adpt), ("Adaptive-KRef Shift-Tol MinDiff_K", s_mink)]:
    sf = sc.reshape(-1)
    roc = roc_auc_score(ya, sf)
    pr  = average_precision_score(ya, sf)
    bg_norm = sf[ya < 0.5].mean()
    bg_hn   = sf[hn > 0.5].mean()
    sig_pos = sf[ya > 0.5].mean()
    snr = sig_pos / max(bg_norm, 1e-6)
    print(f"  {name:35s} | ROC={roc:.4f} PR={pr:.4f} | NormBg={bg_norm:.2f} HardNegBg={bg_hn:.2f} PosSig={sig_pos:.2f} | SNR={snr:.2f}x")

b_to_i = {int(b): i for i, b in enumerate(valid_bnums)}
print("\n=== Hard-Negative & Rot180 Noise Reduction Check ===")
for bn, rname in [(151,'CN4'), (48,'CN4'), (55,'CN4'), (85,'CN5'), (47,'CN8'), (42,'CN8'), (38,'CN8'), (58,'CN6'), (147,'CN1')]:
    bi, ri = b_to_i[bn], refs.index(rname)
    tag = "DEFECT" if Y_any[bi, ri] > 0.5 else ("HARD_NEG" if HN[bi, ri] > 0.5 else "NORMAL")
    print(f"  B{bn:03d} {rname:4s} ({tag:8s}) | Static={s_stat[bi,ri]:5.1f} -> AdaptMed={s_adpt[bi,ri]:5.1f} -> MinDiff_K={s_mink[bi,ri]:5.1f}")

bank_idx = np.zeros((R, 24), dtype=np.int32)
for ri in range(R):
    clean_ids = np.where(Y_any[:, ri] < 0.5)[0]
    q_c = torch.from_numpy(Q_rgb[clean_ids, ri]).to(device).float()
    desc = F.avg_pool2d(q_c, 14, 14).flatten(1)
    chosen = []
    for li, bi in enumerate(clean_ids):
        if bi in rot_set and len(chosen) < 4:
            chosen.append(li)
    if not chosen:
        chosen.append(0)
    while len(chosen) < 24 and len(chosen) < len(clean_ids):
        d_to_c = torch.cdist(desc, desc[chosen], p=1).min(dim=1).values
        d_to_c[chosen] = -1.0
        chosen.append(int(torch.argmax(d_to_c).item()))
    bank_idx[ri] = clean_ids[chosen[:24]]

out_path = os.path.join(V8_DIR, 'v8_adaptive_kref_224x420.npz')
np.savez(
    out_path,
    valid_bnums=valid_bnums,
    refs=np.array(refs),
    Q_rgb=Q_rgb,
    M_adapt=M_adapt,
    MinDiff_K=MinDiff_K,
    MAD_adapt=MAD_adapt,
    TopK_idx=TopK_idx,
    bank_idx=bank_idx,
)
print(f"\nSaved {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB) in {time.time()-t0:.1f}s!")
