import os, time
import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda', "Expected local NVIDIA RTX 2060 CUDA GPU!"
print(f"=== v9 STEP 1 (LOCAL GPU): Fold-Safe Adaptive-KRef + Shift-Tol MinDiff_K on {torch.cuda.get_device_name(0)} ===")

BASE   = r'D:\pcba_b4_inference_20261123'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V7_DIR = os.path.join(BASE, 'improved_model_v7')
V9_DIR = os.path.join(BASE, 'improved_model_v9')
os.makedirs(V9_DIR, exist_ok=True)

al = np.load(os.path.join(V2_DIR, 'cn_crops_aligned_1790.npz'))
v6 = np.load(os.path.join(V6_DIR, 'v6_final_dualclass_oof.npz'))
rp = np.load(os.path.join(BASE, 'RO_PCBA_v7_一键检测工具', 'weights', 'v7_reference_pack.npz'), allow_pickle=True)

valid_bnums = v6['valid_bnums']       # (179,)
refs = list(v6['refs'])               # 10
crops = al['crops']                   # (179, 10, 230, 430, 3) uint8 BGR
clean_meds = rp['clean_meds']         # (10, 230, 430, 3) uint8 BGR (150-board sharp v6 median)
rot_set = set(int(i) for i in al['rot_indices'])

Y_dmg = v6['Y_dmg'].astype(np.float32)
Y_deb = v6['Y_deb'].astype(np.float32)
Y_any = v6['Y_any'].astype(np.float32)
HN    = v6['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
H_F, W_F = 224, 420
K_REF = 5

Q_rgb = np.zeros((N, R, 3, H_F, W_F), dtype=np.uint8)
M_static_rgb = np.zeros((R, 3, H_F, W_F), dtype=np.uint8)

for ri in range(R):
    m = clean_meds[ri, 3:227, 5:425].astype(np.float32)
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
    q_all = torch.from_numpy(Q_rgb[:, ri]).to(device).float()  # (179, 3, 224, 420) ~200 MB VRAM (fits RTX 2060 6GB easily!)
    desc = F.avg_pool2d(q_all, kernel_size=14, stride=14).flatten(1)
    dmat = torch.cdist(desc, desc, p=1) / desc.shape[1]

    for bi in range(N):
        fb = folds[bi]
        elig = np.where((folds != fb) & (Y_any[:, ri] < 0.5))[0]
        dists = dmat[bi, elig]
        topk_local = torch.topk(dists, k=K_REF, largest=False).indices.cpu().numpy()
        sel = elig[topk_local]
        TopK_idx[bi, ri] = sel

        refs_k = q_all[sel]  # (5, 3, 224, 420)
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
    del q_all
    torch.cuda.empty_cache()

# Verify zero-shot SNR gain locally
s_mink = np.zeros((N, R), dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        d = cv2.GaussianBlur(MinDiff_K[bi, ri, 0].astype(np.float32) / 2.5, (5, 5), 1.0)[10:-10, 10:-10]
        s_mink[bi, ri] = np.percentile(d, 99.8)
ya = Y_any.reshape(-1)
print(f"Local RTX 2060 Adaptive-KRef MinDiff_K Zero-Shot | ROC={roc_auc_score(ya, s_mink.reshape(-1)):.4f} PR={average_precision_score(ya, s_mink.reshape(-1)):.4f}")

out_path = os.path.join(V9_DIR, 'v9_local_kref_224x420.npz')
np.savez(
    out_path,
    valid_bnums=valid_bnums,
    refs=np.array(refs),
    Q_rgb=Q_rgb,
    M_adapt=M_adapt,
    M_static_rgb=M_static_rgb,
    MinDiff_K=MinDiff_K,
    MAD_adapt=MAD_adapt,
    TopK_idx=TopK_idx,
    Y_dmg=Y_dmg,
    Y_deb=Y_deb,
    Y_any=Y_any,
    HARD_NEG=HN,
)
print(f"Saved {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB) in {time.time()-t0:.1f}s!")
