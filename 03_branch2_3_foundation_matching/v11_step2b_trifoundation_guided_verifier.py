import os, time, random, gc
os.environ['HF_HOME'] = r'D:\pcba_b4_inference_20261123\.hf_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TORCH_HOME'] = r'D:\pcba_b4_inference_20261123\.torch_cache'

import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda'
print(f"=== v11 STEP 2B (LOCAL RTX 2060): OOF-GUIDED TRI-FOUNDATION VERIFIER (DINOv2-Reg4 86M + ConvNeXt-Base IN22K 89M + WideResNet50-2 69M = 244M Frozen Params) on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')
V11_DIR = os.path.join(BASE, 'improved_model_v11')

kr   = np.load(os.path.join(V9_DIR,  'v9_local_kref_224x420.npz'))
v7   = np.load(os.path.join(V7_DIR,  'v7_grand_dualclass_oof.npz'))
v10b = np.load(os.path.join(V10_DIR, 'v10_bayesian_dmg_vs_deb_oof.npz'))
tok0 = np.load(os.path.join(V11_DIR, 'v11_2x_foundation_hotspot_tokens.npz'))

valid_bnums = kr['valid_bnums']; refs = list(kr['refs'])
Q_rgb  = kr['Q_rgb']          # (179, 10, 3, 224, 420) uint8
M_adp  = kr['M_adapt']        # (179, 10, 3, 224, 420) uint8
MD_k   = kr['MinDiff_K']      # (179, 10, 1, 224, 420) uint8
TopK   = kr['TopK_idx']       # (179, 10, 5) int32 (strictly other-fold normals!)
Y_dmg  = kr['Y_dmg'].astype(np.float32)
Y_deb  = kr['Y_deb'].astype(np.float32)
Y_any  = kr['Y_any'].astype(np.float32)
HN     = kr['HARD_NEG'].astype(np.float32)
M_v7   = v7['M_v7_56x105']    # (179, 10, 56, 105) STRICT 5-FOLD OOF spatial heatmap!

N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
PURE_MASK = ((Yd_f > 0.5) & (Yb_f < 0.5)) | ((Yb_f > 0.5) & (Yd_f < 0.5))
Y_IS_DEB  = (Yb_f > 0.5).astype(np.float32)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

# 1) Strict OOF-Guided Suspect Peak Coordinates (fy, fx) from v7's 25-model OOF heatmap!
FY = np.zeros((N, R), dtype=np.float32)
FX = np.zeros((N, R), dtype=np.float32)
V7_MAP_STATS = np.zeros((N, R, 6), dtype=np.float32)
GUIDED_PHYS  = np.zeros((N, R, 16), dtype=np.float32)

for bi in range(N):
    for ri in range(R):
        m = M_v7[bi, ri]
        if m.ndim == 3: m = np.maximum(m[0], m[1])  # (56, 105)
        inner = m[4:-4, 4:-4]
        vy, vx = np.unravel_index(np.argmax(inner), inner.shape)
        vy += 4; vx += 4
        fy = (vy + 0.5) / 56.0; fx = (vx + 0.5) / 105.0
        FY[bi, ri] = fy; FX[bi, ri] = fx
        flat_m = np.sort(inner.ravel())
        V7_MAP_STATS[bi, ri] = [
            float(m[vy, vx]), float(flat_m[-4:].mean()), float(flat_m[-16:].mean()),
            float(m[vy, vx] - flat_m[-16:].mean()), fy, fx,
        ]
        # Exact 28x28 guided pixel patch physics at (fy, fx) on 224x420!
        cy, cx = int(round(fy * 224)), int(round(fx * 420))
        y1, y2 = max(0, cy - 14), min(224, cy + 14)
        x1, x2 = max(0, cx - 14), min(420, cx + 14)
        qp = Q_rgb[bi, ri, :, y1:y2, x1:x2].astype(np.float32)
        mp = M_adp[bi, ri, :, y1:y2, x1:x2].astype(np.float32)
        dp = qp - mp
        md = MD_k[bi, ri, 0, y1:y2, x1:x2].astype(np.float32) / 255.0
        ql = cv2.cvtColor(Q_rgb[bi, ri, :, y1:y2, x1:x2].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
        ml = cv2.cvtColor(M_adp[bi, ri, :, y1:y2, x1:x2].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
        dl = ql - ml
        pos_e = np.maximum(dp, 0).mean(); neg_e = np.maximum(-dp, 0).mean()
        pos_mx = np.maximum(dp, 0).max(); neg_mx = np.maximum(-dp, 0).max()
        q_gray = qp.mean(axis=0); lap = cv2.Laplacian(q_gray, cv2.CV_32F)
        m_gray = mp.mean(axis=0); mlap = cv2.Laplacian(m_gray, cv2.CV_32F)
        green_excess = float((qp[1] - np.maximum(qp[0], qp[2])).mean())
        GUIDED_PHYS[bi, ri] = [
            pos_e / 40.0, neg_e / 40.0, (pos_e - neg_e) / (pos_e + neg_e + 1.0),
            pos_mx / 100.0, neg_mx / 100.0, (pos_mx - neg_mx) / (pos_mx + neg_mx + 1.0),
            float(dl[:,:,0].mean()) / 30.0, float(dl[:,:,1].mean()) / 15.0, float(dl[:,:,2].mean()) / 15.0,
            float(np.abs(dl[:,:,1]).max()) / 25.0, float(np.abs(dl[:,:,2]).max()) / 25.0,
            float(md.max()), float(np.percentile(md, 95)),
            float(np.abs(lap).mean() - np.abs(mlap).mean()) / 25.0,
            float(q_gray.mean()) / 128.0, green_excess / 30.0,
        ]

def make_shifts(rad):
    return [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]

@torch.no_grad()
def kref_and_pool_guided(F_all_cpu, rad=1):
    """Computes Shift-Tolerant KRef on GPU and immediately pools BOTH:
       (a) v7 OOF-Guided 3x3 peak tokens (q_v7, d_v7, s_v7)
       (b) Zero-Shot Peak 3x3 tokens (q_zs, d_zs, s_zs_top3)
       Uses ZERO persistent 5D CPU RAM!"""
    _, _, C, H, W = F_all_cpu.shape
    shifts = make_shifts(rad)
    q_v7 = np.zeros((N, R, C), dtype=np.float16)
    d_v7 = np.zeros((N, R, C), dtype=np.float16)
    q_zs = np.zeros((N, R, C), dtype=np.float16)
    d_zs = np.zeros((N, R, C), dtype=np.float16)
    sc_out = np.zeros((N, R, 5), dtype=np.float32)  # [s_at_v7_max3x3, s_at_v7_mean3x3, s_zs_top1, s_zs_top3, s_zs_mean]
    brd = min(2, max(1, rad))
    for ri in range(R):
        f_cn = F_all_cpu[:, ri].to(device).float()
        f_cn = F.normalize(f_cn, dim=1, eps=1e-5)
        for bi in range(N):
            sel = TopK[bi, ri]
            q = f_cn[bi]
            refs_k = f_cn[sel]
            best_sim = torch.full((H, W), -2.0, device=device)
            best_ref = torch.zeros((C, H, W), device=device)
            for dy, dx in shifts:
                r_sh = torch.roll(refs_k, shifts=(dy, dx), dims=(2, 3))
                sims = (q.unsqueeze(0) * r_sh).sum(dim=1)
                if dy < 0: sims[:, dy:, :] = -2.0
                elif dy > 0: sims[:, :dy, :] = -2.0
                if dx < 0: sims[:, :, dx:] = -2.0
                elif dx > 0: sims[:, :, :dx] = -2.0
                max_s, arg_k = sims.max(dim=0)
                better = max_s > best_sim
                if better.any():
                    idx_g = arg_k.view(1, 1, H, W).expand(1, C, H, W)
                    matched = torch.gather(r_sh, 0, idx_g).squeeze(0)
                    best_sim = torch.where(better, max_s, best_sim)
                    best_ref = torch.where(better.unsqueeze(0), matched, best_ref)
            delta = q - best_ref
            dist  = (1.0 - best_sim).clamp(0.0, 2.0)

            # (a) Pool at v7 OOF-Guided peak (FY, FX)
            py = int(np.clip(round(FY[bi, ri] * H - 0.5), 0, H - 1))
            px = int(np.clip(round(FX[bi, ri] * W - 0.5), 0, W - 1))
            y1, y2 = max(0, py - 1), min(H, py + 2)
            x1, x2 = max(0, px - 1), min(W, px + 2)
            w_loc = dist[y1:y2, x1:x2]
            w_soft = torch.softmax(w_loc.reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
            q_v7[bi, ri] = (q[:, y1:y2, x1:x2] * w_soft.unsqueeze(0)).sum(dim=(1, 2)).half().cpu().numpy()
            d_v7[bi, ri] = (delta[:, y1:y2, x1:x2] * w_soft.unsqueeze(0)).sum(dim=(1, 2)).half().cpu().numpy()

            # (b) Pool at Zero-Shot peak
            inner = dist[brd:-brd, brd:-brd]
            flat_d = inner.reshape(-1)
            idx_max = int(torch.argmax(flat_d).item())
            zy = idx_max // inner.shape[1] + brd
            zx = idx_max % inner.shape[1] + brd
            zy1, zy2 = max(0, zy - 1), min(H, zy + 2)
            zx1, zx2 = max(0, zx - 1), min(W, zx + 2)
            q_zs[bi, ri] = q[:, zy1:zy2, zx1:zx2].mean(dim=(1, 2)).half().cpu().numpy()
            d_zs[bi, ri] = delta[:, zy1:zy2, zx1:zx2].mean(dim=(1, 2)).half().cpu().numpy()

            top3 = torch.topk(flat_d, k=min(3, flat_d.numel())).values
            sc_out[bi, ri] = [
                float(w_loc.max().item()), float(w_loc.mean().item()),
                float(top3[0].item()), float(top3.mean().item()), float(flat_d.mean().item()),
            ]
        del f_cn; torch.cuda.empty_cache()
    return q_v7, d_v7, q_zs, d_zs, sc_out

# ==============================================================================
# EXTRACT & KREF-POOL ALL 3 ORTHOGONAL FOUNDATION BACKBONES (244M Frozen Params!)
# ==============================================================================
Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)

# --- 1) ConvNeXt-Base IN22K (89M) ---
print("1/3 Extracting ConvNeXt-Base (IN22K, 89M) Stage-1 (stride 8) & Stage-2 (stride 16)...", flush=True)
cnxt = timm.create_model('convnext_base.fb_in22k_ft_in1k', pretrained=True, features_only=True, out_indices=(1, 2)).to(device).eval()
with torch.no_grad():
    t1, t2 = cnxt(torch.zeros(1, 3, 224, 420, device=device))
    C1_sh, C2_sh = t1.shape[1:], t2.shape[1:]
C1_all = torch.empty((N * R, *C1_sh), dtype=torch.float16, device='cpu')
C2_all = torch.empty((N * R, *C2_sh), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 32):
        x = (torch.from_numpy(Q_flat[s:s+32]).to(device).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            f1, f2 = cnxt(x)
        C1_all[s:s+32] = F.normalize(f1.float(), dim=1, eps=1e-5).half().cpu()
        C2_all[s:s+32] = F.normalize(f2.float(), dim=1, eps=1e-5).half().cpu()
del cnxt; torch.cuda.empty_cache()
c1_qv, c1_dv, c1_qz, c1_dz, c1_sc = kref_and_pool_guided(C1_all.view(N, R, *C1_sh), rad=2)
del C1_all; gc.collect()
c2_qv, c2_dv, c2_qz, c2_dz, c2_sc = kref_and_pool_guided(C2_all.view(N, R, *C2_sh), rad=1)
del C2_all; gc.collect()
print(f"  ConvNeXt-B Stage-1 ({C1_sh[1]}x{C1_sh[2]}, +/-2) ZeroShot ROC={roc_auc_score(Ya_f, c1_sc[:,:,3].reshape(-1)):.4f} PR={average_precision_score(Ya_f, c1_sc[:,:,3].reshape(-1)):.4f} | Guided-Peak ROC={roc_auc_score(Ya_f, c1_sc[:,:,0].reshape(-1)):.4f} PR={average_precision_score(Ya_f, c1_sc[:,:,0].reshape(-1)):.4f} ({time.time()-t0:.1f}s)", flush=True)
print(f"  ConvNeXt-B Stage-2 ({C2_sh[1]}x{C2_sh[2]}, +/-1) ZeroShot ROC={roc_auc_score(Ya_f, c2_sc[:,:,3].reshape(-1)):.4f} PR={average_precision_score(Ya_f, c2_sc[:,:,3].reshape(-1)):.4f} | Guided-Peak ROC={roc_auc_score(Ya_f, c2_sc[:,:,0].reshape(-1)):.4f} PR={average_precision_score(Ya_f, c2_sc[:,:,0].reshape(-1)):.4f}", flush=True)

# --- 2) DINOv2-Reg4 (86M) Guided at v7 Peak (Native 16x30 +/-1) ---
print("2/3 Extracting DINOv2-Reg4 (86M) Guided at v7 OOF Peak...", flush=True)
dinov2 = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).eval()
DM_all = torch.empty((N * R, 768, 16, 30), dtype=torch.float16, device='cpu')
DH_all = torch.empty((N * R, 768, 16, 30), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 32):
        x = (torch.from_numpy(Q_flat[s:s+32]).to(device).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            fs = dinov2.forward_intermediates(x, indices=[3, 6, 9, 11], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        dh = 0.5 * (F.normalize(fs[2].float(), dim=1, eps=1e-5) + F.normalize(fs[3].float(), dim=1, eps=1e-5))
        DM_all[s:s+32] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
        DH_all[s:s+32] = F.normalize(dh, dim=1, eps=1e-5).half().cpu()
del dinov2; torch.cuda.empty_cache()
dm_qv, dm_dv, _, _, dm_sc = kref_and_pool_guided(DM_all.view(N, R, 768, 16, 30), rad=1)
del DM_all; gc.collect()
dh_qv, dh_dv, _, _, dh_sc = kref_and_pool_guided(DH_all.view(N, R, 768, 16, 30), rad=1)
del DH_all; gc.collect()
print(f"  DINOv2-Mid Guided-Peak ROC={roc_auc_score(Ya_f, dm_sc[:,:,0].reshape(-1)):.4f} PR={average_precision_score(Ya_f, dm_sc[:,:,0].reshape(-1)):.4f} ({time.time()-t0:.1f}s)", flush=True)

# --- 3) WideResNet50-2 (69M) Guided at v7 Peak (Native 28x53 +/-2 & 14x27 +/-1) ---
print("3/3 Extracting WideResNet50-2 (69M) Guided at v7 OOF Peak...", flush=True)
wrn = timm.create_model('wide_resnet50_2', pretrained=True, features_only=True, out_indices=(2, 3)).to(device).eval()
W2_all = torch.empty((N * R, 512, 28, 53), dtype=torch.float16, device='cpu')
W3_all = torch.empty((N * R, 1024, 14, 27), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 32):
        x = (torch.from_numpy(Q_flat[s:s+32]).to(device).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            f2, f3 = wrn(x)
        W2_all[s:s+32] = F.normalize(f2.float(), dim=1, eps=1e-5).half().cpu()
        W3_all[s:s+32] = F.normalize(f3.float(), dim=1, eps=1e-5).half().cpu()
del wrn; torch.cuda.empty_cache()
w2_qv, w2_dv, _, _, w2_sc = kref_and_pool_guided(W2_all.view(N, R, 512, 28, 53), rad=2)
del W2_all; gc.collect()
w3_qv, w3_dv, _, _, w3_sc = kref_and_pool_guided(W3_all.view(N, R, 1024, 14, 27), rad=1)
del W3_all; gc.collect()
print(f"  WRN50-L2   Guided-Peak ROC={roc_auc_score(Ya_f, w2_sc[:,:,0].reshape(-1)):.4f} PR={average_precision_score(Ya_f, w2_sc[:,:,0].reshape(-1)):.4f} ({time.time()-t0:.1f}s)", flush=True)

# Save compact Tri-Foundation Guided tokens for reproducibility!
np.savez(
    os.path.join(V11_DIR, 'v11_trifoundation_guided_tokens.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    c1_qv=c1_qv, c1_dv=c1_dv, c1_dz=c1_dz, c2_qv=c2_qv, c2_dv=c2_dv, c2_dz=c2_dz,
    dm_qv=dm_qv, dm_dv=dm_dv, dh_qv=dh_qv, dh_dv=dh_dv,
    w2_qv=w2_qv, w2_dv=w2_dv, w3_dv=w3_dv,
    sc_all=np.concatenate([c1_sc, c2_sc, dm_sc, dh_sc, w2_sc, w3_sc, V7_MAP_STATS, GUIDED_PHYS], axis=2),
)

# ==============================================================================
# TRAIN STRICT 5-FOLD TRI-FOUNDATION GUIDED VERIFIER & BAYESIAN DMG-vs-DEB!
# ==============================================================================
def l2n(a): return normalize(a.reshape(N * R, -1).astype(np.float32), norm='l2', axis=1)

# Assemble Guided + Zero-Shot Tri-Foundation Embedding!
X_emb_guided = np.concatenate([
    l2n(dm_qv), l2n(dm_dv), l2n(dh_qv), l2n(dh_dv),
    l2n(c1_qv), l2n(c1_dv), l2n(c2_qv), l2n(c2_dv),
    l2n(w2_qv), l2n(w2_dv), l2n(w3_dv),
    l2n(tok0['HOT_DM24_D']), l2n(c1_dz), l2n(c2_dz),
], axis=1)  # 768*5 + 256*3 + 512*5 + 1024 = 8,192 dims of pure frozen Tri-Foundation semantics!

X_tab_guided = np.concatenate([
    c1_sc.reshape(N*R, -1), c2_sc.reshape(N*R, -1),
    dm_sc.reshape(N*R, -1), dh_sc.reshape(N*R, -1),
    w2_sc.reshape(N*R, -1), w3_sc.reshape(N*R, -1),
    V7_MAP_STATS.reshape(N*R, -1), GUIDED_PHYS.reshape(N*R, -1),
    tok0['HOT_STATS'].reshape(N*R, -1), v10b['p_phys'].reshape(N*R, -1),
], axis=1).astype(np.float32)

print(f"Tri-Foundation Guided Feature Matrix: X_emb={X_emb_guided.shape}, X_tab={X_tab_guided.shape}", flush=True)

class TriFoundMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(d_e, 224), nn.LayerNorm(224), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(d_t, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(304, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.30), nn.Linear(96, 1))
    def forward(self, xe, xt): return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)

def fit_mlp(Xe_tr, Xt_tr, y_tr, sw_tr, Xe_va, Xt_va, seeds=(42, 2026, 777), epochs=48):
    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw_tr.astype(np.float32)).to(device)
    xe_v = torch.from_numpy(Xe_va).to(device); xt_v = torch.from_numpy(Xt_va).to(device)
    preds = np.zeros(len(Xe_va), dtype=np.float64)
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        m = TriFoundMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        B = min(64, max(16, len(Xe_tr) // 4))
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), B):
                idx = perm[s:s+B]
                xe_b, xt_b, y_b, sw_b = xe_t[idx], xt_t[idx], y_t[idx], sw_t[idx]
                if random.random() < 0.5 and len(idx) >= 4:
                    lam = float(np.random.beta(0.4, 0.4))
                    rp = torch.randperm(len(idx), device=device)
                    xe_b = lam * xe_b + (1 - lam) * xe_b[rp]
                    xt_b = lam * xt_b + (1 - lam) * xt_b[rp]
                    y_b  = lam * y_b  + (1 - lam) * y_b[rp]
                    sw_b = lam * sw_b + (1 - lam) * sw_b[rp]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_b, xt_b), y_b, reduction='none') * sw_b).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            preds += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(seeds)
    return preds.astype(np.float32)

oof_tri_deb_cond = np.zeros(N * R, dtype=np.float32)
oof_tri_any      = np.zeros(N * R, dtype=np.float32)
oof_tri_dmg      = np.zeros(N * R, dtype=np.float32)
oof_tri_deb      = np.zeros(N * R, dtype=np.float32)

for fold in range(5):
    va_m = (B_flat % 5) == fold
    tr_all = np.where(~va_m)[0]; va_all = np.where(va_m)[0]
    tr_pure = np.where((~va_m) & PURE_MASK)[0]
    va_pure = np.where(va_m & PURE_MASK)[0]

    # --- TASK A: Guided Tri-Foundation P(Debris | Defect) ---
    sc_p = StandardScaler()
    Xt_tr_p = np.clip(sc_p.fit_transform(X_tab_guided[tr_pure]), -5, 5)
    Xt_va_a = np.clip(sc_p.transform(X_tab_guided[va_all]), -5, 5)
    Xc_tr_p = np.hstack([X_emb_guided[tr_pure], Xt_tr_p * 0.14])
    Xc_va_a = np.hstack([X_emb_guided[va_all],  Xt_va_a * 0.14])

    lr_p = LogisticRegression(C=1.2, class_weight='balanced', max_iter=1000).fit(Xc_tr_p, Y_IS_DEB[tr_pure])
    p_lr = lr_p.predict_proba(Xc_va_a)[:, 1]

    pca = PCA(n_components=min(80, len(tr_pure) - 2), random_state=42)
    Z_tr = np.hstack([pca.fit_transform(X_emb_guided[tr_pure]), Xt_tr_p * 0.22])
    Z_va = np.hstack([pca.transform(X_emb_guided[va_all]),      Xt_va_a * 0.22])
    svm_p = SVC(C=2.0, kernel='rbf', probability=True, class_weight='balanced', random_state=42).fit(Z_tr, Y_IS_DEB[tr_pure])
    p_svm = svm_p.predict_proba(Z_va)[:, 1]

    sw_p = np.where(Y_IS_DEB[tr_pure] > 0.5, 1.55, 1.0)
    p_mlp = fit_mlp(X_emb_guided[tr_pure], Xt_tr_p, Y_IS_DEB[tr_pure], sw_p, X_emb_guided[va_all], Xt_va_a, seeds=(42, 2026, 777), epochs=48)
    oof_tri_deb_cond[va_all] = 0.35 * p_lr + 0.30 * p_svm + 0.35 * p_mlp

    # --- TASK B: Guided Tri-Foundation Hard-Neg Veto & Defect Verifier (ALL 1,790 CNs!) ---
    sc_a = StandardScaler()
    Xt_tr_a = np.clip(sc_a.fit_transform(X_tab_guided[tr_all]), -5, 5)
    Xt_va_all = np.clip(sc_a.transform(X_tab_guided[va_all]), -5, 5)
    Xc_tr_a = np.hstack([X_emb_guided[tr_all], Xt_tr_a * 0.18])
    Xc_va_all = np.hstack([X_emb_guided[va_all], Xt_va_all * 0.18])

    for y_vec, out_arr, pos_w in [
        (Ya_f, oof_tri_any, 2.5),
        (Yd_f, oof_tri_dmg, 3.0),
        (Yb_f, oof_tri_deb, 4.0),
    ]:
        sw_a = np.where(y_vec[tr_all] > 0.5, pos_w, 1.0 + 4.0 * HN_f[tr_all])
        lr_a = LogisticRegression(C=0.6, max_iter=1000).fit(Xc_tr_a, y_vec[tr_all], sample_weight=sw_a)
        p_lr_a = lr_a.predict_proba(Xc_va_all)[:, 1]
        p_mlp_a = fit_mlp(X_emb_guided[tr_all], Xt_tr_a, y_vec[tr_all], sw_a, X_emb_guided[va_all], Xt_va_all, seeds=(101, 202), epochs=34)
        out_arr[va_all] = 0.45 * p_lr_a + 0.55 * p_mlp_a

    vp_p = oof_tri_deb_cond[va_pure]
    print(f"  Fold {fold} | Tri-Found Guided Dmg-vs-Deb AUC={roc_auc_score(Y_IS_DEB[va_pure], vp_p):.4f} Acc={((vp_p>=0.5)==(Y_IS_DEB[va_pure]>0.5)).mean()*100:.1f}% | Guided Verifier ANY ROC={roc_auc_score(Ya_f[va_all], oof_tri_any[va_all]):.4f} PR={average_precision_score(Ya_f[va_all], oof_tri_any[va_all]):.4f}", flush=True)

p_p = oof_tri_deb_cond[PURE_MASK]; y_p = Y_IS_DEB[PURE_MASK]
print("\n=== v11 MODEL 3 (RTX 2060): OOF-GUIDED TRI-FOUNDATION (DINOv2+ConvNeXt-B+WRN50) VERIFIER & BAYESIAN SPECIALIST STRICT 5-FOLD OOF ===")
print(f"  Tri-Found Guided P(Deb|Def) | ROC-AUC={roc_auc_score(y_p, p_p):.4f} | Overall Acc={((p_p>=0.5)==(y_p>0.5)).mean()*100:.1f}% (PureDmg={(p_p[y_p<0.5]<0.5).mean()*100:.1f}%, PureDeb={(p_p[y_p>0.5]>=0.5).mean()*100:.1f}%)")
print(f"  Tri-Found Verifier ANY      | ROC={roc_auc_score(Ya_f, oof_tri_any):.4f} PR={average_precision_score(Ya_f, oof_tri_any):.4f} | Hard-Neg(>=0.50)={(oof_tri_any[HN_f>0.5]>=0.50).sum()}/22")
print(f"  Tri-Found Verifier DMG      | ROC={roc_auc_score(Yd_f, oof_tri_dmg):.4f} PR={average_precision_score(Yd_f, oof_tri_dmg):.4f}")
print(f"  Tri-Found Verifier DEB      | ROC={roc_auc_score(Yb_f, oof_tri_deb):.4f} PR={average_precision_score(Yb_f, oof_tri_deb):.4f}")

np.savez(
    os.path.join(V11_DIR, 'v11_trifoundation_guided_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    p_deb_given_def_tri=oof_tri_deb_cond.reshape(N, R),
    p_any_tri=oof_tri_any.reshape(N, R),
    p_dmg_tri=oof_tri_dmg.reshape(N, R),
    p_deb_tri=oof_tri_deb.reshape(N, R),
)
print(f"Saved v11_trifoundation_guided_oof.npz in {time.time()-t0:.1f}s!")
