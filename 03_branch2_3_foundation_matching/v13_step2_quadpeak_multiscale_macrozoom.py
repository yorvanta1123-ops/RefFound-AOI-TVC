# -*- coding: utf-8 -*-
"""
v13 STEP 2 (LOCAL RTX 2060 6GB):
4-Peak Dual-Scale Ultra-Macro (64x64 3.5x & 80x80 2.8x -> 224x224) Dual-Foundation
(DINOv2-Large 304M + ConvNeXt-Base 89M) Verifier, Co-Occurrence Debris Decoupler,
and Specular-Glare Hard-Negative Veto Specialist.

4 Strictly-OOF Peaks per Connector:
  Peak 1: v7 Damage Heatmap Peak  (64x64 -> 3.5x ultra-macro = 4 px/token!)
  Peak 2: v7 Debris Heatmap Peak  (64x64 -> 3.5x ultra-macro = 4 px/token! Fixes co-occurring Debris!)
  Peak 3: v13 Super-Res DINOv2-L + Stride-4 PatchCore Peak (80x80 -> 2.8x macro)
  Peak 4: v13 Pure-Chromaticity Specular-Invariant Peak    (80x80 -> 2.8x macro)

Strictly Board-Grouped 5-Fold (fold = board_id % 5) — ZERO leakage!
"""
import os, time, gc, random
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
assert device.type == 'cuda', 'Expected local RTX 2060 GPU!'
print(f'=== v13 STEP 2 (LOCAL RTX 2060): 4-PEAK ULTRA-MACRO (3.5x/2.8x) DUAL-FOUNDATION (DINOv2-L 304M + ConvNeXt-B 89M) VERIFIER on {torch.cuda.get_device_name(0)} ===', flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V13_DIR = os.path.join(BASE, 'improved_model_v13')

kr   = np.load(os.path.join(V9_DIR,  'v9_local_kref_224x420.npz'))
v7   = np.load(os.path.join(V7_DIR,  'v7_grand_dualclass_oof.npz'))
sr13 = np.load(os.path.join(V13_DIR, 'v13_superres_specular_patchcore_oof.npz'))

valid_bnums = kr['valid_bnums']; refs = list(kr['refs'])
Q_rgb = kr['Q_rgb']                       # (179, 10, 3, 224, 420) uint8
M_adp = kr['M_adapt']                     # (179, 10, 3, 224, 420) uint8
MD_k  = kr['MinDiff_K']                   # (179, 10, 1, 224, 420) uint8
Y_dmg = kr['Y_dmg'].astype(np.float32)
Y_deb = kr['Y_deb'].astype(np.float32)
Y_any = kr['Y_any'].astype(np.float32)
HN    = kr['HARD_NEG'].astype(np.float32)
M_v7  = v7['M_v7_56x105']                 # (179, 10, 2, 56, 105)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
PURE_MASK = ((Yd_f > 0.5) & (Yb_f < 0.5)) | ((Yb_f > 0.5) & (Yd_f < 0.5))
Y_IS_DEB  = (Yb_f > 0.5).astype(np.float32)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

# 4 Strictly-OOF Peak Coordinate Maps
FY_d0 = np.zeros((N, R), dtype=np.float32); FX_d0 = np.zeros((N, R), dtype=np.float32)
FY_d1 = np.zeros((N, R), dtype=np.float32); FX_d1 = np.zeros((N, R), dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        m0 = M_v7[bi, ri, 0, 3:-3, 3:-3]
        y0, x0 = np.unravel_index(np.argmax(m0), m0.shape)
        FY_d0[bi, ri], FX_d0[bi, ri] = (y0 + 3.5) / 56.0, (x0 + 3.5) / 105.0
        m1 = M_v7[bi, ri, 1, 3:-3, 3:-3]
        y1, x1 = np.unravel_index(np.argmax(m1), m1.shape)
        FY_d1[bi, ri], FX_d1[bi, ri] = (y1 + 3.5) / 56.0, (x1 + 3.5) / 105.0

FY_sr, FX_sr = sr13['FY_sr'], sr13['FX_sr']
FY_ch, FX_ch = sr13['FY_ch'], sr13['FX_ch']

def crop_square(img_chw, fy, fx, sz):
    cy = int(np.clip(round(fy * 224), 0, 223))
    cx = int(np.clip(round(fx * 420), 0, 419))
    pad = sz // 2
    img_hwc = img_chw.transpose(1, 2, 0)
    padded = cv2.copyMakeBorder(img_hwc, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    return padded[cy:cy+sz, cx:cx+sz]

def extract_micro_physics(q_sq, m_sq, md_sq):
    """24-dim specular-glare vs true-material physics on inner core of square crop."""
    S = q_sq.shape[0]; a, b = S // 4, S - S // 4
    qc = q_sq[a:b, a:b].astype(np.float32)
    mc = m_sq[a:b, a:b].astype(np.float32)
    mdc = md_sq[a:b, a:b].astype(np.float32) / 255.0
    dp = qc - mc
    ql = cv2.cvtColor(q_sq[a:b, a:b], cv2.COLOR_RGB2LAB).astype(np.float32)
    ml = cv2.cvtColor(m_sq[a:b, a:b], cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = ql - ml
    # Specular whiteness index on brightest 10% anomaly pixels (metallic glare has high L, low chroma!)
    dL_pos = np.maximum(dl[:, :, 0], 0.0)
    top_mask = dL_pos >= max(8.0, float(np.percentile(dL_pos, 90)))
    if top_mask.any():
        sat_q = np.hypot(ql[:, :, 1] - 128.0, ql[:, :, 2] - 128.0)
        d_chroma = np.hypot(dl[:, :, 1], dl[:, :, 2])
        glare_white = float((qc[top_mask].min(axis=1) / (qc[top_mask].max(axis=1) + 1.0)).mean())
        top_chroma_d = float(d_chroma[top_mask].mean()) / 20.0
        top_sat = float(sat_q[top_mask].mean()) / 40.0
    else:
        glare_white, top_chroma_d, top_sat = 0.0, 0.0, 0.0
    # Normalized RGB chromaticity delta
    qn = qc / (qc.sum(axis=2, keepdims=True) + 20.0)
    mn = mc / (mc.sum(axis=2, keepdims=True) + 20.0)
    dn_rgb = np.linalg.norm(qn - mn, axis=2)
    qg = qc.mean(axis=2); mg = mc.mean(axis=2)
    eq = np.hypot(cv2.Sobel(qg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(qg, cv2.CV_32F, 0, 1, ksize=3))
    em = np.hypot(cv2.Sobel(mg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(mg, cv2.CV_32F, 0, 1, ksize=3))
    pos_d = np.maximum(dp, 0); neg_d = np.maximum(-dp, 0)
    return np.array([
        float(np.percentile(dl[:, :, 0], 10)) / 40.0, float(np.percentile(dl[:, :, 0], 90)) / 40.0,
        float(dl[:, :, 0].mean()) / 30.0, float(dl[:, :, 1].mean()) / 15.0, float(dl[:, :, 2].mean()) / 15.0,
        float(np.abs(dl[:, :, 1]).max()) / 25.0, float(np.abs(dl[:, :, 2]).max()) / 25.0,
        float(np.hypot(dl[:, :, 1], dl[:, :, 2]).max()) / 30.0,
        float(np.percentile(np.hypot(dl[:, :, 1], dl[:, :, 2]), 95)) / 25.0,
        float(dn_rgb.max()) * 10.0, float(np.percentile(dn_rgb, 95)) * 10.0,
        glare_white, top_chroma_d, top_sat,
        float(pos_d.mean()) / 40.0, float(neg_d.mean()) / 40.0,
        float(pos_d.max() - neg_d.max()) / (pos_d.max() + neg_d.max() + 1.0),
        float((qg > 215).mean()), float((qg < 45).mean()),
        float((eq - em).mean()) / 40.0, float(np.maximum(eq - em, 0).max()) / 150.0,
        float(mdc.max()), float(np.percentile(mdc, 97)), float(mdc.mean()),
    ], dtype=np.float32)

PEAKS = [
    ('dmg64', FY_d0, FX_d0, 64),
    ('deb64', FY_d1, FX_d1, 64),
    ('sr80',  FY_sr, FX_sr, 80),
    ('ch80',  FY_ch, FX_ch, 80),
]

@torch.no_grad()
def encode_crops_dinov2l(model, q_crops, m_crops):
    """DINOv2-Large (304M) on 224x224 crops -> shift-tolerant (+/-1 token) center 8x8 residual (1024d) + query (1024d) + 6 stats."""
    D = 1024
    out_diff = np.empty((n_tot, D), dtype=np.float32)
    out_qry  = np.empty((n_tot, D), dtype=np.float32)
    out_sc   = np.empty((n_tot, 6), dtype=np.float32)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    BS = 24
    with torch.amp.autocast('cuda', dtype=torch.float16):
        for i0 in range(0, n_tot, BS):
            i1 = min(n_tot, i0 + BS)
            xq = torch.from_numpy(q_crops[i0:i1]).to(device).permute(0, 3, 1, 2).float() / 255.0
            xm = torch.from_numpy(m_crops[i0:i1]).to(device).permute(0, 3, 1, 2).float() / 255.0
            xq = (F.interpolate(xq, (224, 224), mode='bicubic', align_corners=False).clamp(0, 1) - IMAGENET_MEAN) / IMAGENET_STD
            xm = (F.interpolate(xm, (224, 224), mode='bicubic', align_corners=False).clamp(0, 1) - IMAGENET_MEAN) / IMAGENET_STD
            fq_list = model.forward_intermediates(xq, indices=[17, 23], intermediates_only=True)
            fm_list = model.forward_intermediates(xm, indices=[17, 23], intermediates_only=True)
            # Combine mid (17) + deep (23) after L2 norm -> rich material + texture token!
            fq = F.normalize(0.5 * F.normalize(fq_list[0].float(), dim=1) + 0.5 * F.normalize(fq_list[1].float(), dim=1), dim=1)
            fm = F.normalize(0.5 * F.normalize(fm_list[0].float(), dim=1) + 0.5 * F.normalize(fm_list[1].float(), dim=1), dim=1)
            # fq, fm: (B, 1024, 16, 16)
            best_sim = torch.full((i1 - i0, 16, 16), -2.0, device=device)
            best_fm  = fm.clone()
            for dy, dx in shifts:
                rm = torch.roll(fm, (dy, dx), dims=(2, 3))
                sim = (fq * rm).sum(dim=1)
                upd = sim > best_sim
                best_sim = torch.where(upd, sim, best_sim)
                best_fm  = torch.where(upd.unsqueeze(1), rm, best_fm)
            dist = (1.0 - best_sim).clamp(0.0, 2.0)           # (B, 16, 16)
            diff = fq - best_fm                                # (B, 1024, 16, 16)
            # Core 8x8 center region (4:12, 4:12)
            dc = dist[:, 4:12, 4:12].reshape(i1 - i0, -1)
            w  = F.softmax(dc * 12.0, dim=1)                   # sharp attention on peak defect tokens
            df_c = diff[:, :, 4:12, 4:12].reshape(i1 - i0, D, -1)
            fq_c = fq[:, :, 4:12, 4:12].reshape(i1 - i0, D, -1)
            out_diff[i0:i1] = (df_c * w.unsqueeze(1)).sum(dim=2).cpu().numpy()
            out_qry[i0:i1]  = (fq_c * w.unsqueeze(1)).sum(dim=2).cpu().numpy()
            s_sort = torch.sort(dc, dim=1).values
            out_sc[i0:i1, 0] = s_sort[:, -1].cpu().numpy()
            out_sc[i0:i1, 1] = s_sort[:, -3:].mean(dim=1).cpu().numpy()
            out_sc[i0:i1, 2] = s_sort[:, -8:].mean(dim=1).cpu().numpy()
            out_sc[i0:i1, 3] = dc.mean(dim=1).cpu().numpy()
            out_sc[i0:i1, 4] = dist.reshape(i1 - i0, -1).max(dim=1).values.cpu().numpy()
            out_sc[i0:i1, 5] = (s_sort[:, -1] - dc.mean(dim=1)).cpu().numpy()
    return out_diff, out_qry, out_sc

@torch.no_grad()
def encode_crops_convnext(model, q_crops, m_crops):
    """ConvNeXt-Base (89M, IN22K) on 224x224 crops -> center 3x3 residual (1024d) + 4 stats."""
    D = 1024
    out_diff = np.empty((n_tot, D), dtype=np.float32)
    out_sc   = np.empty((n_tot, 4), dtype=np.float32)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    BS = 32
    with torch.amp.autocast('cuda', dtype=torch.float16):
        for i0 in range(0, n_tot, BS):
            i1 = min(n_tot, i0 + BS)
            xq = torch.from_numpy(q_crops[i0:i1]).to(device).permute(0, 3, 1, 2).float() / 255.0
            xm = torch.from_numpy(m_crops[i0:i1]).to(device).permute(0, 3, 1, 2).float() / 255.0
            xq = (F.interpolate(xq, (224, 224), mode='bicubic', align_corners=False).clamp(0, 1) - IMAGENET_MEAN) / IMAGENET_STD
            xm = (F.interpolate(xm, (224, 224), mode='bicubic', align_corners=False).clamp(0, 1) - IMAGENET_MEAN) / IMAGENET_STD
            fq = F.normalize(model(xq)[0].float(), dim=1)  # (B, 1024, 7, 7)
            fm = F.normalize(model(xm)[0].float(), dim=1)
            best_sim = torch.full((i1 - i0, 7, 7), -2.0, device=device)
            best_fm  = fm.clone()
            for dy, dx in shifts:
                rm = torch.roll(fm, (dy, dx), dims=(2, 3))
                sim = (fq * rm).sum(dim=1)
                upd = sim > best_sim
                best_sim = torch.where(upd, sim, best_sim)
                best_fm  = torch.where(upd.unsqueeze(1), rm, best_fm)
            dist = (1.0 - best_sim).clamp(0.0, 2.0)
            diff = fq - best_fm
            dc = dist[:, 1:6, 1:6].reshape(i1 - i0, -1)
            w  = F.softmax(dc * 10.0, dim=1)
            df_c = diff[:, :, 1:6, 1:6].reshape(i1 - i0, D, -1)
            out_diff[i0:i1] = (df_c * w.unsqueeze(1)).sum(dim=2).cpu().numpy()
            s_sort = torch.sort(dc, dim=1).values
            out_sc[i0:i1, 0] = s_sort[:, -1].cpu().numpy()
            out_sc[i0:i1, 1] = s_sort[:, -3:].mean(dim=1).cpu().numpy()
            out_sc[i0:i1, 2] = dc.mean(dim=1).cpu().numpy()
            out_sc[i0:i1, 3] = (s_sort[:, -1] - dc.mean(dim=1)).cpu().numpy()
    return out_diff, out_sc

# Step 2A: Prepare all 4 peak crops + 24-dim micro-physics
print('Preparing 4-Peak Dual-Scale Crops & 24-dim Specular/Material Physics...', flush=True)
crops_q = {}; crops_m = {}; phys = {}
for pname, fy_m, fx_m, sz in PEAKS:
    cq = np.empty((n_tot, sz, sz, 3), dtype=np.uint8)
    cm = np.empty((n_tot, sz, sz, 3), dtype=np.uint8)
    ph = np.empty((n_tot, 24), dtype=np.float32)
    idx = 0
    for bi in range(N):
        for ri in range(R):
            q_sq = crop_square(Q_rgb[bi, ri], fy_m[bi, ri], fx_m[bi, ri], sz)
            m_sq = crop_square(M_adp[bi, ri], fy_m[bi, ri], fx_m[bi, ri], sz)
            md_sq = crop_square(MD_k[bi, ri], fy_m[bi, ri], fx_m[bi, ri], sz)
            if md_sq.ndim == 3: md_sq = md_sq[:, :, 0]
            cq[idx] = q_sq; cm[idx] = m_sq
            ph[idx] = extract_micro_physics(q_sq, m_sq, md_sq)
            idx += 1
    crops_q[pname] = cq; crops_m[pname] = cm; phys[pname] = ph

# Step 2B: Encode all 4 peaks through DINOv2-Large (304M)
print('Encoding all 4 peaks through frozen DINOv2-Large (304M)...', flush=True)
t_d = time.time()
dinol = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).eval()
dino_d, dino_q, dino_s = {}, {}, {}
for pname, _, _, _ in PEAKS:
    dino_d[pname], dino_q[pname], dino_s[pname] = encode_crops_dinov2l(dinol, crops_q[pname], crops_m[pname])
    print(f'  DINOv2-L peak [{pname}] encoded ({time.time()-t_d:.1f}s)', flush=True)
del dinol; gc.collect(); torch.cuda.empty_cache()

# Step 2C: Encode all 4 peaks through ConvNeXt-Base (89M, IN22K)
print('Encoding all 4 peaks through frozen ConvNeXt-Base (89M, IN22K)...', flush=True)
t_c = time.time()
cnxt = timm.create_model('convnext_base.fb_in22k_ft_in1k', pretrained=True, features_only=True, out_indices=(3,)).to(device).eval()
cnxt_d, cnxt_s = {}, {}
for pname, _, _, _ in PEAKS:
    cnxt_d[pname], cnxt_s[pname] = encode_crops_convnext(cnxt, crops_q[pname], crops_m[pname])
    print(f'  ConvNeXt-B peak [{pname}] encoded ({time.time()-t_c:.1f}s)', flush=True)
del cnxt, crops_q, crops_m; gc.collect(); torch.cuda.empty_cache()

# Step 2D: Strictly Board-Grouped 5-Fold Specialized Verifiers
def set_seed(sd):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)

class GatedMixupMLP(nn.Module):
    def __init__(self, d_in, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(hidden // 2, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

def fit_predict_head(X_blocks_tr, X_blocks_va, y_tr, sw_tr, fold_seed=0, pca_dims=64):
    """Ensemble of L2-Logistic + PCA-RBF-SVM + Feature-Mixup Gated MLP (strictly fold-safe!)."""
    # Normalize each high-dim block independently & concatenate with tabular physics
    Xtr_parts, Xva_parts = [], []
    for xb_tr, xb_va, is_hi in zip(X_blocks_tr[0], X_blocks_va[0], X_blocks_tr[1]):
        if is_hi:
            Xtr_parts.append(normalize(xb_tr))
            Xva_parts.append(normalize(xb_va))
        else:
            sc = StandardScaler().fit(xb_tr)
            Xtr_parts.append(sc.transform(xb_tr) * 0.25)
            Xva_parts.append(sc.transform(xb_va) * 0.25)
    Xtr = np.hstack(Xtr_parts).astype(np.float32)
    Xva = np.hstack(Xva_parts).astype(np.float32)

    # 1) L2-Logistic
    lr = LogisticRegression(C=0.45, max_iter=1000, class_weight='balanced')
    lr.fit(Xtr, y_tr, sample_weight=sw_tr)
    p_lr = lr.predict_proba(Xva)[:, 1]

    # 2) PCA + RBF-SVM
    n_comp = min(pca_dims, Xtr.shape[0] - 2, Xtr.shape[1])
    pca = PCA(n_components=n_comp, random_state=42 + fold_seed).fit(Xtr)
    Xtr_p = pca.transform(Xtr); Xva_p = pca.transform(Xva)
    svm = SVC(C=1.5, kernel='rbf', probability=True, class_weight='balanced', random_state=42 + fold_seed)
    svm.fit(Xtr_p, y_tr, sample_weight=sw_tr)
    p_svm = svm.predict_proba(Xva_p)[:, 1]

    # 3) Feature-Mixup Gated MLP on GPU
    set_seed(100 + fold_seed)
    mlp = GatedMixupMLP(Xtr_p.shape[1], hidden=192).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=2e-2)
    pos_w = torch.tensor([(1.0 - y_tr).sum() / max(1.0, y_tr.sum())], device=device, dtype=torch.float32)
    xt = torch.from_numpy(Xtr_p).to(device).float()
    yt = torch.from_numpy(y_tr).to(device).float()
    wt = torch.from_numpy(sw_tr).to(device).float()
    mlp.train()
    for ep in range(75):
        perm = torch.randperm(len(xt), device=device)
        for j0 in range(0, len(xt), 128):
            idx = perm[j0:j0+128]
            xb, yb, wb = xt[idx], yt[idx], wt[idx]
            if ep < 55 and len(xb) > 4:
                lam = float(np.random.beta(0.3, 0.3))
                rp = torch.randperm(len(xb), device=device)
                xb = lam * xb + (1.0 - lam) * xb[rp]
                yb = lam * yb + (1.0 - lam) * yb[rp]
                wb = lam * wb + (1.0 - lam) * wb[rp]
            opt.zero_grad()
            logits = mlp(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w, reduction='none')
            (loss * wb).mean().backward()
            opt.step()
    mlp.eval()
    with torch.no_grad():
        p_mlp = torch.sigmoid(mlp(torch.from_numpy(Xva_p).to(device).float())).cpu().numpy()

    return (0.40 * p_lr + 0.35 * p_svm + 0.25 * p_mlp).astype(np.float32)

cn_oh = np.eye(R, dtype=np.float32)[np.tile(np.arange(R), N)]
all_sc_tab = np.hstack([
    dino_s['dmg64'], dino_s['deb64'], dino_s['sr80'], dino_s['ch80'],
    cnxt_s['dmg64'], cnxt_s['deb64'], cnxt_s['sr80'], cnxt_s['ch80'],
    phys['dmg64'],   phys['deb64'],   phys['sr80'],   phys['ch80'],
    cn_oh
])  # 40 + 96 + 10 = 146 compact physics + anomaly score features

# Build task-specific feature block definitions
def get_blocks(task, idx_mask):
    if task == 'any':
        blks = [
            dino_d['dmg64'][idx_mask], dino_d['deb64'][idx_mask], dino_d['sr80'][idx_mask], dino_d['ch80'][idx_mask],
            cnxt_d['dmg64'][idx_mask], cnxt_d['deb64'][idx_mask], cnxt_d['sr80'][idx_mask],
            dino_q['sr80'][idx_mask],  all_sc_tab[idx_mask]
        ]
        is_hi = [True, True, True, True, True, True, True, True, False]
    elif task == 'dmg':
        blks = [
            dino_d['dmg64'][idx_mask], dino_q['dmg64'][idx_mask], dino_d['sr80'][idx_mask],
            cnxt_d['dmg64'][idx_mask], cnxt_d['sr80'][idx_mask], all_sc_tab[idx_mask]
        ]
        is_hi = [True, True, True, True, True, False]
    elif task == 'deb':
        # Dedicated Debris head prioritizes Peak 2 (Debris-channel!) + Peak 3 (SR) + Peak 4 (Chromaticity)
        # so co-occurring Damage NEVER drowns out Debris!
        blks = [
            dino_d['deb64'][idx_mask], dino_q['deb64'][idx_mask], dino_d['ch80'][idx_mask], dino_d['sr80'][idx_mask],
            cnxt_d['deb64'][idx_mask], cnxt_d['ch80'][idx_mask], all_sc_tab[idx_mask]
        ]
        is_hi = [True, True, True, True, True, True, False]
    elif task == 'bay':
        # Pure Damage vs Debris contrast: explicit difference between Debris-peak & Damage-peak embeddings!
        blks = [
            dino_d['deb64'][idx_mask], dino_q['deb64'][idx_mask],
            dino_d['dmg64'][idx_mask], dino_q['dmg64'][idx_mask],
            dino_d['ch80'][idx_mask],  cnxt_d['deb64'][idx_mask], cnxt_d['dmg64'][idx_mask],
            all_sc_tab[idx_mask]
        ]
        is_hi = [True, True, True, True, True, True, True, False]
    return blks, is_hi

p_any_q4   = np.zeros(n_tot, dtype=np.float32)
p_dmg_q4   = np.zeros(n_tot, dtype=np.float32)
p_deb_q4   = np.zeros(n_tot, dtype=np.float32)
p_veto_q4  = np.zeros(n_tot, dtype=np.float32)
p_bay_q4   = np.zeros(n_tot, dtype=np.float32)

p7a_f = v7['p_any_v7'].reshape(-1)
print('\nTraining strictly board-grouped 5-fold 4-Peak Dual-Foundation Verifiers...', flush=True)
for fold in range(5):
    va = (B_flat % 5) == fold; tr = ~va
    sw_std  = np.where(HN_f[tr] > 0.5, 2.5, 1.0)
    # Dedicated Hard-Negative & High-FP Specular Veto weighting (strictly training fold only!)
    sw_veto = np.where((Ya_f[tr] < 0.5) & ((HN_f[tr] > 0.5) | (p7a_f[tr] >= 0.35)), 4.5, 1.0)

    p_any_q4[va]  = fit_predict_head(get_blocks('any', tr), get_blocks('any', va), Ya_f[tr], sw_std,  fold_seed=fold*10+1, pca_dims=80)
    p_veto_q4[va] = fit_predict_head(get_blocks('any', tr), get_blocks('any', va), Ya_f[tr], sw_veto, fold_seed=fold*10+2, pca_dims=72)
    p_dmg_q4[va]  = fit_predict_head(get_blocks('dmg', tr), get_blocks('dmg', va), Yd_f[tr], sw_std,  fold_seed=fold*10+3, pca_dims=72)
    p_deb_q4[va]  = fit_predict_head(get_blocks('deb', tr), get_blocks('deb', va), Yb_f[tr], sw_std,  fold_seed=fold*10+4, pca_dims=72)

    # 5th-gen Bayesian P(Debris | Defect) on pure single-class defects in training fold
    tr_p = tr & PURE_MASK
    p_bay_q4[va]  = fit_predict_head(get_blocks('bay', tr_p), get_blocks('bay', va), Y_IS_DEB[tr_p], np.ones(tr_p.sum(), dtype=np.float32), fold_seed=fold*10+5, pca_dims=48)
    print(f'  Fold {fold} done ({time.time()-t0:.1f}s)', flush=True)

print('\n=== v13 STEP 2 STANDALONE STRICT 5-FOLD OOF RESULTS ===')
print(f'  4-Peak ANY    | ROC={roc_auc_score(Ya_f, p_any_q4):.4f}  PR={average_precision_score(Ya_f, p_any_q4):.4f} | R@FP10={recall_at_fp(Ya_f, p_any_q4, 10)*100:.1f}%  R@FP30={recall_at_fp(Ya_f, p_any_q4, 30)*100:.1f}%  R@FP60={recall_at_fp(Ya_f, p_any_q4, 60)*100:.1f}% | HN@0.50={(p_any_q4[HN_f>0.5]>=0.50).sum()}/22')
print(f'  4-Peak VETO   | ROC={roc_auc_score(Ya_f, p_veto_q4):.4f}  PR={average_precision_score(Ya_f, p_veto_q4):.4f} | R@FP10={recall_at_fp(Ya_f, p_veto_q4, 10)*100:.1f}%  R@FP30={recall_at_fp(Ya_f, p_veto_q4, 30)*100:.1f}% | HN@0.50={(p_veto_q4[HN_f>0.5]>=0.50).sum()}/22')
print(f'  4-Peak Damage | ROC={roc_auc_score(Yd_f, p_dmg_q4):.4f}  PR={average_precision_score(Yd_f, p_dmg_q4):.4f} | R@FP15={recall_at_fp(Yd_f, p_dmg_q4, 15)*100:.1f}%')
print(f'  4-Peak Debris | ROC={roc_auc_score(Yb_f, p_deb_q4):.4f}  PR={average_precision_score(Yb_f, p_deb_q4):.4f} | R@FP15={recall_at_fp(Yb_f, p_deb_q4, 15)*100:.1f}%')
print(f'  4-Peak Bayes  | P(Deb|Def) AUC={roc_auc_score(Y_IS_DEB[PURE_MASK], p_bay_q4[PURE_MASK]):.4f}  Acc={((p_bay_q4[PURE_MASK]>=0.5)==(Y_IS_DEB[PURE_MASK]>0.5)).mean()*100:.1f}%')

np.savez_compressed(
    os.path.join(V13_DIR, 'v13_quadpeak_ultramacro_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    p_any_q4=p_any_q4.reshape(N, R),
    p_veto_q4=p_veto_q4.reshape(N, R),
    p_dmg_q4=p_dmg_q4.reshape(N, R),
    p_deb_q4=p_deb_q4.reshape(N, R),
    p_deb_given_def_q4=p_bay_q4.reshape(N, R),
    all_sc_tab=all_sc_tab.reshape(N, R, -1),
)
print(f'\nSaved v13_quadpeak_ultramacro_oof.npz in {time.time()-t0:.1f}s!', flush=True)
