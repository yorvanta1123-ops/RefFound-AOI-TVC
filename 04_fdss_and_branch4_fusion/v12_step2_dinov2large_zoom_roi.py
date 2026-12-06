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
assert device.type == 'cuda', "Expected local RTX 2060 GPU!"
print(f"=== v12 STEP 2 (LOCAL RTX 2060): 2.33x MACRO-ZOOM (96x96 -> 224x224, 6px/token!) DINOv2-Large (304M) DUAL-PEAK ROI VERIFIER & BAYESIAN DMG-vs-DEB SPECIALIST on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')
V12_DIR = os.path.join(BASE, 'improved_model_v12')

kr   = np.load(os.path.join(V9_DIR,  'v9_local_kref_224x420.npz'))
v7   = np.load(os.path.join(V7_DIR,  'v7_grand_dualclass_oof.npz'))
v10b = np.load(os.path.join(V10_DIR, 'v10_bayesian_dmg_vs_deb_oof.npz'))
pc12 = np.load(os.path.join(V12_DIR, 'v12_patchcore_mahalanobis_oof.npz'))

valid_bnums = kr['valid_bnums']; refs = list(kr['refs'])
Q_rgb  = kr['Q_rgb']            # (179, 10, 3, 224, 420) uint8
M_adp  = kr['M_adapt']          # (179, 10, 3, 224, 420) uint8
MD_k   = kr['MinDiff_K']        # (179, 10, 1, 224, 420) uint8
Y_dmg  = kr['Y_dmg'].astype(np.float32)
Y_deb  = kr['Y_deb'].astype(np.float32)
Y_any  = kr['Y_any'].astype(np.float32)
HN     = kr['HARD_NEG'].astype(np.float32)
M_v7   = v7['M_v7_56x105']
FY_pc  = pc12['FY_pc']; FX_pc = pc12['FX_pc']

N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
PURE_MASK = ((Yd_f > 0.5) & (Yb_f < 0.5)) | ((Yb_f > 0.5) & (Yd_f < 0.5))
Y_IS_DEB  = (Yb_f > 0.5).astype(np.float32)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

# Compute v7 OOF peak coords (FY_v7, FX_v7)
FY_v7 = np.zeros((N, R), dtype=np.float32)
FX_v7 = np.zeros((N, R), dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        mv = M_v7[bi, ri]
        if mv.ndim == 3: mv = np.maximum(mv[0], mv[1])
        mvi = mv[4:-4, 4:-4]
        vy, vx = np.unravel_index(np.argmax(mvi), mvi.shape)
        FY_v7[bi, ri] = (vy + 4.5) / 56.0
        FX_v7[bi, ri] = (vx + 4.5) / 105.0

def crop_96(img_chw, fy, fx):
    """Extracts reflect-padded 96x96 RGB patch centered at normalized (fy, fx) on 224x420."""
    cy = int(np.clip(round(fy * 224), 0, 223))
    cx = int(np.clip(round(fx * 420), 0, 419))
    pad = 48
    img_hwc = img_chw.transpose(1, 2, 0)
    padded = cv2.copyMakeBorder(img_hwc, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    y0 = cy; x0 = cx
    return padded[y0:y0+96, x0:x0+96]  # (96, 96, 3) uint8

def extract_macro_geometry(q96, m96, md96):
    """20-dim fine-grained macro geometry & material physics on the inner 48x48 defect core."""
    qc = q96[24:72, 24:72].astype(np.float32)
    mc = m96[24:72, 24:72].astype(np.float32)
    mdc = md96[24:72, 24:72].astype(np.float32) / 255.0
    dp = qc - mc
    ql = cv2.cvtColor(q96[24:72, 24:72], cv2.COLOR_RGB2LAB).astype(np.float32)
    ml = cv2.cvtColor(m96[24:72, 24:72], cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = ql - ml
    # Sobel edge density difference (plastic crack/chip vs soft dust/flux)
    qg = qc.mean(axis=2); mg = mc.mean(axis=2)
    eq = np.hypot(cv2.Sobel(qg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(qg, cv2.CV_32F, 0, 1, ksize=3))
    em = np.hypot(cv2.Sobel(mg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(mg, cv2.CV_32F, 0, 1, ksize=3))
    # Connected component morphology of strong anomaly pixels
    thr = max(0.12, float(np.percentile(mdc, 92)))
    bw = (mdc >= thr).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_cc > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        mx_i = int(np.argmax(areas)) + 1
        a_max = float(areas[mx_i - 1]) / (48.0 * 48.0)
        w_bb = max(1, int(stats[mx_i, cv2.CC_STAT_WIDTH]))
        h_bb = max(1, int(stats[mx_i, cv2.CC_STAT_HEIGHT]))
        aspect = float(max(w_bb, h_bb)) / float(min(w_bb, h_bb))
        fill = float(areas[mx_i - 1]) / float(w_bb * h_bb)
    else:
        a_max, aspect, fill = 0.0, 1.0, 0.0
    pos_d = np.maximum(dp, 0); neg_d = np.maximum(-dp, 0)
    return np.array([
        float(np.percentile(dl[:,:,0], 10)) / 40.0, float(np.percentile(dl[:,:,0], 90)) / 40.0,
        float(dl[:,:,0].mean()) / 30.0, float(dl[:,:,1].mean()) / 15.0, float(dl[:,:,2].mean()) / 15.0,
        float(np.abs(dl[:,:,1]).max()) / 25.0, float(np.abs(dl[:,:,2]).max()) / 25.0,
        float(pos_d.mean()) / 40.0, float(neg_d.mean()) / 40.0,
        float(pos_d.max() - neg_d.max()) / (pos_d.max() + neg_d.max() + 1.0),
        float((qg > 210).mean()), float((qg < 45).mean()),
        float((eq - em).mean()) / 40.0, float(np.maximum(eq - em, 0).max()) / 150.0,
        float(mdc.max()), float(np.percentile(mdc, 97)), float(mdc.mean()),
        a_max, np.log1p(aspect), fill,
    ], dtype=np.float32)

# Prepare all 96x96 crops for BOTH v7-peak AND PatchCore-peak!
print("Preparing 2.33x Macro-Zoom 96x96 Query & Matched-Ref crops (v7-peak + PatchCore-peak)...", flush=True)
Qv_crops = np.empty((N * R, 96, 96, 3), dtype=np.uint8)
Mv_crops = np.empty((N * R, 96, 96, 3), dtype=np.uint8)
Qp_crops = np.empty((N * R, 96, 96, 3), dtype=np.uint8)
Mp_crops = np.empty((N * R, 96, 96, 3), dtype=np.uint8)
GEO_v7   = np.zeros((N * R, 20), dtype=np.float32)
GEO_pc   = np.zeros((N * R, 20), dtype=np.float32)

for bi in range(N):
    for ri in range(R):
        idx = bi * R + ri
        md_3 = np.repeat(MD_k[bi, ri], 3, axis=0)
        qv = crop_96(Q_rgb[bi, ri], FY_v7[bi, ri], FX_v7[bi, ri])
        mv = crop_96(M_adp[bi, ri], FY_v7[bi, ri], FX_v7[bi, ri])
        mdv = crop_96(md_3,         FY_v7[bi, ri], FX_v7[bi, ri])[:, :, 0]
        Qv_crops[idx] = qv; Mv_crops[idx] = mv; GEO_v7[idx] = extract_macro_geometry(qv, mv, mdv)

        qp = crop_96(Q_rgb[bi, ri], FY_pc[bi, ri], FX_pc[bi, ri])
        mp = crop_96(M_adp[bi, ri], FY_pc[bi, ri], FX_pc[bi, ri])
        mdp = crop_96(md_3,         FY_pc[bi, ri], FX_pc[bi, ri])[:, :, 0]
        Qp_crops[idx] = qp; Mp_crops[idx] = mp; GEO_pc[idx] = extract_macro_geometry(qp, mp, mdp)

print(f"Loading DINOv2-Large-Reg4 (304M) for 2.33x Macro-Zoom (96x96 -> 224x224 = 6px/token)...", flush=True)
dl = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()

shifts_9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

@torch.no_grad()
def encode_zoom_pairs(Q_arr, M_arr):
    """Encodes Query & Ref 96x96 -> 224x224 through DINOv2-Large (304M) and computes
       +/-1 token (+/-6px!) shift-tolerant diff in the central 8x8 defect core!"""
    M_tot = len(Q_arr)
    q_core = np.zeros((M_tot, 1024), dtype=np.float16)
    d_core = np.zeros((M_tot, 1024), dtype=np.float16)
    q_high = np.zeros((M_tot, 1024), dtype=np.float16)
    d_high = np.zeros((M_tot, 1024), dtype=np.float16)
    z_sc   = np.zeros((M_tot, 6), dtype=np.float32)  # [mid_max, mid_top3, mid_mean, high_max, high_top3, high_mean]
    BS = 16
    for s in range(0, M_tot, BS):
        e = min(M_tot, s + BS)
        def prep(arr):
            t = torch.from_numpy(arr[s:e]).to(device).permute(0, 3, 1, 2).float() / 255.0
            t = F.interpolate(t, size=(224, 224), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            return ((t - IMAGENET_MEAN) / IMAGENET_STD).half()
        xq, xm = prep(Q_arr), prep(M_arr)
        fq = dl.forward_intermediates(xq, indices=[11, 17, 23], intermediates_only=True)
        fm = dl.forward_intermediates(xm, indices=[11, 17, 23], intermediates_only=True)
        for is_hi, (tq, tm) in enumerate([
            (F.normalize(0.5*(F.normalize(fq[0].float(),dim=1)+F.normalize(fq[1].float(),dim=1)), dim=1),
             F.normalize(0.5*(F.normalize(fm[0].float(),dim=1)+F.normalize(fm[1].float(),dim=1)), dim=1)),
            (F.normalize(0.5*(F.normalize(fq[1].float(),dim=1)+F.normalize(fq[2].float(),dim=1)), dim=1),
             F.normalize(0.5*(F.normalize(fm[1].float(),dim=1)+F.normalize(fm[2].float(),dim=1)), dim=1)),
        ]):
            # tq, tm: (B, 1024, 16, 16) -> shift-tolerant match over +/-1 token (+/-6px!)
            best_sim = torch.full((e - s, 16, 16), -2.0, device=device)
            best_ref = torch.zeros_like(tm)
            for dy, dx in shifts_9:
                r_sh = torch.roll(tm, shifts=(dy, dx), dims=(2, 3))
                sim = (tq * r_sh).sum(dim=1)
                if dy == -1: sim[:, -1, :] = -2.0
                elif dy == 1: sim[:, 0, :] = -2.0
                if dx == -1: sim[:, :, -1] = -2.0
                elif dx == 1: sim[:, :, 0] = -2.0
                better = sim > best_sim
                best_sim = torch.where(better, sim, best_sim)
                best_ref = torch.where(better.unsqueeze(1), r_sh, best_ref)
            dist = (1.0 - best_sim).clamp(0.0, 2.0)  # (B, 16, 16)
            diff = tq - best_ref
            # Focus on central 8x8 core (tokens 4..12 = exact 48x48 defect zone!)
            dc = dist[:, 4:12, 4:12]  # (B, 8, 8)
            w_soft = torch.softmax(dc.reshape(e - s, -1) * 10.0, dim=1).view(e - s, 1, 8, 8)
            qc_v = (tq[:, :, 4:12, 4:12] * w_soft).sum(dim=(2, 3))
            dc_v = (diff[:, :, 4:12, 4:12] * w_soft).sum(dim=(2, 3))
            flat_d = dc.reshape(e - s, -1)
            top3 = torch.topk(flat_d, k=3, dim=1).values
            if is_hi == 0:
                q_core[s:e] = qc_v.half().cpu().numpy()
                d_core[s:e] = dc_v.half().cpu().numpy()
                z_sc[s:e, 0] = top3[:, 0].cpu().numpy()
                z_sc[s:e, 1] = top3.mean(dim=1).cpu().numpy()
                z_sc[s:e, 2] = flat_d.mean(dim=1).cpu().numpy()
            else:
                q_high[s:e] = qc_v.half().cpu().numpy()
                d_high[s:e] = dc_v.half().cpu().numpy()
                z_sc[s:e, 3] = top3[:, 0].cpu().numpy()
                z_sc[s:e, 4] = top3.mean(dim=1).cpu().numpy()
                z_sc[s:e, 5] = flat_d.mean(dim=1).cpu().numpy()
    return q_core, d_core, q_high, d_high, z_sc

qv_m, dv_m, qv_h, dv_h, sc_v7 = encode_zoom_pairs(Qv_crops, Mv_crops)
print(f"  v7-Peak Macro-Zoom encoded ({time.time()-t0:.1f}s) | ZeroShot Macro-Diff ROC={roc_auc_score(Ya_f, sc_v7[:,1]):.4f} PR={average_precision_score(Ya_f, sc_v7[:,1]):.4f}", flush=True)
qp_m, dp_m, qp_h, dp_h, sc_pc = encode_zoom_pairs(Qp_crops, Mp_crops)
print(f"  PC-Peak Macro-Zoom encoded ({time.time()-t0:.1f}s) | ZeroShot Macro-Diff ROC={roc_auc_score(Ya_f, sc_pc[:,1]):.4f} PR={average_precision_score(Ya_f, sc_pc[:,1]):.4f}", flush=True)
del dl, Qv_crops, Mv_crops, Qp_crops, Mp_crops; torch.cuda.empty_cache(); gc.collect()

# Assemble L2-normalized Macro-Zoom DINOv2-Large (304M) Dual-Peak Embedding!
def l2n(a): return normalize(a.astype(np.float32), norm='l2', axis=1)
X_emb = np.concatenate([
    l2n(qv_m), l2n(dv_m), l2n(qv_h), l2n(dv_h),
    l2n(qp_m), l2n(dp_m), l2n(qp_h), l2n(dp_h),
], axis=1)  # (1790, 8192) of pure 2.33x Macro-Zoom DINOv2-Large (304M) semantics!
X_tab = np.concatenate([
    sc_v7, sc_pc, GEO_v7, GEO_pc, v10b['p_phys'].reshape(N * R, -1), pc12['PEAK_AGREE'].reshape(N * R, -1),
], axis=1).astype(np.float32)  # 6+6+20+20+16+6 = 74 dims

class MacroZoomMLP(nn.Module):
    def __init__(self, de, dt):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(de, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(dt, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(336, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.30), nn.Linear(96, 1))
    def forward(self, xe, xt): return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)

def fit_mlp(Xe_tr, Xt_tr, y_tr, sw_tr, Xe_va, Xt_va, seeds=(42, 2026, 777), epochs=48):
    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw_tr.astype(np.float32)).to(device)
    xe_v = torch.from_numpy(Xe_va).to(device); xt_v = torch.from_numpy(Xt_va).to(device)
    preds = np.zeros(len(Xe_va), dtype=np.float64)
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        m = MacroZoomMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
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

oof_z_deb_cond = np.zeros(N * R, dtype=np.float32)
oof_z_any      = np.zeros(N * R, dtype=np.float32)
oof_z_dmg      = np.zeros(N * R, dtype=np.float32)
oof_z_deb      = np.zeros(N * R, dtype=np.float32)

for fold in range(5):
    va_m = (B_flat % 5) == fold
    tr_all = np.where(~va_m)[0]; va_all = np.where(va_m)[0]
    tr_pure = np.where((~va_m) & PURE_MASK)[0]
    va_pure = np.where(va_m & PURE_MASK)[0]

    # --- TASK A: 2.33x Macro-Zoom DINOv2-Large Bayesian P(Debris | Defect) ---
    sc_p = StandardScaler()
    Xt_tr_p = np.clip(sc_p.fit_transform(X_tab[tr_pure]), -5, 5)
    Xt_va_a = np.clip(sc_p.transform(X_tab[va_all]), -5, 5)
    Xc_tr_p = np.hstack([X_emb[tr_pure], Xt_tr_p * 0.14])
    Xc_va_a = np.hstack([X_emb[va_all],  Xt_va_a * 0.14])

    lr_p = LogisticRegression(C=1.2, class_weight='balanced', max_iter=1000).fit(Xc_tr_p, Y_IS_DEB[tr_pure])
    p_lr = lr_p.predict_proba(Xc_va_a)[:, 1]

    pca = PCA(n_components=min(80, len(tr_pure) - 2), random_state=42)
    Z_tr = np.hstack([pca.fit_transform(X_emb[tr_pure]), Xt_tr_p * 0.22])
    Z_va = np.hstack([pca.transform(X_emb[va_all]),      Xt_va_a * 0.22])
    svm_p = SVC(C=2.0, kernel='rbf', probability=True, class_weight='balanced', random_state=42).fit(Z_tr, Y_IS_DEB[tr_pure])
    p_svm = svm_p.predict_proba(Z_va)[:, 1]

    sw_p = np.where(Y_IS_DEB[tr_pure] > 0.5, 1.55, 1.0)
    p_mlp = fit_mlp(X_emb[tr_pure], Xt_tr_p, Y_IS_DEB[tr_pure], sw_p, X_emb[va_all], Xt_va_a, seeds=(42, 2026, 777), epochs=48)
    oof_z_deb_cond[va_all] = 0.35 * p_lr + 0.30 * p_svm + 0.35 * p_mlp

    # --- TASK B: 2.33x Macro-Zoom DINOv2-Large Hard-Neg Veto & Defect Verifier ---
    sc_a = StandardScaler()
    Xt_tr_a = np.clip(sc_a.fit_transform(X_tab[tr_all]), -5, 5)
    Xt_va_all = np.clip(sc_a.transform(X_tab[va_all]), -5, 5)
    Xc_tr_a = np.hstack([X_emb[tr_all], Xt_tr_a * 0.18])
    Xc_va_all = np.hstack([X_emb[va_all], Xt_va_all * 0.18])

    for y_vec, out_arr, pw in [(Ya_f, oof_z_any, 2.5), (Yd_f, oof_z_dmg, 3.0), (Yb_f, oof_z_deb, 4.0)]:
        sw_a = np.where(y_vec[tr_all] > 0.5, pw, 1.0 + 4.0 * HN_f[tr_all])
        lr_a = LogisticRegression(C=0.6, max_iter=1000).fit(Xc_tr_a, y_vec[tr_all], sample_weight=sw_a)
        p_lr_a = lr_a.predict_proba(Xc_va_all)[:, 1]
        p_mlp_a = fit_mlp(X_emb[tr_all], Xt_tr_a, y_vec[tr_all], sw_a, X_emb[va_all], Xt_va_all, seeds=(101, 202), epochs=34)
        out_arr[va_all] = 0.45 * p_lr_a + 0.55 * p_mlp_a

    vp_p = oof_z_deb_cond[va_pure]
    print(f"  Fold {fold} | Macro-Zoom DINOv2-L Dmg-vs-Deb AUC={roc_auc_score(Y_IS_DEB[va_pure], vp_p):.4f} Acc={((vp_p>=0.5)==(Y_IS_DEB[va_pure]>0.5)).mean()*100:.1f}% | ANY ROC={roc_auc_score(Ya_f[va_all], oof_z_any[va_all]):.4f} PR={average_precision_score(Ya_f[va_all], oof_z_any[va_all]):.4f}", flush=True)

p_p = oof_z_deb_cond[PURE_MASK]; y_p = Y_IS_DEB[PURE_MASK]
print("\n=== v12 MODEL 2 (RTX 2060): 2.33x MACRO-ZOOM DINOv2-Large (304M) DUAL-PEAK VERIFIER & BAYESIAN SPECIALIST STRICT 5-FOLD OOF ===")
print(f"  Macro-Zoom P(Deb|Def) | ROC-AUC={roc_auc_score(y_p, p_p):.4f} | Overall Acc={((p_p>=0.5)==(y_p>0.5)).mean()*100:.1f}% (PureDmg={(p_p[y_p<0.5]<0.5).mean()*100:.1f}%, PureDeb={(p_p[y_p>0.5]>=0.5).mean()*100:.1f}%)")
print(f"  Macro-Zoom Verifier ANY | ROC={roc_auc_score(Ya_f, oof_z_any):.4f} PR={average_precision_score(Ya_f, oof_z_any):.4f} | Hard-Neg(>=0.50)={(oof_z_any[HN_f>0.5]>=0.50).sum()}/22")
print(f"  Macro-Zoom Verifier DMG | ROC={roc_auc_score(Yd_f, oof_z_dmg):.4f} PR={average_precision_score(Yd_f, oof_z_dmg):.4f}")
print(f"  Macro-Zoom Verifier DEB | ROC={roc_auc_score(Yb_f, oof_z_deb):.4f} PR={average_precision_score(Yb_f, oof_z_deb):.4f}")

np.savez(
    os.path.join(V12_DIR, 'v12_dinov2large_macrozoom_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    p_deb_given_def_zoom=oof_z_deb_cond.reshape(N, R),
    p_any_zoom=oof_z_any.reshape(N, R),
    p_dmg_zoom=oof_z_dmg.reshape(N, R),
    p_deb_zoom=oof_z_deb.reshape(N, R),
    sc_v7=sc_v7.reshape(N, R, -1), sc_pc=sc_pc.reshape(N, R, -1),
    GEO_v7=GEO_v7.reshape(N, R, -1), GEO_pc=GEO_pc.reshape(N, R, -1),
)
print(f"Saved v12_dinov2large_macrozoom_oof.npz in {time.time()-t0:.1f}s!")
