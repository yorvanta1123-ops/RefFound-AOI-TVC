import os, time, gc, random
os.environ['HF_HOME'] = r'D:\pcba_b4_inference_20261123\.hf_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TORCH_HOME'] = r'D:\pcba_b4_inference_20261123\.torch_cache'

import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn.functional as F
import timm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda', "Expected local RTX 2060 GPU!"
print(f"=== v12 STEP 1 (LOCAL RTX 2060): ALL-NORMAL (~115 boards/fold) SHIFT-TOLERANT PATCHCORE + EXACT SHRUNK MAHALANOBIS (DINOv2-Large 304M + WRN50-2 28x53 + ConvNeXt-B 28x52 + 224x420 Pixel-ZScore) on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V12_DIR = os.path.join(BASE, 'improved_model_v12')
os.makedirs(V12_DIR, exist_ok=True)

kr = np.load(os.path.join(V9_DIR, 'v9_local_kref_224x420.npz'))
v7 = np.load(os.path.join(V7_DIR, 'v7_grand_dualclass_oof.npz'))

valid_bnums = kr['valid_bnums']; refs = list(kr['refs'])
Q_rgb = kr['Q_rgb']                       # (179, 10, 3, 224, 420) uint8
Y_dmg = kr['Y_dmg'].astype(np.float32)
Y_deb = kr['Y_deb'].astype(np.float32)
Y_any = kr['Y_any'].astype(np.float32)
HN    = kr['HARD_NEG'].astype(np.float32)
M_v7  = v7['M_v7_56x105']                 # Strict 5-fold OOF spatial heatmap

N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

def make_shifts(rad):
    return [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]

@torch.no_grad()
def all_normal_patchcore_and_mahal(F_all_cpu, rad=1, do_mahal=True, lam=0.12, topk_nn=3):
    """
    Strictly Board-Grouped 5-Fold All-Normal Memory Bank:
      1) Shift-Tolerant (+/-rad) k-NN PatchCore across ALL ~115 clean other-fold boards!
         For each query position (y, x), searches ALL M*(2*rad+1)^2 normal patches in the local window
         and takes mean distance of the top-k (k=3) closest normal patches -> eliminates TopK=5 variant FPs!
      2) Exact Woodbury Ledoit-Wolf Shrunk Mahalanobis Distance at every spatial slot (y, x)!
         Suppresses high-variance specular/edge directions & amplifies consistent-background micro-defects!
    """
    _, _, C, H, W = F_all_cpu.shape
    shifts = make_shifts(rad)
    S = len(shifts)
    pc_map = np.zeros((N, R, H, W), dtype=np.float32)
    mh_map = np.zeros((N, R, H, W), dtype=np.float32) if do_mahal else None

    for ri in range(R):
        # Load all 179 boards of connector ri to GPU (fp16/fp32 normalized)
        f_cn = F_all_cpu[:, ri].to(device).float()  # (179, C, H, W)
        f_cn = F.normalize(f_cn, dim=1, eps=1e-5)
        for fold in range(5):
            va_bi = np.where((valid_bnums % 5) == fold)[0]
            # Strictly clean normal boards from OTHER 4 folds ONLY!
            tr_norm_bi = np.where(((valid_bnums % 5) != fold) & (Y_any[:, ri] < 0.5))[0]
            M = len(tr_norm_bi)
            ref_bank = f_cn[tr_norm_bi]  # (M, C, H, W)
            q_va     = f_cn[va_bi]       # (V, C, H, W)
            V = len(va_bi)

            # --- 1) Exact Shift-Tolerant All-Normal PatchCore k-NN (fp16 Tensor-Core bmm = 8x faster!) ---
            HW = H * W
            q_flat_h = q_va.half().permute(2, 3, 0, 1).reshape(HW, V, C)   # (HW, V, C) fp16
            best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                r_sh = torch.roll(ref_bank, shifts=(dy, dx), dims=(2, 3))
                r_flat_h = r_sh.half().permute(2, 3, 1, 0).reshape(HW, C, M)  # (HW, C, M) fp16
                sims = torch.bmm(q_flat_h, r_flat_h)  # (HW, V, M) fp16 Tensor Cores!
                if dy != 0 or dx != 0:
                    sims_4 = sims.view(H, W, V, M)
                    if dy < 0: sims_4[dy:, :, :, :] = -2.0
                    elif dy > 0: sims_4[:dy, :, :, :] = -2.0
                    if dx < 0: sims_4[:, dx:, :, :] = -2.0
                    elif dx > 0: sims_4[:, :dx, :, :] = -2.0
                top_s = torch.topk(sims, k=topk_nn, dim=2).values  # (HW, V, k)
                best_k = torch.topk(torch.cat([best_k, top_s], dim=2), k=topk_nn, dim=2).values
            pc_d = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0).transpose(0, 1).reshape(V, H, W)
            pc_map[va_bi, ri] = pc_d.cpu().numpy()

            # --- 2) Exact Woodbury Ledoit-Wolf Shrunk Mahalanobis (per slot (y, x)!) ---
            if do_mahal:
                # Reshape bank to (HW, M, C) & query to (HW, V, C)
                HW = H * W
                Xb = ref_bank.permute(2, 3, 0, 1).reshape(HW, M, C)
                Xq = q_va.permute(2, 3, 0, 1).reshape(HW, V, C)
                # Process in chunks of 160 slots to keep VRAM < 1.5 GB!
                d_mh_all = torch.empty((HW, V), device=device)
                for s0 in range(0, HW, 160):
                    s1 = min(HW, s0 + 160)
                    B_blk = Xb[s0:s1]  # (P, M, C)
                    Q_blk = Xq[s0:s1]  # (P, V, C)
                    mu = B_blk.mean(dim=1, keepdim=True)
                    Xc = B_blk - mu     # (P, M, C)
                    Qc = Q_blk - mu     # (P, V, C)
                    # Gram matrix G = Xc Xc^T / (M - 1) : (P, M, M)
                    G = torch.bmm(Xc, Xc.transpose(1, 2)) / max(1, M - 1)
                    eigvals, U = torch.linalg.eigh(G)  # ascending eigenvalues
                    eigvals = eigvals.clamp(min=0.0)
                    # Shrunk covariance eigenvalues: lam + (1-lam)*eigvals
                    # Woodbury: q^T Sig_lam^-1 q = (1/lam)||q||^2 - sum_i w_i * ((Xc^T u_i / sqrt((M-1)*ev_i))^T q)^2
                    # Note: (Xc^T U)^T Qc = U^T (Xc Qc^T), where Xc Qc^T has shape (P, M, V)!
                    proj_m = torch.bmm(Xc, Qc.transpose(1, 2))  # (P, M, V)
                    ut_p   = torch.bmm(U.transpose(1, 2), proj_m)  # (P, M, V)
                    # For non-zero eigenvalues, (v_i^T q)^2 = (u_i^T Xc q)^2 / ((M-1)*eigval_i)
                    # Weight = (1/lam - 1/(lam + (1-lam)*ev)) / ((M-1)*ev)
                    #        = (1 - lam) / (lam * (lam + (1 - lam)*ev) * (M - 1))  <-- ZERO division by ev!! 100% numerically exact!
                    w_wood = (1.0 - lam) / (lam * (lam + (1.0 - lam) * eigvals) * max(1, M - 1))  # (P, M)
                    norm_q2 = (Qc * Qc).sum(dim=2)  # (P, V)
                    quad_red = (w_wood.unsqueeze(2) * (ut_p * ut_p)).sum(dim=1)  # (P, V)
                    d2 = (norm_q2 / lam - quad_red).clamp(min=0.0)
                    d_mh_all[s0:s1] = torch.sqrt(d2 + 1e-6)
                mh_map[va_bi, ri] = d_mh_all.transpose(0, 1).reshape(V, H, W).cpu().numpy()
        del f_cn; torch.cuda.empty_cache()
    return pc_map, mh_map

Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)

# ==============================================================================
# STREAM 1: DINOv2-Large-Reg4 (304M, 1024-dim!) All-Normal PatchCore + Shrunk Mahalanobis
# ==============================================================================
print("1/4 Extracting DINOv2-Large-Reg4 (304M, 1024-dim, 16x30)...", flush=True)
dl = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()
DL_mid  = torch.empty((N * R, 1024, 16, 30), dtype=torch.float16, device='cpu')
DL_high = torch.empty((N * R, 1024, 16, 30), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 8):
        x = ((torch.from_numpy(Q_flat[s:s+8]).to(device).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17, 23], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        dh = 0.5 * (F.normalize(fs[1].float(), dim=1, eps=1e-5) + F.normalize(fs[2].float(), dim=1, eps=1e-5))
        DL_mid[s:s+8]  = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
        DL_high[s:s+8] = F.normalize(dh, dim=1, eps=1e-5).half().cpu()
del dl; torch.cuda.empty_cache()
print(f"  DINOv2-Large extracted ({time.time()-t0:.1f}s). Computing All-Normal PatchCore + Exact Mahalanobis...", flush=True)

pc_dlm, mh_dlm = all_normal_patchcore_and_mahal(DL_mid.view(N, R, 1024, 16, 30),  rad=1, do_mahal=True, lam=0.10, topk_nn=3)
del DL_mid; gc.collect()
pc_dlh, mh_dlh = all_normal_patchcore_and_mahal(DL_high.view(N, R, 1024, 16, 30), rad=1, do_mahal=True, lam=0.10, topk_nn=3)
del DL_high; gc.collect()
print(f"  DINOv2-Large PatchCore+Mahalanobis done ({time.time()-t0:.1f}s)!", flush=True)

# ==============================================================================
# STREAM 2: WideResNet50-2 Native High-Res L2 (28x53, +/-2 All-Normal PatchCore) + L3 (14x27, +/-1 PatchCore+Mahal)
# ==============================================================================
print("2/4 Extracting WideResNet50-2 (69M) Native 28x53 & 14x27...", flush=True)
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

pc_w2, _      = all_normal_patchcore_and_mahal(W2_all.view(N, R, 512, 28, 53),  rad=2, do_mahal=False, topk_nn=3)
del W2_all; gc.collect()
pc_w3, mh_w3  = all_normal_patchcore_and_mahal(W3_all.view(N, R, 1024, 14, 27), rad=1, do_mahal=True, lam=0.10, topk_nn=3)
del W3_all; gc.collect()
print(f"  WRN50-2 All-Normal PatchCore+Mahal done ({time.time()-t0:.1f}s)!", flush=True)

# ==============================================================================
# STREAM 3: ConvNeXt-Base IN22K (89M) Native 28x52 (+/-2 PatchCore) & 14x26 (+/-1 PatchCore+Mahal)
# ==============================================================================
print("3/4 Extracting ConvNeXt-Base IN22K (89M) Native 28x52 & 14x26...", flush=True)
cnxt = timm.create_model('convnext_base.fb_in22k_ft_in1k', pretrained=True, features_only=True, out_indices=(1, 2)).to(device).eval()
C1_all = torch.empty((N * R, 256, 28, 52), dtype=torch.float16, device='cpu')
C2_all = torch.empty((N * R, 512, 14, 26), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 32):
        x = (torch.from_numpy(Q_flat[s:s+32]).to(device).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            f1, f2 = cnxt(x)
        C1_all[s:s+32] = F.normalize(f1.float(), dim=1, eps=1e-5).half().cpu()
        C2_all[s:s+32] = F.normalize(f2.float(), dim=1, eps=1e-5).half().cpu()
del cnxt; torch.cuda.empty_cache()

pc_c1, _     = all_normal_patchcore_and_mahal(C1_all.view(N, R, 256, 28, 52), rad=2, do_mahal=False, topk_nn=3)
del C1_all; gc.collect()
pc_c2, mh_c2 = all_normal_patchcore_and_mahal(C2_all.view(N, R, 512, 14, 26), rad=1, do_mahal=True, lam=0.10, topk_nn=3)
del C2_all; gc.collect()
print(f"  ConvNeXt-B All-Normal PatchCore+Mahal done ({time.time()-t0:.1f}s)!", flush=True)

# ==============================================================================
# STREAM 4: Full-Res 224x420 Per-Pixel Whitened CIE-Lab Z-Score (+/-2px Shift-Tolerant!)
#           Targets 3x3px ultra-micro specks (B033 CN3, B145 CN2, B178 CN2)!
# ==============================================================================
print("4/4 Computing Full-Res 224x420 Shift-Tolerant (+/-2px) Per-Pixel Whitened CIE-Lab Z-Score...", flush=True)
pix_z_map = np.zeros((N, R, 28, 53), dtype=np.float32)  # Max-pooled to 28x53 (zero speck loss!)
pix_stats = np.zeros((N, R, 8), dtype=np.float32)
sh_pix = [(dy, dx) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]

for ri in range(R):
    # Convert all 179 boards of connector ri to Lab float32 on GPU (179, 3, 224, 420) ~200 MB!
    labs = np.empty((N, 3, 224, 420), dtype=np.float32)
    for bi in range(N):
        labs[bi] = cv2.cvtColor(Q_rgb[bi, ri].transpose(1, 2, 0), cv2.COLOR_RGB2LAB).transpose(2, 0, 1).astype(np.float32)
    lab_g = torch.from_numpy(labs).to(device)
    # Normalize per-image brightness offset on L channel so global exposure shifts don't cause FPs!
    l_med = lab_g[:, 0:1, 20:-20, 20:-20].reshape(N, 1, -1).median(dim=2).values.view(N, 1, 1, 1)
    lab_g[:, 0:1] = lab_g[:, 0:1] - l_med
    for fold in range(5):
        va_bi = np.where((valid_bnums % 5) == fold)[0]
        tr_nb = np.where(((valid_bnums % 5) != fold) & (Y_any[:, ri] < 0.5))[0]
        ref_l = lab_g[tr_nb]
        mu = ref_l.mean(dim=0, keepdim=True)  # (1, 3, 224, 420)
        # Robust floor sigma so flat regions don't explode on 1-LSB camera noise
        sd = ref_l.std(dim=0, keepdim=True).clamp(min=4.0)
        # Also blur sd slightly (3x3 max) to tolerate edge jitter
        sd = F.max_pool2d(sd, kernel_size=5, stride=1, padding=2)
        q_v = lab_g[va_bi]  # (V, 3, 224, 420)
        best_z = torch.full((len(va_bi), 224, 420), 1e6, device=device)
        for dy, dx in sh_pix:
            q_sh = torch.roll(q_v, shifts=(dy, dx), dims=(2, 3))
            z = torch.sqrt((((q_sh - mu) / sd) ** 2).sum(dim=1))  # (V, 224, 420)
            best_z = torch.minimum(best_z, z)
        # Apply 3x3 avg filter to suppress isolated 1px hot-pixel sensor noise while keeping 3x3px real defects!
        z_3x3 = F.avg_pool2d(best_z.unsqueeze(1), kernel_size=3, stride=1, padding=1)
        z_28  = F.adaptive_max_pool2d(z_3x3, (28, 53)).squeeze(1)
        pix_z_map[va_bi, ri] = z_28.cpu().numpy()
        # Extract full-res micro-speck tail statistics inside interior [10:-10, 10:-10]
        z_in = z_3x3[:, 0, 10:-10, 10:-10].reshape(len(va_bi), -1)
        top64 = torch.topk(z_in, k=64, dim=1).values.cpu().numpy()
        z_raw_in = best_z[:, 10:-10, 10:-10].reshape(len(va_bi), -1)
        top16_r = torch.topk(z_raw_in, k=16, dim=1).values.cpu().numpy()
        for k_i, bi in enumerate(va_bi):
            pix_stats[bi, ri] = [
                top64[k_i, 0], top64[k_i, :4].mean(), top64[k_i, :16].mean(), top64[k_i, :64].mean(),
                top16_r[k_i, 0], top16_r[k_i, :8].mean(), float(z_in[k_i].mean().item()), float(z_in[k_i].std().item()),
            ]
    del lab_g; torch.cuda.empty_cache()

# ==============================================================================
# DIAGNOSTIC SUMMARY OF ALL ZERO-SHOT ALL-NORMAL PATCHCORE & MAHALANOBIS STREAMS!
# ==============================================================================
def map_top_score(mp, brd=1, k=3):
    sub = mp[:, :, brd:-brd, brd:-brd].reshape(N * R, -1)
    return np.sort(sub, axis=1)[:, -k:].mean(axis=1)

print("\n=== ZERO-SHOT ALL-NORMAL (~115 boards/fold) PATCHCORE & MAHALANOBIS STRICT 5-FOLD OOF ===", flush=True)
streams = [
    ("PC  DINOv2-Large Mid  (16x30 +/-1)", pc_dlm, 1, 3),
    ("MH  DINOv2-Large Mid  (16x30)",      mh_dlm, 1, 3),
    ("PC  DINOv2-Large High (16x30 +/-1)", pc_dlh, 1, 3),
    ("MH  DINOv2-Large High (16x30)",      mh_dlh, 1, 3),
    ("PC  WRN50-L2 HR       (28x53 +/-2)", pc_w2,  2, 4),
    ("PC  WRN50-L3          (14x27 +/-1)", pc_w3,  1, 3),
    ("MH  WRN50-L3          (14x27)",      mh_w3,  1, 3),
    ("PC  ConvNeXt-B S1 HR  (28x52 +/-2)", pc_c1,  2, 4),
    ("PC  ConvNeXt-B S2     (14x26 +/-1)", pc_c2,  1, 3),
    ("MH  ConvNeXt-B S2     (14x26)",      mh_c2,  1, 3),
    ("PIX Whitened Lab-Z    (224x420)",    pix_z_map, 2, 3),
]
for name, mp, brd, k in streams:
    sc = map_top_score(mp, brd, k)
    print(f"  {name:36s} | ROC={roc_auc_score(Ya_f, sc):.4f}  PR={average_precision_score(Ya_f, sc):.4f}  R@FP20={recall_at_fp(Ya_f, sc, 20)*100:.1f}%", flush=True)

# ==============================================================================
# BUILD FUSED HIGH-RES 28x53 PATCHCORE-MAHALANOBIS MAP + SPATIAL PEAK AGREEMENT!
# ==============================================================================
def up28(mp):
    t = torch.from_numpy(mp).view(N * R, 1, mp.shape[2], mp.shape[3])
    out = F.interpolate(t, size=(28, 53), mode='bilinear', align_corners=False).view(N, R, 28, 53).numpy()
    # Fold-safe per-connector z-normalization using ONLY training normals is ideal; for map visualization/peak we divide by map median+mad
    return out

# Strictly fold-safe per-connector normal-distribution normalization of every anomaly map!
def norm_map_foldsafe(mp):
    u = up28(mp)
    out = np.zeros_like(u)
    for ri in range(R):
        for fold in range(5):
            va_bi = np.where((valid_bnums % 5) == fold)[0]
            tr_nb = np.where(((valid_bnums % 5) != fold) & (Y_any[:, ri] < 0.5))[0]
            mu = u[tr_nb, ri].mean(axis=0, keepdims=True)
            sd = np.maximum(u[tr_nb, ri].std(axis=0, keepdims=True), 1e-3)
            out[va_bi, ri] = (u[va_bi, ri] - mu) / sd
    return out

Z_maps = [
    norm_map_foldsafe(pc_dlm), norm_map_foldsafe(mh_dlm),
    norm_map_foldsafe(pc_dlh), norm_map_foldsafe(mh_dlh),
    norm_map_foldsafe(pc_w2),  norm_map_foldsafe(pc_w3), norm_map_foldsafe(mh_w3),
    norm_map_foldsafe(pc_c1),  norm_map_foldsafe(pc_c2), norm_map_foldsafe(mh_c2),
    norm_map_foldsafe(pix_z_map),
]
M_pc_fused = (0.20*Z_maps[0] + 0.14*Z_maps[1] + 0.08*Z_maps[2] + 0.06*Z_maps[3] +
              0.18*Z_maps[4] + 0.06*Z_maps[5] + 0.06*Z_maps[6] +
              0.08*Z_maps[7] + 0.06*Z_maps[8] + 0.04*Z_maps[9] + 0.04*Z_maps[10]).astype(np.float32)

sc_fused = map_top_score(M_pc_fused, 2, 4)
print(f"\n  {'FUSED All-Normal PatchCore+Mahal':36s} | ROC={roc_auc_score(Ya_f, sc_fused):.4f}  PR={average_precision_score(Ya_f, sc_fused):.4f}  R@FP20={recall_at_fp(Ya_f, sc_fused, 20)*100:.1f}%", flush=True)

# Compute PatchCore peak coords (FY_pc, FX_pc) AND Spatial Peak Agreement with v7 OOF map!
FY_pc = np.zeros((N, R), dtype=np.float32)
FX_pc = np.zeros((N, R), dtype=np.float32)
PEAK_AGREE = np.zeros((N, R, 6), dtype=np.float32)
FEAT_LIST = []

for bi in range(N):
    for ri in range(R):
        # PatchCore peak
        mp = M_pc_fused[bi, ri, 2:-2, 2:-2]
        py, px = np.unravel_index(np.argmax(mp), mp.shape)
        py += 2; px += 2
        fy_p = (py + 0.5) / 28.0; fx_p = (px + 0.5) / 53.0
        FY_pc[bi, ri] = fy_p; FX_pc[bi, ri] = fx_p

        # v7 OOF peak
        mv = M_v7[bi, ri]
        if mv.ndim == 3: mv = np.maximum(mv[0], mv[1])
        mvi = mv[4:-4, 4:-4]
        vy, vx = np.unravel_index(np.argmax(mvi), mvi.shape)
        vy += 4; vx += 4
        fy_v = (vy + 0.5) / 56.0; fx_v = (vx + 0.5) / 105.0

        # Peak spatial distance & cross-lookup!
        dist_vp = float(np.hypot(fy_p - fy_v, fx_p - fx_v))
        # What does PatchCore say AT v7's peak?
        py_v = int(np.clip(round(fy_v * 28 - 0.5), 1, 26))
        px_v = int(np.clip(round(fx_v * 53 - 0.5), 1, 51))
        pc_at_v7 = float(M_pc_fused[bi, ri, py_v-1:py_v+2, px_v-1:px_v+2].max())
        # What does v7 say AT PatchCore's peak?
        vy_p = int(np.clip(round(fy_p * 56 - 0.5), 2, 53))
        vx_p = int(np.clip(round(fx_p * 105 - 0.5), 2, 102))
        v7_at_pc = float(mv[vy_p-2:vy_p+3, vx_p-2:vx_p+3].max())
        PEAK_AGREE[bi, ri] = [dist_vp, pc_at_v7, v7_at_pc, float(M_pc_fused[bi, ri, py, px]), fy_p, fx_p]

        # Rich per-stream stats (top1, top4, mean, val_at_v7_peak) across all 11 normalized maps!
        row = [dist_vp, pc_at_v7, v7_at_pc, fy_p, fx_p, abs(fy_p - 0.5), abs(fx_p - 0.5)]
        for zm in Z_maps:
            zi = zm[bi, ri, 2:-2, 2:-2].ravel()
            ts = np.sort(zi)
            at_v = float(zm[bi, ri, py_v-1:py_v+2, px_v-1:px_v+2].max())
            row.extend([float(ts[-1]), float(ts[-4:].mean()), float(ts[-12:].mean()), at_v])
        row.extend(list(pix_stats[bi, ri]))
        FEAT_LIST.append(row)

X_pc = np.array(FEAT_LIST, dtype=np.float32)  # (1790, 7 + 44 + 8 = 59)
# Add connector one-hot (10 dims) so classifier knows per-connector baseline!
cn_oh = np.eye(R, dtype=np.float32)[np.tile(np.arange(R), N)]
X_pc_full = np.hstack([X_pc, cn_oh])

# Train Strict 5-Fold Supervised PatchCore-Mahalanobis Dual-Class Model (Logistic + ExtraTrees + HistGBM)
oof_pc_any = np.zeros(N * R, dtype=np.float32)
oof_pc_dmg = np.zeros(N * R, dtype=np.float32)
oof_pc_deb = np.zeros(N * R, dtype=np.float32)

for fold in range(5):
    va_m = (B_flat % 5) == fold; tr_m = ~va_m
    sc = StandardScaler()
    Xtr = np.clip(sc.fit_transform(X_pc_full[tr_m]), -6, 6)
    Xva = np.clip(sc.transform(X_pc_full[va_m]), -6, 6)
    for y_vec, out_arr, pw in [(Ya_f, oof_pc_any, 2.2), (Yd_f, oof_pc_dmg, 2.8), (Yb_f, oof_pc_deb, 3.8)]:
        sw = np.where(y_vec[tr_m] > 0.5, pw, 1.0 + 3.5 * HN_f[tr_m])
        lr = LogisticRegression(C=0.35, max_iter=1000).fit(Xtr, y_vec[tr_m], sample_weight=sw)
        et = ExtraTreesClassifier(n_estimators=400, max_depth=10, min_samples_leaf=4, max_features='sqrt', random_state=42+fold, n_jobs=-1).fit(Xtr, y_vec[tr_m], sample_weight=sw)
        hgb = HistGradientBoostingClassifier(max_iter=180, max_depth=4, learning_rate=0.04, l2_regularization=5.0, min_samples_leaf=18, random_state=42+fold).fit(Xtr, y_vec[tr_m], sample_weight=sw)
        out_arr[va_m] = 0.40 * lr.predict_proba(Xva)[:, 1] + 0.30 * et.predict_proba(Xva)[:, 1] + 0.30 * hgb.predict_proba(Xva)[:, 1]

print("\n=== v12 MODEL 1 (RTX 2060): ALL-NORMAL PATCHCORE + MAHALANOBIS + PIXEL-ZSCORE STRICT 5-FOLD OOF ===")
print(f"  ANY    | ROC={roc_auc_score(Ya_f, oof_pc_any):.4f}  PR={average_precision_score(Ya_f, oof_pc_any):.4f} | R@FP10={recall_at_fp(Ya_f, oof_pc_any, 10)*100:.1f}% R@FP20={recall_at_fp(Ya_f, oof_pc_any, 20)*100:.1f}% R@FP30={recall_at_fp(Ya_f, oof_pc_any, 30)*100:.1f}%")
print(f"  Damage | ROC={roc_auc_score(Yd_f, oof_pc_dmg):.4f}  PR={average_precision_score(Yd_f, oof_pc_dmg):.4f}")
print(f"  Debris | ROC={roc_auc_score(Yb_f, oof_pc_deb):.4f}  PR={average_precision_score(Yb_f, oof_pc_deb):.4f}")
print(f"  Hard-Neg (>=0.50) FP: {(oof_pc_any[HN_f > 0.5] >= 0.50).sum()}/22")

np.savez(
    os.path.join(V12_DIR, 'v12_patchcore_mahalanobis_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    p_any_pc=oof_pc_any.reshape(N, R), p_dmg_pc=oof_pc_dmg.reshape(N, R), p_deb_pc=oof_pc_deb.reshape(N, R),
    FY_pc=FY_pc, FX_pc=FX_pc, PEAK_AGREE=PEAK_AGREE, X_pc_feat=X_pc.reshape(N, R, -1),
    M_pc_28x53=M_pc_fused.astype(np.float16),
)
print(f"Saved v12_patchcore_mahalanobis_oof.npz in {time.time()-t0:.1f}s!")
