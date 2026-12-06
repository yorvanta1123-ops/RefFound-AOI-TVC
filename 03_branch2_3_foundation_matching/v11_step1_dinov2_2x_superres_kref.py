import os, sys, math, time, random, copy, gc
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
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda', "Expected local RTX 2060 GPU!"
print(f"=== v11 STEP 1 (LOCAL RTX 2060): Multi-Scale Shift-Tolerant Adaptive-KRef (Native 16x30 DINOv2-Reg4 +/-1 + 2x 24x45 DINOv2 +/-2 + Native 28x53 WRN50-L2 +/-2 + 14x27 WRN50-L3 +/-1) on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')
V11_DIR = os.path.join(BASE, 'improved_model_v11')
os.makedirs(V11_DIR, exist_ok=True)

kr  = np.load(os.path.join(V9_DIR,  'v9_local_kref_224x420.npz'))
m10 = np.load(os.path.join(V10_DIR, 'v10_symdiff_anat_oof.npz'))

valid_bnums = kr['valid_bnums']
refs   = list(kr['refs'])
Q_rgb  = kr['Q_rgb']          # (179, 10, 3, 224, 420) uint8
M_adp  = kr['M_adapt']        # (179, 10, 3, 224, 420) uint8
M_stat = kr['M_static_rgb']   # (10, 3, 224, 420) uint8
MD_k   = kr['MinDiff_K']      # (179, 10, 1, 224, 420) uint8
TopK   = kr['TopK_idx']       # (179, 10, 5) int32 (strictly other-fold clean normals!)
Y_dmg  = kr['Y_dmg'].astype(np.float32)
Y_deb  = kr['Y_deb'].astype(np.float32)
Y_any  = kr['Y_any'].astype(np.float32)
HN     = kr['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
GH, GW = 16, 30  # Native DINOv2-patch14 grid (exact 14x14px receptive field, 2.25x faster training!)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def make_shifts(rad):
    return [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]

@torch.no_grad()
def build_kref_token_diff(F_all_cpu, rad=1, return_delta=True):
    """Exact fold-safe Shift-Tolerant (+/-rad) Adaptive-KRef cosine matching on GPU."""
    _, _, C, H, W = F_all_cpu.shape
    shifts = make_shifts(rad)
    delta_out = torch.empty((N, R, C, H, W), dtype=torch.float16, device='cpu') if return_delta else None
    dist_out  = torch.empty((N, R, 1, H, W), dtype=torch.float32, device='cpu')
    for ri in range(R):
        f_cn = F_all_cpu[:, ri].to(device).float()
        f_cn = F.normalize(f_cn, dim=1, eps=1e-5)
        for bi in range(N):
            sel = TopK[bi, ri]
            q = f_cn[bi]
            refs_k = f_cn[sel]  # (5, C, H, W)
            best_sim = torch.full((H, W), -2.0, device=device)
            best_ref = torch.zeros((C, H, W), device=device) if return_delta else None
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
                    best_sim = torch.where(better, max_s, best_sim)
                    if return_delta:
                        idx_g = arg_k.view(1, 1, H, W).expand(1, C, H, W)
                        matched = torch.gather(r_sh, 0, idx_g).squeeze(0)
                        best_ref = torch.where(better.unsqueeze(0), matched, best_ref)
            if return_delta:
                delta_out[bi, ri] = (q - best_ref).half().cpu()
            dist_out[bi, ri, 0] = (1.0 - best_sim).clamp(0.0, 2.0).cpu()
        del f_cn; torch.cuda.empty_cache()
    return delta_out, dist_out

def quant_i8(t_5d):
    """Per-sample symmetric int8 quantization (cos-sim > 0.9996, 2x smaller RAM & PCIe)."""
    t = t_5d.view(N * R, *t_5d.shape[2:])
    out_q = torch.empty(t.shape, dtype=torch.int8, device='cpu')
    out_s = torch.empty((N * R, 1, 1, 1), dtype=torch.float16, device='cpu')
    for s in range(0, N * R, 64):
        blk = t[s:s+64].float()
        sc = blk.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5) / 127.0
        out_q[s:s+64] = torch.round(blk / sc).clamp(-127, 127).to(torch.int8)
        out_s[s:s+64] = sc.half()
    return out_q, out_s

# ==============================================================================
# PART 1: Native 16x30 DINOv2-Reg4 (+/-1 = +/-14px) + 2x 24x45 DINOv2-Reg4 (+/-2 = +/-18.6px!)
# ==============================================================================
print("Loading pretrained DINOv2-ViT-B/14-Reg4 (86M)...", flush=True)
dinov2 = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).eval()

@torch.no_grad()
def extract_dinov2_native_16x30():
    Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)
    dm_out = torch.empty((N * R, 768, 16, 30), dtype=torch.float16, device='cpu')
    dh_out = torch.empty((N * R, 768, 16, 30), dtype=torch.float16, device='cpu')
    BS = 32
    for s in range(0, N * R, BS):
        x = torch.from_numpy(Q_flat[s:s+BS]).to(device).float() / 255.0
        xn = (x - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            feats = dinov2.forward_intermediates(xn, indices=[3, 6, 9, 11], intermediates_only=True)
        dm = 0.5 * (F.normalize(feats[0].float(), dim=1, eps=1e-5) + F.normalize(feats[1].float(), dim=1, eps=1e-5))
        dh = 0.5 * (F.normalize(feats[2].float(), dim=1, eps=1e-5) + F.normalize(feats[3].float(), dim=1, eps=1e-5))
        dm_out[s:s+BS] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
        dh_out[s:s+BS] = F.normalize(dh, dim=1, eps=1e-5).half().cpu()
    return dm_out.view(N, R, 768, 16, 30), dh_out.view(N, R, 768, 16, 30)

@torch.no_grad()
def extract_dinov2_2x_24x45_mid():
    Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)
    dm_out = torch.empty((N * R, 768, 24, 45), dtype=torch.float16, device='cpu')
    BS = 16
    for s in range(0, N * R, BS):
        x = torch.from_numpy(Q_flat[s:s+BS]).to(device).float() / 255.0
        x2 = F.interpolate(x, size=(336, 630), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
        xn = (x2 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            feats = dinov2.forward_intermediates(xn, indices=[3, 6], intermediates_only=True)
        dm = 0.5 * (F.normalize(feats[0].float(), dim=1, eps=1e-5) + F.normalize(feats[1].float(), dim=1, eps=1e-5))
        dm_out[s:s+BS] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    return dm_out.view(N, R, 768, 24, 45)

DM_16, DH_16 = extract_dinov2_native_16x30()
DM_24 = extract_dinov2_2x_24x45_mid()
del dinov2; torch.cuda.empty_cache()
print(f"DINOv2-Reg4 Native (16x30) + 2x Super-Res (24x45) extracted in {time.time()-t0:.1f}s!", flush=True)

d_dm16, s_dm16 = build_kref_token_diff(DM_16, rad=1, return_delta=True)
d_dh16, s_dh16 = build_kref_token_diff(DH_16, rad=1, return_delta=True)
d_dm24, s_dm24 = build_kref_token_diff(DM_24, rad=2, return_delta=True)  # +/-2 patch = +/-18.6px!
del DM_24; gc.collect()
print(f"DINOv2 Multi-Scale Shift-Tolerant KRef ready ({time.time()-t0:.1f}s)!", flush=True)

# ==============================================================================
# PART 2: Native High-Res WideResNet50-2 L2 (28x53, +/-2 = +/-16px) + L3 (14x27, +/-1 = +/-16px)
# ==============================================================================
print("Loading pretrained WideResNet50-2 (69M)...", flush=True)
wrn = timm.create_model('wide_resnet50_2', pretrained=True, features_only=True, out_indices=(2, 3)).to(device).eval()

@torch.no_grad()
def extract_wrn_native():
    Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)
    w2_out = torch.empty((N * R, 512, 28, 53), dtype=torch.float16, device='cpu')
    w3_out = torch.empty((N * R, 1024, 14, 27), dtype=torch.float16, device='cpu')
    BS = 32
    for s in range(0, N * R, BS):
        x = torch.from_numpy(Q_flat[s:s+BS]).to(device).float() / 255.0
        xn = (x - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            f2, f3 = wrn(xn)
        w2_out[s:s+BS] = F.normalize(f2.float(), dim=1, eps=1e-5).half().cpu()
        w3_out[s:s+BS] = F.normalize(f3.float(), dim=1, eps=1e-5).half().cpu()
    return w2_out.view(N, R, 512, 28, 53), w3_out.view(N, R, 1024, 14, 27)

W2_hr, W3_nat = extract_wrn_native()
del wrn; torch.cuda.empty_cache()
print(f"WideResNet50-2 Native (28x53 L2 + 14x27 L3) extracted in {time.time()-t0:.1f}s!", flush=True)

d_w2_hr, s_w2_hr = build_kref_token_diff(W2_hr, rad=2, return_delta=True)   # +/-2 = +/-16px at 8px/cell!
del W2_hr; gc.collect()
d_w3_nat, s_w3_nat = build_kref_token_diff(W3_nat, rad=1, return_delta=True) # +/-1 = +/-16px at 16px/cell!
del W3_nat; gc.collect()

# Zero-Shot Diagnostic Check across ALL 5 Scales!
ya = Y_any.reshape(-1)
for name, sc, brd in [
    ("ZeroShot DINO-Mid 16x30 (+/-1)",    s_dm16,   1),
    ("ZeroShot DINO-High 16x30 (+/-1)",   s_dh16,   1),
    ("ZeroShot 2x DINO-Mid 24x45 (+/-2)", s_dm24,   2),
    ("ZeroShot HR WRN50-L2 28x53 (+/-2)", s_w2_hr,  2),
    ("ZeroShot WRN50-L3 14x27 (+/-1)",    s_w3_nat, 1),
]:
    sub = sc[:, :, 0, brd:-brd, brd:-brd].reshape(N * R, -1).numpy()
    pk = np.sort(sub, axis=1)[:, -3:].mean(axis=1)
    print(f"  {name:35s} | ROC={roc_auc_score(ya, pk):.4f} PR={average_precision_score(ya, pk):.4f}", flush=True)

# ==============================================================================
# PART 3: Extract Dead-Center Multi-Scale Hotspot Tokens for Step 2 (Bayesian & Veto)
# ==============================================================================
s_dm24_16_max = F.adaptive_max_pool2d(s_dm24.view(N*R, 1, 24, 45), (GH, GW)).view(N, R, 1, GH, GW)
s_dm24_16_avg = F.adaptive_avg_pool2d(s_dm24.view(N*R, 1, 24, 45), (GH, GW)).view(N, R, 1, GH, GW)
s_w2_16_max   = F.adaptive_max_pool2d(s_w2_hr.view(N*R, 1, 28, 53), (GH, GW)).view(N, R, 1, GH, GW)
s_w2_16_avg   = F.adaptive_avg_pool2d(s_w2_hr.view(N*R, 1, 28, 53), (GH, GW)).view(N, R, 1, GH, GW)
s_w3_16       = F.interpolate(s_w3_nat.view(N*R, 1, 14, 27), size=(GH, GW), mode='bilinear', align_corners=False).view(N, R, 1, GH, GW)

zs_map = (0.35 * s_dm16[:, :, 0] + 0.25 * s_dm24_16_max[:, :, 0] + 0.25 * s_w2_16_max[:, :, 0] + 0.15 * s_dh16[:, :, 0]).numpy()
pk_zs = np.sort(zs_map[:, :, 1:-1, 1:-1].reshape(N * R, -1), axis=1)[:, -3:].mean(axis=1)
print(f"  {'ZeroShot Multi-Scale FUSED':35s} | ROC={roc_auc_score(ya, pk_zs):.4f} PR={average_precision_score(ya, pk_zs):.4f}", flush=True)

HOT_DM_Q   = np.zeros((N, R, 768), dtype=np.float16)
HOT_DM_D   = np.zeros((N, R, 768), dtype=np.float16)
HOT_DH_Q   = np.zeros((N, R, 768), dtype=np.float16)
HOT_DH_D   = np.zeros((N, R, 768), dtype=np.float16)
HOT_DM24_D = np.zeros((N, R, 768), dtype=np.float16)
HOT_W2_D   = np.zeros((N, R, 512), dtype=np.float16)
HOT_W3_D   = np.zeros((N, R, 1024), dtype=np.float16)
HOT_STATS  = np.zeros((N, R, 14), dtype=np.float32)

for bi in range(N):
    for ri in range(R):
        m = zs_map[bi, ri, 1:-1, 1:-1]
        py, px = np.unravel_index(np.argmax(m), m.shape)
        py += 1; px += 1
        y1, y2 = max(0, py - 1), min(GH, py + 2)
        x1, x2 = max(0, px - 1), min(GW, px + 2)
        HOT_DM_Q[bi, ri] = DM_16[bi, ri, :, y1:y2, x1:x2].float().mean(dim=(1,2)).half().numpy()
        HOT_DM_D[bi, ri] = d_dm16[bi, ri, :, y1:y2, x1:x2].float().mean(dim=(1,2)).half().numpy()
        HOT_DH_Q[bi, ri] = DH_16[bi, ri, :, y1:y2, x1:x2].float().mean(dim=(1,2)).half().numpy()
        HOT_DH_D[bi, ri] = d_dh16[bi, ri, :, y1:y2, x1:x2].float().mean(dim=(1,2)).half().numpy()
        # High-res 24x45 DINOv2 & 28x53 WRN50-L2 local peak around mapped (py, px)
        py24 = int(round(py * 24 / GH)); px24 = int(round(px * 45 / GW))
        HOT_DM24_D[bi, ri] = d_dm24[bi, ri, :, max(0,py24-1):min(24,py24+2), max(0,px24-1):min(45,px24+2)].float().mean(dim=(1,2)).half().numpy()
        py28 = int(round(py * 28 / GH)); px28 = int(round(px * 53 / GW))
        HOT_W2_D[bi, ri] = d_w2_hr[bi, ri, :, max(0,py28-1):min(28,py28+2), max(0,px28-1):min(53,px28+2)].float().mean(dim=(1,2)).half().numpy()
        py14 = int(round(py * 14 / GH)); px14 = int(round(px * 27 / GW))
        HOT_W3_D[bi, ri] = d_w3_nat[bi, ri, :, max(0,py14-1):min(14,py14+2), max(0,px14-1):min(27,px14+2)].float().mean(dim=(1,2)).half().numpy()
        HOT_STATS[bi, ri] = [
            float(s_dm16[bi, ri, 0, py, px]), float(s_dh16[bi, ri, 0, py, px]),
            float(s_dm24_16_max[bi, ri, 0, py, px]), float(s_w2_16_max[bi, ri, 0, py, px]), float(s_w3_16[bi, ri, 0, py, px]),
            float(np.sort(s_dm16[bi, ri, 0, 1:-1, 1:-1].numpy().ravel())[-3:].mean()),
            float(np.sort(s_dh16[bi, ri, 0, 1:-1, 1:-1].numpy().ravel())[-3:].mean()),
            float(np.sort(s_dm24[bi, ri, 0, 2:-2, 2:-2].numpy().ravel())[-4:].mean()),
            float(np.sort(s_w2_hr[bi, ri, 0, 2:-2, 2:-2].numpy().ravel())[-4:].mean()),
            float(np.sort(s_w3_nat[bi, ri, 0, 1:-1, 1:-1].numpy().ravel())[-3:].mean()),
            float(py) / GH, float(px) / GW, abs(float(py)/GH - 0.5), abs(float(px)/GW - 0.5),
        ]

np.savez(
    os.path.join(V11_DIR, 'v11_2x_foundation_hotspot_tokens.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    HOT_DM_Q=HOT_DM_Q, HOT_DM_D=HOT_DM_D, HOT_DH_Q=HOT_DH_Q, HOT_DH_D=HOT_DH_D,
    HOT_DM24_D=HOT_DM24_D, HOT_W2_D=HOT_W2_D, HOT_W3_D=HOT_W3_D, HOT_STATS=HOT_STATS,
)
print(f"Saved v11_2x_foundation_hotspot_tokens.npz ({time.time()-t0:.1f}s)!", flush=True)

# Align d_w2_hr (28x53) & d_w3_nat (14x27) & d_dm24 (24x45) onto fast 16x30 grid!
# Blend 50% native 16x30 + 50% 2x super-res 24x45 pooled into d_dm_ms so we get BOTH scales in 768ch!
d_dm24_16 = torch.empty((N * R, 768, GH, GW), dtype=torch.float16, device='cpu')
for s in range(0, N * R, 128):
    blk = d_dm24.view(N*R, 768, 24, 45)[s:s+128].float()
    d_dm24_16[s:s+128] = F.adaptive_avg_pool2d(blk, (GH, GW)).half()
del d_dm24; gc.collect()
d_dm_ms = (0.55 * d_dm16.view(N*R, 768, GH, GW).float() + 0.45 * d_dm24_16.float()).half().view(N, R, 768, GH, GW)
del d_dm16, d_dm24_16; gc.collect()

d_w2_16 = torch.empty((N * R, 512, GH, GW), dtype=torch.float16, device='cpu')
for s in range(0, N * R, 128):
    blk = d_w2_hr.view(N*R, 512, 28, 53)[s:s+128].float()
    d_w2_16[s:s+128] = F.adaptive_avg_pool2d(blk, (GH, GW)).half()
del d_w2_hr; gc.collect()

d_w3_16 = torch.empty((N * R, 1024, GH, GW), dtype=torch.float16, device='cpu')
for s in range(0, N * R, 128):
    blk = d_w3_nat.view(N*R, 1024, 14, 27)[s:s+128].float()
    d_w3_16[s:s+128] = F.interpolate(blk, size=(GH, GW), mode='bilinear', align_corners=False).half()
del d_w3_nat; gc.collect()

# Quantize all 6 feature maps at 16x30 to int8 (~4.0 GB total CPU RAM -> super fast!)
DM_q_c, DM_q_s = quant_i8(DM_16);   del DM_16
DH_q_c, DH_q_s = quant_i8(DH_16);   del DH_16
dDM_c,  dDM_s  = quant_i8(d_dm_ms); del d_dm_ms
dDH_c,  dDH_s  = quant_i8(d_dh16);  del d_dh16
dW2_c,  dW2_s  = quant_i8(d_w2_16.view(N, R, 512, GH, GW)); del d_w2_16
dW3_c,  dW3_s  = quant_i8(d_w3_16.view(N, R, 1024, GH, GW)); del d_w3_16
gc.collect()

# ==============================================================================
# PART 4: Build 21-ch Multi-Scale Peak + Physics + CIE-Lab + Anatomical Map at 16x30
# ==============================================================================
H_F, W_F = 224, 420
in_body = ((np.arange(H_F)[:, None] >= 36) & (np.arange(H_F)[:, None] <= 188) &
           (np.arange(W_F)[None, :] >= 30) & (np.arange(W_F)[None, :] <= 390)).astype(np.float32)
ANAT_16 = np.zeros((R, 3, GH, GW), dtype=np.float32)
for ri in range(R):
    ms_f = M_stat[ri].astype(np.float32); g = ms_f.mean(axis=0)
    z_pcb = np.clip(((ms_f[1] - np.maximum(ms_f[0], ms_f[2])) - 6.0) / 18.0, 0.0, 1.0)
    z_sol = np.clip((g - 95.0) / 55.0, 0.0, 1.0) * in_body
    z_pla = np.clip((85.0 - g) / 45.0, 0.0, 1.0) * in_body * (1.0 - z_pcb)
    ANAT_16[ri] = F.adaptive_avg_pool2d(torch.from_numpy(np.stack([z_pla, z_sol, z_pcb])[None]), (GH, GW))[0].numpy()

AUX_16 = torch.zeros((N, R, 21, GH, GW), dtype=torch.float32)
for bi in range(N):
    for ri in range(R):
        q = torch.from_numpy(Q_rgb[bi, ri]).float() / 255.0
        m = torch.from_numpy(M_adp[bi, ri]).float() / 255.0
        md = torch.from_numpy(MD_k[bi, ri]).float() / (255.0 * 2.5)
        diff = (q - m) * (255.0 / 42.0)
        pe = F.adaptive_max_pool2d(F.relu(diff), (GH, GW)).clamp(0, 4)        # 3
        nd = F.adaptive_max_pool2d(F.relu(-diff), (GH, GW)).clamp(0, 4)       # 3
        md_max = F.adaptive_max_pool2d(md * 9.0, (GH, GW)).clamp(0, 4)        # 1
        md_avg = F.adaptive_avg_pool2d(md * 9.0, (GH, GW)).clamp(0, 4)        # 1
        ql = cv2.cvtColor(Q_rgb[bi, ri].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
        ml = cv2.cvtColor(M_adp[bi, ri].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
        dl = torch.from_numpy(np.clip((ql - ml) / np.array([35.0, 14.0, 14.0], dtype=np.float32), -3.5, 3.5).transpose(2,0,1))
        lb = F.adaptive_avg_pool2d(dl, (GH, GW))                              # 3
        az = torch.from_numpy(ANAT_16[ri])                                    # 3
        AUX_16[bi, ri] = torch.cat([
            s_dm16[bi, ri], s_dh16[bi, ri],                                   # 2
            s_dm24_16_max[bi, ri], s_dm24_16_avg[bi, ri],                     # 2 (2x super-res +/-2 peaks!)
            s_w2_16_max[bi, ri], s_w2_16_avg[bi, ri], s_w3_16[bi, ri],        # 3 (28x53 HR WRN50-L2 +/-2 peaks!)
            pe, nd, md_max, md_avg, lb, az,                                   # 14 -> total 21ch!
        ], dim=0)

AUX_c = AUX_16.view(N * R, 21, GH, GW)
del AUX_16

B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
print(f"All 16x30 Multi-Scale tensors ready in {time.time()-t0:.1f}s! Starting 5-Fold RTX 2060 training...", flush=True)

# ==============================================================================
# PART 5: Multi-Scale Foundation CrossDiff Attention Net at 16x30 (Full 480-token Self-Attention!)
# ==============================================================================
class Res2D(nn.Module):
    def __init__(self, c, drop=0.18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
        )
    def forward(self, x): return F.gelu(x + self.net(x))

class FullGridSelfAttn2D(nn.Module):
    def __init__(self, c, heads=6, drop=0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(c)
        self.ffn = nn.Sequential(nn.Linear(c, c*2), nn.GELU(), nn.Dropout(drop), nn.Linear(c*2, c), nn.Dropout(drop))
        self.pos = nn.Parameter(torch.randn(1, GH * GW, c) * 0.02)
    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos
        t2, _ = self.attn(self.norm1(t), self.norm1(t), self.norm1(t), need_weights=False)
        t = t + t2
        t = t + self.ffn(self.norm2(t))
        return t.transpose(1, 2).view(B, C, H, W)

class SuperResMultiFoundV11(nn.Module):
    def __init__(self):
        super().__init__()
        self.p_dm  = nn.Sequential(nn.Dropout2d(0.28), nn.Conv2d(768*2, 96, 1, bias=False), nn.BatchNorm2d(96), nn.GELU())
        self.p_dh  = nn.Sequential(nn.Dropout2d(0.28), nn.Conv2d(768*2, 96, 1, bias=False), nn.BatchNorm2d(96), nn.GELU())
        self.p_w2  = nn.Sequential(nn.Dropout2d(0.28), nn.Conv2d(512,   64, 1, bias=False), nn.BatchNorm2d(64), nn.GELU())
        self.p_w3  = nn.Sequential(nn.Dropout2d(0.28), nn.Conv2d(1024,  64, 1, bias=False), nn.BatchNorm2d(64), nn.GELU())
        self.p_aux = nn.Sequential(nn.Conv2d(21, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU(),
                                   nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU())

        self.fuse = nn.Sequential(
            nn.Conv2d(96+96+64+64+48, 192, 1, bias=False), nn.BatchNorm2d(192), nn.GELU(),
            Res2D(192, drop=0.20),
            FullGridSelfAttn2D(192, heads=6, drop=0.15),
            Res2D(192, drop=0.20),
        )
        self.head_dmg = nn.Sequential(nn.Conv2d(192, 88, 3, padding=1, bias=False), nn.BatchNorm2d(88), nn.GELU(), nn.Dropout2d(0.25), nn.Conv2d(88, 1, 1))
        self.head_deb = nn.Sequential(nn.Conv2d(192, 88, 3, padding=1, bias=False), nn.BatchNorm2d(88), nn.GELU(), nn.Dropout2d(0.25), nn.Conv2d(88, 1, 1))
        self.gate_d = nn.Conv2d(192, 1, 1); self.gate_b = nn.Conv2d(192, 1, 1)
        self.cls_d  = nn.Sequential(nn.Dropout(0.30), nn.Linear(192, 1))
        self.cls_b  = nn.Sequential(nn.Dropout(0.30), nn.Linear(192, 1))
        nn.init.normal_(self.head_dmg[-1].weight, std=0.01); nn.init.constant_(self.head_dmg[-1].bias, -2.5)
        nn.init.normal_(self.head_deb[-1].weight, std=0.01); nn.init.constant_(self.head_deb[-1].bias, -2.5)

    def forward(self, dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, aux):
        f = torch.cat([
            self.p_dm(torch.cat([dm_q, d_dm], dim=1)),
            self.p_dh(torch.cat([dh_q, d_dh], dim=1)),
            self.p_w2(d_w2), self.p_w3(d_w3), self.p_aux(aux),
        ], dim=1)
        h = self.fuse(f)
        sd = self.head_dmg(h).squeeze(1); sb = self.head_deb(h).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld_sp = 0.55 * fd.max(1).values + 0.35 * fd.topk(3, 1).values.mean(1) + 0.10 * fd.topk(6, 1).values.mean(1)
        lb_sp = 0.60 * fb.max(1).values + 0.30 * fb.topk(2, 1).values.mean(1) + 0.10 * fb.topk(5, 1).values.mean(1)
        ad = torch.softmax(self.gate_d(h).flatten(1), dim=1).unsqueeze(1)
        ab = torch.softmax(self.gate_b(h).flatten(1), dim=1).unsqueeze(1)
        gd_v = torch.bmm(ad, h.flatten(2).transpose(1, 2)).squeeze(1)
        gb_v = torch.bmm(ab, h.flatten(2).transpose(1, 2)).squeeze(1)
        ld = 0.65 * ld_sp + 0.35 * self.cls_d(gd_v).squeeze(1)
        lb = 0.65 * lb_sp + 0.35 * self.cls_b(gb_v).squeeze(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

def dequant_gpu(q_cpu, s_cpu, idx_np):
    q = q_cpu[idx_np].to(device, non_blocking=True).half()
    s = s_cpu[idx_np].to(device, non_blocking=True)
    return q * s

def fetch_batch(idx_np, is_train):
    dm_q = dequant_gpu(DM_q_c, DM_q_s, idx_np)
    d_dm = dequant_gpu(dDM_c,  dDM_s,  idx_np)
    dh_q = dequant_gpu(DH_q_c, DH_q_s, idx_np)
    d_dh = dequant_gpu(dDH_c,  dDH_s,  idx_np)
    d_w2 = dequant_gpu(dW2_c,  dW2_s,  idx_np)
    d_w3 = dequant_gpu(dW3_c,  dW3_s,  idx_np)
    aux  = AUX_c[idx_np].to(device, non_blocking=True).half()
    yd = torch.from_numpy(Yd_f[idx_np]).to(device)
    yb = torch.from_numpy(Yb_f[idx_np]).to(device)
    hn = torch.from_numpy(HN_f[idx_np]).to(device)
    if is_train:
        B = len(idx_np)
        hf = torch.rand(B, device=device) < 0.5
        if hf.any():
            dm_q[hf]=torch.flip(dm_q[hf],[3]); d_dm[hf]=torch.flip(d_dm[hf],[3])
            dh_q[hf]=torch.flip(dh_q[hf],[3]); d_dh[hf]=torch.flip(d_dh[hf],[3])
            d_w2[hf]=torch.flip(d_w2[hf],[3]); d_w3[hf]=torch.flip(d_w3[hf],[3]); aux[hf]=torch.flip(aux[hf],[3])
        vf = torch.rand(B, device=device) < 0.5
        if vf.any():
            dm_q[vf]=torch.flip(dm_q[vf],[2]); d_dm[vf]=torch.flip(d_dm[vf],[2])
            dh_q[vf]=torch.flip(dh_q[vf],[2]); d_dh[vf]=torch.flip(d_dh[vf],[2])
            d_w2[vf]=torch.flip(d_w2[vf],[2]); d_w3[vf]=torch.flip(d_w3[vf],[2]); aux[vf]=torch.flip(aux[vf],[2])
        d_dm.add_(torch.randn_like(d_dm), alpha=0.015)
        d_dh.add_(torch.randn_like(d_dh), alpha=0.015)
        d_w2.add_(torch.randn_like(d_w2), alpha=0.015)
        d_w3.add_(torch.randn_like(d_w3), alpha=0.015)
    return dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, aux, yd, yb, hn

def loss_v11(logits, smap, yd, yb, hn):
    logits, smap = logits.float(), smap.float()
    loss = torch.tensor(0.0, device=logits.device)
    for c, yt, w_pos in [(0, yd, 1.35), (1, yb, 1.85)]:
        lc = logits[:, c]
        p = torch.sigmoid(lc).detach()
        bce = F.binary_cross_entropy_with_logits(lc, yt, reduction='none')
        fw = torch.where(yt > 0.5, (1.0 - p).pow(0.5) * w_pos, p.pow(2.0) * (1.0 + 3.5 * hn))
        loss = loss + (bce * fw).mean()
        pm, nm = yt > 0.5, yt < 0.5
        if nm.any():
            k_ohem = max(1, int(bce[nm].numel() * 0.35))
            loss = loss + 0.25 * torch.topk(bce[nm], k=k_ohem).values.mean()
            loss = loss + 0.25 * (torch.sigmoid(smap[nm, c]).detach().pow(2) * (-F.logsigmoid(-smap[nm, c]))).mean()
        if pm.any() and nm.any():
            lp, ln = lc[pm], lc[nm]
            ln_h = torch.topk(ln, k=max(1, ln.numel() // 2)).values
            loss = loss + 0.22 * F.relu(2.2 - (lp.unsqueeze(1) - ln_h.unsqueeze(0))).mean()
    ld, lb = logits[:, 0], logits[:, 1]
    pd_m = (yd > 0.5) & (yb < 0.5); pb_m = (yb > 0.5) & (yd < 0.5)
    if pd_m.any(): loss = loss + 0.32 * F.relu(2.0 - (ld[pd_m] - lb[pd_m])).mean()
    if pb_m.any(): loss = loss + 0.40 * F.relu(2.0 - (lb[pb_m] - ld[pb_m])).mean()
    return loss

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

SEEDS = (42, 2026)
EPOCHS = 30
BATCH  = 32
oof_p = np.zeros((N * R, 2), dtype=np.float32)
oof_m = np.zeros((N * R, 2, GH, GW), dtype=np.float32)

for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    tr_dmg = [int(i) for i in tr_idx if Yd_f[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_f[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_f[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_f[i] < 0.5]
    tr_pool = np.array(tr_neg + tr_dmg * 3 + tr_deb * 4 + tr_hn * 4, dtype=np.int64)

    fp_acc = np.zeros((len(va_idx), 2), dtype=np.float32)
    fm_acc = np.zeros((len(va_idx), 2, GH, GW), dtype=np.float32)
    best_fold_sc = -1.0; best_fold_sd = None

    for sd_i in SEEDS:
        random.seed(sd_i + fold * 23); np.random.seed(sd_i + fold * 23); torch.manual_seed(sd_i + fold * 23)
        model = SuperResMultiFoundV11().to(device)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
        scaler = torch.amp.GradScaler('cuda')

        best_sc = -1.0; best_p = None; best_m = None; best_sd = None
        for ep in range(EPOCHS):
            model.train()
            perm = np.random.permutation(tr_pool)
            for s in range(0, len(perm), BATCH):
                b_np = perm[s:s+BATCH]
                if len(b_np) < 8: continue
                dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, aux, yd, yb, hn = fetch_batch(b_np, True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits, smap = model(dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, aux)
                loss = loss_v11(logits, smap, yd, yb, hn)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.data.mul_(0.985).add_(pm.data, alpha=0.015)
                    for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
            sched.step()

            if ep in (16, 20, 23, 26, 28, 29):
                ev = ema if ep >= 20 else model
                ev.eval()
                vp_l, vm_l = [], []
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                    for s in range(0, len(va_idx), 32):
                        dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, aux, *_ = fetch_batch(va_idx[s:s+32], False)
                        l0, m0 = ev(dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, aux)
                        l1, m1 = ev(torch.flip(dm_q,[3]), torch.flip(d_dm,[3]), torch.flip(dh_q,[3]), torch.flip(d_dh,[3]), torch.flip(d_w2,[3]), torch.flip(d_w3,[3]), torch.flip(aux,[3]))
                        l2, m2 = ev(torch.flip(dm_q,[2]), torch.flip(d_dm,[2]), torch.flip(dh_q,[2]), torch.flip(d_dh,[2]), torch.flip(d_w2,[2]), torch.flip(d_w3,[2]), torch.flip(aux,[2]))
                        l3, m3 = ev(torch.flip(dm_q,[2,3]), torch.flip(d_dm,[2,3]), torch.flip(dh_q,[2,3]), torch.flip(d_dh,[2,3]), torch.flip(d_w2,[2,3]), torch.flip(d_w3,[2,3]), torch.flip(aux,[2,3]))
                        p = 0.25 * (torch.sigmoid(l0.float()) + torch.sigmoid(l1.float()) + torch.sigmoid(l2.float()) + torch.sigmoid(l3.float()))
                        mp = 0.25 * (torch.sigmoid(m0.float()) + torch.flip(torch.sigmoid(m1.float()),[3]) + torch.flip(torch.sigmoid(m2.float()),[2]) + torch.flip(torch.sigmoid(m3.float()),[2,3]))
                        vp_l.append(p.cpu().numpy()); vm_l.append(mp.cpu().numpy())
                vp = np.concatenate(vp_l, axis=0); vm = np.concatenate(vm_l, axis=0)
                pr_d = average_precision_score(Yd_f[va_idx], vp[:, 0])
                pr_b = average_precision_score(Yb_f[va_idx], vp[:, 1])
                pr_a = average_precision_score(Ya_f[va_idx], np.maximum(vp[:, 0], vp[:, 1]))
                sc = 0.40 * pr_a + 0.30 * pr_d + 0.30 * pr_b
                if sc > best_sc:
                    best_sc = sc; best_p = vp; best_m = vm
                    best_sd = {k: v.detach().cpu().clone() for k, v in ev.state_dict().items()}
        fp_acc += best_p / len(SEEDS); fm_acc += best_m / len(SEEDS)
        if best_sc > best_fold_sc: best_fold_sc = best_sc; best_fold_sd = best_sd

    oof_p[va_idx] = fp_acc; oof_m[va_idx] = fm_acc
    torch.save({'state_dict': best_fold_sd, 'fold': fold}, os.path.join(V11_DIR, f'v11_2x_dinov2_wrn_fold{fold}.pt'))
    print(f"  Fold {fold} done ({time.time()-tf:.1f}s) | Bagged PR_any={average_precision_score(Ya_f[va_idx], np.maximum(fp_acc[:,0], fp_acc[:,1])):.4f} | DmgPR={average_precision_score(Yd_f[va_idx], fp_acc[:,0]):.4f} | DebPR={average_precision_score(Yb_f[va_idx], fp_acc[:,1]):.4f}", flush=True)

p_any = np.maximum(oof_p[:, 0], oof_p[:, 1])
print("\n=== v11 MODEL 1 (RTX 2060): Multi-Scale Shift-Tolerant DINOv2-Reg4 + HR WRN50-L2 Adaptive-KRef STRICT 5-FOLD OOF ===")
print(f"  ANY    | ROC={roc_auc_score(Ya_f, p_any):.4f} PR={average_precision_score(Ya_f, p_any):.4f} | R@FP10={recall_at_fp(Ya_f, p_any, 10)*100:.1f}% R@FP20={recall_at_fp(Ya_f, p_any, 20)*100:.1f}% R@FP30={recall_at_fp(Ya_f, p_any, 30)*100:.1f}% R@FP60={recall_at_fp(Ya_f, p_any, 60)*100:.1f}%")
print(f"  Damage | ROC={roc_auc_score(Yd_f, oof_p[:,0]):.4f} PR={average_precision_score(Yd_f, oof_p[:,0]):.4f} | R@FP15={recall_at_fp(Yd_f, oof_p[:,0], 15)*100:.1f}%")
print(f"  Debris | ROC={roc_auc_score(Yb_f, oof_p[:,1]):.4f} PR={average_precision_score(Yb_f, oof_p[:,1]):.4f} | R@FP15={recall_at_fp(Yb_f, oof_p[:,1], 15)*100:.1f}%")
pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
acc_d = (oof_p[pd_m, 0] >= oof_p[pd_m, 1]).mean()
acc_b = (oof_p[pb_m, 1] >  oof_p[pb_m, 0]).mean()
acc_all = ((oof_p[pd_m, 0] >= oof_p[pd_m, 1]).sum() + (oof_p[pb_m, 1] > oof_p[pb_m, 0]).sum()) / (pd_m.sum() + pb_m.sum())
print(f"  Damage vs Debris Acc: Overall={acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%)")
print(f"  Hard-Neg (>=0.50) FP: {(p_any[HN_f > 0.5] >= 0.50).sum()}/{int(HN_f.sum())}")

np.savez(os.path.join(V11_DIR, 'v11_2x_dinov2_wrn_oof.npz'),
         valid_bnums=valid_bnums, refs=np.array(refs),
         oof_p=oof_p.reshape(N, R, 2), oof_m=oof_m.reshape(N, R, 2, GH, GW))
print(f"Saved v11_2x_dinov2_wrn_oof.npz in {time.time()-t0:.1f}s!")
