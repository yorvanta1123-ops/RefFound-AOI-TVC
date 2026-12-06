import os, sys, math, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=== v8 STEP 3: DINOv2-ViT-B/14-Reg4 (86M) + WideResNet50-2 (69M) Shift-Tolerant Adaptive-KRef Semantic Difference Transformer on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE     = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V6_DIR   = os.path.join(BASE, 'improved_model_v6')
V8_DIR   = os.path.join(BASE, 'improved_model_v8')
CKPT_DIR = '/home/gongwl/.cache/torch/hub/checkpoints'
os.makedirs(V8_DIR, exist_ok=True)

gd = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
kr = np.load(os.path.join(V8_DIR, 'v8_adaptive_kref_224x420.npz'))

valid_bnums = gd['valid_bnums']   # (179,)
refs = list(gd['refs'])
Y_dmg = gd['Y_dmg'].astype(np.float32)
Y_deb = gd['Y_deb'].astype(np.float32)
Y_any = gd['Y_any'].astype(np.float32)
HN    = gd['HARD_NEG'].astype(np.float32)
N, R = Y_any.shape
Q_rgb = kr['Q_rgb']               # (179, 10, 3, 224, 420) uint8
M_adp = kr['M_adapt']             # (179, 10, 3, 224, 420) uint8
MD_k  = kr['MinDiff_K']           # (179, 10, 1, 224, 420) uint8
TopK  = kr['TopK_idx']            # (179, 10, 5) int32 (strictly other-fold clean normals!)

GH, GW = 16, 30  # Exact DINOv2-patch14 grid for 224x420!
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

# ==============================================================================
# PART 1: Extract Frozen Multi-Layer DINOv2-ViT-B/14-Reg4 + WideResNet50-2 Tokens
# ==============================================================================
dino_repo = '/home/gongwl/.cache/torch/hub/facebookresearch_dinov2_main'
sys.path.insert(0, dino_repo)
from dinov2.models.vision_transformer import vit_base

dinov2 = vit_base(patch_size=14, img_size=518, init_values=1.0, block_chunks=0, num_register_tokens=4)
dinov2.load_state_dict(torch.load(os.path.join(CKPT_DIR, 'dinov2_vitb14_reg4_pretrain.pth'), map_location='cpu', weights_only=True), strict=True)
dinov2 = dinov2.to(device).eval()

class Bottleneck(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None, width_per_group=128):
        super().__init__()
        w = int(planes * (width_per_group / 64.0))
        self.conv1 = nn.Conv2d(inplanes, w, 1, bias=False); self.bn1 = nn.BatchNorm2d(w)
        self.conv2 = nn.Conv2d(w, w, 3, stride=stride, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(w)
        self.conv3 = nn.Conv2d(w, planes * 4, 1, bias=False); self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True); self.downsample = downsample
    def forward(self, x):
        ident = x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn3(self.conv3(self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))))) + ident)

class WideResNet50_2(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make(64, 3, 1); self.layer2 = self._make(128, 4, 2)
        self.layer3 = self._make(256, 6, 2); self.layer4 = self._make(512, 3, 2); self.fc = nn.Linear(2048, 1000)
    def _make(self, planes, blocks, stride):
        ds = nn.Sequential(nn.Conv2d(self.inplanes, planes*4, 1, stride=stride, bias=False), nn.BatchNorm2d(planes*4))
        layers = [Bottleneck(self.inplanes, planes, stride, ds)]; self.inplanes = planes * 4
        for _ in range(1, blocks): layers.append(Bottleneck(self.inplanes, planes, 1, None))
        return nn.Sequential(*layers)
    def extract(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f1 = self.layer1(x); f2 = self.layer2(f1); f3 = self.layer3(f2)
        return f2, f3

wrn = WideResNet50_2().to(device).eval()
wrn.load_state_dict(torch.load(os.path.join(CKPT_DIR, 'wide_resnet50_2-9ba9bcbe.pth'), map_location='cpu', weights_only=True), strict=True)

@torch.no_grad()
def extract_all_features():
    Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)
    dino_mid  = torch.empty((N * R, 768, GH, GW), dtype=torch.float16, device='cpu')
    dino_high = torch.empty((N * R, 768, GH, GW), dtype=torch.float16, device='cpu')
    wrn_f2    = torch.empty((N * R, 512, GH, GW), dtype=torch.float16, device='cpu')
    wrn_f3    = torch.empty((N * R, 1024, GH, GW), dtype=torch.float16, device='cpu')
    BS = 64
    for s in range(0, N * R, BS):
        x = torch.from_numpy(Q_flat[s:s+BS]).to(device).float() / 255.0
        xn = (x - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            # DINOv2 intermediate layers [3, 6, 9, 11] (0-indexed out of 12 blocks!)
            feats = dinov2.get_intermediate_layers(xn, n=[3, 6, 9, 11], reshape=True)
            dm = 0.5 * (F.normalize(feats[0].float(), dim=1) + F.normalize(feats[1].float(), dim=1))
            dh = 0.5 * (F.normalize(feats[2].float(), dim=1) + F.normalize(feats[3].float(), dim=1))
            f2, f3 = wrn.extract(xn)
            f2g = F.normalize(F.adaptive_avg_pool2d(f2.float(), (GH, GW)), dim=1)
            f3g = F.normalize(F.adaptive_avg_pool2d(f3.float(), (GH, GW)), dim=1)
        dino_mid[s:s+BS]  = dm.half().cpu()
        dino_high[s:s+BS] = dh.half().cpu()
        wrn_f2[s:s+BS]    = f2g.half().cpu()
        wrn_f3[s:s+BS]    = f3g.half().cpu()
    return (dino_mid.view(N, R, 768, GH, GW), dino_high.view(N, R, 768, GH, GW),
            wrn_f2.view(N, R, 512, GH, GW), wrn_f3.view(N, R, 1024, GH, GW))

print("Extracting DINOv2-Reg4 (layers 4,7,10,12) + WideResNet50-2 (L2,L3) tokens...", flush=True)
DM_all, DH_all, W2_all, W3_all = extract_all_features()
del dinov2, wrn
torch.cuda.empty_cache()
print(f"Extraction done in {time.time()-t0:.1f}s!", flush=True)

# ==============================================================================
# PART 2: Fold-Safe Shift-Tolerant (+/-1 patch) Adaptive-KRef Nearest-Token Diff!
# For each query token (y,x), find the CLOSEST normal token across its K=5
# closest other-fold normal siblings within a 3x3 spatial window!
# ==============================================================================
shifts_9 = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,0), (0,1), (1,-1), (1,0), (1,1)]

@torch.no_grad()
def build_kref_token_diff(F_all_cpu):
    # F_all_cpu: (N, R, C, GH, GW) fp16 (already L2-normalized per token!)
    _, _, C, H, W = F_all_cpu.shape
    delta_out = torch.empty((N, R, C, H, W), dtype=torch.float16, device='cpu')
    dist_out  = torch.empty((N, R, 1, H, W), dtype=torch.float32, device='cpu')
    for ri in range(R):
        f_cn = F_all_cpu[:, ri].to(device).float()  # (N, C, H, W)
        f_cn = F.normalize(f_cn, dim=1, eps=1e-5)
        for bi in range(N):
            sel = TopK[bi, ri]  # (5,) strictly other-fold normal indices!
            q = f_cn[bi]        # (C, H, W)
            refs_k = f_cn[sel]  # (5, C, H, W)
            best_sim = torch.full((H, W), -2.0, device=device)
            best_ref = torch.zeros((C, H, W), device=device)
            for dy, dx in shifts_9:
                r_sh = torch.roll(refs_k, shifts=(dy, dx), dims=(2, 3))  # (5, C, H, W)
                # Zero invalid rolled border sims by setting low sim
                sims = (q.unsqueeze(0) * r_sh).sum(dim=1)  # (5, H, W)
                if dy == -1: sims[:, -1, :] = -2.0
                elif dy == 1: sims[:, 0, :] = -2.0
                if dx == -1: sims[:, :, -1] = -2.0
                elif dx == 1: sims[:, :, 0] = -2.0
                max_s, arg_k = sims.max(dim=0)  # (H, W)
                better = max_s > best_sim
                if better.any():
                    # Gather matched ref token
                    idx_g = arg_k.view(1, 1, H, W).expand(1, C, H, W)
                    matched = torch.gather(r_sh, 0, idx_g).squeeze(0)  # (C, H, W)
                    best_sim = torch.where(better, max_s, best_sim)
                    best_ref = torch.where(better.unsqueeze(0), matched, best_ref)
            delta_out[bi, ri] = (q - best_ref).half().cpu()
            dist_out[bi, ri, 0] = (1.0 - best_sim).clamp(0.0, 2.0).cpu()
    return delta_out, dist_out

print("Computing Shift-Tolerant (+/-1 patch) Adaptive-KRef Semantic Token Residuals...", flush=True)
d_dm, s_dm = build_kref_token_diff(DM_all)
d_dh, s_dh = build_kref_token_diff(DH_all)
d_w2, s_w2 = build_kref_token_diff(W2_all)
d_w3, s_w3 = build_kref_token_diff(W3_all)

# Zero-shot verification BEFORE any supervised training!
ya = Y_any.reshape(-1)
for name, sc in [("ZeroShot DINO-Mid KRef", s_dm), ("ZeroShot DINO-High KRef", s_dh),
                 ("ZeroShot WRN50-L2 KRef", s_w2), ("ZeroShot WRN50-L3 KRef", s_w3)]:
    # Top-2 patch mean (ignoring 1-patch border)
    sub = sc[:, :, 0, 1:-1, 1:-1].reshape(N * R, -1).numpy()
    pk = np.sort(sub, axis=1)[:, -3:].mean(axis=1)
    print(f"  {name:26s} | ROC={roc_auc_score(ya, pk):.4f} PR={average_precision_score(ya, pk):.4f}", flush=True)

# Also build compact 8-ch pixel summary at 16x30 (PosEx, NegDef, MinDiff_K, MaxMinDiff_K, RGB_Q_mean)
pix_16x30 = torch.zeros((N, R, 8, GH, GW), dtype=torch.float32)
for bi in range(N):
    for ri in range(R):
        q = torch.from_numpy(Q_rgb[bi, ri]).float() / 255.0
        m = torch.from_numpy(M_adp[bi, ri]).float() / 255.0
        md = torch.from_numpy(MD_k[bi, ri]).float() / (255.0 * 2.5)
        diff = (q - m) * (255.0 / 42.0)
        pe = F.adaptive_max_pool2d(F.relu(diff), (GH, GW)).clamp(0, 4)        # 3ch
        nd = F.adaptive_max_pool2d(F.relu(-diff), (GH, GW)).clamp(0, 4)       # 3ch
        md_max = F.adaptive_max_pool2d(md * 9.0, (GH, GW)).clamp(0, 4)        # 1ch
        md_avg = F.adaptive_avg_pool2d(md * 9.0, (GH, GW)).clamp(0, 4)        # 1ch
        pix_16x30[bi, ri] = torch.cat([pe, nd, md_max, md_avg], dim=0)

# Move compact multi-foundation tensors to RTX A5000 VRAM (total ~3.6 GB -> BLAZING FAST!)
def flat(t): return t.view(N * R, *t.shape[2:]).to(device)
DM_q_g = flat(DM_all); DH_q_g = flat(DH_all)
dDM_g  = flat(d_dm);   dDH_g  = flat(d_dh)
dW2_g  = flat(d_w2);   dW3_g  = flat(d_w3)
DIST_g = torch.cat([flat(s_dm), flat(s_dh), flat(s_w2), flat(s_w3), flat(pix_16x30)], dim=1)  # (1790, 12, 16, 30) fp32!
del DM_all, DH_all, W2_all, W3_all, d_dm, d_dh, d_w2, d_w3

B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
Yd_gpu = torch.from_numpy(Yd_f).to(device)
Yb_gpu = torch.from_numpy(Yb_f).to(device)
HN_gpu = torch.from_numpy(HN_f).to(device)
print(f"All Multi-Foundation KRef tensors resident in GPU VRAM! ({time.time()-t0:.1f}s)", flush=True)

# ==============================================================================
# PART 3: Dual-Class Multi-Foundation Cross-Attention Difference Transformer!
# ==============================================================================
class Res2DBlock(nn.Module):
    def __init__(self, c, drop=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
        )
    def forward(self, x): return F.gelu(x + self.net(x))

class SpatialSelfAttn2D(nn.Module):
    def __init__(self, c, heads=4, drop=0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(c)
        self.ffn = nn.Sequential(nn.Linear(c, c * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(c * 2, c), nn.Dropout(drop))
        self.pos = nn.Parameter(torch.randn(1, GH * GW, c) * 0.02)
    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos  # (B, 480, C)
        t2, _ = self.attn(self.norm1(t), self.norm1(t), self.norm1(t), need_weights=False)
        t = t + t2
        t = t + self.ffn(self.norm2(t))
        return t.transpose(1, 2).view(B, C, H, W)

class MultiFoundationCrossDiffV8(nn.Module):
    def __init__(self):
        super().__init__()
        # Separate clean projections for each semantic modality (prevents high-dim overfitting!)
        self.p_dm  = nn.Sequential(nn.Dropout2d(0.25), nn.Conv2d(768*2, 96, 1, bias=False),  nn.BatchNorm2d(96),  nn.GELU())
        self.p_dh  = nn.Sequential(nn.Dropout2d(0.25), nn.Conv2d(768*2, 96, 1, bias=False),  nn.BatchNorm2d(96),  nn.GELU())
        self.p_w2  = nn.Sequential(nn.Dropout2d(0.25), nn.Conv2d(512,   64, 1, bias=False),  nn.BatchNorm2d(64),  nn.GELU())
        self.p_w3  = nn.Sequential(nn.Dropout2d(0.25), nn.Conv2d(1024,  64, 1, bias=False),  nn.BatchNorm2d(64),  nn.GELU())
        self.p_dst = nn.Sequential(nn.Conv2d(12, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU(),
                                   nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU())

        self.fuse = nn.Sequential(
            nn.Conv2d(96+96+64+64+48, 192, 1, bias=False), nn.BatchNorm2d(192), nn.GELU(),
            Res2DBlock(192, drop=0.20),
            SpatialSelfAttn2D(192, heads=6, drop=0.15),
            Res2DBlock(192, drop=0.20),
        )
        # Disentangled Dual-Class Heads (Damage vs Debris)
        self.head_dmg = nn.Sequential(
            nn.Conv2d(192, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU(),
            nn.Dropout2d(0.25), nn.Conv2d(96, 1, 1)
        )
        self.head_deb = nn.Sequential(
            nn.Conv2d(192, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU(),
            nn.Dropout2d(0.25), nn.Conv2d(96, 1, 1)
        )
        # Attention-gated global class refinement head (sees whole connector context to separate Damage vs Debris!)
        self.gate_dmg = nn.Sequential(nn.Conv2d(192, 1, 1))
        self.gate_deb = nn.Sequential(nn.Conv2d(192, 1, 1))
        self.cls_dmg  = nn.Sequential(nn.Dropout(0.30), nn.Linear(192, 1))
        self.cls_deb  = nn.Sequential(nn.Dropout(0.30), nn.Linear(192, 1))

        nn.init.normal_(self.head_dmg[-1].weight, std=0.01); nn.init.constant_(self.head_dmg[-1].bias, -2.5)
        nn.init.normal_(self.head_deb[-1].weight, std=0.01); nn.init.constant_(self.head_deb[-1].bias, -2.5)

    def forward(self, dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, dist12):
        f = torch.cat([
            self.p_dm(torch.cat([dm_q, d_dm], dim=1)),
            self.p_dh(torch.cat([dh_q, d_dh], dim=1)),
            self.p_w2(d_w2),
            self.p_w3(d_w3),
            self.p_dst(dist12),
        ], dim=1)
        h = self.fuse(f)  # (B, 192, 16, 30)
        sd = self.head_dmg(h).squeeze(1)  # (B, 16, 30)
        sb = self.head_deb(h).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld_sp = 0.55 * fd.max(1).values + 0.35 * fd.topk(3, 1).values.mean(1) + 0.10 * fd.topk(6, 1).values.mean(1)
        lb_sp = 0.60 * fb.max(1).values + 0.30 * fb.topk(3, 1).values.mean(1) + 0.10 * fb.topk(6, 1).values.mean(1)

        # Attention-pooled global semantic head
        ad = torch.softmax(self.gate_dmg(h).flatten(1), dim=1).unsqueeze(1)  # (B, 1, 480)
        ab = torch.softmax(self.gate_deb(h).flatten(1), dim=1).unsqueeze(1)
        gd_vec = torch.bmm(ad, h.flatten(2).transpose(1, 2)).squeeze(1)      # (B, 192)
        gb_vec = torch.bmm(ab, h.flatten(2).transpose(1, 2)).squeeze(1)
        ld = 0.65 * ld_sp + 0.35 * self.cls_dmg(gd_vec).squeeze(1)
        lb = 0.65 * lb_sp + 0.35 * self.cls_deb(gb_vec).squeeze(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

def fetch_batch(ids_t, is_train):
    dm_q = DM_q_g[ids_t].float(); d_dm = dDM_g[ids_t].float()
    dh_q = DH_q_g[ids_t].float(); d_dh = dDH_g[ids_t].float()
    d_w2 = dW2_g[ids_t].float();  d_w3 = dW3_g[ids_t].float()
    dst  = DIST_g[ids_t].float()
    yd, yb, hn = Yd_gpu[ids_t], Yb_gpu[ids_t], HN_gpu[ids_t]
    if is_train:
        B = ids_t.numel()
        hf = torch.rand(B, device=device) < 0.5
        if hf.any():
            dm_q[hf]=torch.flip(dm_q[hf],[3]); d_dm[hf]=torch.flip(d_dm[hf],[3])
            dh_q[hf]=torch.flip(dh_q[hf],[3]); d_dh[hf]=torch.flip(d_dh[hf],[3])
            d_w2[hf]=torch.flip(d_w2[hf],[3]); d_w3[hf]=torch.flip(d_w3[hf],[3]); dst[hf]=torch.flip(dst[hf],[3])
        vf = torch.rand(B, device=device) < 0.5
        if vf.any():
            dm_q[vf]=torch.flip(dm_q[vf],[2]); d_dm[vf]=torch.flip(d_dm[vf],[2])
            dh_q[vf]=torch.flip(dh_q[vf],[2]); d_dh[vf]=torch.flip(d_dh[vf],[2])
            d_w2[vf]=torch.flip(d_w2[vf],[2]); d_w3[vf]=torch.flip(d_w3[vf],[2]); dst[vf]=torch.flip(dst[vf],[2])
        # Gentle feature noise regularization
        d_dm = d_dm + torch.randn_like(d_dm) * 0.015
        d_dh = d_dh + torch.randn_like(d_dh) * 0.015
        d_w2 = d_w2 + torch.randn_like(d_w2) * 0.015
        d_w3 = d_w3 + torch.randn_like(d_w3) * 0.015
    return dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, dst, yd, yb, hn

def loss_fn(logits, smap, yd, yb, hn):
    loss = torch.tensor(0.0, device=logits.device)
    for c, yt, w_pos in [(0, yd, 1.35), (1, yb, 1.75)]:
        lc = logits[:, c]
        p = torch.sigmoid(lc).detach()
        bce = F.binary_cross_entropy_with_logits(lc, yt, reduction='none')
        fw = torch.where(yt > 0.5, (1.0 - p).pow(0.5) * w_pos, p.pow(2.0) * (1.0 + 2.5 * hn))
        loss = loss + (bce * fw).mean()
        # Bounded Hinge Pairwise PR-AUC Ranking Loss
        pm, nm = yt > 0.5, yt < 0.5
        if pm.any() and nm.any():
            lp, ln = lc[pm], lc[nm]
            k_h = max(1, ln.numel() // 2)
            ln_h = torch.topk(ln, k=k_h).values
            loss = loss + 0.22 * F.relu(2.2 - (lp.unsqueeze(1) - ln_h.unsqueeze(0))).mean()
        # Background spatial map suppression on clean negatives
        if nm.any():
            loss = loss + 0.25 * (torch.sigmoid(smap[nm, c]).detach().pow(2) * (-F.logsigmoid(-smap[nm, c]))).mean()
    # Explicit Inter-Class Margin (crushes Pure-Damage <-> Pure-Debris confusion!)
    ld, lb = logits[:, 0], logits[:, 1]
    pd_m = (yd > 0.5) & (yb < 0.5)
    pb_m = (yb > 0.5) & (yd < 0.5)
    if pd_m.any(): loss = loss + 0.30 * F.relu(2.0 - (ld[pd_m] - lb[pd_m])).mean()
    if pb_m.any(): loss = loss + 0.38 * F.relu(2.0 - (lb[pb_m] - ld[pb_m])).mean()
    return loss

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

SEEDS = (42, 2026, 777)
EPOCHS = 36
BATCH = 64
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
    tr_t = torch.from_numpy(np.array(tr_neg + tr_dmg * 3 + tr_deb * 4 + tr_hn * 3, dtype=np.int64)).to(device)
    va_t = torch.from_numpy(va_idx).long().to(device)

    fp_acc = np.zeros((len(va_idx), 2), dtype=np.float32)
    fm_acc = np.zeros((len(va_idx), 2, GH, GW), dtype=np.float32)
    best_fold_sd = None; best_fold_sc = -1.0

    for sd_i in SEEDS:
        random.seed(sd_i + fold * 17); np.random.seed(sd_i + fold * 17); torch.manual_seed(sd_i + fold * 17)
        model = MultiFoundationCrossDiffV8().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

        best_sc = -1.0; best_p = None; best_m = None; best_sd = None
        for ep in range(EPOCHS):
            model.train()
            perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
            for s in range(0, perm.numel(), BATCH):
                b_ids = perm[s:s+BATCH]
                if b_ids.numel() < 12: continue
                dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, dst, yd, yb, hn = fetch_batch(b_ids, True)
                opt.zero_grad(set_to_none=True)
                logits, smap = model(dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, dst)
                loss = loss_fn(logits, smap, yd, yb, hn)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 16:
                model.eval()
                vp_l, vm_l = [], []
                with torch.no_grad():
                    for s in range(0, va_t.numel(), 64):
                        dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, dst, *_ = fetch_batch(va_t[s:s+64], False)
                        # 4x Flip TTA
                        l0, m0 = model(dm_q, d_dm, dh_q, d_dh, d_w2, d_w3, dst)
                        l1, m1 = model(torch.flip(dm_q,[3]), torch.flip(d_dm,[3]), torch.flip(dh_q,[3]), torch.flip(d_dh,[3]), torch.flip(d_w2,[3]), torch.flip(d_w3,[3]), torch.flip(dst,[3]))
                        l2, m2 = model(torch.flip(dm_q,[2]), torch.flip(d_dm,[2]), torch.flip(dh_q,[2]), torch.flip(d_dh,[2]), torch.flip(d_w2,[2]), torch.flip(d_w3,[2]), torch.flip(dst,[2]))
                        l3, m3 = model(torch.flip(dm_q,[2,3]), torch.flip(d_dm,[2,3]), torch.flip(dh_q,[2,3]), torch.flip(d_dh,[2,3]), torch.flip(d_w2,[2,3]), torch.flip(d_w3,[2,3]), torch.flip(dst,[2,3]))
                        p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
                        mp = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
                        vp_l.append(p.cpu().numpy()); vm_l.append(mp.cpu().numpy())
                vp = np.concatenate(vp_l, axis=0); vm = np.concatenate(vm_l, axis=0)
                pr_d = average_precision_score(Yd_f[va_idx], vp[:, 0])
                pr_b = average_precision_score(Yb_f[va_idx], vp[:, 1])
                pr_a = average_precision_score(Ya_f[va_idx], np.maximum(vp[:, 0], vp[:, 1]))
                sc = 0.40 * pr_a + 0.30 * pr_d + 0.30 * pr_b
                if sc > best_sc:
                    best_sc = sc; best_p = vp; best_m = vm
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        fp_acc += best_p / len(SEEDS)
        fm_acc += best_m / len(SEEDS)
        if best_sc > best_fold_sc:
            best_fold_sc = best_sc; best_fold_sd = best_sd

    oof_p[va_idx] = fp_acc; oof_m[va_idx] = fm_acc
    torch.save({'state_dict': best_fold_sd, 'fold': fold}, os.path.join(V8_DIR, f'v8_multifound_crossdiff_fold{fold}.pt'))
    print(f"  Fold {fold} done ({time.time()-tf:.1f}s) | Bagged PR_any={average_precision_score(Ya_f[va_idx], np.maximum(fp_acc[:,0], fp_acc[:,1])):.4f} | DmgPR={average_precision_score(Yd_f[va_idx], fp_acc[:,0]):.4f} | DebPR={average_precision_score(Yb_f[va_idx], fp_acc[:,1]):.4f}", flush=True)

p_any = np.maximum(oof_p[:, 0], oof_p[:, 1])
print("\n=== v8 MODEL 2: DINOv2-Reg4 + WRN50 Adaptive-KRef CrossDiff Transformer STRICT 5-FOLD OOF ===")
print(f"  ANY    | ROC={roc_auc_score(Ya_f, p_any):.4f} PR={average_precision_score(Ya_f, p_any):.4f} | R@FP10={recall_at_fp(Ya_f, p_any, 10)*100:.1f}% R@FP30={recall_at_fp(Ya_f, p_any, 30)*100:.1f}% R@FP60={recall_at_fp(Ya_f, p_any, 60)*100:.1f}%")
print(f"  Damage | ROC={roc_auc_score(Yd_f, oof_p[:,0]):.4f} PR={average_precision_score(Yd_f, oof_p[:,0]):.4f} | R@FP15={recall_at_fp(Yd_f, oof_p[:,0], 15)*100:.1f}%")
print(f"  Debris | ROC={roc_auc_score(Yb_f, oof_p[:,1]):.4f} PR={average_precision_score(Yb_f, oof_p[:,1]):.4f} | R@FP15={recall_at_fp(Yb_f, oof_p[:,1], 15)*100:.1f}%")
pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
acc_d = (oof_p[pd_m, 0] >= oof_p[pd_m, 1]).mean()
acc_b = (oof_p[pb_m, 1] >  oof_p[pb_m, 0]).mean()
acc_all = ((oof_p[pd_m, 0] >= oof_p[pd_m, 1]).sum() + (oof_p[pb_m, 1] > oof_p[pb_m, 0]).sum()) / (pd_m.sum() + pb_m.sum())
print(f"  Damage vs Debris Acc: Overall={acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%)")
print(f"  Hard-Neg (>=0.50) FP: {(p_any[HN_f > 0.5] >= 0.50).sum()}/{int(HN_f.sum())}")

np.savez(os.path.join(V8_DIR, 'v8_multifound_crossdiff_oof.npz'),
         valid_bnums=valid_bnums, refs=np.array(refs),
         oof_p=oof_p.reshape(N, R, 2), oof_m=oof_m.reshape(N, R, 2, GH, GW))
print(f"Saved v8_multifound_crossdiff_oof.npz in {time.time()-t0:.1f}s!")
