import os, json, math, time, random, copy
import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
random.seed(801); np.random.seed(801); torch.manual_seed(801); torch.cuda.manual_seed_all(801)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"=== v8 STEP 2: Siamese-ConvNeXt-Small Dual-Class Change-FPN + Adaptive-KRef + Rank & Margin Loss on {torch.cuda.get_device_name(0)} ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V5_DIR = os.path.join(BASE, 'improved_model_v5')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V8_DIR = os.path.join(BASE, 'improved_model_v8')
CKPT_DIR = '/home/gongwl/.cache/torch/hub/checkpoints'
os.makedirs(V8_DIR, exist_ok=True)

gd = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
m5 = np.load(os.path.join(V5_DIR, 'v5_step1_musc_priors.npz'))
kr = np.load(os.path.join(V8_DIR, 'v8_adaptive_kref_224x420.npz'))

valid_bnums = gd['valid_bnums']   # (179,)
refs = list(gd['refs'])
Y_dmg = gd['Y_dmg'].astype(np.float32)
Y_deb = gd['Y_deb'].astype(np.float32)
Y_any = gd['Y_any'].astype(np.float32)
HN    = gd['HARD_NEG'].astype(np.float32)
N, R = Y_any.shape
H_F, W_F = 224, 420
MAP_H, MAP_W = 56, 105

B_flat  = np.repeat(valid_bnums, R)
RI_flat = np.tile(np.arange(R, dtype=np.int32), N)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)

# Move full-res Adaptive-KRef tensors to GPU VRAM (~1.2 GB total, plenty of room on 25 GB A5000!)
Q_gpu   = torch.from_numpy(kr['Q_rgb'].reshape(N * R, 3, H_F, W_F)).to(device)
M_gpu   = torch.from_numpy(kr['M_adapt'].reshape(N * R, 3, H_F, W_F)).to(device)
MD_gpu  = torch.from_numpy(kr['MinDiff_K'].reshape(N * R, 1, H_F, W_F)).to(device)
MAD_gpu = torch.from_numpy(kr['MAD_adapt']).to(device)  # (10, 1, 224, 420)
RI_gpu  = torch.from_numpy(RI_flat).long().to(device)
Yd_gpu  = torch.from_numpy(Yd_f).to(device)
Yb_gpu  = torch.from_numpy(Yb_f).to(device)
HN_gpu  = torch.from_numpy(HN_f).to(device)

# Exact POS coordinates in 224x420 space for fold-safe CutPaste
pos_xy_map = m5['pos_xy_map']
POS_224 = np.full((N * R, 2), -1.0, dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        fi = bi * R + ri
        if Y_any[bi, ri] < 0.5: continue
        px, py = pos_xy_map[bi, ri]
        if 8 <= px <= W_F - 9 and 8 <= py <= H_F - 9:
            POS_224[fi] = [float(px), float(py)]
        else:
            dm = kr['MinDiff_K'][bi, ri, 0].astype(np.float32)
            dm = cv2.GaussianBlur(dm, (7, 7), 1.8)[12:H_F-12, 12:W_F-12]
            py_a, px_a = np.unravel_index(np.argmax(dm), dm.shape)
            POS_224[fi] = [float(px_a + 12), float(py_a + 12)]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
SOBEL_X = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=device).view(1,1,3,3) / 4.0
SOBEL_Y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=device).view(1,1,3,3) / 4.0

yy_f, xx_f = torch.meshgrid(torch.arange(H_F, device=device, dtype=torch.float32),
                            torch.arange(W_F, device=device, dtype=torch.float32), indexing='ij')
yy_m, xx_m = torch.meshgrid(torch.arange(MAP_H, device=device, dtype=torch.float32),
                            torch.arange(MAP_W, device=device, dtype=torch.float32), indexing='ij')
PH, PW = 36, 44
yy_p, xx_p = torch.meshgrid(torch.arange(PH, device=device, dtype=torch.float32),
                            torch.arange(PW, device=device, dtype=torch.float32), indexing='ij')
ALPHA_P = torch.clamp(1.0 - (((yy_p - PH/2.0)/(PH*0.45))**2 + ((xx_p - PW/2.0)/(PW*0.45))**2), 0.0, 1.0).view(1,1,PH,PW)

def make_batch(ids_t, is_train, dmg_bank=None, deb_bank=None):
    q = Q_gpu[ids_t].float() / 255.0
    m = M_gpu[ids_t].float() / 255.0
    md = MD_gpu[ids_t].float() / (255.0 * 2.5)  # back to [0..1] scale
    mad = MAD_gpu[RI_gpu[ids_t]]
    yd = Yd_gpu[ids_t].clone(); yb = Yb_gpu[ids_t].clone(); hn = HN_gpu[ids_t].clone()
    B = q.shape[0]
    hm_gt = torch.zeros((B, 2, MAP_H, MAP_W), device=device, dtype=torch.float32)
    has_hm = torch.zeros((B, 2), device=device, dtype=torch.float32)

    if is_train:
        clean_ids = torch.where((yd < 0.5) & (yb < 0.5) & (hn < 0.5) & (torch.rand(B, device=device) < 0.28))[0]
        for j in clean_ids.tolist():
            if random.random() < 0.55:
                # Synthetic Damage (real same-fold CutPaste + micro-corner melt/chip)
                if dmg_bank is not None and dmg_bank.shape[0] > 0 and random.random() < 0.55:
                    dp = dmg_bank[random.randint(0, dmg_bank.shape[0] - 1)]
                    if random.random() < 0.5: dp = torch.flip(dp, [2])
                    if random.random() < 0.5: dp = torch.flip(dp, [1])
                    ty = random.randint(24, H_F - 24 - PH); tx = random.randint(24, W_F - 24 - PW)
                    delta = dp * ALPHA_P[0] * random.uniform(0.75, 1.20)
                    q[j, :, ty:ty+PH, tx:tx+PW] = torch.clamp(q[j, :, ty:ty+PH, tx:tx+PW] + delta, 0.0, 1.0)
                    md[j, :, ty:ty+PH, tx:tx+PW] = torch.maximum(md[j, :, ty:ty+PH, tx:tx+PW], delta.abs().mean(dim=0, keepdim=True))
                    cx, cy = tx + PW / 2.0, ty + PH / 2.0
                else:
                    cy = random.choice([random.uniform(30, 68), random.uniform(82, 140), random.uniform(156, 194)])
                    cx = random.uniform(36, 384)
                    ry = random.uniform(4.5, 12.0); rx = random.uniform(5.0, 14.0)
                    d2 = ((yy_f - cy)/ry)**2 + ((xx_f - cx)/rx)**2
                    core = torch.clamp(1.0 - d2, 0.0, 1.0)
                    old = q[j].clone()
                    q[j] = torch.clamp(q[j] * (1.0 - random.uniform(0.35, 0.68) * core[None]), 0.0, 1.0)
                    rim = torch.exp(-((torch.sqrt(torch.clamp(d2, min=1e-4)) - 0.88)/0.22)**2) * random.uniform(0.06, 0.20)
                    q[j] = torch.clamp(q[j] + rim[None], 0.0, 1.0)
                    md[j] = torch.maximum(md[j], (q[j] - old).abs().mean(dim=0, keepdim=True))
                yd[j] = 1.0
                hm_gt[j, 0] = torch.exp(-((xx_m - cx/4.0)**2 + (yy_m - cy/4.0)**2) / (2.0 * 2.2**2))
                has_hm[j, 0] = 1.0
            else:
                # Synthetic Debris (both bright white stain/speck AND dark/gray loose lint/particle so model separates Debris from Damage!)
                if deb_bank is not None and deb_bank.shape[0] > 0 and random.random() < 0.60:
                    dp = deb_bank[random.randint(0, deb_bank.shape[0] - 1)]
                    if random.random() < 0.5: dp = torch.flip(dp, [2])
                    if random.random() < 0.5: dp = torch.flip(dp, [1])
                    ty = random.randint(16, H_F - 16 - PH); tx = random.randint(16, W_F - 16 - PW)
                    delta = dp * ALPHA_P[0] * random.uniform(0.75, 1.25)
                    q[j, :, ty:ty+PH, tx:tx+PW] = torch.clamp(q[j, :, ty:ty+PH, tx:tx+PW] + delta, 0.0, 1.0)
                    md[j, :, ty:ty+PH, tx:tx+PW] = torch.maximum(md[j, :, ty:ty+PH, tx:tx+PW], delta.abs().mean(dim=0, keepdim=True))
                    cx, cy = tx + PW / 2.0, ty + PH / 2.0
                else:
                    cy = random.uniform(22, H_F - 22); cx = random.uniform(22, W_F - 22)
                    rad = random.uniform(2.5, 9.0)
                    blob = torch.exp(-(((yy_f - cy)**2 + (xx_f - cx)**2) / (2.0 * (rad * 0.65)**2)))
                    old = q[j].clone()
                    q[j] = torch.clamp(q[j] + blob[None] * random.uniform(0.32, 0.88), 0.0, 1.0)
                    md[j] = torch.maximum(md[j], (q[j] - old).abs().mean(dim=0, keepdim=True))
                yb[j] = 1.0
                hm_gt[j, 1] = torch.exp(-((xx_m - cx/4.0)**2 + (yy_m - cy/4.0)**2) / (2.0 * 2.0**2))
                has_hm[j, 1] = 1.0

        # Photometric + gentle glare on clean samples
        q = torch.clamp(q * torch.empty(B,1,1,1,device=device).uniform_(0.90,1.10) + torch.empty(B,1,1,1,device=device).uniform_(-0.025,0.025), 0.0, 1.0)
        gl_ids = torch.where((yd < 0.5) & (yb < 0.5) & (torch.rand(B, device=device) < 0.18))[0]
        for j in gl_ids.tolist():
            gy, gx = random.uniform(0, H_F-1), random.uniform(0, W_F-1)
            sy, sx = random.uniform(45, 105), random.uniform(80, 190)
            gl = torch.exp(-(((yy_f - gy)/sy)**2 + ((xx_f - gx)/sx)**2)) * random.uniform(0.12, 0.38)
            q[j] = torch.clamp(q[j] + gl[None], 0.0, 1.0)

        # Joint flips
        hf = torch.rand(B, device=device) < 0.5
        if hf.any():
            q[hf] = torch.flip(q[hf],[3]); m[hf] = torch.flip(m[hf],[3]); md[hf] = torch.flip(md[hf],[3]); mad[hf] = torch.flip(mad[hf],[3]); hm_gt[hf] = torch.flip(hm_gt[hf],[3])
        vf = torch.rand(B, device=device) < 0.5
        if vf.any():
            q[vf] = torch.flip(q[vf],[2]); m[vf] = torch.flip(m[vf],[2]); md[vf] = torch.flip(md[vf],[2]); mad[vf] = torch.flip(mad[vf],[2]); hm_gt[vf] = torch.flip(hm_gt[vf],[2])

    # Build 12-ch high-res pixel difference features (including Shift-Tol MinDiff_K!)
    diff = (q - m) * (255.0 / 42.0)
    pos_ex  = torch.clamp(F.relu(diff), 0.0, 4.0)
    neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
    q_hp = q - F.avg_pool2d(F.avg_pool2d(q, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = m - F.avg_pool2d(F.avg_pool2d(m, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = torch.clamp((q_hp - m_hp) * 6.0, -3.5, 3.5)
    qg = q.mean(dim=1, keepdim=True); mg = m.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, SOBEL_X, padding=1)**2 + F.conv2d(qg, SOBEL_Y, padding=1)**2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, SOBEL_X, padding=1)**2 + F.conv2d(mg, SOBEL_Y, padding=1)**2 + 1e-6)
    ed_diff = torch.clamp(torch.abs(q_ed - m_ed) * 5.0, 0.0, 4.0)
    min_d_n = torch.clamp(md * (255.0 / 28.0), 0.0, 4.0)
    zdiff = torch.clamp(torch.abs(q - m).mean(dim=1, keepdim=True) / mad / 3.0, 0.0, 4.0)
    pix12 = torch.cat([pos_ex, neg_def, hp_diff, ed_diff, min_d_n, zdiff], dim=1)  # (B, 12, 224, 420)

    qn = (q - IMAGENET_MEAN) / IMAGENET_STD
    mn = (m - IMAGENET_MEAN) / IMAGENET_STD
    return qn, mn, pix12, yd, yb, hn, hm_gt, has_hm

# ==============================================================================
# Architecture: Siamese ConvNeXt-Small Dual-Class Change-FPN (Stride-4 56x105!)
# ==============================================================================
class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(0, 3, 1, 2)

class Permute(nn.Module):
    def __init__(self, dims): super().__init__(); self.dims = dims
    def forward(self, x): return x.permute(*self.dims)

class CNBlock(nn.Module):
    def __init__(self, dim, layer_scale=1e-6):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim),
            Permute([0, 2, 3, 1]),
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
            Permute([0, 3, 1, 2]),
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * layer_scale)
    def forward(self, x):
        return x + self.layer_scale * self.block(x)

class ConvNeXtSmallStages012(nn.Module):
    def __init__(self, sd=None):
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, 96, 4, stride=4), LayerNorm2d(96, eps=1e-6)),
            nn.Sequential(*[CNBlock(96) for _ in range(3)]),
            nn.Sequential(LayerNorm2d(96, eps=1e-6), nn.Conv2d(96, 192, 2, stride=2)),
            nn.Sequential(*[CNBlock(192) for _ in range(3)]),
            nn.Sequential(LayerNorm2d(192, eps=1e-6), nn.Conv2d(192, 384, 2, stride=2)),
            nn.Sequential(*[CNBlock(384) for _ in range(6)]),
        )
        if sd is not None:
            own = self.state_dict()
            loaded = 0
            for k, v in own.items():
                if k in sd and sd[k].shape == v.shape:
                    own[k].copy_(sd[k]); loaded += 1
            assert loaded == len(own), f"ConvNeXt mismatch: {loaded}/{len(own)}"

    def forward_pyr(self, x):
        f0 = self.features[1](self.features[0](x))   # 56x105, 96ch
        f1 = self.features[3](self.features[2](f0))  # 28x52, 192ch
        f2 = self.features[5](self.features[4](f1))  # 14x26, 384ch
        return f0, f1, f2

class ConvBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class SiameseConvNeXtDualFPNV8(nn.Module):
    def __init__(self, cn_sd=None):
        super().__init__()
        self.backbone = ConvNeXtSmallStages012(cn_sd)
        # Freeze early stem & stage0 to prevent small-dataset overfitting; fine-tune stage1 + top blocks of stage2!
        for i in (0, 1, 2, 3, 4):
            for p in self.backbone.features[i].parameters():
                p.requires_grad = False
        for b_i in range(3):
            for p in self.backbone.features[5][b_i].parameters():
                p.requires_grad = False

        # High-res pixel + MinDiff_K stem down to Stride-4 (56x105)
        self.pix_stem = nn.Sequential(
            nn.Conv2d(12, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            ConvBlock(64, 64),
        )
        # Multi-scale Change-Interaction projections: [|fq-fr|, fq-fr, 1-cos(fq,fr), fq] -> compact channels
        self.chg2 = nn.Sequential(nn.Conv2d(384*3 + 1, 128, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True), ConvBlock(128, 128))
        self.chg1 = nn.Sequential(nn.Conv2d(192*3 + 1, 96, 1, bias=False),  nn.BatchNorm2d(96),  nn.SiLU(inplace=True), ConvBlock(96, 96))
        self.chg0 = nn.Sequential(nn.Conv2d(96*3 + 1, 64, 1, bias=False),   nn.BatchNorm2d(64),  nn.SiLU(inplace=True))

        # Top-down Change-FPN Decoder -> 56x105
        self.dec1 = ConvBlock(128 + 96, 96)
        self.dec0 = ConvBlock(96 + 64 + 64, 96)

        # Dual-Class Disentangled Heads (Damage vs Debris)
        self.head_dmg = nn.Sequential(
            nn.Conv2d(96, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            nn.Dropout2d(0.25), nn.Conv2d(48, 1, 1)
        )
        self.head_deb = nn.Sequential(
            nn.Conv2d(96, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            nn.Dropout2d(0.25), nn.Conv2d(48, 1, 1)
        )
        nn.init.normal_(self.head_dmg[-1].weight, std=0.01)
        nn.init.constant_(self.head_dmg[-1].bias, -2.5)
        nn.init.normal_(self.head_deb[-1].weight, std=0.01)
        nn.init.constant_(self.head_deb[-1].bias, -2.5)

    @staticmethod
    def change_feat(fq, fr):
        fq32, fr32 = fq.float(), fr.float()
        fq_n = F.normalize(fq32, dim=1, eps=1e-5)
        fr_n = F.normalize(fr32, dim=1, eps=1e-5)
        cos = 1.0 - (fq_n * fr_n).sum(dim=1, keepdim=True)
        diff = fq32 - fr32
        adiff = torch.sqrt(diff * diff + 1e-4)
        return torch.cat([adiff, diff, cos, fq32], dim=1).to(fq.dtype)

    def forward(self, qn, mn, pix12):
        f0q, f1q, f2q = self.backbone.forward_pyr(qn)
        f0r, f1r, f2r = self.backbone.forward_pyr(mn)
        with torch.amp.autocast('cuda', enabled=False):
            f0q, f1q, f2q = f0q.float(), f1q.float(), f2q.float()
            f0r, f1r, f2r = f0r.float(), f1r.float(), f2r.float()
            pix12 = pix12.float()
            c2 = self.chg2(self.change_feat(f2q, f2r))  # 14x26
            c1 = self.chg1(self.change_feat(f1q, f1r))  # 28x52
            c0 = self.chg0(self.change_feat(f0q, f0r))  # 56x105
            p0 = self.pix_stem(pix12)                   # 56x105

            d1 = self.dec1(torch.cat([F.interpolate(c2, size=c1.shape[-2:], mode='bilinear', align_corners=False), c1], dim=1))
            d0 = self.dec0(torch.cat([F.interpolate(d1, size=c0.shape[-2:], mode='bilinear', align_corners=False), c0, p0], dim=1))

            sd = self.head_dmg(d0).squeeze(1)  # (B, 56, 105)
            sb = self.head_deb(d0).squeeze(1)  # (B, 56, 105)
            fd, fb = sd.flatten(1), sb.flatten(1)
            ld = 0.50 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.15 * fd.topk(12, 1).values.mean(1)
            lb = 0.60 * fb.max(1).values + 0.30 * fb.topk(3, 1).values.mean(1) + 0.10 * fb.topk(8, 1).values.mean(1)
            return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

# ==============================================================================
# Triple-Objective SOTA Loss: Asymmetric Focal + Pairwise PR-Rank + Class-Margin!
# ==============================================================================
def v8_sota_loss(logits, smap, yd, yb, hn, hm_gt, has_hm):
    logits = logits.float(); smap = smap.float()
    loss = torch.tensor(0.0, device=logits.device)

    # 1) Asymmetric Focal BCE with 3.5x Hard-Negative weighting
    for c, yt, w_pos in [(0, yd, 1.35), (1, yb, 1.80)]:
        lc = logits[:, c]
        p = torch.sigmoid(lc)
        bce = F.binary_cross_entropy_with_logits(lc, yt, reduction='none')
        focal_w = torch.where(yt > 0.5, (1.0 - p).pow(0.5) * w_pos, p.pow(2.2) * (1.0 + 2.5 * hn))
        loss = loss + (bce * focal_w).mean()

        # 2) Direct Pairwise PR-AUC Ranking Loss (pushes every positive above the top-K hardest negatives in batch!)
        pos_m = yt > 0.5
        neg_m = yt < 0.5
        if pos_m.any() and neg_m.any():
            lp = lc[pos_m]
            ln = lc[neg_m]
            # Focus on top-50% hardest negatives in batch
            k_hard = max(1, ln.numel() // 2)
            ln_hard = torch.topk(ln, k=k_hard).values
            pair_diff = lp.unsqueeze(1) - ln_hard.unsqueeze(0)  # (P, K_hard)
            loss = loss + 0.18 * F.relu(2.0 - pair_diff).mean()

    # 3) Explicit Inter-Class Margin Loss (eliminates Pure-Damage <-> Pure-Debris confusion!)
    ld, lb = logits[:, 0], logits[:, 1]
    pure_dmg = (yd > 0.5) & (yb < 0.5)
    pure_deb = (yb > 0.5) & (yd < 0.5)
    if pure_dmg.any():
        loss = loss + 0.25 * F.relu(1.8 - (ld[pure_dmg] - lb[pure_dmg])).mean()
    if pure_deb.any():
        loss = loss + 0.30 * F.relu(1.8 - (lb[pure_deb] - ld[pure_deb])).mean()

    # 4) CenterNet Gaussian Heatmap Loss on synthetic defects + clean background suppression (100% fp32 logsigmoid!)
    log_p = F.logsigmoid(smap); log_1mp = F.logsigmoid(-smap)
    p_map = torch.sigmoid(smap)
    hm_loss = torch.tensor(0.0, device=logits.device); cnt = 0
    for c, yt in [(0, yd), (1, yb)]:
        m_sup = has_hm[:, c] > 0.5
        if m_sup.any():
            gt = hm_gt[m_sup, c]; pm = p_map[m_sup, c]
            lp_m = log_p[m_sup, c]; l1_m = log_1mp[m_sup, c]
            pos_pix = gt >= 0.70
            l_pos = -((1.0 - pm) ** 2 * lp_m)[pos_pix].mean() if pos_pix.any() else 0.0
            l_neg = -((1.0 - gt) ** 4 * (pm ** 2) * l1_m)[~pos_pix].mean()
            hm_loss = hm_loss + l_pos + l_neg; cnt += 1
        # Suppress heatmap peaks on clean negatives
        m_neg = yt < 0.5
        if m_neg.any():
            l_bg = -((p_map[m_neg, c] ** 2) * log_1mp[m_neg, c]).mean()
            hm_loss = hm_loss + 0.5 * l_bg; cnt += 1
    if cnt > 0:
        loss = loss + 0.30 * hm_loss / cnt
    return loss

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

cn_sd = torch.load(os.path.join(CKPT_DIR, 'convnext_small-0c510722.pth'), map_location='cpu', weights_only=True)
oof_p = np.zeros((N * R, 2), dtype=np.float32)
oof_m = np.zeros((N * R, 2, MAP_H, MAP_W), dtype=np.float32)

EPOCHS = 18
BATCH  = 48

for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    tr_dmg = [int(i) for i in tr_idx if Yd_f[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_f[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_f[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_f[i] < 0.5]
    tr_t = torch.from_numpy(np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 3, dtype=np.int64)).to(device)
    va_t = torch.from_numpy(va_idx).long().to(device)

    # Fold-safe CutPaste banks
    dmg_l, deb_l = [], []
    for fi in tr_idx:
        if Ya_f[fi] < 0.5: continue
        px, py = POS_224[fi]
        if px < 0: continue
        x1 = int(np.clip(round(px - PW/2), 0, W_F - PW))
        y1 = int(np.clip(round(py - PH/2), 0, H_F - PH))
        dp = (Q_gpu[fi, :, y1:y1+PH, x1:x1+PW].float() - M_gpu[fi, :, y1:y1+PH, x1:x1+PW].float()) / 255.0
        if Yd_f[fi] > 0.5 and Yb_f[fi] < 0.5: dmg_l.append(dp)
        elif Yb_f[fi] > 0.5 and Yd_f[fi] < 0.5: deb_l.append(dp)
    dmg_bank = torch.stack(dmg_l, dim=0) if dmg_l else None
    deb_bank = torch.stack(deb_l, dim=0) if deb_l else None

    model = SiameseConvNeXtDualFPNV8(cn_sd).to(device)
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('backbone.')]
    hd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')]
    opt = torch.optim.AdamW([
        {'params': bb_params, 'lr': 5e-5, 'weight_decay': 2e-2},
        {'params': hd_params, 'lr': 5e-4, 'weight_decay': 1.5e-2},
    ])
    def lr_lam(e):
        if e < 2: return (e + 1) / 2.0
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (e - 2) / max(1, EPOCHS - 2)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lam)

    best_score = -1.0; best_sd = None; best_p = None; best_m = None
    for ep in range(EPOCHS):
        model.train()
        perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
        for s in range(0, perm.numel(), BATCH):
            b_ids = perm[s:s+BATCH]
            if b_ids.numel() < 8: continue
            qn, mn, pix12, yd, yb, hn, hm_gt, has_hm = make_batch(b_ids, True, dmg_bank, deb_bank)
            opt.zero_grad(set_to_none=True)
            if True:
                logits, smap = model(qn, mn, pix12)
            loss = v8_sota_loss(logits.clamp(-20.0, 20.0), smap.clamp(-20.0, 20.0), yd, yb, hn, hm_gt, has_hm)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep in (3, 7) or ep >= 10:
            model.eval()
            vp_l, vm_l = [], []
            with torch.no_grad():
                for s in range(0, va_t.numel(), 32):
                    qn, mn, pix12, *_ = make_batch(va_t[s:s+32], False)
                    # 4x Flip TTA
                    l0, m0 = model(qn, mn, pix12)
                    l1, m1 = model(torch.flip(qn,[3]), torch.flip(mn,[3]), torch.flip(pix12,[3]))
                    l2, m2 = model(torch.flip(qn,[2]), torch.flip(mn,[2]), torch.flip(pix12,[2]))
                    l3, m3 = model(torch.flip(qn,[2,3]), torch.flip(mn,[2,3]), torch.flip(pix12,[2,3]))
                    p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
                    mp = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
                    vp_l.append(p.float().cpu().numpy()); vm_l.append(mp.float().cpu().numpy())
            vp = np.nan_to_num(np.concatenate(vp_l, axis=0), nan=0.0); vm = np.nan_to_num(np.concatenate(vm_l, axis=0), nan=0.0)
            pr_d = average_precision_score(Yd_f[va_idx], vp[:, 0])
            pr_b = average_precision_score(Yb_f[va_idx], vp[:, 1])
            pr_a = average_precision_score(Ya_f[va_idx], np.maximum(vp[:, 0], vp[:, 1]))
            sc = 0.40 * pr_a + 0.30 * pr_d + 0.30 * pr_b
            if fold == 0 and ep in (3, 7, 11, 15, EPOCHS - 1):
                print(f"    [F0 ep={ep:2d}] PR_any={pr_a:.4f} PR_dmg={pr_d:.4f} PR_deb={pr_b:.4f} comp={sc:.4f}", flush=True)
            if sc > best_score:
                best_score = sc; best_p = vp; best_m = vm
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    oof_p[va_idx] = best_p; oof_m[va_idx] = best_m
    torch.save({'state_dict': best_sd, 'fold': fold}, os.path.join(V8_DIR, f'v8_siamese_convnext_fold{fold}.pt'))
    print(f"  Fold {fold} done ({time.time()-tf:.1f}s) | Best Composite PR={best_score:.4f} | DmgPR={average_precision_score(Yd_f[va_idx], best_p[:,0]):.4f} DebPR={average_precision_score(Yb_f[va_idx], best_p[:,1]):.4f}", flush=True)

# Full OOF Evaluation
p_any = np.maximum(oof_p[:, 0], oof_p[:, 1])
print("\n=== v8 MODEL 1: Siamese-ConvNeXt-Small-DualFPN-v8 STRICT 5-FOLD OOF ===")
print(f"  ANY    | ROC={roc_auc_score(Ya_f, p_any):.4f} PR={average_precision_score(Ya_f, p_any):.4f} | R@FP10={recall_at_fp(Ya_f, p_any, 10)*100:.1f}% R@FP30={recall_at_fp(Ya_f, p_any, 30)*100:.1f}% R@FP60={recall_at_fp(Ya_f, p_any, 60)*100:.1f}%")
print(f"  Damage | ROC={roc_auc_score(Yd_f, oof_p[:,0]):.4f} PR={average_precision_score(Yd_f, oof_p[:,0]):.4f} | R@FP15={recall_at_fp(Yd_f, oof_p[:,0], 15)*100:.1f}%")
print(f"  Debris | ROC={roc_auc_score(Yb_f, oof_p[:,1]):.4f} PR={average_precision_score(Yb_f, oof_p[:,1]):.4f} | R@FP15={recall_at_fp(Yb_f, oof_p[:,1], 15)*100:.1f}%")
pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
acc_d = (oof_p[pd_m, 0] >= oof_p[pd_m, 1]).mean()
acc_b = (oof_p[pb_m, 1] >  oof_p[pb_m, 0]).mean()
acc_all = ((oof_p[pd_m, 0] >= oof_p[pd_m, 1]).sum() + (oof_p[pb_m, 1] > oof_p[pb_m, 0]).sum()) / (pd_m.sum() + pb_m.sum())
print(f"  Damage vs Debris Acc: Overall={acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%)")
print(f"  Hard-Neg (>=0.50) FP: {(p_any[HN_f > 0.5] >= 0.50).sum()}/{int(HN_f.sum())}")

np.savez(os.path.join(V8_DIR, 'v8_siamese_convnext_oof.npz'),
         valid_bnums=valid_bnums, refs=np.array(refs),
         oof_p=oof_p.reshape(N, R, 2), oof_m=oof_m.reshape(N, R, 2, MAP_H, MAP_W))
print(f"Saved v8_siamese_convnext_oof.npz in {time.time()-t0:.1f}s!")
