import os, json, math, time, random, copy
import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=== v7 STEP 1: FullRes-CenterNet-FPN-v7 (Native 224x420 -> Stride-4 56x105 Box-Level Detector + HighPass Rot180 Shadow Invariance + Sobel Corner Edge) on {torch.cuda.get_device_name(0)} ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V5_DIR = os.path.join(BASE, 'improved_model_v5')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V7_DIR = os.path.join(BASE, 'improved_model_v7')
os.makedirs(V7_DIR, exist_ok=True)

al = np.load(os.path.join(V2_DIR, 'cn_crops_aligned_1790.npz'))
gd = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
m5 = np.load(os.path.join(V5_DIR, 'v5_step1_musc_priors.npz'))

valid_bnums = gd['valid_bnums']       # (179,)
refs = list(gd['refs'])               # 10
crops = al['crops']                   # (179, 10, 230, 430, 3) uint8 BGR
clean_meds_v6 = gd['clean_meds_v6']   # (10, 230, 430, 3) uint8 BGR — ultra-sharp 150-board clean median!
rot_meds_v6   = gd['rot_meds_v6']     # (10, 230, 430, 3) uint8 BGR
rot_set = set(int(i) for i in al['rot_indices'])

Y_dmg = gd['Y_dmg'].astype(np.float32)
Y_deb = gd['Y_deb'].astype(np.float32)
Y_any = gd['Y_any'].astype(np.float32)
HARD_NEG = gd['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
H_F, W_F = 224, 420   # FULL NATIVE RESOLUTION [3:227, 5:425] — ZERO corner cropping!
MAP_H, MAP_W = 56, 105  # Exact Stride-4 CenterNet Heatmap! (4px per cell!)
B_flat = np.repeat(valid_bnums, R)
RI_flat = np.tile(np.arange(R, dtype=np.int32), N)
Yd_f = Y_dmg.reshape(-1); Yb_f = Y_deb.reshape(-1); Ya_f = Y_any.reshape(-1); HN_f = HARD_NEG.reshape(-1)

# Build FULL-RES 224x420 gain-matched pairs using the SHARP 150-board clean_meds_v6 for ALL boards
# (including 180-rotated boards! High-pass illumination removal cancels directional shadow cleanly,
# eliminating the noisy 3-board rot_meds bottleneck that hurt 047 CN8!)
Q_u8 = np.zeros((N * R, 3, H_F, W_F), dtype=np.uint8)
M_u8 = np.zeros((N * R, 3, H_F, W_F), dtype=np.uint8)
MAD_f32 = np.zeros((R, 1, H_F, W_F), dtype=np.float32)

norm_bis = [i for i in range(N) if i not in rot_set]
for ri in range(R):
    m_c = clean_meds_v6[ri, 3:227, 5:425].astype(np.float32)
    clean_bis = [bi for bi in norm_bis if Y_any[bi, ri] < 0.5]
    diff = np.abs(crops[clean_bis, ri, 3:227, 5:425].astype(np.float32) - m_c[None]).mean(axis=3)
    MAD_f32[ri, 0] = np.clip(np.median(diff, axis=0) * 1.4826, 6.0, 38.0) / 255.0

idx = 0
for bi in range(N):
    for ri in range(R):
        q = crops[bi, ri, 3:227, 5:425].astype(np.float32)
        # Always match against the razor-sharp 150-board clean_meds_v6 (even for rotated boards 004/045/046/047!)
        m = clean_meds_v6[ri, 3:227, 5:425].astype(np.float32)
        qg, mg = q.mean(axis=2), m.mean(axis=2)
        vm = (qg > 8) & (qg < 170) & (mg > 8) & (mg < 170)
        gain = float(np.clip(np.median(mg[vm] / np.maximum(qg[vm], 1.0)), 0.65, 1.55)) if vm.sum() > 200 else 1.0
        qn = np.clip(q * gain, 0, 255)
        Q_u8[idx] = qn[:, :, ::-1].astype(np.uint8).transpose(2, 0, 1)
        M_u8[idx] = m[:, :, ::-1].astype(np.uint8).transpose(2, 0, 1)
        idx += 1

# Exact POS coordinates in 224x420 space for fold-safe CutPaste + CenterNet Gaussian targets!
pos_xy_map = m5['pos_xy_map']  # already in 224x420!
POS_224 = np.full((N * R, 2), -1.0, dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        fi = bi * R + ri
        if Y_any[bi, ri] < 0.5: continue
        px, py = pos_xy_map[bi, ri]
        if 8 <= px <= W_F - 9 and 8 <= py <= H_F - 9:
            POS_224[fi] = [float(px), float(py)]
        else:
            # Auto-localize peak residual for newly user-added sites (038 CN8, 042 CN8, 047 CN8, etc.)
            dm = np.abs(Q_u8[fi].astype(np.float32) - M_u8[fi].astype(np.float32)).mean(axis=0) / (MAD_f32[ri, 0] * 255.0)
            dm = cv2.GaussianBlur(dm, (7, 7), 1.8)
            sub = dm[12:H_F-12, 12:W_F-12]
            py_a, px_a = np.unravel_index(np.argmax(sub), sub.shape)
            POS_224[fi] = [float(px_a + 12), float(py_a + 12)]

print(f"Prepared full-res 224x420 pairs in {time.time()-t0:.1f}s -> moving 100% to RTX A5000 VRAM!")
Q_gpu   = torch.from_numpy(Q_u8).to(device)
M_gpu   = torch.from_numpy(M_u8).to(device)
MAD_gpu = torch.from_numpy(MAD_f32).to(device)
RI_gpu  = torch.from_numpy(RI_flat).long().to(device)
Yd_gpu  = torch.from_numpy(Yd_f).to(device)
Yb_gpu  = torch.from_numpy(Yb_f).to(device)
HN_gpu  = torch.from_numpy(HN_f).to(device)

# Fixed GPU Sobel & High-Pass kernels (zero CPU overhead!)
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

def compute_17ch_gpu(q, m, mad):
    """Build 17-channel native 224x420 tensor on GPU:
    [Q(3), M(3), PosExcess(3), NegDeficit(3), HighPassDiff(3), SobelEdgeDiff(1), |Q-M|/MAD(1)]"""
    diff = (q - m) * (255.0 / 42.0)
    pos_ex  = torch.clamp(F.relu(diff), 0.0, 4.0)
    neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
    # Illumination-invariant High-Pass Difference (separable 1x25 + 25x1 avg_pool -> 100% mathematically identical, 10x faster!)
    q_hp = q - F.avg_pool2d(F.avg_pool2d(q, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = m - F.avg_pool2d(F.avg_pool2d(m, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = torch.clamp((q_hp - m_hp) * 6.0, -3.5, 3.5)
    # Sobel edge magnitude difference (highlights dark-on-black corner chips & broken plastic walls!)
    qg = q.mean(dim=1, keepdim=True); mg = m.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, SOBEL_X, padding=1)**2 + F.conv2d(qg, SOBEL_Y, padding=1)**2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, SOBEL_X, padding=1)**2 + F.conv2d(mg, SOBEL_Y, padding=1)**2 + 1e-6)
    ed_diff = torch.clamp(torch.abs(q_ed - m_ed) * 5.0, 0.0, 4.0)
    zdiff = torch.clamp(torch.abs(q - m).mean(dim=1, keepdim=True) / mad / 3.0, 0.0, 4.0)
    return torch.cat([q, m, pos_ex, neg_def, hp_diff, ed_diff, zdiff], dim=1)  # (B, 17, 224, 420)

def make_v7_batch(ids_t, is_train, dmg_bank=None, deb_bank=None):
    q = Q_gpu[ids_t].float() / 255.0
    m = M_gpu[ids_t].float() / 255.0
    mad = MAD_gpu[RI_gpu[ids_t]]
    yd = Yd_gpu[ids_t].clone(); yb = Yb_gpu[ids_t].clone(); hn = HN_gpu[ids_t].clone()
    B = q.shape[0]
    # CenterNet Gaussian target heatmaps ONLY for synthetic micro-defects (exact pixel coords known!)
    hm_gt = torch.zeros((B, 2, MAP_H, MAP_W), device=device, dtype=torch.float32)
    has_hm = torch.zeros((B, 2), device=device, dtype=torch.float32)

    if is_train:
        # 1) Micro-Corner / Inner-Lip / Debris Box-Level Synthesis on clean samples (30%!)
        clean_ids = torch.where((yd < 0.5) & (yb < 0.5) & (hn < 0.5) & (torch.rand(B, device=device) < 0.30))[0]
        for j in clean_ids.tolist():
            if random.random() < 0.62:
                # SYNTHESIZE DAMAGE (specifically emphasizing TINY 5-14px corner chips & inner-wall melts!)
                mode = random.random()
                if mode < 0.42 and dmg_bank is not None and dmg_bank.shape[0] > 0:
                    dp = dmg_bank[random.randint(0, dmg_bank.shape[0] - 1)]
                    if random.random() < 0.5: dp = torch.flip(dp, [2])
                    if random.random() < 0.5: dp = torch.flip(dp, [1])
                    ty = random.randint(24, H_F - 24 - PH); tx = random.randint(24, W_F - 24 - PW)
                    q[j, :, ty:ty+PH, tx:tx+PW] = torch.clamp(q[j, :, ty:ty+PH, tx:tx+PW] + dp * ALPHA_P[0] * random.uniform(0.75, 1.25), 0.0, 1.0)
                    cx, cy = tx + PW / 2.0, ty + PH / 2.0
                elif mode < 0.78:
                    # MICRO CORNER CHIP / OUTER-WALL NOTCH (exact 042 CN8 / 038 CN8 / 047 CN8 failure mode!)
                    # Place specifically along the 4 connector walls or corners!
                    wall = random.randint(0, 3)
                    if wall == 0:   cy, cx = random.uniform(55, 85), random.uniform(45, 375)    # top housing wall / pin lip
                    elif wall == 1: cy, cx = random.uniform(135, 168), random.uniform(45, 375)  # bottom housing wall / pin lip
                    elif wall == 2: cy, cx = random.uniform(60, 162), random.uniform(35, 85)    # left outer corner / wall
                    else:           cy, cx = random.uniform(60, 162), random.uniform(335, 385)  # right outer corner / wall
                    ry = random.uniform(4.5, 11.0); rx = random.uniform(5.0, 13.0)
                    d2 = ((yy_f - cy)/ry)**2 + ((xx_f - cx)/rx)**2
                    core = torch.clamp(1.0 - d2, 0.0, 1.0)
                    # Subtle dark dent + local specular scuff or edge fracture
                    q[j] = torch.clamp(q[j] * (1.0 - random.uniform(0.32, 0.65) * core[None]), 0.0, 1.0)
                    rim = torch.exp(-((torch.sqrt(torch.clamp(d2, min=1e-4)) - 0.90)/0.20)**2) * random.uniform(0.06, 0.22)
                    q[j] = torch.clamp(q[j] + rim[None], 0.0, 1.0)
                else:
                    # Inner slot dark melt crater
                    cy = random.uniform(82, 140); cx = random.uniform(75, 345)
                    ry = random.uniform(6.0, 15.0); rx = random.uniform(7.0, 20.0)
                    d2 = ((yy_f - cy)/ry)**2 + ((xx_f - cx)/rx)**2
                    core = torch.clamp(1.0 - d2, 0.0, 1.0)
                    q[j] = torch.clamp(q[j] * (1.0 - random.uniform(0.35, 0.68) * core[None]), 0.0, 1.0)
                    rim = torch.exp(-((torch.sqrt(torch.clamp(d2, min=1e-4)) - 0.85)/0.22)**2) * random.uniform(0.07, 0.22)
                    q[j] = torch.clamp(q[j] + rim[None], 0.0, 1.0)
                yd[j] = 1.0
                # Exact Stride-4 CenterNet Gaussian Target!
                gx, gy = cx / 4.0, cy / 4.0
                hm_gt[j, 0] = torch.exp(-((xx_m - gx)**2 + (yy_m - gy)**2) / (2.0 * 2.2**2))
                has_hm[j, 0] = 1.0
            else:
                # SYNTHESIZE MICRO DEBRIS / CORNER WHITE SPECK (exact 058 CN6 / 145 CN2 / 147 CN1 mode!)
                if deb_bank is not None and deb_bank.shape[0] > 0 and random.random() < 0.50:
                    dp = deb_bank[random.randint(0, deb_bank.shape[0] - 1)]
                    if random.random() < 0.5: dp = torch.flip(dp, [2])
                    if random.random() < 0.5: dp = torch.flip(dp, [1])
                    ty = random.randint(16, H_F - 16 - PH); tx = random.randint(16, W_F - 16 - PW)
                    q[j, :, ty:ty+PH, tx:tx+PW] = torch.clamp(q[j, :, ty:ty+PH, tx:tx+PW] + dp * ALPHA_P[0] * random.uniform(0.75, 1.25), 0.0, 1.0)
                    cx, cy = tx + PW / 2.0, ty + PH / 2.0
                else:
                    cy = random.uniform(22, H_F - 22); cx = random.uniform(22, W_F - 22)
                    rad = random.uniform(2.5, 8.5)
                    blob = torch.exp(-(((yy_f - cy)**2 + (xx_f - cx)**2) / (2.0 * (rad * 0.65)**2)))
                    q[j] = torch.clamp(q[j] + blob[None] * random.uniform(0.35, 0.88), 0.0, 1.0)
                yb[j] = 1.0
                gx, gy = cx / 4.0, cy / 4.0
                hm_gt[j, 1] = torch.exp(-((xx_m - gx)**2 + (yy_m - gy)**2) / (2.0 * 2.0**2))
                has_hm[j, 1] = 1.0

        # 2) Directional Shadow Gradient Augmentation (35% of ALL samples -> teaches 100% 0° vs 180° rotated-board invariance!)
        sh_ids = torch.where(torch.rand(B, device=device) < 0.35)[0]
        if sh_ids.numel() > 0:
            # Smooth linear lighting tilt across Y and X (simulates 180-deg LED shadow reversal!)
            grad_y = (yy_f / H_F - 0.5).view(1, 1, H_F, W_F)
            grad_x = (xx_f / W_F - 0.5).view(1, 1, H_F, W_F)
            sy_s = torch.empty(sh_ids.numel(), 1, 1, 1, device=device).uniform_(-0.22, 0.22)
            sx_s = torch.empty(sh_ids.numel(), 1, 1, 1, device=device).uniform_(-0.16, 0.16)
            q[sh_ids] = torch.clamp(q[sh_ids] * (1.0 + sy_s * grad_y + sx_s * grad_x), 0.0, 1.0)

        # 3) Photometric jitter + 22% Specular Flash Glare on clean samples
        q = torch.clamp(q * torch.empty(B,1,1,1,device=device).uniform_(0.88,1.12) + torch.empty(B,1,1,1,device=device).uniform_(-0.03,0.03), 0.0, 1.0)
        gl_ids = torch.where((yd < 0.5) & (yb < 0.5) & (torch.rand(B, device=device) < 0.22))[0]
        for j in gl_ids.tolist():
            gy, gx = random.uniform(0, H_F-1), random.uniform(0, W_F-1)
            sy, sx = random.uniform(40, 100), random.uniform(75, 190)
            gl = torch.exp(-(((yy_f - gy)/sy)**2 + ((xx_f - gx)/sx)**2)) * random.uniform(0.15, 0.48)
            q[j] = torch.clamp(q[j] + gl[None], 0.0, 1.0)

        # 4) Joint flips & joint roll (including hm_gt!)
        hf = torch.rand(B, device=device) < 0.5
        if hf.any():
            q[hf] = torch.flip(q[hf],[3]); m[hf] = torch.flip(m[hf],[3]); mad[hf] = torch.flip(mad[hf],[3]); hm_gt[hf] = torch.flip(hm_gt[hf],[3])
        vf = torch.rand(B, device=device) < 0.5
        if vf.any():
            q[vf] = torch.flip(q[vf],[2]); m[vf] = torch.flip(m[vf],[2]); mad[vf] = torch.flip(mad[vf],[2]); hm_gt[vf] = torch.flip(hm_gt[vf],[2])
        dx = random.randint(-4, 4); dy = random.randint(-4, 4)
        if dx != 0 or dy != 0:
            q = torch.roll(q, (dy, dx), (2, 3)); m = torch.roll(m, (dy, dx), (2, 3)); mad = torch.roll(mad, (dy, dx), (2, 3))
            hm_gt = torch.roll(hm_gt, (dy // 4, dx // 4), (2, 3))

    x17 = compute_17ch_gpu(q, m, mad)
    return x17, torch.stack([yd, yb], dim=1), hn, hm_gt, has_hm

# ==============================================================================
# Architecture: FullRes-CenterNet-FPN-v7 (224x420 -> Stride-4 56x105 Dual Heatmap!)
# ==============================================================================
class CBAM(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Conv2d(ch, max(8, ch//r), 1), nn.SiLU(inplace=True), nn.Conv2d(max(8, ch//r), ch, 1))
        self.sp = nn.Conv2d(2, 1, 7, padding=3, bias=False)
    def forward(self, x):
        x = x * torch.sigmoid(self.fc(F.adaptive_avg_pool2d(x, 1) + F.adaptive_max_pool2d(x, 1)))
        return x * torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))

class ResCBAM(nn.Module):
    def __init__(self, ci, co, stride=1, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=dilation, dilation=dilation, bias=False); self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, stride=1, padding=1, bias=False); self.b2 = nn.BatchNorm2d(co)
        self.cbam = CBAM(co)
        self.skip = nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride, bias=False), nn.BatchNorm2d(co)) if (stride!=1 or ci!=co) else nn.Identity()
    def forward(self, x):
        return F.silu(self.cbam(self.b2(self.c2(F.silu(self.b1(self.c1(x)))))) + self.skip(x))

class FullResCenterNetFPNV7(nn.Module):
    """Native 224x420 UNet-FPN -> Stride-4 (56x105) CenterNet Box-Level Detector!
    Preserves 4x4 raw-pixel spatial precision for tiny outer-corner chips & inner-wall indents."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(17, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(inplace=True),  # 112x210
            ResCBAM(24, 40, stride=1),
        )
        self.enc1 = ResCBAM(40, 64, stride=2)    # 56x105 (Stride 4!)
        self.enc2 = ResCBAM(64, 96, stride=2)    # 28x53  (Stride 8!)
        self.enc3 = nn.Sequential(ResCBAM(96, 128, stride=2), ResCBAM(128, 128, stride=1, dilation=2))  # 14x27

        # Top-down FPN Skip Decoder back to Stride-4 (56x105)!
        self.lat2 = nn.Conv2d(96, 80, 1, bias=False)
        self.dec2 = ResCBAM(128 + 80, 88, stride=1)  # 28x53
        self.lat1 = nn.Conv2d(64, 64, 1, bias=False)
        self.dec1 = ResCBAM(88 + 64, 80, stride=1)   # 56x105 (Razor-sharp Stride-4!)

        self.head_dmg = nn.Sequential(
            nn.Conv2d(80, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            nn.Dropout2d(0.22),
            nn.Conv2d(48, 1, 1),
        )
        self.head_deb = nn.Sequential(
            nn.Conv2d(80, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            nn.Dropout2d(0.22),
            nn.Conv2d(48, 1, 1),
        )

    def forward(self, x17):
        s0 = self.stem(x17)   # 112x210
        e1 = self.enc1(s0)    # 56x105
        e2 = self.enc2(e1)    # 28x53
        e3 = self.enc3(e2)    # 14x27

        d2 = self.dec2(torch.cat([F.interpolate(e3, size=(28, 53), mode='bilinear', align_corners=False), self.lat2(e2)], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=(MAP_H, MAP_W), mode='bilinear', align_corners=False), self.lat1(e1)], dim=1))

        sd = self.head_dmg(d1).squeeze(1)  # (B, 56, 105)
        sb = self.head_deb(d1).squeeze(1)  # (B, 56, 105)
        fd, fb = sd.flatten(1), sb.flatten(1)
        # Corner-sensitive Stride-4 MIL pooling: Top1 + Top4 + Top12!
        ld = 0.50 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.15 * fd.topk(12, 1).values.mean(1)
        lb = 0.60 * fb.max(1).values + 0.30 * fb.topk(3, 1).values.mean(1) + 0.10 * fb.topk(8, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

def centernet_v7_loss(logits2, smap2, y2, hn, hm_gt, has_hm):
    # Always compute loss in strict float32 using overflow-proof logsigmoid (ZERO NaN possible!)
    logits2 = logits2.float()
    smap2 = smap2.float()
    # 1) Dual-class image MIL loss with Hard-Negative & Cross-Class weights
    yt = y2 * 0.94 + 0.02
    bce2 = F.binary_cross_entropy_with_logits(logits2, yt, reduction='none')
    w = torch.ones_like(bce2)
    w[hn > 0.5, :] = 2.2
    w[(y2[:, 1] > 0.5) & (y2[:, 0] < 0.5), 0] = 1.6
    w[(y2[:, 0] > 0.5) & (y2[:, 1] < 0.5), 1] = 1.4
    loss_cls = (bce2 * w).mean()

    # 2) CornerNet/CenterNet Penalty-Reduced Focal Loss using numerically exact logsigmoid!
    loss_cn = torch.tensor(0.0, device=logits2.device)
    if has_hm.sum() > 0:
        pred_p = torch.sigmoid(smap2)
        log_p  = F.logsigmoid(smap2)
        log_1p = F.logsigmoid(-smap2)
        pos_w = (hm_gt >= 0.75).float()
        neg_w = ((1.0 - hm_gt) ** 4) * (1.0 - pos_w)
        pos_l = -((1.0 - pred_p) ** 2) * log_p * pos_w
        neg_l = -(pred_p ** 2) * log_1p * neg_w
        mask_s = has_hm.view(-1, 2, 1, 1)
        loss_cn = ((pos_l + 0.25 * neg_l) * mask_s).sum() / (pos_w.sum() + 10.0)

    # 3) Clean negative top-12 hard pixel suppression (keeps 56x105 maps super clean!)
    clean_m = (y2[:, 0] < 0.5) & (y2[:, 1] < 0.5)
    loss_hnm = torch.tensor(0.0, device=logits2.device)
    if clean_m.any():
        top12 = smap2[clean_m].flatten(2).topk(12, dim=2).values
        loss_hnm = F.binary_cross_entropy_with_logits(top12, torch.zeros_like(top12))

    return loss_cls + 0.22 * loss_cn + 0.14 * loss_hnm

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

oof_p = np.zeros((N * R, 2), dtype=np.float32)
oof_m = np.zeros((N * R, 2, MAP_H, MAP_W), dtype=np.float32)

SEEDS = (42, 2026)  # 2-seed bagged per fold with fast separable high-pass!
EPOCHS = 28
BATCH  = 64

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

    dmg_l, deb_l = [], []
    for fi in tr_idx:
        if POS_224[fi, 0] < 0: continue
        cx, cy = int(round(POS_224[fi, 0])), int(round(POS_224[fi, 1]))
        x1 = max(0, min(W_F - PW, cx - PW // 2)); y1 = max(0, min(H_F - PH, cy - PH // 2))
        dp = (Q_gpu[fi, :, y1:y1+PH, x1:x1+PW].float() - M_gpu[fi, :, y1:y1+PH, x1:x1+PW].float()) / 255.0
        if Yd_f[fi] > 0.5 and Yb_f[fi] < 0.5: dmg_l.append(dp)
        elif Yb_f[fi] > 0.5 and Yd_f[fi] < 0.5: deb_l.append(dp)
    dmg_bank = torch.stack(dmg_l, 0) if dmg_l else None
    deb_bank = torch.stack(deb_l, 0) if deb_l else None

    fp_s, fm_s = [], []
    for s_idx, seed in enumerate(SEEDS):
        random.seed(seed + fold * 23); np.random.seed(seed + fold * 23); torch.manual_seed(seed + fold * 23); torch.cuda.manual_seed_all(seed + fold * 23)
        model = FullResCenterNetFPNV7().to(device)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=1.3e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=2e-5)

        for ep in range(EPOCHS):
            model.train()
            perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
            for s in range(0, perm.numel() - BATCH + 1, BATCH):
                x17, y2, hn, hmg, hhm = make_v7_batch(perm[s:s+BATCH], True, dmg_bank, deb_bank)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    l2, sm2 = model(x17)
                loss = centernet_v7_loss(l2, sm2, y2, hn, hmg, hhm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
                opt.step()
            sched.step()
            d_ema = 0.86 if ep >= 8 else 0.5
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()): pe.data.mul_(d_ema).add_(pm.data, alpha=1.0 - d_ema)
                for be, bm in zip(ema.buffers(), model.buffers()): be.data.copy_(bm.data)

        ema.eval(); vp_l, vm_l = [], []
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for s in range(0, va_t.numel(), 48):
                x17, _, _, _, _ = make_v7_batch(va_t[s:s+48], False)
                l0, m0 = ema(x17)
                l1, m1 = ema(torch.flip(x17, [3]))
                l2, m2 = ema(torch.flip(x17, [2]))
                l3, m3 = ema(torch.flip(x17, [2, 3]))
                p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
                m = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
                vp_l.append(p.float().cpu().numpy()); vm_l.append(m.float().cpu().numpy())
        fp_s.append(np.concatenate(vp_l, 0)); fm_s.append(np.concatenate(vm_l, 0))
        if s_idx == 0:
            torch.save({'fold': fold, 'state_dict': ema.state_dict(), 'arch': 'FullResCenterNetFPNV7', 'input_hw': [H_F, W_F], 'map_hw': [MAP_H, MAP_W]},
                       os.path.join(V7_DIR, f'fullres_centernet_v7_fold{fold}.pt'))

    vp = np.mean(fp_s, axis=0); vm = np.mean(fm_s, axis=0)
    oof_p[va_idx] = vp; oof_m[va_idx] = vm
    p_af = 1.0 - (1.0 - vp[:, 0]) * (1.0 - vp[:, 1])
    print(f"  [v7 CenterNet-56x105] Fold {fold} (2 seeds, {time.time()-tf:.1f}s) | "
          f"ANY ROC={roc_auc_np(Ya_f[va_idx], p_af):.4f} PR={pr_auc_np(Ya_f[va_idx], p_af):.4f} | "
          f"DMG ROC={roc_auc_np(Yd_f[va_idx], vp[:,0]):.4f} PR={pr_auc_np(Yd_f[va_idx], vp[:,0]):.4f} | "
          f"DEB ROC={roc_auc_np(Yb_f[va_idx], vp[:,1]):.4f} PR={pr_auc_np(Yb_f[va_idx], vp[:,1]):.4f}")

p_any = 1.0 - (1.0 - oof_p[:, 0]) * (1.0 - oof_p[:, 1])
print("\n=====================================================================================================")
print(" v7 STEP 1 RESULT: FullRes-CenterNet-FPN-v7 (Native 224x420 -> Stride-4 56x105, STRICT 5-FOLD OOF)")
print("=====================================================================================================")
print(f"  ANY-DEFECT  | ROC={roc_auc_np(Ya_f, p_any):.4f} | PR={pr_auc_np(Ya_f, p_any):.4f} | R@15={recall_at_fp(Ya_f, p_any, 15):.3f} | R@30={recall_at_fp(Ya_f, p_any, 30):.3f} | R@60={recall_at_fp(Ya_f, p_any, 60):.3f}")
print(f"  DAMAGE(损伤)| ROC={roc_auc_np(Yd_f, oof_p[:,0]):.4f} | PR={pr_auc_np(Yd_f, oof_p[:,0]):.4f} | R@15={recall_at_fp(Yd_f, oof_p[:,0], 15):.3f} | R@30={recall_at_fp(Yd_f, oof_p[:,0], 30):.3f}")
print(f"  DEBRIS(异物)| ROC={roc_auc_np(Yb_f, oof_p[:,1]):.4f} | PR={pr_auc_np(Yb_f, oof_p[:,1]):.4f} | R@15={recall_at_fp(Yb_f, oof_p[:,1], 15):.3f} | R@30={recall_at_fp(Yb_f, oof_p[:,1], 30):.3f}")

# Check specifically the 8 extreme micro-corner / rotated-board cases!
b2i = {int(b): i for i, b in enumerate(valid_bnums)}; r2i = {r: i for i, r in enumerate(refs)}
p2d = oof_p.reshape(N, R, 2)
print("\n=== v7 SINGLE MODEL CHECK ON EXTREME MICRO-CORNER & ROTATED-BOARD CASES (STRICT OOF!) ===")
for bn, rf in [(38,'CN8'),(42,'CN8'),(47,'CN8'),(58,'CN6'),(127,'CN8'),(147,'CN8'),(145,'CN2'),(147,'CN1'),(9,'CN8'),(12,'CN8'),(30,'CN8'),(31,'CN8'),(34,'CN8')]:
    bi, ri = b2i[bn], r2i[rf]
    print(f"  B{bn:03d} {rf:4s}: v7_dmg={p2d[bi,ri,0]:.3f} | v7_deb={p2d[bi,ri,1]:.3f}")

np.savez_compressed(
    os.path.join(V7_DIR, 'fullres_centernet_v7_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    oof_p=p2d, oof_m=oof_m.reshape(N, R, 2, MAP_H, MAP_W),
)
print(f"v7 Step 1 TOTAL elapsed: {time.time()-t0:.1f}s!")
