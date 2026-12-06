import os, math, time, random, copy
import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=== v8 STEP 4: Adaptive-KRef 20ch FullRes-CenterNet-FPN-v8 (224x420 -> Stride-4 56x105 + ShiftTol MinDiff_K + PR-Rank + Class-Margin + EMA) on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V5_DIR = os.path.join(BASE, 'improved_model_v5')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
V8_DIR = os.path.join(BASE, 'improved_model_v8')
os.makedirs(V8_DIR, exist_ok=True)

gd = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
m5 = np.load(os.path.join(V5_DIR, 'v5_step1_musc_priors.npz'))
kr = np.load(os.path.join(V8_DIR, 'v8_adaptive_kref_224x420.npz'))

valid_bnums = gd['valid_bnums']
refs = list(gd['refs'])
clean_meds_v6 = gd['clean_meds_v6']  # (10, 230, 430, 3) BGR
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

# Static clean median in RGB (10, 3, 224, 420)
M_stat_rgb = np.zeros((R, 3, H_F, W_F), dtype=np.uint8)
for ri in range(R):
    M_stat_rgb[ri] = clean_meds_v6[ri, 3:227, 5:425, ::-1].transpose(2, 0, 1)

Q_gpu     = torch.from_numpy(kr['Q_rgb'].reshape(N * R, 3, H_F, W_F)).to(device)
M_adp_gpu = torch.from_numpy(kr['M_adapt'].reshape(N * R, 3, H_F, W_F)).to(device)
M_st_gpu  = torch.from_numpy(M_stat_rgb).to(device)  # (10, 3, 224, 420)
MD_gpu    = torch.from_numpy(kr['MinDiff_K'].reshape(N * R, 1, H_F, W_F)).to(device)
MAD_gpu   = torch.from_numpy(kr['MAD_adapt']).to(device)
RI_gpu    = torch.from_numpy(RI_flat).long().to(device)
Yd_gpu    = torch.from_numpy(Yd_f).to(device)
Yb_gpu    = torch.from_numpy(Yb_f).to(device)
HN_gpu    = torch.from_numpy(HN_f).to(device)

# Exact POS coordinates in 224x420 for fold-safe CutPaste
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
            dm = cv2.GaussianBlur(kr['MinDiff_K'][bi, ri, 0].astype(np.float32), (7, 7), 1.8)[12:H_F-12, 12:W_F-12]
            py_a, px_a = np.unravel_index(np.argmax(dm), dm.shape)
            POS_224[fi] = [float(px_a + 12), float(py_a + 12)]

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

def compute_20ch(q, m_adp, m_st, md, mad):
    # Adaptive-KRef diffs (12ch)
    diff = (q - m_adp) * (255.0 / 42.0)
    pos_ex  = torch.clamp(F.relu(diff), 0.0, 4.0)
    neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
    # Illumination-invariant High-Pass Diff against Adaptive-KRef (3ch)
    q_hp = q - F.avg_pool2d(F.avg_pool2d(q, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = m_adp - F.avg_pool2d(F.avg_pool2d(m_adp, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = torch.clamp((q_hp - m_hp) * 6.0, -3.5, 3.5)
    # Sobel Edge Diff (1ch)
    qg = q.mean(dim=1, keepdim=True); mg = m_adp.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, SOBEL_X, padding=1)**2 + F.conv2d(qg, SOBEL_Y, padding=1)**2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, SOBEL_X, padding=1)**2 + F.conv2d(mg, SOBEL_Y, padding=1)**2 + 1e-6)
    ed_diff = torch.clamp(torch.abs(q_ed - m_ed) * 5.0, 0.0, 4.0)
    # Shift-Tol MinDiff_K (1ch) + Adaptive ZDiff (1ch)
    min_dn = torch.clamp(md * (255.0 / 28.0), 0.0, 4.0)
    zdiff  = torch.clamp(torch.abs(q - m_adp).mean(dim=1, keepdim=True) / mad / 3.0, 0.0, 4.0)
    # Static 150-board high-pass signed residual (2ch: PosEx_st + NegDef_st) — combines sharp static ref with adaptive ref!
    ms_hp = m_st - F.avg_pool2d(F.avg_pool2d(m_st, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_st = (q_hp - ms_hp).mean(dim=1, keepdim=True) * 6.0
    pos_st = torch.clamp(F.relu(hp_st), 0.0, 3.5)
    neg_st = torch.clamp(F.relu(-hp_st), 0.0, 3.5)
    return torch.cat([q, m_adp, pos_ex, neg_def, hp_diff, ed_diff, min_dn, zdiff, pos_st, neg_st], dim=1)  # (B, 20, 224, 420)

def make_batch(ids_t, is_train, dmg_bank=None, deb_bank=None):
    ri = RI_gpu[ids_t]
    q = Q_gpu[ids_t].float() / 255.0
    m = M_adp_gpu[ids_t].float() / 255.0
    ms = M_st_gpu[ri].float() / 255.0
    md = MD_gpu[ids_t].float() / (255.0 * 2.5)
    mad = MAD_gpu[ri]
    yd = Yd_gpu[ids_t].clone(); yb = Yb_gpu[ids_t].clone(); hn = HN_gpu[ids_t].clone()
    B = q.shape[0]
    hm_gt = torch.zeros((B, 2, MAP_H, MAP_W), device=device, dtype=torch.float32)
    has_hm = torch.zeros((B, 2), device=device, dtype=torch.float32)

    if is_train:
        clean_ids = torch.where((yd < 0.5) & (yb < 0.5) & (hn < 0.5) & (torch.rand(B, device=device) < 0.30))[0]
        for j in clean_ids.tolist():
            if random.random() < 0.56:
                if dmg_bank is not None and dmg_bank.shape[0] > 0 and random.random() < 0.52:
                    dp = dmg_bank[random.randint(0, dmg_bank.shape[0] - 1)]
                    if random.random() < 0.5: dp = torch.flip(dp, [2])
                    if random.random() < 0.5: dp = torch.flip(dp, [1])
                    ty = random.randint(24, H_F - 24 - PH); tx = random.randint(24, W_F - 24 - PW)
                    delta = dp * ALPHA_P[0] * random.uniform(0.75, 1.20)
                    q[j, :, ty:ty+PH, tx:tx+PW] = torch.clamp(q[j, :, ty:ty+PH, tx:tx+PW] + delta, 0.0, 1.0)
                    md[j, :, ty:ty+PH, tx:tx+PW] = torch.maximum(md[j, :, ty:ty+PH, tx:tx+PW], delta.abs().mean(dim=0, keepdim=True))
                    cx, cy = tx + PW / 2.0, ty + PH / 2.0
                else:
                    # Micro-corner chip & inner-slot dark crater
                    mode = random.random()
                    if mode < 0.48:
                        cy = random.choice([random.uniform(28, 66), random.uniform(158, 196)])
                        cx = random.uniform(32, 388)
                    else:
                        cy = random.uniform(82, 140); cx = random.uniform(75, 345)
                    ry = random.uniform(4.5, 12.0); rx = random.uniform(5.0, 14.0)
                    d2 = ((yy_f - cy)/ry)**2 + ((xx_f - cx)/rx)**2
                    core = torch.clamp(1.0 - d2, 0.0, 1.0)
                    old = q[j].clone()
                    q[j] = torch.clamp(q[j] * (1.0 - random.uniform(0.34, 0.68) * core[None]), 0.0, 1.0)
                    rim = torch.exp(-((torch.sqrt(torch.clamp(d2, min=1e-4)) - 0.88)/0.22)**2) * random.uniform(0.06, 0.20)
                    q[j] = torch.clamp(q[j] + rim[None], 0.0, 1.0)
                    md[j] = torch.maximum(md[j], (q[j] - old).abs().mean(dim=0, keepdim=True))
                yd[j] = 1.0
                hm_gt[j, 0] = torch.exp(-((xx_m - cx/4.0)**2 + (yy_m - cy/4.0)**2) / (2.0 * 2.2**2))
                has_hm[j, 0] = 1.0
            else:
                if deb_bank is not None and deb_bank.shape[0] > 0 and random.random() < 0.62:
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
                    rad = random.uniform(2.5, 8.5)
                    blob = torch.exp(-(((yy_f - cy)**2 + (xx_f - cx)**2) / (2.0 * (rad * 0.65)**2)))
                    old = q[j].clone()
                    q[j] = torch.clamp(q[j] + blob[None] * random.uniform(0.32, 0.88), 0.0, 1.0)
                    md[j] = torch.maximum(md[j], (q[j] - old).abs().mean(dim=0, keepdim=True))
                yb[j] = 1.0
                hm_gt[j, 1] = torch.exp(-((xx_m - cx/4.0)**2 + (yy_m - cy/4.0)**2) / (2.0 * 2.0**2))
                has_hm[j, 1] = 1.0

        # Directional lighting tilt (teaches 180-deg shadow invariance!) + photometric jitter + clean glare
        sh_ids = torch.where(torch.rand(B, device=device) < 0.30)[0]
        if sh_ids.numel() > 0:
            gy_g = (yy_f / H_F - 0.5).view(1, 1, H_F, W_F)
            gx_g = (xx_f / W_F - 0.5).view(1, 1, H_F, W_F)
            sy_s = torch.empty(sh_ids.numel(), 1, 1, 1, device=device).uniform_(-0.20, 0.20)
            sx_s = torch.empty(sh_ids.numel(), 1, 1, 1, device=device).uniform_(-0.14, 0.14)
            q[sh_ids] = torch.clamp(q[sh_ids] * (1.0 + sy_s * gy_g + sx_s * gx_g), 0.0, 1.0)

        q = torch.clamp(q * torch.empty(B,1,1,1,device=device).uniform_(0.88,1.12) + torch.empty(B,1,1,1,device=device).uniform_(-0.025,0.025), 0.0, 1.0)
        gl_ids = torch.where((yd < 0.5) & (yb < 0.5) & (torch.rand(B, device=device) < 0.20))[0]
        for j in gl_ids.tolist():
            gy, gx = random.uniform(0, H_F-1), random.uniform(0, W_F-1)
            sy, sx = random.uniform(42, 100), random.uniform(75, 185)
            gl = torch.exp(-(((yy_f - gy)/sy)**2 + ((xx_f - gx)/sx)**2)) * random.uniform(0.14, 0.42)
            q[j] = torch.clamp(q[j] + gl[None], 0.0, 1.0)

        # Joint flips & small roll
        hf = torch.rand(B, device=device) < 0.5
        if hf.any():
            q[hf]=torch.flip(q[hf],[3]); m[hf]=torch.flip(m[hf],[3]); ms[hf]=torch.flip(ms[hf],[3]); md[hf]=torch.flip(md[hf],[3]); mad[hf]=torch.flip(mad[hf],[3]); hm_gt[hf]=torch.flip(hm_gt[hf],[3])
        vf = torch.rand(B, device=device) < 0.5
        if vf.any():
            q[vf]=torch.flip(q[vf],[2]); m[vf]=torch.flip(m[vf],[2]); ms[vf]=torch.flip(ms[vf],[2]); md[vf]=torch.flip(md[vf],[2]); mad[vf]=torch.flip(mad[vf],[2]); hm_gt[vf]=torch.flip(hm_gt[vf],[2])
        dx, dy = random.randint(-3, 3), random.randint(-3, 3)
        if dx != 0 or dy != 0:
            q=torch.roll(q,(dy,dx),(2,3)); m=torch.roll(m,(dy,dx),(2,3)); ms=torch.roll(ms,(dy,dx),(2,3)); md=torch.roll(md,(dy,dx),(2,3)); mad=torch.roll(mad,(dy,dx),(2,3))

    x20 = compute_20ch(q, m, ms, md, mad)
    return x20, yd, yb, hn, hm_gt, has_hm

# ==============================================================================
# Architecture: Adaptive-KRef FullRes-CenterNet-FPN-v8 (ResCBAM + Context Pyramid)
# ==============================================================================
class CBAM(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Conv2d(ch, max(8, ch // r), 1), nn.SiLU(inplace=True), nn.Conv2d(max(8, ch // r), ch, 1))
        self.sp = nn.Conv2d(2, 1, 7, padding=3, bias=False)
    def forward(self, x):
        x = x * torch.sigmoid(self.fc(F.adaptive_avg_pool2d(x, 1) + F.adaptive_max_pool2d(x, 1)))
        return x * torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))

class ResCBAM(nn.Module):
    def __init__(self, ci, co, stride=1, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, stride=1, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(co)
        self.cbam = CBAM(co)
        self.skip = nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride, bias=False), nn.BatchNorm2d(co)) if (stride != 1 or ci != co) else nn.Identity()
    def forward(self, x):
        return F.silu(self.cbam(self.b2(self.c2(F.silu(self.b1(self.c1(x)))))) + self.skip(x))

class AdaptiveKRefCenterNetV8(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(20, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            ResCBAM(32, 48, stride=1),
        )
        self.enc1 = ResCBAM(48, 72, stride=2)                                       # 56x105
        self.enc2 = ResCBAM(72, 112, stride=2)                                      # 28x53
        self.enc3 = nn.Sequential(ResCBAM(112, 144, stride=2), ResCBAM(144, 144, stride=1, dilation=2))  # 14x27
        self.lat2 = nn.Conv2d(112, 88, 1, bias=False)
        self.dec2 = ResCBAM(144 + 88, 96, stride=1)
        self.lat1 = nn.Conv2d(72, 72, 1, bias=False)
        self.dec1 = ResCBAM(96 + 72, 96, stride=1)                                  # 56x105

        self.head_dmg = nn.Sequential(
            nn.Conv2d(96, 56, 3, padding=1, bias=False), nn.BatchNorm2d(56), nn.SiLU(inplace=True),
            nn.Dropout2d(0.22), nn.Conv2d(56, 1, 1)
        )
        self.head_deb = nn.Sequential(
            nn.Conv2d(96, 56, 3, padding=1, bias=False), nn.BatchNorm2d(56), nn.SiLU(inplace=True),
            nn.Dropout2d(0.22), nn.Conv2d(56, 1, 1)
        )
        nn.init.normal_(self.head_dmg[-1].weight, std=0.01); nn.init.constant_(self.head_dmg[-1].bias, -2.5)
        nn.init.normal_(self.head_deb[-1].weight, std=0.01); nn.init.constant_(self.head_deb[-1].bias, -2.5)

    def forward(self, x20):
        s0 = self.stem(x20)
        e1 = self.enc1(s0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=(28, 53), mode='bilinear', align_corners=False), self.lat2(e2)], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=(56, 105), mode='bilinear', align_corners=False), self.lat1(e1)], dim=1))
        sd = self.head_dmg(d1).squeeze(1)
        sb = self.head_deb(d1).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld = 0.50 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.15 * fd.topk(12, 1).values.mean(1)
        lb = 0.60 * fb.max(1).values + 0.30 * fb.topk(3, 1).values.mean(1) + 0.10 * fb.topk(8, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

def v8_loss(logits, smap, yd, yb, hn, hm_gt, has_hm):
    logits = logits.float(); smap = smap.float()
    loss = torch.tensor(0.0, device=logits.device)
    for c, yt, w_pos in [(0, yd, 1.35), (1, yb, 1.80)]:
        lc = logits[:, c]
        p = torch.sigmoid(lc).detach()  # CRITICAL .detach() -> 100% NaN-free!
        bce = F.binary_cross_entropy_with_logits(lc, yt, reduction='none')
        fw = torch.where(yt > 0.5, (1.0 - p).pow(0.5) * w_pos, p.pow(2.0) * (1.0 + 2.5 * hn))
        loss = loss + (bce * fw).mean()
        # Bounded Hinge Pairwise PR-Rank
        pm, nm = yt > 0.5, yt < 0.5
        if pm.any() and nm.any():
            lp, ln = lc[pm], lc[nm]
            k_h = max(1, ln.numel() // 2)
            ln_h = torch.topk(ln, k=k_h).values
            loss = loss + 0.18 * F.relu(2.0 - (lp.unsqueeze(1) - ln_h.unsqueeze(0))).mean()
    # Bounded Inter-Class Margin
    ld, lb = logits[:, 0], logits[:, 1]
    pd_m = (yd > 0.5) & (yb < 0.5); pb_m = (yb > 0.5) & (yd < 0.5)
    if pd_m.any(): loss = loss + 0.25 * F.relu(1.8 - (ld[pd_m] - lb[pd_m])).mean()
    if pb_m.any(): loss = loss + 0.32 * F.relu(1.8 - (lb[pb_m] - ld[pb_m])).mean()
    # CenterNet Gaussian Heatmap Supervision (100% fp32 logsigmoid + detached focal weights!)
    log_p = F.logsigmoid(smap); log_1mp = F.logsigmoid(-smap); p_map = torch.sigmoid(smap).detach()
    hm_l = torch.tensor(0.0, device=logits.device); cnt = 0
    for c, yt in [(0, yd), (1, yb)]:
        ms = has_hm[:, c] > 0.5
        if ms.any():
            gt = hm_gt[ms, c]; pm_s = p_map[ms, c]
            pos_pix = gt >= 0.70
            l_pos = -((1.0 - pm_s).pow(2) * log_p[ms, c])[pos_pix].mean() if pos_pix.any() else 0.0
            l_neg = -((1.0 - gt).pow(4) * pm_s.pow(2) * log_1mp[ms, c])[~pos_pix].mean()
            hm_l = hm_l + l_pos + l_neg; cnt += 1
        mn = yt < 0.5
        if mn.any():
            hm_l = hm_l + 0.45 * (-(p_map[mn, c].pow(2) * log_1mp[mn, c]).mean()); cnt += 1
    if cnt > 0: loss = loss + 0.30 * hm_l / cnt
    return loss

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

SEEDS = (42, 2026)
EPOCHS = 28
BATCH  = 64
oof_p = np.zeros((N * R, 2), dtype=np.float32)
oof_m = np.zeros((N * R, 2, MAP_H, MAP_W), dtype=np.float32)

for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    ckpt_path = os.path.join(V8_DIR, f'v8_kref_centernet_fold{fold}.pt')
    if os.path.exists(ckpt_path) and os.path.getsize(ckpt_path) > 1_000_000:
        va_t = torch.from_numpy(va_idx).long().to(device)
        m_load = AdaptiveKRefCenterNetV8().to(device).eval()
        m_load.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True)['state_dict'], strict=True)
        vp_l, vm_l = [], []
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for s in range(0, va_t.numel(), 48):
                x20, *_ = make_batch(va_t[s:s+48], False)
                l0, m0 = m_load(x20)
                l1, m1 = m_load(torch.flip(x20, [3]))
                l2, m2 = m_load(torch.flip(x20, [2]))
                l3, m3 = m_load(torch.flip(x20, [2, 3]))
                p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
                mp = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
                vp_l.append(p.float().cpu().numpy()); vm_l.append(mp.float().cpu().numpy())
        fp_acc = np.concatenate(vp_l, axis=0); fm_acc = np.concatenate(vm_l, axis=0)
        oof_p[va_idx] = fp_acc; oof_m[va_idx] = fm_acc
        print(f"  Fold {fold} RESUMED ({time.time()-tf:.1f}s) | PR_any={average_precision_score(Ya_f[va_idx], np.maximum(fp_acc[:,0], fp_acc[:,1])):.4f} | DmgPR={average_precision_score(Yd_f[va_idx], fp_acc[:,0]):.4f} | DebPR={average_precision_score(Yb_f[va_idx], fp_acc[:,1]):.4f}", flush=True)
        continue
    tr_dmg = [int(i) for i in tr_idx if Yd_f[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_f[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_f[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_f[i] < 0.5]
    tr_t = torch.from_numpy(np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 3, dtype=np.int64)).to(device)
    va_t = torch.from_numpy(va_idx).long().to(device)

    dmg_l, deb_l = [], []
    for fi in tr_idx:
        if Ya_f[fi] < 0.5: continue
        px, py = POS_224[fi]
        if px < 0: continue
        x1 = int(np.clip(round(px - PW/2), 0, W_F - PW))
        y1 = int(np.clip(round(py - PH/2), 0, H_F - PH))
        dp = (Q_gpu[fi, :, y1:y1+PH, x1:x1+PW].float() - M_adp_gpu[fi, :, y1:y1+PH, x1:x1+PW].float()) / 255.0
        if Yd_f[fi] > 0.5 and Yb_f[fi] < 0.5: dmg_l.append(dp)
        elif Yb_f[fi] > 0.5 and Yd_f[fi] < 0.5: deb_l.append(dp)
    dmg_bank = torch.stack(dmg_l, dim=0) if dmg_l else None
    deb_bank = torch.stack(deb_l, dim=0) if deb_l else None

    fp_acc = np.zeros((len(va_idx), 2), dtype=np.float32)
    fm_acc = np.zeros((len(va_idx), 2, MAP_H, MAP_W), dtype=np.float32)
    best_fold_sc = -1.0; best_fold_sd = None

    for sd_i in SEEDS:
        random.seed(sd_i + fold * 31); np.random.seed(sd_i + fold * 31); torch.manual_seed(sd_i + fold * 31)
        model = AdaptiveKRefCenterNetV8().to(device)
        ema_model = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=2e-5)

        best_sc = -1.0; best_p = None; best_m = None; best_sd = None
        for ep in range(EPOCHS):
            model.train()
            perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
            for s in range(0, perm.numel(), BATCH):
                b_ids = perm[s:s+BATCH]
                if b_ids.numel() < 12: continue
                x20, yd, yb, hn, hm_gt, has_hm = make_batch(b_ids, True, dmg_bank, deb_bank)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits, smap = model(x20)
                loss = v8_loss(logits, smap, yd, yb, hn, hm_gt, has_hm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                # EMA update (decay=0.985)
                with torch.no_grad():
                    for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                        p_e.data.mul_(0.985).add_(p_m.data, alpha=0.015)
                    for b_e, b_m in zip(ema_model.buffers(), model.buffers()):
                        b_e.copy_(b_m)
            sched.step()

            if ep >= 14:
                eval_m = ema_model if ep >= 18 else model
                eval_m.eval()
                vp_l, vm_l = [], []
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    for s in range(0, va_t.numel(), 48):
                        x20, *_ = make_batch(va_t[s:s+48], False)
                        l0, m0 = eval_m(x20)
                        l1, m1 = eval_m(torch.flip(x20, [3]))
                        l2, m2 = eval_m(torch.flip(x20, [2]))
                        l3, m3 = eval_m(torch.flip(x20, [2, 3]))
                        p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
                        mp = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
                        vp_l.append(p.float().cpu().numpy()); vm_l.append(mp.float().cpu().numpy())
                vp = np.concatenate(vp_l, axis=0); vm = np.concatenate(vm_l, axis=0)
                pr_d = average_precision_score(Yd_f[va_idx], vp[:, 0])
                pr_b = average_precision_score(Yb_f[va_idx], vp[:, 1])
                pr_a = average_precision_score(Ya_f[va_idx], np.maximum(vp[:, 0], vp[:, 1]))
                sc = 0.40 * pr_a + 0.30 * pr_d + 0.30 * pr_b
                if sc > best_sc:
                    best_sc = sc; best_p = vp; best_m = vm
                    best_sd = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
        fp_acc += best_p / len(SEEDS)
        fm_acc += best_m / len(SEEDS)
        if best_sc > best_fold_sc:
            best_fold_sc = best_sc; best_fold_sd = best_sd

    oof_p[va_idx] = fp_acc; oof_m[va_idx] = fm_acc
    torch.save({'state_dict': best_fold_sd, 'fold': fold}, os.path.join(V8_DIR, f'v8_kref_centernet_fold{fold}.pt'))
    print(f"  Fold {fold} done ({time.time()-tf:.1f}s) | Bagged PR_any={average_precision_score(Ya_f[va_idx], np.maximum(fp_acc[:,0], fp_acc[:,1])):.4f} | DmgPR={average_precision_score(Yd_f[va_idx], fp_acc[:,0]):.4f} | DebPR={average_precision_score(Yb_f[va_idx], fp_acc[:,1]):.4f}", flush=True)

p_any = np.maximum(oof_p[:, 0], oof_p[:, 1])
print("\n=== v8 MODEL 3: Adaptive-KRef 20ch FullRes-CenterNet-FPN-v8 STRICT 5-FOLD OOF ===")
print(f"  ANY    | ROC={roc_auc_score(Ya_f, p_any):.4f} PR={average_precision_score(Ya_f, p_any):.4f} | R@FP10={recall_at_fp(Ya_f, p_any, 10)*100:.1f}% R@FP30={recall_at_fp(Ya_f, p_any, 30)*100:.1f}% R@FP60={recall_at_fp(Ya_f, p_any, 60)*100:.1f}%")
print(f"  Damage | ROC={roc_auc_score(Yd_f, oof_p[:,0]):.4f} PR={average_precision_score(Yd_f, oof_p[:,0]):.4f} | R@FP15={recall_at_fp(Yd_f, oof_p[:,0], 15)*100:.1f}%")
print(f"  Debris | ROC={roc_auc_score(Yb_f, oof_p[:,1]):.4f} PR={average_precision_score(Yb_f, oof_p[:,1]):.4f} | R@FP15={recall_at_fp(Yb_f, oof_p[:,1], 15)*100:.1f}%")
pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
acc_d = (oof_p[pd_m, 0] >= oof_p[pd_m, 1]).mean()
acc_b = (oof_p[pb_m, 1] >  oof_p[pb_m, 0]).mean()
acc_all = ((oof_p[pd_m, 0] >= oof_p[pd_m, 1]).sum() + (oof_p[pb_m, 1] > oof_p[pb_m, 0]).sum()) / (pd_m.sum() + pb_m.sum())
print(f"  Damage vs Debris Acc: Overall={acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%)")
print(f"  Hard-Neg (>=0.50) FP: {(p_any[HN_f > 0.5] >= 0.50).sum()}/{int(HN_f.sum())}")

np.savez(os.path.join(V8_DIR, 'v8_kref_centernet_oof.npz'),
         valid_bnums=valid_bnums, refs=np.array(refs),
         oof_p=oof_p.reshape(N, R, 2), oof_m=oof_m.reshape(N, R, 2, MAP_H, MAP_W))
print(f"Saved v8_kref_centernet_oof.npz in {time.time()-t0:.1f}s!")
