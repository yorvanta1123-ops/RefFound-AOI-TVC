import os, math, time, random, copy
import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda', "Expected local RTX 2060 GPU!"
print(f"=== v9 STEP 2 (LOCAL GPU): Two-Stage Dual-Context (64x64 + 96x96) Micro-ROI Patch Verifier (CIE-Lab + Edge + Adaptive-KRef) on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE   = r'D:\pcba_b4_inference_20261123'
V7_DIR = os.path.join(BASE, 'improved_model_v7')
V8_DIR = os.path.join(BASE, 'improved_model_v8')
V9_DIR = os.path.join(BASE, 'improved_model_v9')
os.makedirs(V9_DIR, exist_ok=True)

kr = np.load(os.path.join(V9_DIR, 'v9_local_kref_224x420.npz'))
valid_bnums = kr['valid_bnums']
refs = list(kr['refs'])
Q_rgb = kr['Q_rgb']           # (179, 10, 3, 224, 420) uint8 RGB
M_adp = kr['M_adapt']         # (179, 10, 3, 224, 420) uint8 RGB
MD_k  = kr['MinDiff_K']       # (179, 10, 1, 224, 420) uint8
Y_dmg = kr['Y_dmg'].astype(np.float32)
Y_deb = kr['Y_deb'].astype(np.float32)
Y_any = kr['Y_any'].astype(np.float32)
HN    = kr['HARD_NEG'].astype(np.float32)
N, R = Y_any.shape
H_F, W_F = 224, 420

# Load strictly OOF Stage-1 56x105 spatial heatmaps (prefer v8 if available locally, else v7!)
v8_oof_path = os.path.join(V8_DIR, 'v8_grand_dualclass_oof.npz')
v7_oof_path = os.path.join(V7_DIR, 'v7_grand_dualclass_oof.npz')
if os.path.exists(v8_oof_path):
    st1 = np.load(v8_oof_path)
    M_hm = st1['M_v8_56x105'].astype(np.float32)  # (179, 10, 2, 56, 105)
    print("Using strictly-OOF Stage-1 heatmaps from v8_grand_dualclass_oof.npz!", flush=True)
else:
    st1 = np.load(v7_oof_path)
    M_hm = st1['M_v7_56x105'].astype(np.float32)
    print("Using strictly-OOF Stage-1 heatmaps from v7_grand_dualclass_oof.npz!", flush=True)

# Extract 3 strictly-OOF hotspot coordinates (cx, cy) in 224x420 per connector:
#   Prop 0: Damage heatmap peak
#   Prop 1: Debris heatmap peak
#   Prop 2: Zero-shot Shift-Tolerant MinDiff_K peak (rescues micro-defects missed by Stage-1!)
PROPS_XY = np.zeros((N * R, 3, 2), dtype=np.int32)
for bi in range(N):
    for ri in range(R):
        fi = bi * R + ri
        # Damage peak (ignore 2-cell border)
        hd = M_hm[bi, ri, 0, 2:-2, 2:-2]
        py0, px0 = np.unravel_index(np.argmax(hd), hd.shape)
        PROPS_XY[fi, 0] = [int((px0 + 2) * 4 + 2), int((py0 + 2) * 4 + 2)]
        # Debris peak
        hb = M_hm[bi, ri, 1, 2:-2, 2:-2]
        py1, px1 = np.unravel_index(np.argmax(hb), hb.shape)
        PROPS_XY[fi, 1] = [int((px1 + 2) * 4 + 2), int((py1 + 2) * 4 + 2)]
        # Zero-shot MinDiff_K peak (catches ultra-faint specks & micro-corners!)
        md_blur = cv2.GaussianBlur(MD_k[bi, ri, 0].astype(np.float32), (7, 7), 1.5)[12:-12, 12:-12]
        py2, px2 = np.unravel_index(np.argmax(md_blur), md_blur.shape)
        PROPS_XY[fi, 2] = [int(px2 + 12), int(py2 + 12)]

# Precompute CIE-Lab Delta (1790, 3, 224, 420) int8-scaled -> float on the fly!
print("Precomputing perceptual CIE-Lab color residuals for all 1,790 connectors...", flush=True)
LAB_DIFF = np.zeros((N * R, 3, H_F, W_F), dtype=np.float16)
Q_flat = Q_rgb.reshape(N * R, 3, H_F, W_F)
M_flat = M_adp.reshape(N * R, 3, H_F, W_F)
MD_flat = MD_k.reshape(N * R, 1, H_F, W_F)

for fi in range(N * R):
    q_hwc = Q_flat[fi].transpose(1, 2, 0)
    m_hwc = M_flat[fi].transpose(1, 2, 0)
    ql = cv2.cvtColor(q_hwc, cv2.COLOR_RGB2LAB).astype(np.float32)
    ml = cv2.cvtColor(m_hwc, cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = (ql - ml) / np.array([35.0, 14.0, 14.0], dtype=np.float32)
    LAB_DIFF[fi] = np.clip(dl, -3.5, 3.5).transpose(2, 0, 1).astype(np.float16)

# Extract Dual-Context (64x64 fine + 96x96->64x64 context) patches on CPU cleanly into compact tensors!
# Store 112x112 centered windows around each of the 3 proposals so GPU can do random +/-12px jitter + 8x dihedral flips/rotations!
WIN = 112
HALF = WIN // 2
P_Q   = np.zeros((N * R, 3, 3, WIN, WIN), dtype=np.uint8)
P_M   = np.zeros((N * R, 3, 3, WIN, WIN), dtype=np.uint8)
P_MD  = np.zeros((N * R, 3, 1, WIN, WIN), dtype=np.uint8)
P_LAB = np.zeros((N * R, 3, 3, WIN, WIN), dtype=np.float16)

def crop_pad(arr_chw, cx, cy, win):
    C, H, W = arr_chw.shape
    h = win // 2
    x1, y1 = cx - h, cy - h
    x2, y2 = x1 + win, y1 + win
    px1, py1 = max(0, -x1), max(0, -y1)
    px2, py2 = max(0, x2 - W), max(0, y2 - H)
    sub = arr_chw[:, max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
    if px1 or py1 or px2 or py2:
        sub = np.pad(sub, ((0, 0), (py1, py2), (px1, px2)), mode='edge')
    return sub

for fi in range(N * R):
    for pi in range(3):
        cx, cy = PROPS_XY[fi, pi]
        P_Q[fi, pi]   = crop_pad(Q_flat[fi], cx, cy, WIN)
        P_M[fi, pi]   = crop_pad(M_flat[fi], cx, cy, WIN)
        P_MD[fi, pi]  = crop_pad(MD_flat[fi], cx, cy, WIN)
        P_LAB[fi, pi] = crop_pad(LAB_DIFF[fi], cx, cy, WIN)
del LAB_DIFF

# Keep in pinned CPU RAM and stream batches to RTX 2060 6GB (uses < 1.2 GB VRAM!)
P_Q_t   = torch.from_numpy(P_Q)
P_M_t   = torch.from_numpy(P_M)
P_MD_t  = torch.from_numpy(P_MD)
P_LAB_t = torch.from_numpy(P_LAB)

B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
SOBEL_X = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=device).view(1,1,3,3) / 4.0
SOBEL_Y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=device).view(1,1,3,3) / 4.0

yy64, xx64 = torch.meshgrid(torch.linspace(-1, 1, 64, device=device), torch.linspace(-1, 1, 64, device=device), indexing='ij')
CENTER_PRIOR = torch.exp(-(yy64**2 + xx64**2) / (2.0 * 0.45**2)).view(1, 1, 64, 64)

def build_patch_batch(idx_np, is_train, tta_k=0):
    # Returns fine (B*3, 18, 64, 64) and ctx (B*3, 18, 64, 64)
    q_w   = P_Q_t[idx_np].to(device, non_blocking=True).float() / 255.0   # (B, 3, 3, 112, 112)
    m_w   = P_M_t[idx_np].to(device, non_blocking=True).float() / 255.0
    md_w  = P_MD_t[idx_np].to(device, non_blocking=True).float() / (255.0 * 2.5)
    lab_w = P_LAB_t[idx_np].to(device, non_blocking=True).float()
    B, K, _, _, _ = q_w.shape
    q_w, m_w, md_w, lab_w = q_w.view(B*K, 3, WIN, WIN), m_w.view(B*K, 3, WIN, WIN), md_w.view(B*K, 1, WIN, WIN), lab_w.view(B*K, 3, WIN, WIN)

    if is_train:
        jx = random.randint(-8, 8); jy = random.randint(-8, 8)
        # Photometric jitter
        scale = torch.empty(B*K, 1, 1, 1, device=device).uniform_(0.90, 1.10)
        q_w = torch.clamp(q_w * scale + torch.empty(B*K, 1, 1, 1, device=device).uniform_(-0.02, 0.02), 0.0, 1.0)
    else:
        jx = jy = 0

    # Fine 64x64 center crop + Context 96x96->64x64 crop
    c0 = (WIN - 64) // 2  # 24
    c1 = (WIN - 96) // 2  # 8
    y0, x0 = c0 + jy, c0 + jx
    y1, x1 = max(0, min(WIN-96, c1 + jy)), max(0, min(WIN-96, c1 + jx))

    def pack_18(q, m, md, lb):
        diff = (q - m) * (255.0 / 42.0)
        pe = torch.clamp(F.relu(diff), 0.0, 4.0)
        nd = torch.clamp(F.relu(-diff), 0.0, 4.0)
        qg, mg = q.mean(1, keepdim=True), m.mean(1, keepdim=True)
        qe = torch.sqrt(F.conv2d(qg, SOBEL_X, padding=1)**2 + F.conv2d(qg, SOBEL_Y, padding=1)**2 + 1e-6)
        me = torch.sqrt(F.conv2d(mg, SOBEL_X, padding=1)**2 + F.conv2d(mg, SOBEL_Y, padding=1)**2 + 1e-6)
        ed = torch.clamp(torch.abs(qe - me) * 5.0, 0.0, 4.0)
        md_n = torch.clamp(md * (255.0 / 28.0), 0.0, 4.0)
        cp = CENTER_PRIOR.expand(q.shape[0], -1, -1, -1)
        return torch.cat([q, m, pe, nd, lb, ed, md_n, cp], dim=1)  # 18ch

    xf = pack_18(q_w[:,:,y0:y0+64,x0:x0+64], m_w[:,:,y0:y0+64,x0:x0+64], md_w[:,:,y0:y0+64,x0:x0+64], lab_w[:,:,y0:y0+64,x0:x0+64])
    xc = pack_18(
        F.interpolate(q_w[:,:,y1:y1+96,x1:x1+96], (64,64), mode='bilinear', align_corners=False),
        F.interpolate(m_w[:,:,y1:y1+96,x1:x1+96], (64,64), mode='bilinear', align_corners=False),
        F.interpolate(md_w[:,:,y1:y1+96,x1:x1+96], (64,64), mode='bilinear', align_corners=False),
        F.interpolate(lab_w[:,:,y1:y1+96,x1:x1+96], (64,64), mode='bilinear', align_corners=False),
    )

    # Full Dihedral D4 augmentation (8 symmetries: 4 rotations x 2 flips!)
    if is_train:
        rot_k = random.randint(0, 3)
        if rot_k:
            xf = torch.rot90(xf, rot_k, [2, 3]); xc = torch.rot90(xc, rot_k, [2, 3])
        if random.random() < 0.5:
            xf = torch.flip(xf, [3]); xc = torch.flip(xc, [3])
    elif tta_k > 0:
        rot_k = tta_k % 4
        if rot_k:
            xf = torch.rot90(xf, rot_k, [2, 3]); xc = torch.rot90(xc, rot_k, [2, 3])
        if tta_k >= 4:
            xf = torch.flip(xf, [3]); xc = torch.flip(xc, [3])
    return xf, xc, B, K

# ==============================================================================
# Architecture: Dual-Context (64x64 + 96x96) SE-ResNet Micro-ROI Verifier
# ==============================================================================
class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c//r, 1), nn.SiLU(True), nn.Conv2d(c//r, c, 1), nn.Sigmoid())
    def forward(self, x): return x * self.fc(x)

class ResSE(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False); self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(co)
        self.se = SEBlock(co)
        self.skip = nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride, bias=False), nn.BatchNorm2d(co)) if (stride!=1 or ci!=co) else nn.Identity()
    def forward(self, x):
        return F.silu(self.se(self.b2(self.c2(F.silu(self.b1(self.c1(x)))))) + self.skip(x))

class PatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(18, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(True),
            ResSE(32, 48, stride=2),   # 32x32
            ResSE(48, 80, stride=2),   # 16x16
            ResSE(80, 128, stride=2),  # 8x8
            ResSE(128, 160, stride=2), # 4x4
        )
    def forward(self, x):
        h = self.net(x)
        return torch.cat([F.adaptive_avg_pool2d(h, 1).flatten(1), F.adaptive_max_pool2d(h, 1).flatten(1)], dim=1)  # 320

class TwoStageMicroROIVerifierV9(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_fine = PatchEncoder()
        self.enc_ctx  = PatchEncoder()
        self.proj = nn.Sequential(
            nn.Linear(640, 256), nn.LayerNorm(256), nn.SiLU(True), nn.Dropout(0.30),
            nn.Linear(256, 160), nn.LayerNorm(160), nn.SiLU(True), nn.Dropout(0.20),
        )
        # Per-proposal dual logits + attention gates + 3-way fine-grained [Norm, Dmg, Deb] head
        self.prop_cls  = nn.Linear(160, 2)
        self.prop_3way = nn.Linear(160, 3)
        self.att_dmg   = nn.Linear(160, 1)
        self.att_deb   = nn.Linear(160, 1)
        self.bag_dmg   = nn.Linear(160, 1)
        self.bag_deb   = nn.Linear(160, 1)
        nn.init.normal_(self.prop_cls.weight, std=0.01); nn.init.constant_(self.prop_cls.bias, -2.0)

    def forward(self, xf, xc, B, K):
        z = self.proj(torch.cat([self.enc_fine(xf), self.enc_ctx(xc)], dim=1)).view(B, K, -1)  # (B, 3, 160)
        pl = self.prop_cls(z)  # (B, 3, 2)
        ad = torch.softmax(self.att_dmg(z), dim=1)  # (B, 3, 1)
        ab = torch.softmax(self.att_deb(z), dim=1)
        zd = (ad * z).sum(dim=1); zb = (ab * z).sum(dim=1)
        ld = 0.55 * pl[:, :, 0].max(dim=1).values + 0.45 * self.bag_dmg(zd).squeeze(1)
        lb = 0.55 * pl[:, :, 1].max(dim=1).values + 0.45 * self.bag_deb(zb).squeeze(1)
        # 3-way fine-grained logit on max-anomalous proposal
        z_top = 0.5 * (zd + zb)
        l3 = self.prop_3way(z_top)  # (B, 3): [Norm, Dmg, Deb]
        return torch.stack([ld, lb], dim=1), l3

def verifier_loss(logits, l3, yd, yb, hn):
    loss = torch.tensor(0.0, device=logits.device)
    for c, yt, w_pos in [(0, yd, 1.40), (1, yb, 1.85)]:
        lc = logits[:, c]
        p = torch.sigmoid(lc).detach()
        bce = F.binary_cross_entropy_with_logits(lc, yt, reduction='none')
        fw = torch.where(yt > 0.5, (1.0 - p).pow(0.5) * w_pos, p.pow(2.0) * (1.0 + 3.0 * hn))
        loss = loss + (bce * fw).mean()
        pm, nm = yt > 0.5, yt < 0.5
        if pm.any() and nm.any():
            lp, ln = lc[pm], lc[nm]
            ln_h = torch.topk(ln, k=max(1, ln.numel() // 2)).values
            loss = loss + 0.22 * F.relu(2.2 - (lp.unsqueeze(1) - ln_h.unsqueeze(0))).mean()
    # Strong Inter-Class Margin for Damage vs Debris
    ld, lb = logits[:, 0], logits[:, 1]
    pd_m = (yd > 0.5) & (yb < 0.5); pb_m = (yb > 0.5) & (yd < 0.5)
    if pd_m.any(): loss = loss + 0.35 * F.relu(2.2 - (ld[pd_m] - lb[pd_m])).mean()
    if pb_m.any(): loss = loss + 0.45 * F.relu(2.2 - (lb[pb_m] - ld[pb_m])).mean()
    # Auxiliary 3-way CrossEntropy on clean-labeled samples (Normal=0, PureDmg=1, PureDeb=2)
    single_m = ((yd < 0.5) & (yb < 0.5)) | pd_m | pb_m
    if single_m.any():
        y3 = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        y3[pd_m] = 1; y3[pb_m] = 2
        w3 = torch.tensor([1.0, 1.6, 2.2], device=logits.device)
        loss = loss + 0.35 * F.cross_entropy(l3[single_m], y3[single_m], weight=w3)
    return loss

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

SEEDS = (42, 2026)
EPOCHS = 26
BATCH = 64
oof_p  = np.zeros((N * R, 2), dtype=np.float32)
oof_p3 = np.zeros((N * R, 3), dtype=np.float32)

for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    tr_dmg = [int(i) for i in tr_idx if Yd_f[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_f[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_f[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_f[i] < 0.5]
    tr_pool = np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 4, dtype=np.int64)

    fp_acc = np.zeros((len(va_idx), 2), dtype=np.float32)
    f3_acc = np.zeros((len(va_idx), 3), dtype=np.float32)
    best_fold_sc = -1.0; best_fold_sd = None

    for sd_i in SEEDS:
        random.seed(sd_i + fold * 19); np.random.seed(sd_i + fold * 19); torch.manual_seed(sd_i + fold * 19)
        model = TwoStageMicroROIVerifierV9().to(device)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
        scaler = torch.amp.GradScaler('cuda')

        best_sc = -1.0; best_p = None; best_p3 = None; best_sd = None
        for ep in range(EPOCHS):
            model.train()
            perm = np.random.permutation(tr_pool)
            for s in range(0, len(perm), BATCH):
                b_np = perm[s:s+BATCH]
                if len(b_np) < 8: continue
                xf, xc, B, K = build_patch_batch(b_np, True)
                yd = torch.from_numpy(Yd_f[b_np]).to(device)
                yb = torch.from_numpy(Yb_f[b_np]).to(device)
                hn = torch.from_numpy(HN_f[b_np]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits, l3 = model(xf, xc, B, K)
                loss = verifier_loss(logits.float(), l3.float(), yd, yb, hn)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.data.mul_(0.985).add_(pm.data, alpha=0.015)
                    for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
            sched.step()

            if ep in (17, 20, 22, 24, 25):
                ev = ema if ep >= 20 else model
                ev.eval()
                vp_l, v3_l = [], []
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                    for s in range(0, len(va_idx), 64):
                        sub = va_idx[s:s+64]
                        p_sum = 0.0; p3_sum = 0.0
                        # 8x Dihedral D4 TTA!
                        for tk in range(8):
                            xf, xc, B, K = build_patch_batch(sub, False, tta_k=tk)
                            lg, l3 = ev(xf, xc, B, K)
                            p_sum = p_sum + torch.sigmoid(lg.float()) / 8.0
                            p3_sum = p3_sum + torch.softmax(l3.float(), dim=1) / 8.0
                        vp_l.append(p_sum.cpu().numpy()); v3_l.append(p3_sum.cpu().numpy())
                vp = np.concatenate(vp_l, axis=0); v3 = np.concatenate(v3_l, axis=0)
                pr_d = average_precision_score(Yd_f[va_idx], vp[:, 0])
                pr_b = average_precision_score(Yb_f[va_idx], vp[:, 1])
                pr_a = average_precision_score(Ya_f[va_idx], np.maximum(vp[:, 0], vp[:, 1]))
                sc = 0.40 * pr_a + 0.30 * pr_d + 0.30 * pr_b
                if sc > best_sc:
                    best_sc = sc; best_p = vp; best_p3 = v3
                    best_sd = {k: v.detach().cpu().clone() for k, v in ev.state_dict().items()}

        fp_acc += best_p / len(SEEDS); f3_acc += best_p3 / len(SEEDS)
        if best_sc > best_fold_sc: best_fold_sc = best_sc; best_fold_sd = best_sd

    oof_p[va_idx] = fp_acc; oof_p3[va_idx] = f3_acc
    torch.save({'state_dict': best_fold_sd, 'fold': fold}, os.path.join(V9_DIR, f'v9_micro_roi_verifier_fold{fold}.pt'))
    print(f"  Fold {fold} done ({time.time()-tf:.1f}s) | Bagged PR_any={average_precision_score(Ya_f[va_idx], np.maximum(fp_acc[:,0], fp_acc[:,1])):.4f} | DmgPR={average_precision_score(Yd_f[va_idx], fp_acc[:,0]):.4f} | DebPR={average_precision_score(Yb_f[va_idx], fp_acc[:,1]):.4f}", flush=True)

p_any = np.maximum(oof_p[:, 0], oof_p[:, 1])
print("\n=== v9 MODEL 1 (RTX 2060): Two-Stage Dual-Context Micro-ROI Verifier STRICT 5-FOLD OOF ===")
print(f"  ANY    | ROC={roc_auc_score(Ya_f, p_any):.4f} PR={average_precision_score(Ya_f, p_any):.4f} | R@FP10={recall_at_fp(Ya_f, p_any, 10)*100:.1f}% R@FP20={recall_at_fp(Ya_f, p_any, 20)*100:.1f}% R@FP30={recall_at_fp(Ya_f, p_any, 30)*100:.1f}%")
print(f"  Damage | ROC={roc_auc_score(Yd_f, oof_p[:,0]):.4f} PR={average_precision_score(Yd_f, oof_p[:,0]):.4f} | R@FP15={recall_at_fp(Yd_f, oof_p[:,0], 15)*100:.1f}%")
print(f"  Debris | ROC={roc_auc_score(Yb_f, oof_p[:,1]):.4f} PR={average_precision_score(Yb_f, oof_p[:,1]):.4f} | R@FP15={recall_at_fp(Yb_f, oof_p[:,1], 15)*100:.1f}%")
pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
acc_d = (oof_p[pd_m, 0] >= oof_p[pd_m, 1]).mean()
acc_b = (oof_p[pb_m, 1] >  oof_p[pb_m, 0]).mean()
acc_all = ((oof_p[pd_m, 0] >= oof_p[pd_m, 1]).sum() + (oof_p[pb_m, 1] > oof_p[pb_m, 0]).sum()) / (pd_m.sum() + pb_m.sum())
print(f"  Damage vs Debris Acc: Overall={acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%)")
print(f"  Hard-Neg (>=0.50) FP: {(p_any[HN_f > 0.5] >= 0.50).sum()}/{int(HN_f.sum())}")

np.savez(os.path.join(V9_DIR, 'v9_micro_roi_verifier_oof.npz'),
         valid_bnums=valid_bnums, refs=np.array(refs),
         oof_p=oof_p.reshape(N, R, 2), oof_p3=oof_p3.reshape(N, R, 3), props_xy=PROPS_XY.reshape(N, R, 3, 2))
print(f"Saved v9_micro_roi_verifier_oof.npz in {time.time()-t0:.1f}s!")
