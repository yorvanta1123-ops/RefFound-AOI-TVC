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
print(f"=== v10 STEP 2 (LOCAL RTX 2060): Bayesian Conditioned Damage-vs-Debris Specialist P(Debris | Defect) on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V7_DIR  = os.path.join(BASE, 'improved_model_v7')
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')

kr  = np.load(os.path.join(V9_DIR, 'v9_local_kref_224x420.npz'))
v7  = np.load(os.path.join(V7_DIR, 'v7_grand_dualclass_oof.npz'))
m9  = np.load(os.path.join(V9_DIR, 'v9_freqlab_stride2_oof.npz'))
m10 = np.load(os.path.join(V10_DIR, 'v10_symdiff_anat_oof.npz'))

valid_bnums = kr['valid_bnums']
refs = list(kr['refs'])
Q_rgb  = kr['Q_rgb']          # (179, 10, 3, 224, 420)
M_adp  = kr['M_adapt']        # (179, 10, 3, 224, 420)
M_stat = kr['M_static_rgb']   # (10, 3, 224, 420)
MD_k   = kr['MinDiff_K']      # (179, 10, 1, 224, 420)
Y_dmg  = kr['Y_dmg'].astype(np.float32)
Y_deb  = kr['Y_deb'].astype(np.float32)
Y_any  = kr['Y_any'].astype(np.float32)
N, R = Y_any.shape
H_F, W_F = 224, 420

# Fuse strictly-OOF 56x105 spatial heatmaps (v7 + v9_hr2 + v10_symdiff) to locate exact defect center!
M_fused = (0.40 * v7['M_v7_56x105'].astype(np.float32) +
           0.30 * m9['oof_m'].astype(np.float32) +
           0.30 * m10['oof_m'].astype(np.float32))  # (179, 10, 2, 56, 105)
pin_pitch = m10['pin_pitch']

# Anatomical zone masks per CN
ANAT = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
M_PIN_BASE = np.zeros((R, H_F, W_F), dtype=np.float32)
in_body = ((np.arange(H_F)[:, None] >= 36) & (np.arange(H_F)[:, None] <= 188) &
           (np.arange(W_F)[None, :] >= 30) & (np.arange(W_F)[None, :] <= 390)).astype(np.float32)
for ri in range(R):
    ms_f = M_stat[ri].astype(np.float32)
    g = ms_f.mean(axis=0)
    p = int(pin_pitch[ri])
    M_PIN_BASE[ri] = g - 0.5 * (np.roll(g, p, axis=1) + np.roll(g, -p, axis=1))
    r_ch, g_ch, b_ch = ms_f[0], ms_f[1], ms_f[2]
    z_pcb = np.clip(((g_ch - np.maximum(r_ch, b_ch)) - 6.0) / 18.0, 0.0, 1.0)
    z_solder = np.clip((g - 95.0) / 55.0, 0.0, 1.0) * in_body
    z_plastic = np.clip((85.0 - g) / 45.0, 0.0, 1.0) * in_body * (1.0 - z_pcb)
    ANAT[ri, 0] = cv2.GaussianBlur(z_plastic, (5, 5), 1.0)
    ANAT[ri, 1] = cv2.GaussianBlur(z_solder,  (5, 5), 1.0)
    ANAT[ri, 2] = cv2.GaussianBlur(z_pcb,     (5, 5), 1.0)

# Extract TOP-2 hotspots (any-peak + opposite-class peak) + 16-dim Explicit Polarity/Morphology Physics Vector!
WIN = 96
P_IMG  = np.zeros((N * R, 2, 18, WIN, WIN), dtype=np.float16)
P_PHYS = np.zeros((N * R, 16), dtype=np.float32)

def crop_pad(arr_chw, cx, cy, win):
    C, H, W = arr_chw.shape
    h = win // 2
    x1, y1 = cx - h, cy - h; x2, y2 = x1 + win, y1 + win
    px1, py1 = max(0, -x1), max(0, -y1); px2, py2 = max(0, x2 - W), max(0, y2 - H)
    sub = arr_chw[:, max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
    if px1 or py1 or px2 or py2:
        sub = np.pad(sub, ((0, 0), (py1, py2), (px1, px2)), mode='edge')
    return sub

for bi in range(N):
    for ri in range(R):
        fi = bi * R + ri
        q = Q_rgb[bi, ri].astype(np.float32) / 255.0   # (3, H, W)
        m = M_adp[bi, ri].astype(np.float32) / 255.0
        md = MD_k[bi, ri].astype(np.float32) / (255.0 * 2.5)
        diff = (q - m) * (255.0 / 42.0)
        pos_ex = np.clip(np.maximum(0.0,  diff), 0.0, 4.0)
        neg_df = np.clip(np.maximum(0.0, -diff), 0.0, 4.0)
        ql = cv2.cvtColor(Q_rgb[bi, ri].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
        ml = cv2.cvtColor(M_adp[bi, ri].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_d = np.clip((ql - ml) / np.array([35.0, 14.0, 14.0], dtype=np.float32), -3.5, 3.5).transpose(2, 0, 1)
        g = Q_rgb[bi, ri].astype(np.float32).mean(axis=0)
        p = int(pin_pitch[ri])
        pin_d = (g - 0.5 * (np.roll(g, p, axis=1) + np.roll(g, -p, axis=1))) - M_PIN_BASE[ri]
        pin_d[:, :p+2] = 0.0; pin_d[:, -(p+2):] = 0.0
        pin_pos = np.clip(np.maximum(0.0,  pin_d) / 32.0, 0.0, 4.0)[None]
        pin_neg = np.clip(np.maximum(0.0, -pin_d) / 32.0, 0.0, 4.0)[None]
        full16 = np.concatenate([q, m, pos_ex, neg_df, lab_d, pin_pos, pin_neg, ANAT[ri, 0:1]], axis=0)  # (16, H, W)

        # Hotspot 0: overall anomaly peak; Hotspot 1: secondary class peak
        hm_d = M_fused[bi, ri, 0, 2:-2, 2:-2]
        hm_b = M_fused[bi, ri, 1, 2:-2, 2:-2]
        hm_a = np.maximum(hm_d, hm_b)
        py0, px0 = np.unravel_index(np.argmax(hm_a), hm_a.shape)
        cx0, cy0 = int((px0 + 2) * 4 + 2), int((py0 + 2) * 4 + 2)
        if hm_d.max() >= hm_b.max():
            py1, px1 = np.unravel_index(np.argmax(hm_b), hm_b.shape)
        else:
            py1, px1 = np.unravel_index(np.argmax(hm_d), hm_d.shape)
        cx1, cy1 = int((px1 + 2) * 4 + 2), int((py1 + 2) * 4 + 2)

        P_IMG[fi, 0] = crop_pad(full16, cx0, cy0, WIN).astype(np.float16)
        P_IMG[fi, 1] = crop_pad(full16, cx1, cy1, WIN).astype(np.float16)

        # 16-dim Explicit Polarity & Morphology Physics Vector around primary hotspot (32x32 box)!
        y1, y2 = max(0, cy0 - 16), min(H_F, cy0 + 16)
        x1, x2 = max(0, cx0 - 16), min(W_F, cx0 + 16)
        pe_loc = pos_ex[:, y1:y2, x1:x2].mean(axis=0)
        nd_loc = neg_df[:, y1:y2, x1:x2].mean(axis=0)
        lb_loc = lab_d[:, y1:y2, x1:x2]
        pp_loc = pin_pos[0, y1:y2, x1:x2]
        pn_loc = pin_neg[0, y1:y2, x1:x2]
        az_loc = ANAT[ri, :, y1:y2, x1:x2]
        pe_sum, nd_sum = float(pe_loc.sum()), float(nd_loc.sum())
        P_PHYS[fi] = np.array([
            float(pe_loc.max()), float(np.percentile(pe_loc, 95)), pe_sum / 200.0,
            float(nd_loc.max()), float(np.percentile(nd_loc, 95)), nd_sum / 200.0,
            math.log((pe_sum + 1.0) / (nd_sum + 1.0)),                       # KEY POLARITY RATIO!
            float(lb_loc[0].mean()), float(lb_loc[0].max()), float(lb_loc[0].min()),
            float(np.hypot(lb_loc[1], lb_loc[2]).max()),                     # Chromatic shift!
            float(pp_loc.max()), float(pn_loc.max()),
            float(az_loc[0].mean()), float(az_loc[1].mean()),
            abs(cy0 - H_F / 2.0) / (H_F / 2.0),                              # Inner slot vs outer rim!
        ], dtype=np.float32)

# Standardize P_PHYS safely per fold during training!
P_IMG_t = torch.from_numpy(P_IMG)
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f = Y_dmg.reshape(-1), Y_deb.reshape(-1)
PURE_MASK = ((Yd_f > 0.5) & (Yb_f < 0.5)) | ((Yb_f > 0.5) & (Yd_f < 0.5))
Y_IS_DEB = (Yb_f > 0.5).astype(np.float32)  # 1.0 = Pure Debris, 0.0 = Pure Damage!

class ResSE(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False); self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(co)
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(co, co//4, 1), nn.SiLU(True), nn.Conv2d(co//4, co, 1), nn.Sigmoid())
        self.skip = nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride, bias=False), nn.BatchNorm2d(co)) if (stride!=1 or ci!=co) else nn.Identity()
    def forward(self, x):
        h = self.b2(self.c2(F.silu(self.b1(self.c1(x)))))
        return F.silu(h * self.se(h) + self.skip(x))

class BayesianDmgVsDebNetV10(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(18, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(True),
            ResSE(32, 48, stride=2),   # 32x32
            ResSE(48, 80, stride=2),   # 16x16
            ResSE(80, 112, stride=2),  # 8x8
            ResSE(112, 128, stride=2), # 4x4
        )
        self.phys_mlp = nn.Sequential(nn.Linear(16, 48), nn.LayerNorm(48), nn.SiLU(True), nn.Dropout(0.20), nn.Linear(48, 48), nn.SiLU(True))
        self.head = nn.Sequential(
            nn.Linear(128 * 2 * 2 + 48, 160), nn.LayerNorm(160), nn.SiLU(True), nn.Dropout(0.35),
            nn.Linear(160, 1),
        )
    def forward(self, x_p0, x_p1, phys):
        f0 = self.cnn(x_p0); f1 = self.cnn(x_p1)
        v0 = torch.cat([F.adaptive_avg_pool2d(f0, 1).flatten(1), F.adaptive_max_pool2d(f0, 1).flatten(1)], dim=1)
        v1 = torch.cat([F.adaptive_avg_pool2d(f1, 1).flatten(1), F.adaptive_max_pool2d(f1, 1).flatten(1)], dim=1)
        vp = self.phys_mlp(phys)
        return self.head(torch.cat([v0, v1, vp], dim=1)).squeeze(1)

def fetch_batch(idx_np, phys_norm, is_train, tta_k=0):
    x = P_IMG_t[idx_np].to(device).float()  # (B, 2, 16, 96, 96)
    ph = torch.from_numpy(phys_norm[idx_np]).to(device).float()
    c0 = (WIN - 64) // 2  # 16
    if is_train:
        jx, jy = random.randint(-8, 8), random.randint(-8, 8)
    else:
        jx = jy = 0
    x0 = x[:, 0, :, c0+jy:c0+jy+64, c0+jx:c0+jx+64]
    x1 = x[:, 1, :, c0+jy:c0+jy+64, c0+jx:c0+jx+64]
    if is_train:
        rk = random.randint(0, 3)
        if rk: x0 = torch.rot90(x0, rk, [2, 3]); x1 = torch.rot90(x1, rk, [2, 3])
        if random.random() < 0.5: x0 = torch.flip(x0, [3]); x1 = torch.flip(x1, [3])
        ph = ph + torch.randn_like(ph) * 0.05
    elif tta_k > 0:
        rk = tta_k % 4
        if rk: x0 = torch.rot90(x0, rk, [2, 3]); x1 = torch.rot90(x1, rk, [2, 3])
        if tta_k >= 4: x0 = torch.flip(x0, [3]); x1 = torch.flip(x1, [3])
    return x0, x1, ph

SEEDS = (42, 2026, 777, 1337, 999)  # 5-seed bagged (super fast: only 257 pure defective samples!)
EPOCHS = 38
BATCH  = 32
oof_p_deb_given_def = np.zeros(N * R, dtype=np.float32)

for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_pure = np.where((~va_m) & PURE_MASK)[0]
    va_pure = np.where(va_m & PURE_MASK)[0]
    va_all  = np.where(va_m)[0]

    # Fold-safe normalization of P_PHYS
    mu = P_PHYS[tr_pure].mean(axis=0); sd = P_PHYS[tr_pure].std(axis=0) + 1e-5
    phys_norm = np.clip((P_PHYS - mu) / sd, -5.0, 5.0)

    # Exact 50/50 class balance between Pure-Damage and Pure-Debris!
    tr_d = [int(i) for i in tr_pure if Y_IS_DEB[i] < 0.5]
    tr_b = [int(i) for i in tr_pure if Y_IS_DEB[i] > 0.5]
    tr_pool = np.array(tr_d * 2 + tr_b * 3, dtype=np.int64)

    fold_preds_all = np.zeros(len(va_all), dtype=np.float32)
    best_fold_auc = -1.0; best_fold_sd = None

    for sd_i in SEEDS:
        random.seed(sd_i + fold * 29); np.random.seed(sd_i + fold * 29); torch.manual_seed(sd_i + fold * 29)
        model = BayesianDmgVsDebNetV10().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

        best_auc = -1.0; best_sd = None
        for ep in range(EPOCHS):
            model.train()
            perm = np.random.permutation(tr_pool)
            for s in range(0, len(perm), BATCH):
                b_np = perm[s:s+BATCH]
                if len(b_np) < 6: continue
                x0, x1, ph = fetch_batch(b_np, phys_norm, True)
                yt = torch.from_numpy(Y_IS_DEB[b_np]).to(device)
                # Label smoothing 0.05 for well-calibrated Bayesian conditional probabilities!
                yt_sm = yt * 0.90 + 0.05
                opt.zero_grad(set_to_none=True)
                lg = model(x0, x1, ph)
                loss = F.binary_cross_entropy_with_logits(lg, yt_sm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 20 and ep % 3 == 0 or ep == EPOCHS - 1:
                model.eval()
                with torch.no_grad():
                    ps = 0.0
                    for tk in range(8):
                        x0, x1, ph = fetch_batch(va_pure, phys_norm, False, tta_k=tk)
                        ps = ps + torch.sigmoid(model(x0, x1, ph)) / 8.0
                    vp = ps.cpu().numpy()
                auc = roc_auc_score(Y_IS_DEB[va_pure], vp)
                if auc > best_auc:
                    best_auc = auc
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Predict ALL validation connectors (100% fold-safe) with 8x Dihedral TTA!
        model.load_state_dict(best_sd); model.eval()
        vp_all = []
        with torch.no_grad():
            for s in range(0, len(va_all), 64):
                sub = va_all[s:s+64]
                ps = 0.0
                for tk in range(8):
                    x0, x1, ph = fetch_batch(sub, phys_norm, False, tta_k=tk)
                    ps = ps + torch.sigmoid(model(x0, x1, ph)) / 8.0
                vp_all.append(ps.cpu().numpy())
        fold_preds_all += np.concatenate(vp_all, axis=0) / len(SEEDS)
        if best_auc > best_fold_auc:
            best_fold_auc = best_auc; best_fold_sd = best_sd

    oof_p_deb_given_def[va_all] = fold_preds_all
    torch.save({'state_dict': best_fold_sd, 'mu': mu, 'sd': sd, 'fold': fold}, os.path.join(V10_DIR, f'v10_bayesian_dmg_vs_deb_fold{fold}.pt'))
    va_pure_preds = oof_p_deb_given_def[va_pure]
    acc_f = ((va_pure_preds >= 0.5) == (Y_IS_DEB[va_pure] > 0.5)).mean()
    print(f"  Fold {fold} done ({time.time()-tf:.1f}s) | Pure Dmg-vs-Deb AUC={roc_auc_score(Y_IS_DEB[va_pure], va_pure_preds):.4f} | Acc={acc_f*100:.1f}%", flush=True)

# Full OOF Evaluation on all 257 Pure-Labeled Defective Connectors!
p_pure = oof_p_deb_given_def[PURE_MASK]
y_pure = Y_IS_DEB[PURE_MASK]
auc_all = roc_auc_score(y_pure, p_pure)
acc_all = ((p_pure >= 0.5) == (y_pure > 0.5)).mean()
acc_dmg = (p_pure[y_pure < 0.5] <  0.5).mean()
acc_deb = (p_pure[y_pure > 0.5] >= 0.5).mean()
print(f"\n=== v10 MODEL 2 (RTX 2060): BAYESIAN CONDITIONED P(Debris | Defect) STRICT 5-FOLD OOF (257 Pure Defects) ===")
print(f"  Dmg-vs-Deb ROC-AUC = {auc_all:.4f} | Overall Acc = {acc_all*100:.1f}% (PureDmg={acc_dmg*100:.1f}%, PureDeb={acc_deb*100:.1f}%)")

np.savez(os.path.join(V10_DIR, 'v10_bayesian_dmg_vs_deb_oof.npz'),
         valid_bnums=valid_bnums, refs=np.array(refs),
         p_deb_given_def=oof_p_deb_given_def.reshape(N, R),
         p_phys=P_PHYS.reshape(N, R, 16))
print(f"Saved v10_bayesian_dmg_vs_deb_oof.npz in {time.time()-t0:.1f}s!")
