import os, json, math, time, random, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=== v6 STEP 2: RefDiffNet-v6-DualClass (15ch Optical-Physics Pos/Neg Diff, Dual-Scale 128x256 + 192x384, [Damage, Debris], Hard-Neg Mining, 3-Seed x 5-Fold) on {torch.cuda.get_device_name(0)} ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V6_DIR = os.path.join(BASE, 'improved_model_v6')
gd = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))

valid_bnums = gd['valid_bnums']
refs = list(gd['refs'])
Y_dmg = gd['Y_dmg'].astype(np.float32)       # (179, 10)
Y_deb = gd['Y_deb'].astype(np.float32)       # (179, 10)
Y_any = gd['Y_any'].astype(np.float32)       # (179, 10)
HARD_NEG = gd['HARD_NEG'].astype(np.float32) # (179, 10)
POS_192 = gd['POS_192']                      # (1790, 2)

N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
RI_flat = np.tile(np.arange(R, dtype=np.int32), N)
Yd_flat = Y_dmg.reshape(-1)
Yb_flat = Y_deb.reshape(-1)
Ya_flat = Y_any.reshape(-1)
HN_flat = HARD_NEG.reshape(-1)

class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, max(8, ch // r), 1)
        self.fc2 = nn.Conv2d(max(8, ch // r), ch, 1)
    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(F.adaptive_avg_pool2d(x, 1)))))

class ResSE(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout)
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)) if (stride != 1 or cin != cout) else nn.Identity()
    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))

class RefDiffNetV6DualClass(nn.Module):
    """15ch Optical-Physics Dual-Class Spatial-MIL Network:
    Input: [Q(3), M(3), PosExcess ReLU(Q-M)(3), NegDeficit ReLU(M-Q)(3), |Q-M|/MAD(3)]
    Output: 2-channel spatial logit maps [Damage, Debris] + per-class MIL logits!"""
    def __init__(self, width=1.25):
        super().__init__()
        c0 = int(32 * width); c1 = int(56 * width); c2 = int(96 * width); c3 = int(144 * width)
        self.stem = nn.Sequential(
            nn.Conv2d(15, c0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
        )
        self.s1 = ResSE(c0, c1, stride=2)
        self.s2 = ResSE(c1, c2, stride=2)
        self.s3a = ResSE(c2, c3, stride=1, dilation=1)
        self.s3b = ResSE(c3, c3, stride=1, dilation=2)

        # Dedicated class-specific refinement heads so Damage vs Debris features cleanly separate!
        self.head_dmg = nn.Sequential(
            nn.Conv2d(c3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 1, 1),
        )
        self.head_deb = nn.Sequential(
            nn.Conv2d(c3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        h = self.s3b(self.s3a(self.s2(self.s1(self.stem(x)))))
        sd = self.head_dmg(h).squeeze(1)  # (B, H/8, W/8)
        sb = self.head_deb(h).squeeze(1)  # (B, H/8, W/8)
        fd = sd.flatten(1); fb = sb.flatten(1)
        # Damage can be localized or multi-spot -> Max + Top4 + Top8
        ld = 0.55 * fd.max(dim=1).values + 0.35 * fd.topk(4, dim=1).values.mean(dim=1) + 0.10 * fd.topk(8, dim=1).values.mean(dim=1)
        # Debris can be tiny 1-2 cell solder speck OR white stain -> Max + Top3
        lb = 0.65 * fb.max(dim=1).values + 0.35 * fb.topk(3, dim=1).values.mean(dim=1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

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

RI_gpu = torch.from_numpy(RI_flat).long().to(device)
Yd_gpu = torch.from_numpy(Yd_flat).to(device)
Yb_gpu = torch.from_numpy(Yb_flat).to(device)
HN_gpu = torch.from_numpy(HN_flat).to(device)

def run_scale(Q_u8, M_u8, MAD_f32, H_IN, W_IN, seeds, epochs, tag):
    ts = time.time()
    Q_g = torch.from_numpy(Q_u8).to(device)
    M_g = torch.from_numpy(M_u8).to(device)
    MAD_g = torch.from_numpy(MAD_f32 / 255.0).to(device)
    MAP_H, MAP_W = H_IN // 8, W_IN // 8
    PH, PW = max(24, H_IN // 4), max(32, int(W_IN * 0.16))
    yy_p, xx_p = torch.meshgrid(torch.arange(PH, device=device, dtype=torch.float32),
                                torch.arange(PW, device=device, dtype=torch.float32), indexing='ij')
    ALPHA_P = torch.clamp(1.0 - (((yy_p - PH/2.0)/(PH*0.45))**2 + ((xx_p - PW/2.0)/(PW*0.45))**2), 0.0, 1.0).view(1, 1, PH, PW)
    yy_f, xx_f = torch.meshgrid(torch.arange(H_IN, device=device, dtype=torch.float32),
                                torch.arange(W_IN, device=device, dtype=torch.float32), indexing='ij')

    sx_pos = W_IN / 384.0; sy_pos = H_IN / 192.0

    def make_batch(ids_t, is_train, dmg_bank=None, deb_bank=None):
        q = Q_g[ids_t].float() / 255.0
        m = M_g[ids_t].float() / 255.0
        mad = MAD_g[RI_gpu[ids_t]]
        yd = Yd_gpu[ids_t].clone()
        yb = Yb_gpu[ids_t].clone()
        hn = HN_gpu[ids_t].clone()
        B = q.shape[0]

        if is_train:
            # Class-pure synthetic injection ONLY on clean normal connectors (NEVER corrupt HARD_NEG!)
            clean_ids = torch.where((yd < 0.5) & (yb < 0.5) & (hn < 0.5) & (torch.rand(B, device=device) < 0.24))[0]
            for j in clean_ids.tolist():
                if random.random() < 0.55:
                    # Synthesize PURE DAMAGE (y_dmg=1, y_deb=0): dark melt pit / deformed black housing / real dmg CutPaste
                    if dmg_bank is not None and dmg_bank.shape[0] > 0 and random.random() < 0.62:
                        dp = dmg_bank[random.randint(0, dmg_bank.shape[0] - 1)]
                        if random.random() < 0.5: dp = torch.flip(dp, [2])
                        if random.random() < 0.5: dp = torch.flip(dp, [1])
                        ty = random.randint(int(H_IN*0.18), H_IN - int(H_IN*0.18) - PH)
                        tx = random.randint(int(W_IN*0.10), W_IN - int(W_IN*0.10) - PW)
                        q[j, :, ty:ty+PH, tx:tx+PW] = torch.clamp(q[j, :, ty:ty+PH, tx:tx+PW] + dp * ALPHA_P[0] * random.uniform(0.78, 1.22), 0.0, 1.0)
                    else:
                        # Procedural dark thermal melt pit + subtle glossy plastic rim inside connector housing
                        cy = random.uniform(H_IN*0.26, H_IN*0.72); cx = random.uniform(W_IN*0.14, W_IN*0.86)
                        ry = random.uniform(H_IN*0.03, H_IN*0.085); rx = random.uniform(W_IN*0.02, W_IN*0.055)
                        d2 = ((yy_f - cy)/ry)**2 + ((xx_f - cx)/rx)**2
                        core = torch.clamp(1.0 - d2, 0.0, 1.0)
                        q[j] = torch.clamp(q[j] * (1.0 - random.uniform(0.38, 0.68) * core[None]), 0.0, 1.0)
                        rim = torch.exp(-((torch.sqrt(torch.clamp(d2, min=1e-4)) - 0.88)/0.22)**2) * random.uniform(0.06, 0.20)
                        q[j] = torch.clamp(q[j] + rim[None], 0.0, 1.0)
                    yd[j] = 1.0
                else:
                    # Synthesize PURE DEBRIS (y_dmg=0, y_deb=1): bright white speck / solder ball / white flux stain / real deb CutPaste
                    if deb_bank is not None and deb_bank.shape[0] > 0 and random.random() < 0.58:
                        dp = deb_bank[random.randint(0, deb_bank.shape[0] - 1)]
                        if random.random() < 0.5: dp = torch.flip(dp, [2])
                        if random.random() < 0.5: dp = torch.flip(dp, [1])
                        ty = random.randint(int(H_IN*0.10), H_IN - int(H_IN*0.10) - PH)
                        tx = random.randint(int(W_IN*0.08), W_IN - int(W_IN*0.08) - PW)
                        q[j, :, ty:ty+PH, tx:tx+PW] = torch.clamp(q[j, :, ty:ty+PH, tx:tx+PW] + dp * ALPHA_P[0] * random.uniform(0.80, 1.25), 0.0, 1.0)
                    else:
                        # Procedural bright solder ball OR diffuse white stain (白渍)
                        cy = random.uniform(H_IN*0.10, H_IN*0.88); cx = random.uniform(W_IN*0.08, W_IN*0.92)
                        if random.random() < 0.65:
                            rad = random.uniform(H_IN*0.018, H_IN*0.045)
                            blob = torch.exp(-(((yy_f - cy)**2 + (xx_f - cx)**2) / (2.0 * (rad * 0.65)**2)))
                            q[j] = torch.clamp(q[j] + blob[None] * random.uniform(0.45, 0.90), 0.0, 1.0)
                        else:
                            ry = random.uniform(H_IN*0.03, H_IN*0.075); rx = random.uniform(W_IN*0.025, W_IN*0.06)
                            stain = torch.exp(-(((yy_f - cy)/ry)**2 + ((xx_f - cx)/rx)**2))
                            q[j] = torch.clamp(q[j] + stain[None] * random.uniform(0.22, 0.45), 0.0, 1.0)
                    yb[j] = 1.0

            # Photometric jitter + 25% Specular Flash Glare Immunity on clean samples!
            gain = torch.empty(B, 1, 1, 1, device=device).uniform_(0.88, 1.12)
            bias = torch.empty(B, 1, 1, 1, device=device).uniform_(-0.03, 0.03)
            q = torch.clamp(q * gain + bias, 0.0, 1.0)
            glare_ids = torch.where((yd < 0.5) & (yb < 0.5) & (torch.rand(B, device=device) < 0.25))[0]
            for j in glare_ids.tolist():
                gy = random.uniform(0, H_IN - 1); gx = random.uniform(0, W_IN - 1)
                sy = random.uniform(H_IN*0.20, H_IN*0.48); sx = random.uniform(W_IN*0.18, W_IN*0.48)
                gl = torch.exp(-(((yy_f - gy)/sy)**2 + ((xx_f - gx)/sx)**2)) * random.uniform(0.15, 0.50)
                q[j] = torch.clamp(q[j] + gl[None], 0.0, 1.0)

            # Joint flips & joint alignment-preserving roll
            hf = torch.rand(B, device=device) < 0.5
            if hf.any():
                q[hf] = torch.flip(q[hf], [3]); m[hf] = torch.flip(m[hf], [3]); mad[hf] = torch.flip(mad[hf], [3])
            vf = torch.rand(B, device=device) < 0.5
            if vf.any():
                q[vf] = torch.flip(q[vf], [2]); m[vf] = torch.flip(m[vf], [2]); mad[vf] = torch.flip(mad[vf], [2])
            dx = random.randint(-3, 3); dy = random.randint(-2, 2)
            if dx != 0 or dy != 0:
                q = torch.roll(q, shifts=(dy, dx), dims=(2, 3))
                m = torch.roll(m, shifts=(dy, dx), dims=(2, 3))
                mad = torch.roll(mad, shifts=(dy, dx), dims=(2, 3))

        # 15-Channel Optical-Physics Input: [Q, M, PosExcess, NegDeficit, |Q-M|/MAD]
        diff = (q - m) * (255.0 / 42.0)
        pos_ex  = torch.clamp(F.relu(diff), 0.0, 4.0)
        neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
        zdiff   = torch.clamp(torch.abs(q - m) / mad / 3.0, 0.0, 4.0)
        x15 = torch.cat([q, m, pos_ex, neg_def, zdiff], dim=1)
        return x15, torch.stack([yd, yb], dim=1), hn

    oof_p = np.zeros((N * R, 2), dtype=np.float32)
    oof_m = np.zeros((N * R, 2, MAP_H, MAP_W), dtype=np.float32)

    for fold in range(5):
        tf = time.time()
        va_mask = (B_flat % 5) == fold
        tr_idx = np.where(~va_mask)[0]
        va_idx = np.where(va_mask)[0]

        tr_dmg = [int(i) for i in tr_idx if Yd_flat[i] > 0.5]
        tr_deb = [int(i) for i in tr_idx if Yb_flat[i] > 0.5]
        tr_hn  = [int(i) for i in tr_idx if HN_flat[i] > 0.5]
        tr_neg = [int(i) for i in tr_idx if Ya_flat[i] < 0.5]

        # Class-balanced oversampling + 3x user-corrected Hard Negatives!
        tr_bal = np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 3, dtype=np.int64)
        tr_t = torch.from_numpy(tr_bal).to(device)
        va_t = torch.from_numpy(va_idx).long().to(device)

        # Build PURE same-fold Damage bank & PURE same-fold Debris bank (ZERO fold leakage, ZERO cross-class mixing!)
        dmg_list, deb_list = [], []
        for fi in tr_idx:
            if POS_192[fi, 0] < 0: continue
            cx = int(round(POS_192[fi, 0] * sx_pos)); cy = int(round(POS_192[fi, 1] * sy_pos))
            x1 = max(0, min(W_IN - PW, cx - PW // 2)); y1 = max(0, min(H_IN - PH, cy - PH // 2))
            dp = (Q_g[fi, :, y1:y1+PH, x1:x1+PW].float() - M_g[fi, :, y1:y1+PH, x1:x1+PW].float()) / 255.0
            if Yd_flat[fi] > 0.5 and Yb_flat[fi] < 0.5:
                dmg_list.append(dp)
            elif Yb_flat[fi] > 0.5 and Yd_flat[fi] < 0.5:
                deb_list.append(dp)
        dmg_bank = torch.stack(dmg_list, dim=0) if dmg_list else None
        deb_bank = torch.stack(deb_list, dim=0) if deb_list else None

        fold_p_s, fold_m_s = [], []
        for s_idx, seed in enumerate(seeds):
            random.seed(seed + fold * 19); np.random.seed(seed + fold * 19); torch.manual_seed(seed + fold * 19); torch.cuda.manual_seed_all(seed + fold * 19)
            model = RefDiffNetV6DualClass(width=1.25).to(device)
            ema = copy.deepcopy(model).eval()
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
            scaler = torch.amp.GradScaler('cuda')
            BATCH = 64

            for ep in range(epochs):
                model.train()
                perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
                for s in range(0, perm.numel() - BATCH + 1, BATCH):
                    x15, y2, hn = make_batch(perm[s:s+BATCH], True, dmg_bank, deb_bank)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda'):
                        logits2, smap2 = model(x15)  # (B, 2)
                        yt = y2 * 0.94 + 0.02
                        bce2 = F.binary_cross_entropy_with_logits(logits2, yt, reduction='none')  # (B, 2)
                        # Sample weights: 2.2x on user-confirmed Hard Negatives, 1.4x on cross-class contrast (Debris->Dmg=0)!
                        w_mat = torch.ones_like(bce2)
                        w_mat[hn > 0.5, :] = 2.2
                        # Extra penalty when Debris-only is mispredicted as Damage (directly fixes user's #1 complaint!)
                        deb_only = (y2[:, 1] > 0.5) & (y2[:, 0] < 0.5)
                        w_mat[deb_only, 0] = 1.6
                        dmg_only = (y2[:, 0] > 0.5) & (y2[:, 1] < 0.5)
                        w_mat[dmg_only, 1] = 1.4
                        loss_cls = (bce2 * w_mat).mean()

                        # Gentle hard-pixel suppression on clean normal samples (reduces multi-peak FP!)
                        clean_m = (y2[:, 0] < 0.5) & (y2[:, 1] < 0.5)
                        loss_hnm = torch.tensor(0.0, device=device)
                        if clean_m.any():
                            top6_c = smap2[clean_m].flatten(2).topk(6, dim=2).values
                            loss_hnm = F.binary_cross_entropy_with_logits(top6_c, torch.zeros_like(top6_c))
                        loss = loss_cls + 0.12 * loss_hnm
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()
                d_ema = 0.85 if ep >= 8 else 0.5
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.data.mul_(d_ema).add_(pm.data, alpha=1.0 - d_ema)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.data.copy_(bm.data)

            # 4x TTA OOF inference!
            ema.eval()
            vp_l, vm_l = [], []
            with torch.no_grad(), torch.amp.autocast('cuda'):
                for s in range(0, va_t.numel(), 64):
                    x15, _, _ = make_batch(va_t[s:s+64], False)
                    l0, m0 = ema(x15)
                    l1, m1 = ema(torch.flip(x15, [3]))
                    l2, m2 = ema(torch.flip(x15, [2]))
                    l3, m3 = ema(torch.flip(x15, [2, 3]))
                    p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
                    m = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1), [3]) + torch.flip(torch.sigmoid(m2), [2]) + torch.flip(torch.sigmoid(m3), [2, 3]))
                    vp_l.append(p.float().cpu().numpy()); vm_l.append(m.float().cpu().numpy())
            fold_p_s.append(np.concatenate(vp_l, 0))
            fold_m_s.append(np.concatenate(vm_l, 0))
            if s_idx == 0:
                torch.save({'fold': fold, 'state_dict': ema.state_dict(), 'arch': f'RefDiffNetV6DualClass_{tag}'},
                           os.path.join(V6_DIR, f'refdiff_v6dual_{tag}_fold{fold}.pt'))

        vp = np.mean(fold_p_s, axis=0)  # (M_va, 2)
        vm = np.mean(fold_m_s, axis=0)  # (M_va, 2, H, W)
        oof_p[va_idx] = vp; oof_m[va_idx] = vm
        p_any_f = 1.0 - (1.0 - vp[:, 0]) * (1.0 - vp[:, 1])
        print(f"  [{tag}] Fold {fold} (3 seeds, {time.time()-tf:.1f}s) | "
              f"ANY ROC={roc_auc_np(Ya_flat[va_idx], p_any_f):.4f} PR={pr_auc_np(Ya_flat[va_idx], p_any_f):.4f} | "
              f"DMG ROC={roc_auc_np(Yd_flat[va_idx], vp[:,0]):.4f} PR={pr_auc_np(Yd_flat[va_idx], vp[:,0]):.4f} | "
              f"DEB ROC={roc_auc_np(Yb_flat[va_idx], vp[:,1]):.4f} PR={pr_auc_np(Yb_flat[va_idx], vp[:,1]):.4f}")

    p_any = 1.0 - (1.0 - oof_p[:, 0]) * (1.0 - oof_p[:, 1])
    met = {
        'tag': tag,
        'any': dict(roc=round(roc_auc_np(Ya_flat, p_any), 4), pr=round(pr_auc_np(Ya_flat, p_any), 4),
                    r15=round(recall_at_fp(Ya_flat, p_any, 15), 4), r30=round(recall_at_fp(Ya_flat, p_any, 30), 4), r60=round(recall_at_fp(Ya_flat, p_any, 60), 4)),
        'dmg': dict(roc=round(roc_auc_np(Yd_flat, oof_p[:, 0]), 4), pr=round(pr_auc_np(Yd_flat, oof_p[:, 0]), 4),
                    r15=round(recall_at_fp(Yd_flat, oof_p[:, 0], 15), 4), r30=round(recall_at_fp(Yd_flat, oof_p[:, 0], 30), 4)),
        'deb': dict(roc=round(roc_auc_np(Yb_flat, oof_p[:, 1]), 4), pr=round(pr_auc_np(Yb_flat, oof_p[:, 1]), 4),
                    r15=round(recall_at_fp(Yb_flat, oof_p[:, 1], 15), 4), r30=round(recall_at_fp(Yb_flat, oof_p[:, 1], 30), 4)),
    }
    print(f"==> [{tag}] 5-FOLD STRICT OOF ({time.time()-ts:.1f}s):")
    print(f"    ANY-DEFECT: ROC={met['any']['roc']:.4f} | PR={met['any']['pr']:.4f} | R@15={met['any']['r15']:.3f} | R@30={met['any']['r30']:.3f} | R@60={met['any']['r60']:.3f}")
    print(f"    DAMAGE(损伤): ROC={met['dmg']['roc']:.4f} | PR={met['dmg']['pr']:.4f} | R@15={met['dmg']['r15']:.3f} | R@30={met['dmg']['r30']:.3f}")
    print(f"    DEBRIS(异物): ROC={met['deb']['roc']:.4f} | PR={met['deb']['pr']:.4f} | R@15={met['deb']['r15']:.3f} | R@30={met['deb']['r30']:.3f}\n")
    return oof_p, oof_m, met

p128, m128, met128 = run_scale(gd['Q128'], gd['M128'], gd['MAD128'], 128, 256, seeds=(42, 137, 2026), epochs=28, tag="128x256")
p192, m192, met192 = run_scale(gd['Q192'], gd['M192'], gd['MAD192'], 192, 384, seeds=(77, 314, 999),  epochs=28, tag="192x384")

p_dual = 0.50 * p128 + 0.50 * p192
p_any_d = 1.0 - (1.0 - p_dual[:, 0]) * (1.0 - p_dual[:, 1])
print("=====================================================================================================")
print(" STEP 2 RESULT: RefDiffNet-v6-DualClass DUAL-SCALE (STRICT 5-FOLD BOARD-LEVEL OOF, 271 POS)")
print("=====================================================================================================")
print(f"  ANY-DEFECT  | ROC={roc_auc_np(Ya_flat, p_any_d):.4f} | PR={pr_auc_np(Ya_flat, p_any_d):.4f} | R@15={recall_at_fp(Ya_flat, p_any_d, 15):.3f} | R@30={recall_at_fp(Ya_flat, p_any_d, 30):.3f} | R@60={recall_at_fp(Ya_flat, p_any_d, 60):.3f}")
print(f"  DAMAGE(损伤)| ROC={roc_auc_np(Yd_flat, p_dual[:,0]):.4f} | PR={pr_auc_np(Yd_flat, p_dual[:,0]):.4f} | R@15={recall_at_fp(Yd_flat, p_dual[:,0], 15):.3f} | R@30={recall_at_fp(Yd_flat, p_dual[:,0], 30):.3f}")
print(f"  DEBRIS(异物)| ROC={roc_auc_np(Yb_flat, p_dual[:,1]):.4f} | PR={pr_auc_np(Yb_flat, p_dual[:,1]):.4f} | R@15={recall_at_fp(Yb_flat, p_dual[:,1], 15):.3f} | R@30={recall_at_fp(Yb_flat, p_dual[:,1], 30):.3f}")

np.savez_compressed(
    os.path.join(V6_DIR, 'refdiff_v6dual_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    p128=p128.reshape(N, R, 2), m128=m128.reshape(N, R, 2, 16, 32),
    p192=p192.reshape(N, R, 2), m192=m192.reshape(N, R, 2, 24, 48),
    p_dual=p_dual.reshape(N, R, 2),
)
with open(os.path.join(V6_DIR, 'v6_step2_metrics.json'), 'w') as f:
    json.dump({'s128': met128, 's192': met192, 'elapsed_s': round(time.time()-t0, 1)}, f, indent=2)
print(f"Step 2 TOTAL elapsed: {time.time()-t0:.1f}s!")
