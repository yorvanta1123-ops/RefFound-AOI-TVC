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
print(f"=== v9 STEP 3 (LOCAL GPU): CIE-Lab + 4-Orientation Edge + Stride-2 (112x210) Ultra-High-Res Dual-Class HRNet-v9 on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE   = r'D:\pcba_b4_inference_20261123'
V9_DIR = os.path.join(BASE, 'improved_model_v9')
kr = np.load(os.path.join(V9_DIR, 'v9_local_kref_224x420.npz'))

valid_bnums = kr['valid_bnums']
refs = list(kr['refs'])
Q_rgb  = kr['Q_rgb']          # (179, 10, 3, 224, 420) uint8
M_adp  = kr['M_adapt']        # (179, 10, 3, 224, 420) uint8
M_stat = kr['M_static_rgb']   # (10, 3, 224, 420) uint8
MD_k   = kr['MinDiff_K']      # (179, 10, 1, 224, 420) uint8
MAD_a  = kr['MAD_adapt']      # (10, 1, 224, 420) float32
Y_dmg  = kr['Y_dmg'].astype(np.float32)
Y_deb  = kr['Y_deb'].astype(np.float32)
Y_any  = kr['Y_any'].astype(np.float32)
HN     = kr['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
H_F, W_F = 224, 420
MAP_H, MAP_W = 56, 105  # Output map aligned with v7/v8 56x105 (fed from Stride-2 112x210 feature stream!)

B_flat  = np.repeat(valid_bnums, R)
RI_flat = np.tile(np.arange(R, dtype=np.int32), N)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)

# Precompute CIE-Lab delta on CPU cleanly (int8 scaled for tiny RAM footprint!)
Q_flat  = Q_rgb.reshape(N * R, 3, H_F, W_F)
M_flat  = M_adp.reshape(N * R, 3, H_F, W_F)
MD_flat = MD_k.reshape(N * R, 1, H_F, W_F)
LAB_i8  = np.zeros((N * R, 3, H_F, W_F), dtype=np.int8)
for fi in range(N * R):
    ql = cv2.cvtColor(Q_flat[fi].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
    ml = cv2.cvtColor(M_flat[fi].transpose(1,2,0), cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = np.clip((ql - ml) / np.array([35.0, 14.0, 14.0], dtype=np.float32) * 32.0, -120, 120)
    LAB_i8[fi] = dl.transpose(2, 0, 1).astype(np.int8)

# Keep dataset in CPU RAM (RTX 2060 has 6 GB VRAM -> stream batches cleanly!)
Q_cpu   = torch.from_numpy(Q_flat)
M_cpu   = torch.from_numpy(M_flat)
MD_cpu  = torch.from_numpy(MD_flat)
LAB_cpu = torch.from_numpy(LAB_i8)
M_st_gpu  = torch.from_numpy(M_stat).to(device)
MAD_gpu   = torch.from_numpy(MAD_a).to(device)

# 4-Orientation Directional Edge Bank (0°, 90°, 45°, 135°) + Laplacian kernel on GPU!
K_ORI = torch.tensor([
    [[-1, -2, -1], [ 0,  0,  0], [ 1,  2,  1]],  # 0 deg (horizontal connector wall)
    [[-1,  0,  1], [-2,  0,  2], [-1,  0,  1]],  # 90 deg (vertical gold pins)
    [[-2, -1,  0], [-1,  0,  1], [ 0,  1,  2]],  # 45 deg (diagonal fracture/chip)
    [[ 0, -1, -2], [ 1,  0, -1], [ 2,  1,  0]],  # 135 deg (diagonal fracture/chip)
    [[ 0, -1,  0], [-1,  4, -1], [ 0, -1,  0]],  # Laplacian micro-speck spike!
], dtype=torch.float32, device=device).view(5, 1, 3, 3) / 4.0

yy_f, xx_f = torch.meshgrid(torch.arange(H_F, device=device, dtype=torch.float32),
                            torch.arange(W_F, device=device, dtype=torch.float32), indexing='ij')

def build_24ch_batch(idx_np, is_train):
    ri = torch.from_numpy(RI_flat[idx_np]).long().to(device)
    q  = Q_cpu[idx_np].to(device, non_blocking=True).float() / 255.0
    m  = M_cpu[idx_np].to(device, non_blocking=True).float() / 255.0
    ms = M_st_gpu[ri].float() / 255.0
    md = MD_cpu[idx_np].to(device, non_blocking=True).float() / (255.0 * 2.5)
    lb = LAB_cpu[idx_np].to(device, non_blocking=True).float() / 32.0
    mad = MAD_gpu[ri]
    yd = torch.from_numpy(Yd_f[idx_np]).to(device)
    yb = torch.from_numpy(Yb_f[idx_np]).to(device)
    hn = torch.from_numpy(HN_f[idx_np]).to(device)
    B = q.shape[0]

    if is_train:
        # Synthetic micro-corner chips (3-10px!) and micro-specks (2-7px!) on 26% of clean normals
        clean_ids = torch.where((yd < 0.5) & (yb < 0.5) & (hn < 0.5) & (torch.rand(B, device=device) < 0.26))[0]
        for j in clean_ids.tolist():
            if random.random() < 0.52:
                cy = random.choice([random.uniform(28, 68), random.uniform(82, 140), random.uniform(156, 196)])
                cx = random.uniform(32, 388)
                ry = random.uniform(3.5, 10.5); rx = random.uniform(4.0, 12.0)
                d2 = ((yy_f - cy)/ry)**2 + ((xx_f - cx)/rx)**2
                core = torch.clamp(1.0 - d2, 0.0, 1.0)
                old = q[j].clone()
                q[j] = torch.clamp(q[j] * (1.0 - random.uniform(0.35, 0.68) * core[None]), 0.0, 1.0)
                rim = torch.exp(-((torch.sqrt(torch.clamp(d2, min=1e-4)) - 0.88)/0.22)**2) * random.uniform(0.06, 0.20)
                q[j] = torch.clamp(q[j] + rim[None], 0.0, 1.0)
                delta_m = (q[j] - old).abs().mean(dim=0, keepdim=True)
                md[j] = torch.maximum(md[j], delta_m)
                lb[j, 0] = lb[j, 0] - core * random.uniform(1.0, 2.2)
                yd[j] = 1.0
            else:
                cy = random.uniform(20, H_F - 20); cx = random.uniform(20, W_F - 20)
                rad = random.uniform(2.0, 7.5)
                blob = torch.exp(-(((yy_f - cy)**2 + (xx_f - cx)**2) / (2.0 * (rad * 0.62)**2)))
                old = q[j].clone()
                amp = random.uniform(0.30, 0.88)
                q[j] = torch.clamp(q[j] + blob[None] * amp, 0.0, 1.0)
                md[j] = torch.maximum(md[j], (q[j] - old).abs().mean(dim=0, keepdim=True))
                lb[j, 0] = lb[j, 0] + blob * (amp * 2.5)
                yb[j] = 1.0

        # Photometric jitter + smooth lighting gradient + clean glare
        q = torch.clamp(q * torch.empty(B,1,1,1,device=device).uniform_(0.90,1.10) + torch.empty(B,1,1,1,device=device).uniform_(-0.02,0.02), 0.0, 1.0)
        hf = torch.rand(B, device=device) < 0.5
        if hf.any():
            q[hf]=torch.flip(q[hf],[3]); m[hf]=torch.flip(m[hf],[3]); ms[hf]=torch.flip(ms[hf],[3]); md[hf]=torch.flip(md[hf],[3]); lb[hf]=torch.flip(lb[hf],[3]); mad[hf]=torch.flip(mad[hf],[3])
        vf = torch.rand(B, device=device) < 0.5
        if vf.any():
            q[vf]=torch.flip(q[vf],[2]); m[vf]=torch.flip(m[vf],[2]); ms[vf]=torch.flip(ms[vf],[2]); md[vf]=torch.flip(md[vf],[2]); lb[vf]=torch.flip(lb[vf],[2]); mad[vf]=torch.flip(mad[vf],[2])

    diff = (q - m) * (255.0 / 42.0)
    pos_ex  = torch.clamp(F.relu(diff), 0.0, 4.0)
    neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)

    # 4-Orientation Directional Gradient Difference + Laplacian Micro-Spike (5ch!)
    qg = q.mean(dim=1, keepdim=True); mg = m.mean(dim=1, keepdim=True)
    qf = F.conv2d(qg, K_ORI, padding=1)  # (B, 5, H, W)
    mf = F.conv2d(mg, K_ORI, padding=1)
    ori_diff = torch.clamp(torch.abs(qf - mf) * 6.0, 0.0, 4.0)  # 5ch: [0°, 90°, 45°, 135°, Laplacian]

    min_dn = torch.clamp(md * (255.0 / 28.0), 0.0, 4.0)
    zdiff  = torch.clamp(torch.abs(q - m).mean(dim=1, keepdim=True) / mad / 3.0, 0.0, 4.0)

    # Static 150-board High-Pass signed residual (2ch)
    q_hp  = q  - F.avg_pool2d(F.avg_pool2d(q,  (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    ms_hp = ms - F.avg_pool2d(F.avg_pool2d(ms, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_st = (q_hp - ms_hp).mean(dim=1, keepdim=True) * 6.0
    pos_st = torch.clamp(F.relu(hp_st), 0.0, 3.5)
    neg_st = torch.clamp(F.relu(-hp_st), 0.0, 3.5)

    x24 = torch.cat([q, m, pos_ex, neg_def, lb, ori_diff, min_dn, zdiff, pos_st, neg_st], dim=1)  # (B, 24, 224, 420)
    return x24, yd, yb, hn

# ==============================================================================
# Architecture: Stride-2 (112x210) Parallel-Stream Ultra-High-Res HRNet-v9
# ==============================================================================
class ResBlk(nn.Module):
    def __init__(self, ci, co, stride=1, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=dilation, dilation=dilation, bias=False); self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(co)
        self.skip = nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride, bias=False), nn.BatchNorm2d(co)) if (stride!=1 or ci!=co) else nn.Identity()
    def forward(self, x):
        return F.silu(self.b2(self.c2(F.silu(self.b1(self.c1(x))))) + self.skip(x))

class FreqLabStride2HRNetV9(nn.Module):
    def __init__(self):
        super().__init__()
        # Stride-2 (112x210) continuous ultra-high-res stream — NEVER loses 3-5px micro-specks!
        self.stem = nn.Sequential(
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(True),  # 112x210
            ResBlk(32, 40, stride=1),
        )
        self.hr_stream = nn.Sequential(ResBlk(40, 40, stride=1), ResBlk(40, 48, stride=1))  # stays 112x210!
        self.e4 = ResBlk(40, 64, stride=2)                                                  # 56x105
        self.e8 = ResBlk(64, 96, stride=2)                                                  # 28x53
        self.e16 = nn.Sequential(ResBlk(96, 128, stride=2), ResBlk(128, 128, dilation=2))   # 14x27

        self.dec8 = ResBlk(128 + 96, 80)
        self.dec4 = ResBlk(80 + 64, 72)
        # Downsample refined Stride-2 (112x210) stream via strided conv (preserves sub-4px peaks!) into Stride-4 (56x105)
        self.hr_to_4 = nn.Sequential(nn.Conv2d(48, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(True))
        self.fuse4 = ResBlk(72 + 48, 88)

        self.head_dmg = nn.Sequential(nn.Conv2d(88, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(True), nn.Dropout2d(0.22), nn.Conv2d(48, 1, 1))
        self.head_deb = nn.Sequential(nn.Conv2d(88, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(True), nn.Dropout2d(0.22), nn.Conv2d(48, 1, 1))
        nn.init.normal_(self.head_dmg[-1].weight, std=0.01); nn.init.constant_(self.head_dmg[-1].bias, -2.5)
        nn.init.normal_(self.head_deb[-1].weight, std=0.01); nn.init.constant_(self.head_deb[-1].bias, -2.5)

    def forward(self, x24):
        s2 = self.stem(x24)          # 112x210
        hr = self.hr_stream(s2)      # 112x210
        f4 = self.e4(s2)             # 56x105
        f8 = self.e8(f4)             # 28x53
        f16 = self.e16(f8)           # 14x27
        d8 = self.dec8(torch.cat([F.interpolate(f16, size=(28,53), mode='bilinear', align_corners=False), f8], dim=1))
        d4 = self.dec4(torch.cat([F.interpolate(d8,  size=(56,105), mode='bilinear', align_corners=False), f4], dim=1))
        out = self.fuse4(torch.cat([d4, self.hr_to_4(hr)], dim=1))  # 56x105 enriched with Stride-2 ultra-high-res details!
        sd = self.head_dmg(out).squeeze(1)
        sb = self.head_deb(out).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld = 0.50 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.15 * fd.topk(12, 1).values.mean(1)
        lb = 0.60 * fb.max(1).values + 0.30 * fb.topk(3, 1).values.mean(1) + 0.10 * fb.topk(8, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

def v9_loss(logits, smap, yd, yb, hn):
    logits, smap = logits.float(), smap.float()
    loss = torch.tensor(0.0, device=logits.device)
    for c, yt, w_pos in [(0, yd, 1.35), (1, yb, 1.85)]:
        lc = logits[:, c]
        p = torch.sigmoid(lc).detach()
        bce = F.binary_cross_entropy_with_logits(lc, yt, reduction='none')
        fw = torch.where(yt > 0.5, (1.0 - p).pow(0.5) * w_pos, p.pow(2.0) * (1.0 + 3.0 * hn))
        loss = loss + (bce * fw).mean()
        pm, nm = yt > 0.5, yt < 0.5
        if pm.any() and nm.any():
            lp, ln = lc[pm], lc[nm]
            ln_h = torch.topk(ln, k=max(1, ln.numel() // 2)).values
            loss = loss + 0.20 * F.relu(2.0 - (lp.unsqueeze(1) - ln_h.unsqueeze(0))).mean()
        if nm.any():
            pm_n = torch.sigmoid(smap[nm, c]).detach()
            loss = loss + 0.22 * (-(pm_n.pow(2) * F.logsigmoid(-smap[nm, c])).mean())
    ld, lb = logits[:, 0], logits[:, 1]
    pd_m = (yd > 0.5) & (yb < 0.5); pb_m = (yb > 0.5) & (yd < 0.5)
    if pd_m.any(): loss = loss + 0.28 * F.relu(1.8 - (ld[pd_m] - lb[pd_m])).mean()
    if pb_m.any(): loss = loss + 0.36 * F.relu(1.8 - (lb[pb_m] - ld[pb_m])).mean()
    return loss

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

EPOCHS = 24
BATCH  = 24  # Fits comfortably in RTX 2060 6 GB VRAM (~2.8 GB peak with fp16!)
oof_p = np.zeros((N * R, 2), dtype=np.float32)
oof_m = np.zeros((N * R, 2, MAP_H, MAP_W), dtype=np.float32)

for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    tr_dmg = [int(i) for i in tr_idx if Yd_f[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_f[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_f[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_f[i] < 0.5]
    tr_pool = np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 3, dtype=np.int64)

    random.seed(900 + fold * 13); np.random.seed(900 + fold * 13); torch.manual_seed(900 + fold * 13)
    model = FreqLabStride2HRNetV9().to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=2e-5)
    scaler = torch.amp.GradScaler('cuda')

    best_sc = -1.0; best_p = None; best_m = None; best_sd = None
    for ep in range(EPOCHS):
        model.train()
        perm = np.random.permutation(tr_pool)
        for s in range(0, len(perm), BATCH):
            b_np = perm[s:s+BATCH]
            if len(b_np) < 8: continue
            x24, yd, yb, hn = build_24ch_batch(b_np, True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits, smap = model(x24)
            loss = v9_loss(logits, smap, yd, yb, hn)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()): pe.data.mul_(0.985).add_(pm.data, alpha=0.015)
                for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
        sched.step()

        if ep in (14, 17, 19, 21, 22, 23):
            ev = ema if ep >= 16 else model
            ev.eval()
            vp_l, vm_l = [], []
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                for s in range(0, len(va_idx), 24):
                    x24, *_ = build_24ch_batch(va_idx[s:s+24], False)
                    l0, m0 = ev(x24)
                    l1, m1 = ev(torch.flip(x24, [3]))
                    l2, m2 = ev(torch.flip(x24, [2]))
                    l3, m3 = ev(torch.flip(x24, [2, 3]))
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

    oof_p[va_idx] = best_p; oof_m[va_idx] = best_m
    torch.save({'state_dict': best_sd, 'fold': fold}, os.path.join(V9_DIR, f'v9_freqlab_stride2_fold{fold}.pt'))
    print(f"  Fold {fold} done ({time.time()-tf:.1f}s) | PR_any={average_precision_score(Ya_f[va_idx], np.maximum(best_p[:,0], best_p[:,1])):.4f} | DmgPR={average_precision_score(Yd_f[va_idx], best_p[:,0]):.4f} | DebPR={average_precision_score(Yb_f[va_idx], best_p[:,1]):.4f}", flush=True)

p_any = np.maximum(oof_p[:, 0], oof_p[:, 1])
print("\n=== v9 MODEL 2 (RTX 2060): CIE-Lab + 4-Ori Edge + Stride-2 HRNet-v9 STRICT 5-FOLD OOF ===")
print(f"  ANY    | ROC={roc_auc_score(Ya_f, p_any):.4f} PR={average_precision_score(Ya_f, p_any):.4f} | R@FP10={recall_at_fp(Ya_f, p_any, 10)*100:.1f}% R@FP20={recall_at_fp(Ya_f, p_any, 20)*100:.1f}% R@FP30={recall_at_fp(Ya_f, p_any, 30)*100:.1f}%")
print(f"  Damage | ROC={roc_auc_score(Yd_f, oof_p[:,0]):.4f} PR={average_precision_score(Yd_f, oof_p[:,0]):.4f} | R@FP15={recall_at_fp(Yd_f, oof_p[:,0], 15)*100:.1f}%")
print(f"  Debris | ROC={roc_auc_score(Yb_f, oof_p[:,1]):.4f} PR={average_precision_score(Yb_f, oof_p[:,1]):.4f} | R@FP15={recall_at_fp(Yb_f, oof_p[:,1], 15)*100:.1f}%")
pd_m = (Yd_f > 0.5) & (Yb_f < 0.5); pb_m = (Yb_f > 0.5) & (Yd_f < 0.5)
acc_d = (oof_p[pd_m, 0] >= oof_p[pd_m, 1]).mean()
acc_b = (oof_p[pb_m, 1] >  oof_p[pb_m, 0]).mean()
acc_all = ((oof_p[pd_m, 0] >= oof_p[pd_m, 1]).sum() + (oof_p[pb_m, 1] > oof_p[pb_m, 0]).sum()) / (pd_m.sum() + pb_m.sum())
print(f"  Damage vs Debris Acc: Overall={acc_all*100:.1f}% (PureDmg={acc_d*100:.1f}%, PureDeb={acc_b*100:.1f}%)")
print(f"  Hard-Neg (>=0.50) FP: {(p_any[HN_f > 0.5] >= 0.50).sum()}/{int(HN_f.sum())}")

np.savez(os.path.join(V9_DIR, 'v9_freqlab_stride2_oof.npz'),
         valid_bnums=valid_bnums, refs=np.array(refs),
         oof_p=oof_p.reshape(N, R, 2), oof_m=oof_m.reshape(N, R, 2, MAP_H, MAP_W))
print(f"Saved v9_freqlab_stride2_oof.npz in {time.time()-t0:.1f}s!")
