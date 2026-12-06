# -*- coding: utf-8 -*-
"""
Controlled 5-Fold Synthetic Specular-Glare Ablation on Local RTX 2060 (6GB):
  Siamese-ConvNeXtB-IN22K with p_glare = 0% vs frozen v13 p_glare = 35%.
Strictly identical architecture, board-grouped 5-fold split (board_id % 5),
seeds (42 + fold * 17), epochs=12, bs=10, AdamW (lr_bb=6e-5, lr_head=5e-4),
focal BCE + 2.5x HN weight + 0.08 hm_reg, and last-2-epoch 4x flip TTA as
v13_step2b_finetuned_siamese_convnext_fpn.py.
Saves per-fold checkpoint progress to siamese_cnxt_noglare_oof.npz.
"""
import os, json, time, gc, random
os.environ['HF_HOME'] = r'D:\pcba_b4_inference_20261123\.hf_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TORCH_HOME'] = r'D:\pcba_b4_inference_20261123\.torch_cache'

import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import roc_auc_score as roc, average_precision_score as pr

torch.backends.cudnn.benchmark = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda', 'Expected local CUDA GPU!'

BASE    = r'D:\pcba_b4_inference_20261123'
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V13_DIR = os.path.join(BASE, 'improved_model_v13')
OUT_DIR = os.path.join(V13_DIR, 'reviewer_experiments')
os.makedirs(OUT_DIR, exist_ok=True)

OOF_NPZ  = os.path.join(OUT_DIR, 'siamese_cnxt_noglare_oof.npz')
ABL_JSON = os.path.join(OUT_DIR, 'glare_ablation_results.json')
GPU_JSON = os.path.join(OUT_DIR, 'reviewer_gpu_results.json')

print(f'=== Controlled 5-Fold Glare Ablation (p_glare=0% vs 35%) on {torch.cuda.get_device_name(0)} ===', flush=True)
t_all = time.time()

kr = np.load(os.path.join(V9_DIR, 'v9_local_kref_224x420.npz'))
valid_bnums = kr['valid_bnums']
Q_rgb = kr['Q_rgb']
M_adp = kr['M_adapt']
MD_k  = kr['MinDiff_K']
Y_dmg = kr['Y_dmg'].astype(np.float32)
Y_deb = kr['Y_deb'].astype(np.float32)
Y_any = kr['Y_any'].astype(np.float32)
HN    = kr['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
F_flat = B_flat % 5
Ya_f, Yd_f, Yb_f, HN_f = Y_any.reshape(-1), Y_dmg.reshape(-1), Y_deb.reshape(-1), HN.reshape(-1)
Q_flat = Q_rgb.reshape(n_tot, 3, 224, 420)
M_flat = M_adp.reshape(n_tot, 3, 224, 420)
MD_flat = MD_k.reshape(n_tot, 1, 224, 420)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

def set_seed(sd):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

def thr_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]; sc = y_score[order]
    fps = np.cumsum(1.0 - yt)
    valid = np.where(fps <= max_fp)[0]
    return float(sc[valid[-1]]) if len(valid) else float(sc[0] + 1.0)

def eval_dual(tag, pa, pd, pb):
    f_rocs, f_prs = [], []
    for f in range(5):
        m = (F_flat == f)
        f_rocs.append(roc(Ya_f[m], pa[m]) * 100.0)
        f_prs.append(pr(Ya_f[m], pa[m]) * 100.0)
    t30 = thr_at_fp(Ya_f, pa, 30)
    pa_2d = pa.reshape(N, R)
    yb_def = (Y_any.max(axis=1) > 0.5)
    brd_max = pa_2d.max(axis=1)
    def_loc_30 = int((brd_max[yb_def] >= t30).sum())
    nrm_alm_30 = int((brd_max[~yb_def] >= t30).sum())
    hn_mask = (HN_f > 0.5)
    res = {
        'tag': tag,
        'any_roc': round(roc(Ya_f, pa) * 100.0, 2),
        'any_pr': round(pr(Ya_f, pa) * 100.0, 2),
        'fold_roc_mean': round(float(np.mean(f_rocs)), 2),
        'fold_roc_std': round(float(np.std(f_rocs, ddof=1)), 2),
        'fold_pr_mean': round(float(np.mean(f_prs)), 2),
        'fold_pr_std': round(float(np.std(f_prs, ddof=1)), 2),
        'r_fp10': round(recall_at_fp(Ya_f, pa, 10) * 100.0, 2),
        'r_fp30': round(recall_at_fp(Ya_f, pa, 30) * 100.0, 2),
        'r_fp60': round(recall_at_fp(Ya_f, pa, 60) * 100.0, 2),
        'board_loc_fp30': round(def_loc_30 / int(yb_def.sum()) * 100.0, 2),
        'board_loc_fp30_cnt': f'{def_loc_30}/{int(yb_def.sum())}',
        'norm_board_fp30_cnt': f'{nrm_alm_30}/{int((~yb_def).sum())}',
        'hn_fp50': int((pa[hn_mask] >= 0.50).sum()),
        'hn_fp30_thr': int((pa[hn_mask] >= t30).sum()),
        'hn_mean_prob': round(float(pa[hn_mask].mean()), 4),
        'hn_max_prob': round(float(pa[hn_mask].max()), 4),
        'dmg_roc': round(roc(Yd_f, pd) * 100.0, 2),
        'dmg_pr': round(pr(Yd_f, pd) * 100.0, 2),
        'dmg_r_fp15': round(recall_at_fp(Yd_f, pd, 15) * 100.0, 2),
        'dmg_r_fp30_clsneg': round(recall_at_fp(Yd_f, pd, 30) * 100.0, 2),
        'deb_roc': round(roc(Yb_f, pb) * 100.0, 2),
        'deb_pr': round(pr(Yb_f, pb) * 100.0, 2),
        'deb_r_fp15': round(recall_at_fp(Yb_f, pb, 15) * 100.0, 2),
        'deb_r_fp30_clsneg': round(recall_at_fp(Yb_f, pb, 30) * 100.0, 2),
    }
    print(
        f'  [{tag}] ANY ROC={res["any_roc"]:.2f} ({res["fold_roc_mean"]:.2f}±{res["fold_roc_std"]:.2f}) '
        f'PR={res["any_pr"]:.2f} ({res["fold_pr_mean"]:.2f}±{res["fold_pr_std"]:.2f}) | '
        f'R@10={res["r_fp10"]:.2f} R@30={res["r_fp30"]:.2f} R@60={res["r_fp60"]:.2f} | '
        f'Brd@30={res["board_loc_fp30_cnt"]} Nrm@30={res["norm_board_fp30_cnt"]} | '
        f'HN@0.5={res["hn_fp50"]}/22 (mean={res["hn_mean_prob"]:.4f}) | '
        f'DMG PR={res["dmg_pr"]:.2f} DEB PR={res["deb_pr"]:.2f}',
        flush=True
    )
    return res

def paired_board_bootstrap(y_2d, s_a_2d, s_b_2d, metric_fn, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    diffs = []
    n_b = y_2d.shape[0]
    for _ in range(n_boot):
        idx = rng.integers(0, n_b, size=n_b)
        yt = y_2d[idx].reshape(-1)
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        sa = s_a_2d[idx].reshape(-1)
        sb = s_b_2d[idx].reshape(-1)
        diffs.append((metric_fn(yt, sa) - metric_fn(yt, sb)) * 100.0)
    diffs = np.array(diffs, dtype=np.float64)
    p_two = float(2.0 * min((diffs <= 0.0).mean(), (diffs >= 0.0).mean()))
    return {
        'delta_pct': round(float(diffs.mean()), 3),
        'ci95_low': round(float(np.percentile(diffs, 2.5)), 3),
        'ci95_high': round(float(np.percentile(diffs, 97.5)), 3),
        'p_two_sided': round(min(1.0, p_two), 4),
    }

class SiameseDiffDatasetAbl(Dataset):
    def __init__(self, idxs, is_train=True, glare_prob=0.0):
        self.idxs = idxs; self.is_train = is_train; self.glare_prob = glare_prob
    def __len__(self): return len(self.idxs)
    def __getitem__(self, k):
        i = int(self.idxs[k])
        q = Q_flat[i].astype(np.float32) / 255.0
        m = M_flat[i].astype(np.float32) / 255.0
        md = MD_flat[i].astype(np.float32) / 255.0
        yd, yb, ya, hn = Yd_f[i], Yb_f[i], Ya_f[i], HN_f[i]
        if self.is_train:
            if random.random() < 0.5:
                q = q[:, :, ::-1].copy(); m = m[:, :, ::-1].copy(); md = md[:, :, ::-1].copy()
            if random.random() < 0.5:
                q = q[:, ::-1, :].copy(); m = m[:, ::-1, :].copy(); md = md[:, ::-1, :].copy()
            if random.random() < 0.65:
                dy, dx = random.randint(-6, 6), random.randint(-6, 6)
                q = np.roll(q, (dy, dx), axis=(1, 2)); m = np.roll(m, (dy, dx), axis=(1, 2)); md = np.roll(md, (dy, dx), axis=(1, 2))
            if random.random() < 0.5:
                jdy, jdx = random.randint(-2, 2), random.randint(-2, 2)
                q = np.roll(q, (jdy, jdx), axis=(1, 2))
            if random.random() < 0.7:
                gain = random.uniform(0.88, 1.12); bias = random.uniform(-0.04, 0.04)
                q = np.clip(q * gain + bias, 0.0, 1.0)
            # p_glare = 0.0 disables synthetic glare injection completely
            if ya < 0.5 and self.glare_prob > 0.0 and random.random() < self.glare_prob:
                cy = random.randint(25, 198); cx = random.randint(35, 384)
                ry = random.randint(4, 14); rx = random.randint(4, 16)
                yy, xx = np.ogrid[:224, :420]
                blob = np.exp(-0.5 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)).astype(np.float32)
                amp = random.uniform(0.18, 0.45)
                q = np.clip(q + amp * blob[None, :, :], 0.0, 1.0)
                md = np.clip(md + 0.6 * amp * blob[None, :, :], 0.0, 1.0)
        qn = (q - IMAGENET_MEAN) / IMAGENET_STD
        mn = (m - IMAGENET_MEAN) / IMAGENET_STD
        pix_diff = np.concatenate([np.maximum(q - m, 0.0) * 3.0, np.maximum(m - q, 0.0) * 3.0, md * 3.0], axis=0)
        return (
            torch.from_numpy(qn), torch.from_numpy(mn), torch.from_numpy(pix_diff),
            torch.tensor([yd, yb, ya], dtype=torch.float32),
            torch.tensor(hn, dtype=torch.float32),
        )

class ShiftTolDiffBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(c_in * 2 + 1, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.GELU(),
        )
    def forward(self, fq, fm):
        fq_n, fm_n = F.normalize(fq, dim=1, eps=1e-5), F.normalize(fm, dim=1, eps=1e-5)
        best_sim = (fq_n * fm_n).sum(dim=1, keepdim=True); best_fm = fm
        for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
            sim = (fq_n * torch.roll(fm_n, (dy, dx), dims=(2, 3))).sum(dim=1, keepdim=True)
            upd = sim > best_sim
            best_sim = torch.where(upd, sim, best_sim)
            best_fm  = torch.where(upd, torch.roll(fm, (dy, dx), dims=(2, 3)), best_fm)
        ds = fq - best_fm
        return self.proj(torch.cat([ds, ds.abs(), (1.0 - best_sim).clamp(0.0, 2.0)], dim=1))

class SiamesePretrainedFPN(nn.Module):
    def __init__(self, backbone_name='convnext_base.fb_in22k_ft_in1k'):
        super().__init__()
        self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(0, 1, 2))
        chs = self.enc.feature_info.channels()
        for n, p in self.enc.named_parameters():
            if not n.startswith('stages_2'):
                p.requires_grad = False
        self.d0 = ShiftTolDiffBlock(chs[0], 96)
        self.d1 = ShiftTolDiffBlock(chs[1], 128)
        self.d2 = ShiftTolDiffBlock(chs[2], 128)
        self.pix_stem = nn.Sequential(
            nn.Conv2d(7, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(96 + 128 + 128 + 48, 160, 3, padding=1, bias=False), nn.BatchNorm2d(160), nn.GELU(), nn.Dropout2d(0.15),
            nn.Conv2d(160, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
        )
        self.hm_head = nn.Conv2d(128, 3, 1)
        self.att_gate = nn.Conv2d(128, 3, 1)
        self.cls_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(128 * 3 + 6, 3))
    def forward(self, q, m, pix_d):
        fq0, fq1, fq2 = self.enc(q)
        with torch.no_grad():
            fm0, fm1, fm2 = self.enc(m)
        t0, t1, t2, tp = self.d0(fq0, fm0), self.d1(fq1, fm1), self.d2(fq2, fm2), self.pix_stem(pix_d)
        H4, W4 = tp.shape[-2], tp.shape[-1]
        if t0.shape[-2:] != (H4, W4): t0 = F.interpolate(t0, (H4, W4), mode='bilinear', align_corners=False)
        feat = self.fuse(torch.cat([
            t0,
            F.interpolate(t1, (H4, W4), mode='bilinear', align_corners=False),
            F.interpolate(t2, (H4, W4), mode='bilinear', align_corners=False),
            tp,
        ], dim=1))
        hm = self.hm_head(feat)
        hm_in = hm[:, :, 2:-2, 2:-2]; B_sz = hm_in.shape[0]; hf = hm_in.reshape(B_sz, 3, -1)
        top5, mx1 = torch.topk(hf, k=5, dim=2).values.mean(dim=2), hf.max(dim=2).values
        w_att = F.softmax(self.att_gate(feat[:, :, 2:-2, 2:-2]).reshape(B_sz, 3, -1), dim=2)
        pooled = torch.bmm(w_att, feat[:, :, 2:-2, 2:-2].reshape(B_sz, 128, -1).transpose(1, 2)).reshape(B_sz, 128 * 3)
        return 0.55 * top5 + 0.45 * self.cls_head(torch.cat([pooled, top5, mx1], dim=1)), hm

# Resume-capable fold buffer
oof_logits = np.zeros((n_tot, 3), dtype=np.float32)
done_folds = set()
if os.path.exists(OOF_NPZ):
    prev = np.load(OOF_NPZ)
    if 'oof_logits' in prev and 'done_folds' in prev:
        oof_logits = prev['oof_logits'].astype(np.float32)
        done_folds = set(int(x) for x in prev['done_folds'].tolist())
        print(f'Resuming from existing checkpoint, completed folds: {sorted(done_folds)}', flush=True)

pos_w = torch.tensor([6.5, 9.5, 4.2], device=device)

for fold in range(5):
    if fold in done_folds:
        print(f'  [SiamCNX-NoGlare] Fold {fold} already done, skipping.', flush=True)
        continue
    tf = time.time()
    set_seed(42 + fold * 17)
    va_idx, tr_idx = np.where(F_flat == fold)[0], np.where(F_flat != fold)[0]
    tr_ld = DataLoader(SiameseDiffDatasetAbl(tr_idx, True, glare_prob=0.0), batch_size=10, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(SiameseDiffDatasetAbl(va_idx, False, glare_prob=0.0), batch_size=12, shuffle=False, num_workers=0, pin_memory=True)

    model = SiamesePretrainedFPN('convnext_base.fb_in22k_ft_in1k').to(device)
    bb_p = [p for n, p in model.named_parameters() if n.startswith('enc.') and p.requires_grad]
    hd_p = [p for n, p in model.named_parameters() if not n.startswith('enc.') and p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': bb_p, 'lr': 6e-5, 'weight_decay': 2e-2},
        {'params': hd_p, 'lr': 5e-4, 'weight_decay': 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda')
    va_acc = None

    for ep in range(12):
        model.train()
        for q, m, pd, y, hn in tr_ld:
            q, m, pd, y, hn = q.to(device, non_blocking=True), m.to(device, non_blocking=True), pd.to(device, non_blocking=True), y.to(device, non_blocking=True), hn.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                lg, hm = model(q, m, pd)
                bce = F.binary_cross_entropy_with_logits(lg, y, pos_weight=pos_w, reduction='none')
                pt = torch.exp(-F.binary_cross_entropy_with_logits(lg, y, reduction='none'))
                sw = torch.where(hn > 0.5, 2.5, 1.0).unsqueeze(1)
                hm_reg = (F.relu(hm + 1.5) * (y[:, 2] < 0.5).float().view(-1, 1, 1, 1)).mean() * 0.08
                loss = (((1.0 - pt) ** 1.2) * bce * sw).mean() + hm_reg
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        if (ep + 1) % 4 == 0:
            print(f'    [SiamCNX-NoGlare] Fold {fold} ep {ep+1}/12 ({time.time()-tf:.1f}s)', flush=True)
        if ep >= 10:
            model.eval(); ep_l = []
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                for q, m, pd, _, _ in va_ld:
                    q, m, pd = q.to(device), m.to(device), pd.to(device)
                    l = 0.25 * (
                        model(q, m, pd)[0]
                        + model(torch.flip(q, [3]), torch.flip(m, [3]), torch.flip(pd, [3]))[0]
                        + model(torch.flip(q, [2]), torch.flip(m, [2]), torch.flip(pd, [2]))[0]
                        + model(torch.flip(q, [2, 3]), torch.flip(m, [2, 3]), torch.flip(pd, [2, 3]))[0]
                    )
                    ep_l.append(l.float().cpu().numpy())
            ep_l = np.concatenate(ep_l, axis=0)
            va_acc = ep_l / 2.0 if va_acc is None else va_acc + ep_l / 2.0

    oof_logits[va_idx] = va_acc
    done_folds.add(fold)
    p_va = 1.0 / (1.0 + np.exp(-np.clip(va_acc, -25, 25)))
    print(
        f'  [SiamCNX-NoGlare] Fold {fold} DONE in {time.time()-tf:.1f}s | '
        f'ANY ROC={roc(Ya_f[va_idx], p_va[:,2])*100:.2f}% PR={pr(Ya_f[va_idx], p_va[:,2])*100:.2f}% | '
        f'DMG PR={pr(Yd_f[va_idx], p_va[:,0])*100:.2f}% DEB PR={pr(Yb_f[va_idx], p_va[:,1])*100:.2f}%',
        flush=True
    )
    p_cur = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -25, 25)))
    np.savez_compressed(
        OOF_NPZ,
        valid_bnums=valid_bnums,
        oof_logits=oof_logits,
        p_noglare=p_cur.reshape(N, R, 3),
        done_folds=np.array(sorted(done_folds), dtype=np.int32),
    )
    del model, opt, sched; gc.collect(); torch.cuda.empty_cache()

# Final full 5-fold comparison vs frozen v13 p_glare=35%
p_ng = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -25, 25)))
v13f = np.load(os.path.join(V13_DIR, 'v13_finetuned_siamese_fpn_oof.npz'))
p_35 = v13f['p_cnxt'].reshape(n_tot, 3)

print('\n=== FINAL 5-FOLD GLARE ABLATION COMPARISON (Siamese-ConvNeXtB-IN22K) ===', flush=True)
res_ng = eval_dual('Siam-ConvNeXtB (p_glare=0%)',  p_ng[:, 2], p_ng[:, 0], p_ng[:, 1])
res_35 = eval_dual('Siam-ConvNeXtB (p_glare=35%)', p_35[:, 2], p_35[:, 0], p_35[:, 1])

boot = {
    'any_roc_35_vs_0': paired_board_bootstrap(Y_any, p_35[:, 2].reshape(N, R), p_ng[:, 2].reshape(N, R), roc),
    'any_pr_35_vs_0':  paired_board_bootstrap(Y_any, p_35[:, 2].reshape(N, R), p_ng[:, 2].reshape(N, R), pr),
    'dmg_pr_35_vs_0':  paired_board_bootstrap(Y_dmg, p_35[:, 0].reshape(N, R), p_ng[:, 0].reshape(N, R), pr),
    'deb_pr_35_vs_0':  paired_board_bootstrap(Y_deb, p_35[:, 1].reshape(N, R), p_ng[:, 1].reshape(N, R), pr),
}
print('  Bootstrap (35% - 0%):', json.dumps(boot, ensure_ascii=False), flush=True)

abl_payload = {
    'gpu': torch.cuda.get_device_name(0),
    'wall_sec': round(time.time() - t_all, 1),
    'p_glare_0': res_ng,
    'p_glare_35': res_35,
    'paired_bootstrap_35_minus_0': boot,
}
with open(ABL_JSON, 'w', encoding='utf-8') as f:
    json.dump(abl_payload, f, ensure_ascii=False, indent=2)

if os.path.exists(GPU_JSON):
    with open(GPU_JSON, 'r', encoding='utf-8') as f:
        gpu_res = json.load(f)
else:
    gpu_res = {}
gpu_res['glare_ablation_siam_cnxt'] = abl_payload
with open(GPU_JSON, 'w', encoding='utf-8') as f:
    json.dump(gpu_res, f, ensure_ascii=False, indent=2)

print(f'=== GLARE ABLATION COMPLETE in {abl_payload["wall_sec"]}s -> {ABL_JSON} ===', flush=True)
