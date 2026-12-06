# -*- coding: utf-8 -*-
"""
Comprehensive Reviewer-Response GPU Experiment Suite on Local RTX 2060 (6GB):
  2A. Fair Standard 5-Fold Single-Image Fine-Tuned Baselines (WideResNet50-2, ConvNeXt-Base)
  2B. Hyperparameter Sensitivity Sweeps (Shrinkage lambda, PatchCore Top-k, Reference count K)
  2C. Synthetic Specular-Glare Ablation (p_glare = 0% vs 35% on Siamese-ConvNeXtB-IN22K)
  2D. Local RTX 2060 (6GB) Per-Connector / Per-Board Inference Latency & Peak VRAM Benchmark

100% Offline (local .hf_cache), 100% Strictly Board-Grouped 5-Fold (valid_bnums % 5), ZERO leakage!
"""
import os, sys, json, time, gc, random
os.environ['HF_HOME'] = r'D:\pcba_b4_inference_20261123\.hf_cache'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TORCH_HOME'] = r'D:\pcba_b4_inference_20261123\.torch_cache'

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

t_all = time.time()
device = torch.device('cuda')
assert torch.cuda.is_available(), 'CUDA RTX 2060 required!'
GPU_NAME = torch.cuda.get_device_name(0)
print(f'=== REVIEWER GPU SUITE on {GPU_NAME} (PyTorch {torch.__version__}) ===', flush=True)

BASE = r'D:\pcba_b4_inference_20261123'
OUT_DIR = os.path.join(BASE, 'improved_model_v13', 'reviewer_experiments')
os.makedirs(OUT_DIR, exist_ok=True)
RES_JSON = os.path.join(OUT_DIR, 'reviewer_gpu_results.json')

kr = np.load(os.path.join(BASE, 'improved_model_v9', 'v9_local_kref_224x420.npz'))
valid_bnums = kr['valid_bnums']
refs = list(kr['refs'])
Q_rgb = kr['Q_rgb']                       # (179, 10, 3, 224, 420) uint8
M_adp = kr['M_adapt']                     # (179, 10, 3, 224, 420) uint8
MD_k  = kr['MinDiff_K']                   # (179, 10, 1, 224, 420) uint8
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

IMAGENET_MEAN_NP = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD_NP  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_MEAN_T  = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD_T   = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def set_seed(sd):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)

def roc(y, s):
    o = np.argsort(-s); yt = y[o]
    return float(np.trapezoid(np.cumsum(yt) / max(1.0, yt.sum()), np.cumsum(1 - yt) / max(1.0, (1 - yt).sum())))

def pr(y, s):
    o = np.argsort(-s); yt = y[o]
    tp = np.cumsum(yt)
    return float(np.sum((tp / np.arange(1, len(yt) + 1)) * np.diff(np.concatenate([[0.0], tp / max(1.0, yt.sum())]))))

def rfp(y, s, k):
    o = np.argsort(-s); yt = y[o]; fp = np.cumsum(1 - yt); tp = np.cumsum(yt)
    v = np.where(fp <= k)[0]
    return float(tp[v[-1]] / max(1.0, yt.sum())) if len(v) else 0.0

def rfp_type(s, y_type, k):
    o = np.argsort(-s); yt = Ya_f[o]; fp = np.cumsum(1 - yt)
    v = np.where(fp <= k)[0]
    thr = float(s[o[v[-1]]]) if len(v) else 1e9
    return float(((s >= thr) & (y_type > 0.5)).sum() / max(1.0, y_type.sum()))

def brd_rfp(s, k):
    o = np.argsort(-s); yt = Ya_f[o]; fp = np.cumsum(1 - yt)
    v = np.where(fp <= k)[0]
    thr = float(s[o[v[-1]]]) if len(v) else 1e9
    return float((((s.reshape(N, R) >= thr) & (Y_any > 0.5)).sum(axis=1) > 0).sum() / 144.0)

def eval_dual(name, p_any, p_dmg=None, p_deb=None):
    pa = p_any.reshape(-1).astype(np.float64)
    rocs = [roc(Ya_f[F_flat == f], pa[F_flat == f]) * 100 for f in range(5)]
    prs  = [pr(Ya_f[F_flat == f], pa[F_flat == f]) * 100 for f in range(5)]
    res = {
        'any_roc': round(roc(Ya_f, pa) * 100, 2),
        'any_pr': round(pr(Ya_f, pa) * 100, 2),
        'fold_roc_mean': round(float(np.mean(rocs)), 2),
        'fold_roc_std': round(float(np.std(rocs)), 2),
        'fold_pr_mean': round(float(np.mean(prs)), 2),
        'fold_pr_std': round(float(np.std(prs)), 2),
        'r_fp10': round(rfp(Ya_f, pa, 10) * 100, 2),
        'r_fp30': round(rfp(Ya_f, pa, 30) * 100, 2),
        'r_fp60': round(rfp(Ya_f, pa, 60) * 100, 2),
        'dmg_r_fp30': round(rfp_type(pa, Yd_f, 30) * 100, 2),
        'deb_r_fp30': round(rfp_type(pa, Yb_f, 30) * 100, 2),
        'board_loc_fp30': round(brd_rfp(pa, 30) * 100, 2),
        'hn_fp50': int((pa[HN_f > 0.5] >= 0.50).sum()),
    }
    if p_dmg is not None and p_deb is not None:
        pd = p_dmg.reshape(-1).astype(np.float64)
        pb = p_deb.reshape(-1).astype(np.float64)
        res['dmg_roc'] = round(roc(Yd_f, pd) * 100, 2)
        res['dmg_pr']  = round(pr(Yd_f, pd) * 100, 2)
        res['deb_roc'] = round(roc(Yb_f, pb) * 100, 2)
        res['deb_pr']  = round(pr(Yb_f, pb) * 100, 2)
        res['dmg_r_fp15'] = round(rfp(Yd_f, pd, 15) * 100, 2)
    print(f'  [{name}] ROC={res["any_roc"]:.1f} ({res["fold_roc_mean"]:.1f}±{res["fold_roc_std"]:.1f}) | PR={res["any_pr"]:.1f} ({res["fold_pr_mean"]:.1f}±{res["fold_pr_std"]:.1f}) | R@10/30/60={res["r_fp10"]:.1f}/{res["r_fp30"]:.1f}/{res["r_fp60"]:.1f} | D/B@30={res["dmg_r_fp30"]:.1f}/{res["deb_r_fp30"]:.1f} | Brd@30={res["board_loc_fp30"]:.1f} | HN={res["hn_fp50"]}/22' + (f' | DmgPR={res["dmg_pr"]:.1f} DebPR={res["deb_pr"]:.1f}' if p_dmg is not None else ''), flush=True)
    return res

RESULTS = {'gpu': GPU_NAME}
def save_res():
    with open(RES_JSON, 'w', encoding='utf-8') as f:
        json.dump(RESULTS, f, indent=2, ensure_ascii=False)

# ==============================================================================
# 2A. FAIR STANDARD 5-FOLD SINGLE-IMAGE SUPERVISED BASELINES (NO REFERENCE)
# ==============================================================================
class SingleImgDataset(Dataset):
    def __init__(self, idxs, is_train=True):
        self.idxs = idxs; self.is_train = is_train
    def __len__(self): return len(self.idxs)
    def __getitem__(self, k):
        i = int(self.idxs[k])
        q = Q_flat[i].astype(np.float32) / 255.0
        yd, yb, ya, hn = Yd_f[i], Yb_f[i], Ya_f[i], HN_f[i]
        if self.is_train:
            if random.random() < 0.5: q = q[:, :, ::-1].copy()
            if random.random() < 0.5: q = q[:, ::-1, :].copy()
            if random.random() < 0.65:
                dy, dx = random.randint(-6, 6), random.randint(-6, 6)
                q = np.roll(q, (dy, dx), axis=(1, 2))
            if random.random() < 0.7:
                q = np.clip(q * random.uniform(0.88, 1.12) + random.uniform(-0.04, 0.04), 0.0, 1.0)
        qn = (q - IMAGENET_MEAN_NP) / IMAGENET_STD_NP
        return torch.from_numpy(qn), torch.tensor([yd, yb, ya], dtype=torch.float32), torch.tensor(hn, dtype=torch.float32)

class SingleImgClassifier(nn.Module):
    def __init__(self, backbone_name):
        super().__init__()
        self.enc = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool='avg')
        feat_dim = self.enc.num_features
        # Freeze early stages just like Branch 2 for fair small-sample stability
        if 'convnext' in backbone_name:
            for n, p in self.enc.named_parameters():
                if not (n.startswith('stages.2') or n.startswith('stages.3') or n.startswith('head')):
                    p.requires_grad = False
        else:
            for n, p in self.enc.named_parameters():
                if not (n.startswith('layer3') or n.startswith('layer4')):
                    p.requires_grad = False
        self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(feat_dim, 3))
    def forward(self, x):
        return self.head(self.enc(x))

def run_single_img_baseline(backbone_name, tag, epochs=12, bs=12, lr_bb=6e-5, lr_head=5e-4):
    print(f'\n--- 2A. Training 5-Fold Single-Image Baseline: {tag} ({backbone_name}) ---', flush=True)
    tb = time.time()
    oof_logits = np.zeros((n_tot, 3), dtype=np.float32)
    pos_w = torch.tensor([6.5, 9.5, 4.2], device=device)
    for fold in range(5):
        set_seed(42 + fold * 17)
        va_idx = np.where(F_flat == fold)[0]
        tr_idx = np.where(F_flat != fold)[0]
        tr_ld = DataLoader(SingleImgDataset(tr_idx, True), batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        va_ld = DataLoader(SingleImgDataset(va_idx, False), batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        model = SingleImgClassifier(backbone_name).to(device)
        bb_p = [p for n, p in model.named_parameters() if n.startswith('enc.') and p.requires_grad]
        hd_p = [p for n, p in model.named_parameters() if not n.startswith('enc.') and p.requires_grad]
        opt = torch.optim.AdamW([{'params': bb_p, 'lr': lr_bb, 'weight_decay': 2e-2}, {'params': hd_p, 'lr': lr_head, 'weight_decay': 1e-2}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler('cuda')
        va_acc = None
        for ep in range(epochs):
            model.train()
            if 'resnet' in backbone_name:
                for m_sub in model.enc.modules():
                    if isinstance(m_sub, nn.BatchNorm2d): m_sub.eval()
            for q, y, hn in tr_ld:
                q, y, hn = q.to(device, non_blocking=True), y.to(device, non_blocking=True), hn.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    lg = model(q)
                    bce = F.binary_cross_entropy_with_logits(lg, y, pos_weight=pos_w, reduction='none')
                    pt = torch.exp(-F.binary_cross_entropy_with_logits(lg, y, reduction='none'))
                    sw = torch.where(hn > 0.5, 2.5, 1.0).unsqueeze(1)
                    loss = (((1.0 - pt) ** 1.2) * bce * sw).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            sched.step()
            if ep >= epochs - 2:
                model.eval(); ep_l = []
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                    for q, _, _ in va_ld:
                        q = q.to(device)
                        l = 0.25 * (model(q) + model(torch.flip(q, [3])) + model(torch.flip(q, [2])) + model(torch.flip(q, [2, 3])))
                        ep_l.append(l.float().cpu().numpy())
                ep_l = np.concatenate(ep_l, axis=0)
                va_acc = ep_l / 2.0 if va_acc is None else va_acc + ep_l / 2.0
        oof_logits[va_idx] = va_acc
        p_va = 1.0 / (1.0 + np.exp(-np.clip(va_acc, -25, 25)))
        print(f'    [{tag}] Fold {fold} ROC={roc(Ya_f[va_idx], p_va[:,2])*100:.1f}% PR={pr(Ya_f[va_idx], p_va[:,2])*100:.1f}% ({time.time()-tb:.1f}s)', flush=True)
        del model, opt, sched; gc.collect(); torch.cuda.empty_cache()
    p_oof = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -25, 25)))
    res = eval_dual(tag, p_oof[:, 2], p_oof[:, 0], p_oof[:, 1])
    res['train_sec'] = round(time.time() - tb, 1)
    return p_oof.reshape(N, R, 3), res

p_wrn_s, res_wrn_s   = run_single_img_baseline('wide_resnet50_2.racm_in1k',     'WideResNet50-2 (Single-Img 5-Fold)')
p_cnxt_s, res_cnxt_s = run_single_img_baseline('convnext_base.fb_in22k_ft_in1k', 'ConvNeXt-Base (Single-Img 5-Fold)')
np.savez_compressed(os.path.join(OUT_DIR, 'single_img_baselines_oof.npz'), valid_bnums=valid_bnums, p_wrn_single=p_wrn_s, p_cnxt_single=p_cnxt_s)
RESULTS['single_img_baselines'] = {'WideResNet50-2': res_wrn_s, 'ConvNeXt-Base': res_cnxt_s}
save_res()

# ==============================================================================
# 2B. HYPERPARAMETER SENSITIVITY SWEEPS (lambda, Top-k, K templates)
# ==============================================================================
print('\n--- 2B. Hyperparameter Sensitivity Sweeps (DINOv2-L 16x30 & WRN50-2 28x53) ---', flush=True)
ts = time.time()

# Extract DINOv2-Large (16x30) mid features once
dl = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()
DL_mid = torch.empty((n_tot, 1024, 16, 30), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, n_tot, 8):
        x = ((torch.from_numpy(Q_flat[s:s+8]).to(device).float() / 255.0 - IMAGENET_MEAN_T) / IMAGENET_STD_T).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        DL_mid[s:s+8] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
del dl; torch.cuda.empty_cache()

# Extract WRN50-2 (28x53) layer2 features once
wrn = timm.create_model('wide_resnet50_2.racm_in1k', pretrained=True, features_only=True, out_indices=(2,)).to(device).half().eval()
WRN_l2 = torch.empty((n_tot, 512, 28, 53), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, n_tot, 16):
        x = ((torch.from_numpy(Q_flat[s:s+16]).to(device).float() / 255.0 - IMAGENET_MEAN_T) / IMAGENET_STD_T).half()
        f2 = wrn(x)[0].float()
        WRN_l2[s:s+16] = F.normalize(f2, dim=1, eps=1e-5).half().cpu()
del wrn; torch.cuda.empty_cache()
print(f'  Features extracted in {time.time()-ts:.1f}s', flush=True)

def norm_score_zero_shot(mp, margin=2, topk_sp=4):
    # Fold-safe per-connector pixel Z-norm (strictly using other-4-fold normal boards!)
    out = np.zeros_like(mp, dtype=np.float32)
    for ri in range(R):
        for fold in range(5):
            va_bi = np.where((valid_bnums % 5) == fold)[0]
            tr_nb = np.where(((valid_bnums % 5) != fold) & (Y_any[:, ri] < 0.5))[0]
            mu = mp[tr_nb, ri].mean(axis=0, keepdims=True)
            sd = np.maximum(mp[tr_nb, ri].std(axis=0, keepdims=True), 1e-3)
            out[va_bi, ri] = (mp[va_bi, ri] - mu) / sd
    inner = out[:, :, margin:-margin, margin:-margin].reshape(n_tot, -1)
    sc = np.sort(inner, axis=1)[:, -topk_sp:].mean(axis=1)
    return sc, out

@torch.no_grad()
def sweep_mahal_lambdas(F_cpu, lambdas):
    _, _, C, H, W = F_cpu.shape
    HW = H * W
    maps = {lam: np.zeros((N, R, H, W), dtype=np.float32) for lam in lambdas}
    for ri in range(R):
        f_cn = F.normalize(F_cpu[:, ri].to(device).float(), dim=1, eps=1e-5)
        for fold in range(5):
            va_bi = np.where((valid_bnums % 5) == fold)[0]
            tr_nb = np.where(((valid_bnums % 5) != fold) & (Y_any[:, ri] < 0.5))[0]
            M, V = len(tr_nb), len(va_bi)
            Xb = f_cn[tr_nb].permute(2, 3, 0, 1).reshape(HW, M, C)
            Xq = f_cn[va_bi].permute(2, 3, 0, 1).reshape(HW, V, C)
            d_all = {lam: torch.empty((HW, V), device=device) for lam in lambdas}
            for s0 in range(0, HW, 160):
                s1 = min(HW, s0 + 160)
                B_blk, Q_blk = Xb[s0:s1], Xq[s0:s1]
                mu = B_blk.mean(dim=1, keepdim=True)
                Xc, Qc = B_blk - mu, Q_blk - mu
                G = torch.bmm(Xc, Xc.transpose(1, 2)) / max(1, M - 1)
                eigvals, U = torch.linalg.eigh(G)
                eigvals = eigvals.clamp(min=0.0)
                ut_p = torch.bmm(U.transpose(1, 2), torch.bmm(Xc, Qc.transpose(1, 2)))
                ut_p2 = ut_p * ut_p
                norm_q2 = (Qc * Qc).sum(dim=2)
                for lam in lambdas:
                    w = (1.0 - lam) / (lam * (lam + (1.0 - lam) * eigvals) * max(1, M - 1))
                    d2 = (norm_q2 / lam - (w.unsqueeze(2) * ut_p2).sum(dim=1)).clamp(min=0.0)
                    d_all[lam][s0:s1] = torch.sqrt(d2 + 1e-6)
            for lam in lambdas:
                maps[lam][va_bi, ri] = d_all[lam].transpose(0, 1).reshape(V, H, W).cpu().numpy()
        del f_cn; torch.cuda.empty_cache()
    return maps

@torch.no_grad()
def sweep_patchcore_topk_and_K(F_cpu, rad, topks, Ks):
    _, _, C, H, W = F_cpu.shape
    HW = H * W
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    max_tk = max(topks)
    maps_tk = {tk: np.zeros((N, R, H, W), dtype=np.float32) for tk in topks}
    maps_K  = {K:  np.zeros((N, R, H, W), dtype=np.float32) for K in Ks}
    for ri in range(R):
        f_cn = F.normalize(F_cpu[:, ri].to(device).float(), dim=1, eps=1e-5)
        g_vec = F.normalize(f_cn.mean(dim=(2, 3)), dim=1, eps=1e-5)  # (N, C) global appearance vector for K selection
        for fold in range(5):
            va_bi = np.where((valid_bnums % 5) == fold)[0]
            tr_nb = np.where(((valid_bnums % 5) != fold) & (Y_any[:, ri] < 0.5))[0]
            M, V = len(tr_nb), len(va_bi)
            ref_bank = f_cn[tr_nb]
            q_va     = f_cn[va_bi]
            # Precompute global similarity (V, M) to select top-K closest normal references per query (strictly other-4-fold)
            gsim = torch.mm(g_vec[va_bi], g_vec[tr_nb].t())  # (V, M)
            rank_m = torch.argsort(gsim, dim=1, descending=True)  # (V, M)

            q_flat_h = q_va.half().permute(2, 3, 0, 1).reshape(HW, V, C)
            # Store max similarity across all shifts for every (HW, V, M) -> wait: HW*V*M for WRN (1484*36*122*2B = 13MB!) super tiny!
            max_sim_m = torch.full((HW, V, M), -2.0, device=device, dtype=torch.float16)
            best_k_all = torch.full((HW, V, max_tk), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                r_sh = torch.roll(ref_bank, shifts=(dy, dx), dims=(2, 3))
                r_flat_h = r_sh.half().permute(2, 3, 1, 0).reshape(HW, C, M)
                sims = torch.bmm(q_flat_h, r_flat_h)
                if dy != 0 or dx != 0:
                    s4 = sims.view(H, W, V, M)
                    if dy < 0: s4[dy:, :, :, :] = -2.0
                    elif dy > 0: s4[:dy, :, :, :] = -2.0
                    if dx < 0: s4[:, dx:, :, :] = -2.0
                    elif dx > 0: s4[:, :dx, :, :] = -2.0
                max_sim_m = torch.maximum(max_sim_m, sims)
                top_s = torch.topk(sims, k=max_tk, dim=2).values
                best_k_all = torch.topk(torch.cat([best_k_all, top_s], dim=2), k=max_tk, dim=2).values
            # 1) Top-k PatchCore (all normal samples)
            for tk in topks:
                d = (1.0 - best_k_all[:, :, :tk].float().mean(dim=2)).clamp(0.0, 2.0).transpose(0, 1).reshape(V, H, W)
                maps_tk[tk][va_bi, ri] = d.cpu().numpy()
            # 2) Reference count K (min cosine distance over top-K retrieved normal boards)
            # Gather max_sim_m along M using rank_m (V, M)
            idx_exp = rank_m.unsqueeze(0).expand(HW, V, M)
            sorted_by_K = torch.gather(max_sim_m, 2, idx_exp)  # (HW, V, M)
            for K in Ks:
                k_eff = M if K == 'All' else min(int(K), M)
                best1 = sorted_by_K[:, :, :k_eff].max(dim=2).values.float()
                d = (1.0 - best1).clamp(0.0, 2.0).transpose(0, 1).reshape(V, H, W)
                maps_K[K][va_bi, ri] = d.cpu().numpy()
        del f_cn; torch.cuda.empty_cache()
    return maps_tk, maps_K

LAMBDAS = [0.01, 0.05, 0.10, 0.25, 0.50]
TOPKS   = [1, 3, 5, 10]
KS      = [1, 3, 5, 10, 20, 'All']

mh_dl_maps = sweep_mahal_lambdas(DL_mid.view(N, R, 1024, 16, 30), LAMBDAS)
tk_dl_maps, K_dl_maps = sweep_patchcore_topk_and_K(DL_mid.view(N, R, 1024, 16, 30), rad=1, topks=TOPKS, Ks=KS)
tk_wr_maps, K_wr_maps = sweep_patchcore_topk_and_K(WRN_l2.view(N, R, 512, 28, 53),  rad=2, topks=TOPKS, Ks=KS)
del DL_mid, WRN_l2; gc.collect(); torch.cuda.empty_cache()

sens = {'lambda_mahal_dl': {}, 'lambda_fused_dl': {}, 'topk_dl': {}, 'topk_wrn': {}, 'K_dl': {}, 'K_wrn': {}}
_, z_pc_dl_base = norm_score_zero_shot(tk_dl_maps[3], margin=1, topk_sp=4)
print('  [Sensitivity: Shrinkage lambda on DINOv2-L 16x30]')
for lam in LAMBDAS:
    sc_m, z_m = norm_score_zero_shot(mh_dl_maps[lam], margin=1, topk_sp=4)
    z_f = 0.6 * z_pc_dl_base + 0.4 * z_m
    sc_f = np.sort(z_f[:, :, 1:-1, 1:-1].reshape(n_tot, -1), axis=1)[:, -4:].mean(axis=1)
    sens['lambda_mahal_dl'][str(lam)] = {'roc': round(roc(Ya_f, sc_m)*100, 2), 'pr': round(pr(Ya_f, sc_m)*100, 2)}
    sens['lambda_fused_dl'][str(lam)] = {'roc': round(roc(Ya_f, sc_f)*100, 2), 'pr': round(pr(Ya_f, sc_f)*100, 2)}
    print(f'    lam={lam:4.2f} | Mahal-only ROC/PR={sens["lambda_mahal_dl"][str(lam)]["roc"]:5.2f}/{sens["lambda_mahal_dl"][str(lam)]["pr"]:5.2f} | PC+Mahal ROC/PR={sens["lambda_fused_dl"][str(lam)]["roc"]:5.2f}/{sens["lambda_fused_dl"][str(lam)]["pr"]:5.2f}', flush=True)

print('  [Sensitivity: PatchCore Top-k]')
for tk in TOPKS:
    sc_d, _ = norm_score_zero_shot(tk_dl_maps[tk], margin=1, topk_sp=4)
    sc_w, _ = norm_score_zero_shot(tk_wr_maps[tk], margin=2, topk_sp=4)
    sens['topk_dl'][str(tk)]  = {'roc': round(roc(Ya_f, sc_d)*100, 2), 'pr': round(pr(Ya_f, sc_d)*100, 2)}
    sens['topk_wrn'][str(tk)] = {'roc': round(roc(Ya_f, sc_w)*100, 2), 'pr': round(pr(Ya_f, sc_w)*100, 2)}
    print(f'    Top-{tk:<2d} | DINOv2-L ROC/PR={sens["topk_dl"][str(tk)]["roc"]:5.2f}/{sens["topk_dl"][str(tk)]["pr"]:5.2f} | WRN50-2 ROC/PR={sens["topk_wrn"][str(tk)]["roc"]:5.2f}/{sens["topk_wrn"][str(tk)]["pr"]:5.2f}', flush=True)

print('  [Sensitivity: Reference Template Count K]')
for K in KS:
    sc_d, _ = norm_score_zero_shot(K_dl_maps[K], margin=1, topk_sp=4)
    sc_w, _ = norm_score_zero_shot(K_wr_maps[K], margin=2, topk_sp=4)
    sens['K_dl'][str(K)]  = {'roc': round(roc(Ya_f, sc_d)*100, 2), 'pr': round(pr(Ya_f, sc_d)*100, 2)}
    sens['K_wrn'][str(K)] = {'roc': round(roc(Ya_f, sc_w)*100, 2), 'pr': round(pr(Ya_f, sc_w)*100, 2)}
    print(f'    K={str(K):<3s} | DINOv2-L ROC/PR={sens["K_dl"][str(K)]["roc"]:5.2f}/{sens["K_dl"][str(K)]["pr"]:5.2f} | WRN50-2 ROC/PR={sens["K_wrn"][str(K)]["roc"]:5.2f}/{sens["K_wrn"][str(K)]["pr"]:5.2f}', flush=True)

RESULTS['hyperparameter_sensitivity'] = sens
save_res()

# ==============================================================================
# 2C. SYNTHETIC SPECULAR-GLARE ABLATION (p_glare = 0% vs 35% on Siamese-ConvNeXtB)
# ==============================================================================
print('\n--- 2C. Synthetic Glare Ablation (p_glare = 0% vs 35% on Siamese-ConvNeXtB-IN22K) ---', flush=True)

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
                q = np.clip(q * random.uniform(0.88, 1.12) + random.uniform(-0.04, 0.04), 0.0, 1.0)
            if ya < 0.5 and self.glare_prob > 0.0 and random.random() < self.glare_prob:
                cy = random.randint(25, 198); cx = random.randint(35, 384)
                ry = random.randint(4, 14); rx = random.randint(4, 16)
                yy, xx = np.ogrid[:224, :420]
                blob = np.exp(-0.5 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)).astype(np.float32)
                amp = random.uniform(0.18, 0.45)
                q = np.clip(q + amp * blob[None, :, :], 0.0, 1.0)
                md = np.clip(md + 0.6 * amp * blob[None, :, :], 0.0, 1.0)
        qn = (q - IMAGENET_MEAN_NP) / IMAGENET_STD_NP
        mn = (m - IMAGENET_MEAN_NP) / IMAGENET_STD_NP
        pix_diff = np.concatenate([np.maximum(q - m, 0.0) * 3.0, np.maximum(m - q, 0.0) * 3.0, md * 3.0], axis=0)
        return torch.from_numpy(qn), torch.from_numpy(mn), torch.from_numpy(pix_diff), torch.tensor([yd, yb, ya], dtype=torch.float32), torch.tensor(hn, dtype=torch.float32)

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
        if 'convnext' in backbone_name:
            self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(0, 1, 2))
            chs = self.enc.feature_info.channels()
            for n, p in self.enc.named_parameters():
                if not n.startswith('stages_2'): p.requires_grad = False
        else:
            self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(1, 2, 3))
            chs = self.enc.feature_info.channels()
            for n, p in self.enc.named_parameters():
                if not n.startswith('layer3'): p.requires_grad = False
        self.d0, self.d1, self.d2 = ShiftTolDiffBlock(chs[0], 96), ShiftTolDiffBlock(chs[1], 128), ShiftTolDiffBlock(chs[2], 128)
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
        with torch.no_grad(): fm0, fm1, fm2 = self.enc(m)
        t0, t1, t2, tp = self.d0(fq0, fm0), self.d1(fq1, fm1), self.d2(fq2, fm2), self.pix_stem(pix_d)
        H4, W4 = tp.shape[-2], tp.shape[-1]
        if t0.shape[-2:] != (H4, W4): t0 = F.interpolate(t0, (H4, W4), mode='bilinear', align_corners=False)
        feat = self.fuse(torch.cat([t0, F.interpolate(t1, (H4, W4), mode='bilinear', align_corners=False), F.interpolate(t2, (H4, W4), mode='bilinear', align_corners=False), tp], dim=1))
        hm = self.hm_head(feat)
        hm_in = hm[:, :, 2:-2, 2:-2]; B_sz = hm_in.shape[0]; hf = hm_in.reshape(B_sz, 3, -1)
        top5, mx1 = torch.topk(hf, k=5, dim=2).values.mean(dim=2), hf.max(dim=2).values
        w_att = F.softmax(self.att_gate(feat[:, :, 2:-2, 2:-2]).reshape(B_sz, 3, -1), dim=2)
        pooled = torch.bmm(w_att, feat[:, :, 2:-2, 2:-2].reshape(B_sz, 128, -1).transpose(1, 2)).reshape(B_sz, 128 * 3)
        return 0.55 * top5 + 0.45 * self.cls_head(torch.cat([pooled, top5, mx1], dim=1)), hm

tg = time.time()
oof_noglare = np.zeros((n_tot, 3), dtype=np.float32)
pos_w = torch.tensor([6.5, 9.5, 4.2], device=device)
for fold in range(5):
    set_seed(42 + fold * 17)
    va_idx, tr_idx = np.where(F_flat == fold)[0], np.where(F_flat != fold)[0]
    tr_ld = DataLoader(SiameseDiffDatasetAbl(tr_idx, True, glare_prob=0.0), batch_size=10, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(SiameseDiffDatasetAbl(va_idx, False, glare_prob=0.0), batch_size=12, shuffle=False, num_workers=0, pin_memory=True)
    model = SiamesePretrainedFPN('convnext_base.fb_in22k_ft_in1k').to(device)
    bb_p = [p for n, p in model.named_parameters() if n.startswith('enc.') and p.requires_grad]
    hd_p = [p for n, p in model.named_parameters() if not n.startswith('enc.') and p.requires_grad]
    opt = torch.optim.AdamW([{'params': bb_p, 'lr': 6e-5, 'weight_decay': 2e-2}, {'params': hd_p, 'lr': 5e-4, 'weight_decay': 1e-2}])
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
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update()
        sched.step()
        if ep >= 10:
            model.eval(); ep_l = []
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                for q, m, pd, _, _ in va_ld:
                    q, m, pd = q.to(device), m.to(device), pd.to(device)
                    l = 0.25 * (model(q, m, pd)[0] + model(torch.flip(q,[3]), torch.flip(m,[3]), torch.flip(pd,[3]))[0] + model(torch.flip(q,[2]), torch.flip(m,[2]), torch.flip(pd,[2]))[0] + model(torch.flip(q,[2,3]), torch.flip(m,[2,3]), torch.flip(pd,[2,3]))[0])
                    ep_l.append(l.float().cpu().numpy())
            ep_l = np.concatenate(ep_l, axis=0)
            va_acc = ep_l / 2.0 if va_acc is None else va_acc + ep_l / 2.0
    oof_noglare[va_idx] = va_acc
    print(f'    [SiamCNX-NoGlare] Fold {fold} done ({time.time()-tg:.1f}s)', flush=True)
    del model, opt, sched; gc.collect(); torch.cuda.empty_cache()

p_ng = 1.0 / (1.0 + np.exp(-np.clip(oof_noglare, -25, 25)))
v13f = np.load(os.path.join(BASE, 'improved_model_v13', 'v13_finetuned_siamese_fpn_oof.npz'))
p_35 = v13f['p_cnxt'].reshape(n_tot, 3)
res_ng = eval_dual('Siam-ConvNeXtB (p_glare=0%)',  p_ng[:, 2], p_ng[:, 0], p_ng[:, 1])
res_35 = eval_dual('Siam-ConvNeXtB (p_glare=35%)', p_35[:, 2], p_35[:, 0], p_35[:, 1])
np.savez_compressed(os.path.join(OUT_DIR, 'siamese_cnxt_noglare_oof.npz'), valid_bnums=valid_bnums, p_noglare=p_ng.reshape(N, R, 3))
RESULTS['glare_ablation_siam_cnxt'] = {'p_glare_0': res_ng, 'p_glare_35': res_35}
save_res()

# ==============================================================================
# 2D. LOCAL RTX 2060 (6GB) INFERENCE LATENCY & PEAK VRAM BENCHMARK
# ==============================================================================
print('\n--- 2D. Real RTX 2060 (6GB) Latency & Peak VRAM Benchmark (fp16, batch=10 = 1 full board) ---', flush=True)

def bench_fn(name, fn, n_warm=5, n_rep=15):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        for _ in range(n_warm): fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep): fn()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f'  {name:42s} | {dt_ms/10.0:6.1f} ms/CN | {dt_ms:7.1f} ms/board(10 CN) | Peak VRAM={vram_gb:.2f} GB', flush=True)
    return {'ms_per_cn': round(dt_ms / 10.0, 2), 'ms_per_board': round(dt_ms, 1), 'peak_vram_gb': round(vram_gb, 2)}

timing = {}
x10 = torch.randn(10, 3, 224, 420, device=device, dtype=torch.float16)
x10_sr = torch.randn(10, 3, 336, 630, device=device, dtype=torch.float16)
x10_p7 = torch.randn(10, 7, 224, 420, device=device, dtype=torch.float16)
x20_zm = torch.randn(20, 3, 224, 224, device=device, dtype=torch.float16)  # 2 peaks/CN * 10 CN
x40_zm = torch.randn(40, 3, 224, 224, device=device, dtype=torch.float16)  # 4 peaks/CN * 10 CN

# 1) Fine-tuned Siamese FPNs (Branch 2)
m_sc = SiamesePretrainedFPN('convnext_base.fb_in22k_ft_in1k').to(device).eval()
timing['Siamese-ConvNeXtB-FPN (1x)'] = bench_fn('Branch 2: Siamese-ConvNeXtB-FPN', lambda: m_sc(x10, x10, x10_p7))
del m_sc; torch.cuda.empty_cache()

m_sw = SiamesePretrainedFPN('wide_resnet50_2.racm_in1k').to(device).eval()
timing['Siamese-WRN50-2-FPN (1x)'] = bench_fn('Branch 2: Siamese-WRN50-2-FPN', lambda: m_sw(x10, x10, x10_p7))
del m_sw; torch.cuda.empty_cache()

# 2) Frozen Foundation Backbones (Branch 3 & 4)
db = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()
timing['DINOv2-B (224x420)'] = bench_fn('Branch 3: DINOv2-B (224x420)', lambda: db.forward_intermediates(x10, indices=[5,8,11], intermediates_only=True))
timing['DINOv2-B (336x630)'] = bench_fn('Branch 3: DINOv2-B (336x630)', lambda: db.forward_intermediates(x10_sr, indices=[5,8,11], intermediates_only=True))
del db; torch.cuda.empty_cache()

dl = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()
timing['DINOv2-L (224x420)'] = bench_fn('Branch 4: DINOv2-L (224x420)', lambda: dl.forward_intermediates(x10, indices=[11,17,23], intermediates_only=True))
timing['DINOv2-L (336x630)'] = bench_fn('Branch 4: DINOv2-L (336x630)', lambda: dl.forward_intermediates(x10_sr, indices=[11,17,23], intermediates_only=True))
timing['LocalZoom-96 (DINOv2-L, 2p/CN)'] = bench_fn('Zoom 96x96: DINOv2-L (2 peaks/CN)', lambda: dl.forward_intermediates(x20_zm, indices=[17,23], intermediates_only=True))
del dl; torch.cuda.empty_cache()

wr = timm.create_model('wide_resnet50_2.racm_in1k', pretrained=True, features_only=True, out_indices=(1,2,3)).to(device).half().eval()
timing['WRN50-2 (224x420)'] = bench_fn('Branch 3+4: WRN50-2 (224x420)', lambda: wr(x10))
del wr; torch.cuda.empty_cache()

cx = timm.create_model('convnext_base.fb_in22k_ft_in1k', pretrained=True, features_only=True, out_indices=(0,1,2)).to(device).half().eval()
timing['ConvNeXt-B (224x420)'] = bench_fn('Branch 3+4: ConvNeXt-B (224x420)', lambda: cx(x10))
timing['QuadZoom-CNX (4p/CN)'] = bench_fn('Zoom 64/80: ConvNeXt-B (4 peaks/CN)', lambda: cx(x40_zm))
del cx; torch.cuda.empty_cache()

# 3) Branch 4 PatchCore + Woodbury Mahalanobis GPU lookup for 1 board (10 CNs, M=122, 16x30, C=1024)
q_m = torch.randn(480, 1, 1024, device=device, dtype=torch.float16)
r_m = torch.randn(480, 1024, 122, device=device, dtype=torch.float16)
xc_m = torch.randn(480, 122, 1024, device=device, dtype=torch.float16)
u_m  = torch.randn(480, 122, 122, device=device, dtype=torch.float16)
w_m  = torch.rand(480, 122, 1, device=device, dtype=torch.float16)
def lookup_10cn():
    for _ in range(10):
        for _ in range(9): _ = torch.bmm(q_m, r_m)  # 9 shifts PatchCore
        proj = torch.bmm(xc_m, q_m.transpose(1, 2))
        ut = torch.bmm(u_m, proj)
        _ = (w_m * (ut * ut)).sum(dim=1)
timing['AllNormal PC+Woodbury (16x30)'] = bench_fn('Branch 4: AllNorm PC+Woodbury lookup', lookup_10cn)

RESULTS['rtx2060_timing'] = timing
RESULTS['total_wall_sec'] = round(time.time() - t_all, 1)
save_res()
print(f'\n=== ALL GPU EXPERIMENTS COMPLETED in {RESULTS["total_wall_sec"]}s -> {RES_JSON} ===', flush=True)
