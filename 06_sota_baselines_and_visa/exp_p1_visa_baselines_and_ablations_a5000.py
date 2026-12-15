# -*- coding: utf-8 -*-
"""
P1 Same-Protocol External Supervised Baselines (VisA pcb1-pcb4 & Lot-II Raw-Image 5-Fold)
+ VisA pcb3/pcb4 Supervised Radius (r=0,2,inf) & ResHead Feature (Q,D,S,Q+D,Q+D+S) Ablations
============================================================================================
Part A: Same-protocol external supervised baselines under EXACT outer-fold isolated splits:
  1. ConvNeXt-Base (single-image supervised classifier, pretrained convnext_base.fb_in22k_ft_in1k)
  2. SuperSimpleNet-adapted (frozen WRN50-2 layers 2+3 + adaptor + synthetic feature noise + sup head)
  Evaluated on:
    - Public VisA pcb1-pcb4 (4,416 images, EXACT fold_ids from Table 7, locked 1% FPR threshold)
    - Industrial Lot-II (179 raw 20 MP boards / 1,790 connectors, EXACT outer-fold isolated templates,
      R@FP30 & locked 1.65% FPR threshold)

Part B: VisA pcb3 & pcb4 Supervised Radius Ablation (r=0, r=2, r=inf) & ResHead Feature Ablation
        (Q, D, S, Q+D, Q+D+S) under exact 5x4 nested CV fusing with exact saved Branch 1 predictions.
"""
import os, sys, re, gc, glob, json, time, random, itertools
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")

VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
DSP_BASE     = os.environ.get("DSP_BASE", "./data/lot2_meta")
V7_TOOL      = os.environ.get("V7_TOOL_DIR", os.path.join(DSP_BASE, "v7_tool"))
LOT2_RAW_DIR = os.environ.get("LOT2_RAW_DIR", "./data/lot2_raw_png")
LOT2_OUT_DIR = os.environ.get("LOT2_OUT_DIR", "./lot2_outputs")
LOT2_WT_DIR  = os.environ.get("LOT2_WT_DIR", os.path.join(LOT2_OUT_DIR, "zero_leak_5x4_outer_weights"))

for p in (VISA_E2E_OUT, V7_TOOL):
    if p and p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import timm

import exp_visa_pcb_e2e_supervised as base
# Note: industrial Lot-II alignment helper (infer_ro_back_v7) is imported lazily inside
# Part A2 only when running industrial Lot-II baselines (skipped under --visa-only).

OUT_JSON = os.path.join(VISA_E2E_OUT, "p1_visa_baselines_and_ablations_a5000.json")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
device = base.device
IM_MEAN = base.IM_MEAN
IM_STD  = base.IM_STD


def set_seed(sd=42):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)


def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def tie_grouped_r30(y_bool, scores, max_fp=30):
    order = np.argsort(-scores, kind="mergesort")
    sc_s, yt_s = scores[order], y_bool[order]
    ch = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cum_tp = np.cumsum(yt_s)[ch]
    cum_fp = np.cumsum(~yt_s)[ch]
    v = np.where(cum_fp <= max_fp)[0]
    if len(v) == 0:
        return 0.0, float("inf")
    vi = int(v[-1])
    return 100.0 * float(cum_tp[vi] / max(int(y_bool.sum()), 1)), float(sc_s[ch[vi]])


class SuperSimpleNetHead(nn.Module):
    def __init__(self, in_ch=1536, mid_ch=512):
        super().__init__()
        self.adaptor = nn.Sequential(nn.Conv2d(in_ch, mid_ch, 1), nn.BatchNorm2d(mid_ch), nn.GELU())
        self.seg_head = nn.Sequential(
            nn.Conv2d(mid_ch, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 1, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(mid_ch + 2, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1)
        )

    def forward(self, f, add_noise_prob=0.0, noise_std=0.08):
        z = self.adaptor(f)
        if add_noise_prob > 0.0 and self.training:
            B, C, H, W = z.shape
            mask = torch.zeros((B, 1, H, W), device=z.device, dtype=z.dtype)
            has_anom = (torch.rand(B, device=z.device) < add_noise_prob)
            for b in torch.where(has_anom)[0].tolist():
                rh = np.random.randint(2, max(3, min(7, H - 2)))
                rw = np.random.randint(2, max(3, min(9, W - 2)))
                y0 = np.random.randint(1, max(2, H - rh - 1))
                x0 = np.random.randint(1, max(2, W - rw - 1))
                mask[b, 0, y0:y0 + rh, x0:x0 + rw] = 1.0
            z = z + mask * (torch.randn_like(z) * noise_std)
        else:
            mask = None
        seg = self.seg_head(z)
        gap = z.mean(dim=(2, 3))
        s_max = seg[:, :, 1:-1, 1:-1].amax(dim=(2, 3))
        s_mean = seg[:, :, 1:-1, 1:-1].mean(dim=(2, 3))
        logit = self.cls_head(torch.cat([gap, s_max, s_mean], dim=1)).squeeze(1)
        return logit, seg, mask


class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.d_e = d_e; self.d_t = d_t
        if d_e > 0:
            self.emb = nn.Sequential(nn.Linear(d_e, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35),
                                     nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25))
        if d_t > 0:
            self.tab = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.2))
        d_in = (64 if d_e > 0 else 0) + (32 if d_t > 0 else 0)
        self.head = nn.Linear(d_in, 1)

    def forward(self, xe, xt):
        parts = []
        if self.d_e > 0: parts.append(self.emb(xe))
        if self.d_t > 0: parts.append(self.tab(xt))
        return self.head(torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]).squeeze(1)


def fit_nonneg_logreg(X_tr, y_tr, reg_l2=0.5):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xn = (X_tr - mu) / sd
    d = Xn.shape[1]
    w0 = np.full(d, 1.0 / d)
    def loss_fn(params):
        w, b = params[:d], params[d]
        z = Xn @ w + b
        bce = np.mean(np.logaddexp(0.0, z) - y_tr * z)
        return float(bce + reg_l2 * np.sum((w - w0) ** 2))
    bounds = [(0.0, 4.0)] * d + [(-10.0, 10.0)]
    res = minimize(loss_fn, np.concatenate([w0, [-1.5]]), method="L-BFGS-B", bounds=bounds)
    return res.x[:d], res.x[d], mu, sd


def eval_convnext_5fold(Q_folds_list, labels, fold_ids, fpr_budget=0.01, epochs=12, bs=16, is_lot2=False):
    """Low-VRAM (<1.4 GiB) ConvNeXt-Base fine-tuning (stage 3 + head) with 4x TTA & out-of-fold threshold."""
    N = len(labels)
    oof_4x = np.zeros(N, dtype=np.float64)
    lock_pred = np.zeros(N, dtype=bool)
    per_fold = []
    for f in range(5):
        Q_f = Q_folds_list[f]  # (N, 3, H, W) float32 [0,1] isolated for fold f
        tr_idx = np.where(fold_ids != f)[0]
        va_idx = np.where(fold_ids == f)[0]
        # Internal 15% normal holdout inside tr_idx for strictly leak-free threshold locking
        tr_nrm = tr_idx[labels[tr_idx] < 0.5]
        tr_pos = tr_idx[labels[tr_idx] > 0.5]
        rng = np.random.default_rng(100 + f)
        perm_n = rng.permutation(tr_nrm)
        n_cal = max(50, int(round(0.20 * len(tr_nrm))))
        cal_nrm = perm_n[:n_cal]
        fit_idx = np.concatenate([perm_n[n_cal:], tr_pos])

        set_seed(42 + f)
        model = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=1)
        for name, param in model.named_parameters():
            param.requires_grad = ("stages.3" in name) or ("head" in name) or ("norm_pre" in name)
        model.to(device)
        pos_w = torch.tensor([min(float((labels[fit_idx] < 0.5).sum() / max((labels[fit_idx] > 0.5).sum(), 1)), 10.0)], device=device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda")

        for _ in range(epochs):
            model.train()
            perm = fit_idx[np.random.permutation(len(fit_idx))]
            for s in range(0, len(perm), bs):
                bi = perm[s:s + bs]
                x = torch.from_numpy(Q_f[bi]).to(device, non_blocking=True)
                if np.random.rand() < 0.5: x = torch.flip(x, dims=[3])
                if np.random.rand() < 0.5: x = torch.flip(x, dims=[2])
                x = (x - IM_MEAN) / IM_STD
                y = torch.from_numpy(labels[bi].astype(np.float32)).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logit = model(x).squeeze(1)
                    loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()

        model.eval()
        def pred_idx(idxs):
            out = np.zeros(len(idxs), dtype=np.float64)
            with torch.no_grad():
                for s in range(0, len(idxs), bs):
                    bi = idxs[s:s + bs]
                    xb = torch.from_numpy(Q_f[bi]).to(device)
                    ps = []
                    for fl in ([], [3], [2], [2, 3]):
                        xt = torch.flip(xb, dims=fl) if fl else xb
                        xt = (xt - IM_MEAN) / IM_STD
                        with torch.amp.autocast("cuda"):
                            ps.append(torch.sigmoid(model(xt).squeeze(1)).float())
                    out[s:s + len(bi)] = torch.stack(ps, dim=0).mean(dim=0).cpu().numpy()
            return out

        cal_sc = pred_idx(cal_nrm)
        va_sc = pred_idx(va_idx)
        thr = float(np.quantile(cal_sc, 1.0 - fpr_budget))
        oof_4x[va_idx] = va_sc
        lock_pred[va_idx] = (va_sc >= thr)
        yvf = labels[va_idx] > 0.5
        pvf = (va_sc >= thr)
        per_fold.append({
            "fold": int(f), "thr": round(thr, 6),
            "roc": round(100.0 * float(roc_auc_score(yvf, va_sc)), 2),
            "ap": round(100.0 * float(average_precision_score(yvf, va_sc)), 2),
            "lock_rec": round(100.0 * float(pvf[yvf].sum() / max(int(yvf.sum()), 1)), 2),
            "lock_fpr": round(100.0 * float(pvf[~yvf].sum() / max(int((~yvf).sum()), 1)), 2),
            "lock_tp": int(pvf[yvf].sum()), "lock_fp": int(pvf[~yvf].sum()),
        })
        del model; torch.cuda.empty_cache()

    yb = labels > 0.5
    p_arr, r_arr, _ = precision_recall_curve(yb, oof_4x)
    f1 = 100.0 * float(np.max(2 * p_arr * r_arr / np.maximum(p_arr + r_arr, 1e-8)))
    res = {
        "roc": round(100.0 * float(roc_auc_score(yb, oof_4x)), 2),
        "ap": round(100.0 * float(average_precision_score(yb, oof_4x)), 2),
        "f1_max": round(f1, 2),
        "lock_rec": round(100.0 * float(lock_pred[yb].sum() / yb.sum()), 2),
        "lock_fpr": round(100.0 * float(lock_pred[~yb].sum() / (~yb).sum()), 2),
        "lock_tp": int(lock_pred[yb].sum()),
        "lock_fp": int(lock_pred[~yb].sum()),
        "per_fold": per_fold,
    }
    if is_lot2:
        res["r30"] = round(tie_grouped_r30(yb, oof_4x, 30)[0], 2)
    return oof_4x, res


def eval_supersimplenet_5fold(Q_folds_list, labels, fold_ids, fpr_budget=0.01, epochs=16, bs=24, is_lot2=False):
    """SuperSimpleNet-adapted (frozen WRN50-2 layers 2+3 + supervised adaptor/head) on same outer-fold splits."""
    wrn23 = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2, 3)).to(device).half().eval()
    N = len(labels)
    oof = np.zeros(N, dtype=np.float64)
    lock_pred = np.zeros(N, dtype=bool)
    per_fold = []
    for f in range(5):
        Q_f = Q_folds_list[f]
        tr_idx = np.where(fold_ids != f)[0]
        va_idx = np.where(fold_ids == f)[0]
        tr_nrm = tr_idx[labels[tr_idx] < 0.5]
        tr_pos = tr_idx[labels[tr_idx] > 0.5]
        rng = np.random.default_rng(200 + f)
        perm_n = rng.permutation(tr_nrm)
        n_cal = max(50, int(round(0.20 * len(tr_nrm))))
        cal_nrm = perm_n[:n_cal]
        fit_idx = np.concatenate([perm_n[n_cal:], tr_pos])

        # Extract WRN23 features for all N images under fold f's isolated inputs
        feats = []
        with torch.no_grad():
            for s in range(0, N, bs):
                x = ((torch.from_numpy(Q_f[s:s + bs]).to(device) - IM_MEAN) / IM_STD).half()
                f2, f3 = wrn23(x)
                f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
                feats.append(torch.cat([F.normalize(f2.float(), dim=1), F.normalize(f3u.float(), dim=1)], dim=1).half().cpu())
        F_wrn = torch.cat(feats, dim=0)

        set_seed(142 + f)
        net = SuperSimpleNetHead(1536, 512).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda")
        pos_w = torch.tensor([min(float((labels[fit_idx] < 0.5).sum() / max((labels[fit_idx] > 0.5).sum(), 1)), 6.0)], device=device)

        for _ in range(epochs):
            net.train()
            perm = fit_idx[np.random.permutation(len(fit_idx))]
            for s in range(0, len(perm), bs):
                bi = perm[s:s + bs]
                fb = F_wrn[bi].to(device).float()
                yb_t = torch.from_numpy(labels[bi].astype(np.float32)).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logit, _, _ = net(fb, add_noise_prob=0.0)
                    loss = F.binary_cross_entropy_with_logits(logit.float(), yb_t, pos_weight=pos_w)
                    nm = yb_t < 0.5
                    if nm.any():
                        ls, ss, ms = net(fb[nm], add_noise_prob=0.5, noise_std=0.10)
                        ys = (ms.amax(dim=(1, 2, 3)) > 0.5).float()
                        loss = loss + 0.4 * (F.binary_cross_entropy_with_logits(ss.float(), ms.float()) + 0.5 * F.binary_cross_entropy_with_logits(ls.float(), ys))
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()

        net.eval()
        def pred_f(idxs):
            out = np.zeros(len(idxs), dtype=np.float64)
            with torch.no_grad():
                for s in range(0, len(idxs), bs):
                    bi = idxs[s:s + bs]
                    with torch.amp.autocast("cuda"):
                        logit, _, _ = net(F_wrn[bi].to(device).float(), add_noise_prob=0.0)
                    out[s:s + len(bi)] = torch.sigmoid(logit.float()).cpu().numpy()
            return out

        cal_sc = pred_f(cal_nrm)
        va_sc = pred_f(va_idx)
        thr = float(np.quantile(cal_sc, 1.0 - fpr_budget))
        oof[va_idx] = va_sc
        lock_pred[va_idx] = (va_sc >= thr)
        yvf = labels[va_idx] > 0.5
        pvf = (va_sc >= thr)
        per_fold.append({
            "fold": int(f), "thr": round(thr, 6),
            "roc": round(100.0 * float(roc_auc_score(yvf, va_sc)), 2),
            "ap": round(100.0 * float(average_precision_score(yvf, va_sc)), 2),
            "lock_rec": round(100.0 * float(pvf[yvf].sum() / max(int(yvf.sum()), 1)), 2),
            "lock_fpr": round(100.0 * float(pvf[~yvf].sum() / max(int((~yvf).sum()), 1)), 2),
            "lock_tp": int(pvf[yvf].sum()), "lock_fp": int(pvf[~yvf].sum()),
        })
        del net, F_wrn; torch.cuda.empty_cache()

    del wrn23; torch.cuda.empty_cache()
    yb = labels > 0.5
    p_arr, r_arr, _ = precision_recall_curve(yb, oof)
    f1 = 100.0 * float(np.max(2 * p_arr * r_arr / np.maximum(p_arr + r_arr, 1e-8)))
    res = {
        "roc": round(100.0 * float(roc_auc_score(yb, oof)), 2),
        "ap": round(100.0 * float(average_precision_score(yb, oof)), 2),
        "f1_max": round(f1, 2),
        "lock_rec": round(100.0 * float(lock_pred[yb].sum() / yb.sum()), 2),
        "lock_fpr": round(100.0 * float(lock_pred[~yb].sum() / (~yb).sum()), 2),
        "lock_tp": int(lock_pred[yb].sum()),
        "lock_fp": int(lock_pred[~yb].sum()),
        "per_fold": per_fold,
    }
    if is_lot2:
        res["r30"] = round(tie_grouped_r30(yb, oof, 30)[0], 2)
    return oof, res


def run_visa_pcb3_pcb4_radius_and_qds():
    """Exact 5x4 nested CV supervised radius (r=0,2,inf) & Q/D/S ablation on VisA pcb3 & pcb4."""
    base.DINO_MODEL.cpu(); base.WRN_MODEL.cpu(); torch.cuda.empty_cache()
    results = {}

    @torch.no_grad()
    def compute_visa_res(feats_4d, tr_idx, labels, eval_map, mode_r="r2"):
        _, C, H, W = feats_4d.shape; HW = H * W
        tr_nrm = [i for i in tr_idx if labels[i] < 0.5]
        M = len(tr_nrm); b2m = {b: mi for mi, b in enumerate(tr_nrm)}
        r_gpu = feats_4d[tr_nrm].to(device)
        r_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous()
        idx_all = torch.arange(HW, device=device)
        yy_all, xx_all = idx_all // W, idx_all % W

        def pool_s(q_v, ref_v, dist_v):
            V = q_v.shape[0]
            inner = dist_v[:, 1:-1, 1:-1].reshape(V, -1)
            s_sorted, _ = torch.sort(inner, dim=1)
            q95_idx = int(0.95 * (inner.shape[1] - 1))
            st = torch.stack([
                s_sorted[:, -1], s_sorted[:, -3:].mean(dim=1), s_sorted[:, -5:].mean(dim=1),
                s_sorted[:, -10:].mean(dim=1), inner.mean(dim=1), inner.std(dim=1),
                s_sorted[:, q95_idx], s_sorted[:, -1] - inner.mean(dim=1),
            ], dim=1)
            arg_in = torch.argmax(inner, dim=1)
            sy = (arg_in // (W - 2) + 1).cpu().numpy(); sx = (arg_in % (W - 2) + 1).cpu().numpy()
            qs = torch.empty((V, C), device=device, dtype=torch.float16)
            ds = torch.empty((V, C), device=device, dtype=torch.float16)
            for vi in range(V):
                y1, y2 = max(0, int(sy[vi]) - 1), min(H, int(sy[vi]) + 2)
                x1, x2 = max(0, int(sx[vi]) - 1), min(W, int(sx[vi]) + 2)
                ws = torch.softmax(dist_v[vi, y1:y2, x1:x2].reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
                qw = q_v[vi, :, y1:y2, x1:x2].float()
                dw = qw - ref_v[vi, :, y1:y2, x1:x2].float()
                qs[vi] = (qw * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
                ds[vi] = (dw * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            return qs.cpu().numpy(), ds.cpu().numpy(), st.cpu().numpy()

        def query_sub(b_list, excl_self):
            ne = len(b_list)
            qs_a = np.zeros((ne, C), dtype=np.float16)
            ds_a = np.zeros((ne, C), dtype=np.float16)
            st_a = np.zeros((ne, 8), dtype=np.float32)
            if mode_r == "rinf":
                for b0 in range(0, ne, 8):
                    b1 = min(ne, b0 + 8); sub = b_list[b0:b1]; V = len(sub)
                    q_gpu = feats_4d[sub].to(device)
                    q_2d = q_gpu.permute(0, 2, 3, 1).reshape(V * HW, C).contiguous()
                    top3 = torch.full((V * HW, 3), -2.0, device=device, dtype=torch.float16)
                    bsim = torch.full((V * HW,), -2.0, device=device, dtype=torch.float16)
                    bgid = torch.zeros((V * HW,), device=device, dtype=torch.long)
                    self_ms = [b2m.get(bi, -1) if excl_self else -1 for bi in sub]
                    for m0 in range(0, M, 64):
                        m1 = min(M, m0 + 64)
                        sims = torch.matmul(q_2d, r_flat[m0 * HW:m1 * HW].T)
                        for vi, sm in enumerate(self_ms):
                            if m0 <= sm < m1:
                                off = (sm - m0) * HW
                                sims[vi * HW:(vi + 1) * HW, off:off + HW] = -2.0
                        ms, am = sims.max(dim=1)
                        bt = ms > bsim; bsim = torch.where(bt, ms, bsim); bgid = torch.where(bt, am + m0 * HW, bgid)
                        top3 = torch.topk(torch.cat([top3, torch.topk(sims, k=3, dim=1).values], dim=1), k=3, dim=1).values
                    bref = r_flat[bgid].reshape(V, H, W, C).permute(0, 3, 1, 2)
                    dist = (1.0 - top3.float().mean(dim=1)).clamp(0.0, 2.0).reshape(V, H, W)
                    qs, ds, st = pool_s(q_gpu, bref, dist)
                    qs_a[b0:b1] = qs; ds_a[b0:b1] = ds; st_a[b0:b1] = st
                    del q_gpu, q_2d, top3, bsim, bgid, bref, dist
                return qs_a, ds_a, st_a

            rv = 0 if mode_r == "r0" else 2
            shifts = [(dy, dx) for dy in range(-rv, rv + 1) for dx in range(-rv, rv + 1)]
            r_hwmc = r_gpu.permute(2, 3, 0, 1).reshape(HW, M, C).contiguous()
            for b0 in range(0, ne, 48):
                b1 = min(ne, b0 + 48); sub = b_list[b0:b1]; V = len(sub)
                q_gpu = feats_4d[sub].to(device)
                qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
                self_m = None
                if excl_self:
                    sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                    for vi, b in enumerate(sub):
                        if b in b2m: sm[vi, b2m[b]] = True
                    if sm.any(): self_m = sm.unsqueeze(0)
                bsim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
                btop = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
                bm = torch.zeros((HW, V), device=device, dtype=torch.long)
                bsh = torch.zeros((HW, V), device=device, dtype=torch.long)
                for si, (dy, dx) in enumerate(shifts):
                    if dy == 0 and dx == 0:
                        rf = r_hwmc; bad = None
                    else:
                        sy_i = (yy_all - dy).clamp(0, H - 1); sx_i = (xx_all - dx).clamp(0, W - 1)
                        rf = r_hwmc[sy_i * W + sx_i]
                        bad = ((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)
                    sims = torch.bmm(qf, rf.transpose(1, 2))
                    if bad is not None and bad.any(): sims[bad] = -2.0
                    if self_m is not None: sims.masked_fill_(self_m, -2.0)
                    ms, am = sims.max(dim=2); bt = ms > bsim
                    bsim = torch.where(bt, ms, bsim); bm = torch.where(bt, am, bm)
                    bsh = torch.where(bt, torch.full_like(am, si), bsh)
                    btop = torch.topk(torch.cat([btop, torch.topk(sims, k=3, dim=2).values], dim=2), k=3, dim=2).values
                sh_dy = torch.tensor([s[0] for s in shifts], device=device)[bsh]
                sh_dx = torch.tensor([s[1] for s in shifts], device=device)[bsh]
                ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1); rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
                bref = r_hwmc[(ry * W + rx).reshape(-1), bm.reshape(-1)].reshape(H, W, V, C).permute(2, 3, 0, 1)
                dist = (1.0 - btop.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
                qs, ds, st = pool_s(q_gpu, bref, dist)
                qs_a[b0:b1] = qs; ds_a[b0:b1] = ds; st_a[b0:b1] = st
            del r_hwmc
            return qs_a, ds_a, st_a

        tr_p = query_sub(tr_idx, True)
        ev_p = {ef: dict(zip(("qs", "ds", "st"), query_sub(eb, False))) for ef, eb in eval_map.items()}
        del r_gpu, r_flat; torch.cuda.empty_cache()
        return tr_p, ev_p

    def fit_vhead(tr_p, y_tr, ev_p, fm="QDS"):
        tr_qs, tr_ds, tr_st = tr_p; C = tr_qs.shape[1]; ns = len(y_tr)
        uq, ud, us = "Q" in fm, "D" in fm, "S" in fm
        def mk(qs, ds):
            ps = []
            if uq: ps.append(normalize(qs.astype(np.float32), axis=1))
            if ud: ps.append(normalize(ds.astype(np.float32), axis=1))
            return np.hstack(ps) if ps else np.zeros((len(qs), 0), dtype=np.float32)
        Xe = mk(tr_qs, tr_ds)
        sc = StandardScaler()
        Xt = np.clip(sc.fit_transform(tr_st.astype(np.float32)), -5, 5) if us else np.zeros((ns, 0), dtype=np.float32)
        sw = np.where(y_tr > 0.5, min(float((y_tr < 0.5).sum() / max((y_tr > 0.5).sum(), 1)), 12.0), 1.0).astype(np.float32)
        Xlr = np.hstack(([Xe] if Xe.shape[1] > 0 else []) + ([Xt * (0.18 if Xe.shape[1] > 0 else 1.0)] if us else []))
        lr = LogisticRegression(C=0.6, max_iter=1000).fit(Xlr, y_tr, sample_weight=sw)
        xe_t = torch.from_numpy(Xe).to(device); xt_t = torch.from_numpy(Xt).to(device)
        y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device); sw_t = torch.from_numpy(sw).to(device)
        mlps = []
        for sd in (101, 202, 303):
            set_seed(sd)
            m = ResHeadMLP(Xe.shape[1], Xt.shape[1]).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=5e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=2e-5)
            for _ in range(28):
                m.train(); perm = torch.randperm(ns, device=device)
                for s in range(0, ns, 64):
                    idx = perm[s:s + 64]; opt.zero_grad(set_to_none=True)
                    loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                    loss.backward(); opt.step()
                sch.step()
            m.eval(); mlps.append(m)
        out = {}
        for ef, ep in ev_p.items():
            Xe_v = mk(ep["qs"], ep["ds"])
            Xt_v = np.clip(sc.transform(ep["st"].astype(np.float32)), -5, 5) if us else np.zeros((len(ep["qs"]), 0), dtype=np.float32)
            Xlr_v = np.hstack(([Xe_v] if Xe_v.shape[1] > 0 else []) + ([Xt_v * (0.18 if Xe_v.shape[1] > 0 else 1.0)] if us else []))
            pl = lr.predict_proba(Xlr_v)[:, 1]
            pm = np.zeros(len(ep["qs"]), dtype=np.float64)
            with torch.no_grad():
                xv = torch.from_numpy(Xe_v).to(device); tv = torch.from_numpy(Xt_v).to(device)
                for m in mlps: pm += torch.sigmoid(m(xv, tv)).cpu().numpy() / 3.0
            out[ef] = 0.45 * pl + 0.55 * pm
        del mlps; torch.cuda.empty_cache()
        return out

    CFGS = [("r0_QDS", "r0", "QDS"), ("r2_QDS", "r2", "QDS"), ("rinf_QDS", "rinf", "QDS"),
            ("r2_Q", "r2", "Q"), ("r2_D", "r2", "D"), ("r2_S", "r2", "S"), ("r2_QD", "r2", "QD")]

    for pcb in ("pcb3", "pcb4"):
        tp = time.time()
        print(f"\n[Part B] VisA {pcb} Supervised Radius (r=0,2,inf) & Q/D/S Ablation (5x4 Nested CV)...", flush=True)
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(pcb)
        oofs = np.load(os.path.join(VISA_E2E_OUT, f"visa_e2e_{pcb}_oofs.npz"))
        fold_ids = oofs["fold_ids"]
        N = len(labels)
        in_st, out_st = {}, {}

        all_sp = list(itertools.combinations(range(5), 2)) + [(f,) for f in range(5)]
        for excl in all_sp:
            tag = "_".join(str(x) for x in excl)
            z = np.load(os.path.join(VISA_E2E_OUT, "cache", pcb, f"split_excl_{tag}.npz"))
            tr_m = ~np.isin(fold_ids, list(excl))
            tr_idx = np.where(tr_m)[0].tolist()
            ev_map = {ef: np.where(fold_ids == ef)[0].tolist() for ef in excl}
            act = sorted(list(set(tr_idx) | set(sum(ev_map.values(), []))))
            Q_norm, Q_336, _, _, _ = base.build_split_isolated_inputs(s1_336, labels, tr_m, act)

            # Extract DINOv2-L & WRN50-2 one at a time (<1.2 GiB VRAM)
            feats_d = torch.zeros((N, 1024, 24, 24), dtype=torch.float16)
            base.DINO_MODEL.half().to(device)
            od = []
            with torch.no_grad():
                for i in range(0, len(act), 6):
                    x = ((torch.from_numpy(Q_336[act[i:i + 6]]).to(device) - IM_MEAN) / IM_STD).half()
                    os_ = base.DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
                    od.append(F.normalize(0.5 * (F.normalize(os_[0].float(), dim=1) + F.normalize(os_[1].float(), dim=1)), dim=1).half().cpu())
            base.DINO_MODEL.cpu(); torch.cuda.empty_cache()
            cd = torch.cat(od, dim=0)
            for ki, bi in enumerate(act): feats_d[bi] = cd[ki]

            feats_w = torch.zeros((N, 512, 32, 32), dtype=torch.float16)
            base.WRN_MODEL.half().to(device)
            ow = []
            with torch.no_grad():
                for i in range(0, len(act), 12):
                    x = ((torch.from_numpy(Q_norm[act[i:i + 12]]).to(device) - IM_MEAN) / IM_STD).half()
                    fw = base.WRN_MODEL(x)[0]
                    ow.append(F.normalize(fw.float(), dim=1).half().cpu())
            base.WRN_MODEL.cpu(); torch.cuda.empty_cache()
            cw = torch.cat(ow, dim=0)
            for ki, bi in enumerate(act): feats_w[bi] = cw[ki]
            del Q_norm, Q_336, od, cd, ow, cw

            pd_m = {mr: compute_visa_res(feats_d, tr_idx, labels, ev_map, mr) for mr in ("r0", "r2", "rinf")}
            pw_m = {mr: compute_visa_res(feats_w, tr_idx, labels, ev_map, mr) for mr in ("r0", "r2", "rinf")}
            del feats_d, feats_w; torch.cuda.empty_cache()

            sr = {
                ef: {
                    "s128_4x": z[f"f{ef}_s128_4x"],
                    "s192_4x": z[f"f{ef}_s192_4x"],
                    "hr25_4x": z[f"f{ef}_hr25_4x"] if f"f{ef}_hr25_4x" in z else z[f"f{ef}_hr256_4x"],
                }
                for ef in excl
            }
            for cn, mr, fm in CFGS:
                po_d = fit_vhead(pd_m[mr][0], labels[tr_idx], pd_m[mr][1], fm)
                po_w = fit_vhead(pw_m[mr][0], labels[tr_idx], pw_m[mr][1], fm)
                for ef in excl:
                    sr[ef][f"{cn}_d"] = po_d[ef]; sr[ef][f"{cn}_w"] = po_w[ef]
            if len(excl) == 2: in_st[excl] = sr
            else: out_st[excl[0]] = sr[excl[0]]

        # Nested 5x4 evaluation
        yb = labels > 0.5; reg_grid = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)
        def eval_v(fn):
            oof = np.zeros(N, dtype=np.float64); lk1 = np.zeros(N, dtype=bool)
            for fo in range(5):
                vi = np.where(fold_ids == fo)[0]; ifs = [k for k in range(5) if k != fo]
                Xi_l, yi_l, fi_l = [], [], []
                for fi in ifs:
                    ik = np.where(fold_ids == fi)[0]
                    Xi_l.append(fn(in_st[(min(fo, fi), max(fo, fi))][fi]))
                    yi_l.append(labels[ik]); fi_l.append(np.full(len(ik), fi))
                Xi = np.concatenate(Xi_l); yi = np.concatenate(yi_l); fa = np.concatenate(fi_l)
                Xo = fn(out_st[fo])
                if Xi.shape[1] == 1:
                    pi = sig(Xi[:, 0]); po = sig(Xo[:, 0])
                else:
                    br, bap, bip = reg_grid[0], -1.0, None
                    for reg in reg_grid:
                        ip = np.zeros(len(yi))
                        for fi in ifs:
                            mt = fa != fi; mv = fa == fi
                            wi, bi, mui, sdi = fit_nonneg_logreg(Xi[mt], yi[mt], reg)
                            ip[mv] = sig(((Xi[mv] - mui) / sdi) @ wi + bi)
                        ap_i = average_precision_score(yi > 0.5, ip)
                        if ap_i > bap: bap, br, bip = ap_i, reg, ip
                    pi = bip
                    w, b, mu, sd = fit_nonneg_logreg(Xi, yi, br)
                    po = sig(((Xo - mu) / sd) @ w + b)
                thr = float(np.quantile(pi[yi < 0.5], 0.99))
                oof[vi] = po; lk1[vi] = (po >= thr)
            return {
                "roc": round(100.0 * float(roc_auc_score(yb, oof)), 2),
                "ap": round(100.0 * float(average_precision_score(yb, oof)), 2),
                "lock1_rec": round(100.0 * float(lk1[yb].sum() / yb.sum()), 2),
                "lock1_fpr": round(100.0 * float(lk1[~yb].sum() / (~yb).sum()), 2),
            }

        res_p = {"fused": {}, "solo_dinov2l": {}}
        res_p["fused"]["Branch1"] = eval_v(lambda r: np.stack([lg(r["s128_4x"]), lg(r["s192_4x"]), lg(r["hr25_4x"])], axis=1))
        for cn, _, _ in CFGS:
            res_p["fused"][cn] = eval_v(lambda r, c=cn: np.stack([lg(r["s128_4x"]), lg(r["s192_4x"]), lg(r["hr25_4x"]), lg(r[f"{c}_d"]), lg(r[f"{c}_w"])], axis=1))
            res_p["solo_dinov2l"][cn] = eval_v(lambda r, c=cn: lg(r[f"{c}_d"])[:, None])
        results[pcb] = res_p
        print(f"  [{pcb} done in {time.time()-tp:.1f}s] Fused AP: B1={res_p['fused']['Branch1']['ap']} | r0={res_p['fused']['r0_QDS']['ap']} | r2={res_p['fused']['r2_QDS']['ap']} | rinf={res_p['fused']['rinf_QDS']['ap']} | Q={res_p['solo_dinov2l']['r2_Q']['ap']} D={res_p['solo_dinov2l']['r2_D']['ap']} S={res_p['solo_dinov2l']['r2_S']['ap']} QD={res_p['solo_dinov2l']['r2_QD']['ap']} QDS={res_p['solo_dinov2l']['r2_QDS']['ap']}", flush=True)
    return results


def main():
    t0_all = time.time()
    print("=== P1 EXTERNAL SUPERVISED BASELINES (SAME PROTOCOL) + VisA pcb3/4 RADIUS & Q/D/S ABLATIONS ===", flush=True)
    # Keep VisA frozen backbones off GPU while running ConvNeXt/SuperSimpleNet
    base.DINO_MODEL.cpu(); base.WRN_MODEL.cpu(); torch.cuda.empty_cache()

    # 1. VisA pcb1-pcb4 Same-Protocol External Baselines (ConvNeXt-Base & SuperSimpleNet-adapted)
    visa_ext = {"ConvNeXt_Base": {}, "SuperSimpleNet_Sup": {}}
    all_y, all_cx, all_ss = [], [], []
    for pcb in PCBS:
        tp = time.time()
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(pcb)
        oofs = np.load(os.path.join(VISA_E2E_OUT, f"visa_e2e_{pcb}_oofs.npz"))
        fold_ids = oofs["fold_ids"]
        N = len(labels)
        Q_folds = []
        for f in range(5):
            Q_norm, _, _, _, _ = base.build_split_isolated_inputs(s1_336, labels, fold_ids != f, list(range(N)))
            Q_folds.append(Q_norm)
        cx_oof, cx_res = eval_convnext_5fold(Q_folds, labels, fold_ids, fpr_budget=0.01, epochs=12, bs=8)
        ss_oof, ss_res = eval_supersimplenet_5fold(Q_folds, labels, fold_ids, fpr_budget=0.01, epochs=16, bs=16)
        visa_ext["ConvNeXt_Base"][pcb] = cx_res
        visa_ext["SuperSimpleNet_Sup"][pcb] = ss_res
        all_y.append(labels); all_cx.append(cx_oof); all_ss.append(ss_oof)
        print(f"  [VisA {pcb} in {time.time()-tp:.1f}s] ConvNeXt-Base: AP={cx_res['ap']} L1%={cx_res['lock_rec']} (FPR {cx_res['lock_fpr']}) | SuperSimpleNet: AP={ss_res['ap']} L1%={ss_res['lock_rec']} (FPR {ss_res['lock_fpr']})", flush=True)
        del Q_folds, s1_336; gc.collect()

    for m_nm, arr_l in [("ConvNeXt_Base", all_cx), ("SuperSimpleNet_Sup", all_ss)]:
        yy = np.concatenate(all_y) > 0.5; sc = np.concatenate(arr_l)
        visa_ext[m_nm]["macro_4pcb"] = {
            "roc": round(float(np.mean([visa_ext[m_nm][p]["roc"] for p in PCBS])), 2),
            "ap": round(float(np.mean([visa_ext[m_nm][p]["ap"] for p in PCBS])), 2),
            "f1_max": round(float(np.mean([visa_ext[m_nm][p]["f1_max"] for p in PCBS])), 2),
            "pooled_ap": round(100.0 * float(average_precision_score(yy, sc)), 2),
            "pooled_lock1_rec": round(100.0 * float(sum(visa_ext[m_nm][p]["lock_tp"] for p in PCBS) / 400.0), 2),
            "pooled_lock1_fpr": round(100.0 * float(sum(visa_ext[m_nm][p]["lock_fp"] for p in PCBS) / float((~yy).sum())), 2),
        }

    # Save public VisA external-baseline JSON + per-image OOF predictions immediately
    # (enabling full public-data reproduction with --visa-only without private industrial data)
    visa_only = "--visa-only" in sys.argv
    base_json = os.path.join(VISA_E2E_OUT, "p1_external_supervised_baselines_a5000.json")
    base_npz  = os.path.join(VISA_E2E_OUT, "p1_external_supervised_baselines_oofs.npz")
    ext_out = {
        "experiment": "P1 External Supervised Baselines (ConvNeXt-Base & SuperSimpleNet-adapted) on Identical Outer-Fold Test Splits (VisA pcb1-4" + (")" if visa_only else " & Lot-II Raw 5-Fold)"),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "visa_external_supervised": visa_ext,
    }
    npz_dict = {}
    for pi, pcb in enumerate(PCBS):
        npz_dict[f"{pcb}_y"] = all_y[pi]
        npz_dict[f"{pcb}_convnext_oof"] = all_cx[pi]
        npz_dict[f"{pcb}_supersimplenet_oof"] = all_ss[pi]

    l2_cx, l2_ss = None, None
    if not visa_only:
        # 2. Lot-II Raw-Image Outer-Fold Isolated 5-Fold External Baselines (requires private industrial Lot-II data)
        from infer_ro_back_v7 import imread_unicode, grad_mag_f32, BoardAligner
        print("\n[Part A2] Lot-II Raw-Image Outer-Fold Isolated 5-Fold ConvNeXt-Base & SuperSimpleNet-adapted...", flush=True)
        tl = time.time()
        kr = np.load(os.path.join(DSP_BASE, "v9_local_kref_224x420.npz"))
        valid_bnums = kr["valid_bnums"].astype(np.int32)
        Y_any = kr["Y_any"].astype(np.float32); del kr
        N_b, R = Y_any.shape
        F_flat = np.repeat(valid_bnums, R) % 5
        Ya_f = Y_any.reshape(-1)

        png_map = {}
        for p in sorted(glob.glob(os.path.join(LOT2_RAW_DIR, "*26B4*BACK*.png"))):
            m = re.search(r"-(\d+)-BACK", os.path.basename(p))
            if m: png_map[int(m.group(1))] = p
        raw_paths = [png_map[int(b)] for b in valid_bnums]
        wdir = os.path.join(V7_TOOL, "weights")
        rnz = np.load(os.path.join(wdir, "v7_reference_pack.npz"), allow_pickle=True)
        sites = {s["refdes"]: s for s in json.loads(str(rnz["sites_json"]))}
        refs = list(rnz["refs"]); anchor_path = os.path.join(wdir, "anchor_back_q.png")
        hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
        rpd = {k: rnz[k] for k in rnz.files}; del rnz

        PAD180 = 28; H_C, W_C = 230, 430; H_F, W_F = 224, 420
        padded_all = np.zeros((N_b, R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
        rot180_all = np.zeros(N_b, dtype=bool)
        def s1_one(idx):
            al = BoardAligner(anchor_path, rpd); im = imread_unicode(raw_paths[idx])
            M, isr, _ = al.register_board(im)
            pp = np.zeros((R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
            for ri, ref in enumerate(refs):
                sb = sites[ref]["box"]
                Mp = M.copy(); Mp[0, 2] -= (sb[0] - PAD180); Mp[1, 2] -= (sb[1] - PAD180)
                pp[ri] = cv2.warpAffine(im, Mp, (W_C + 2 * PAD180, H_C + 2 * PAD180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return idx, pp, isr
        with ThreadPoolExecutor(max_workers=8) as ex:
            for idx, pp, isr in ex.map(s1_one, range(N_b)):
                padded_all[idx] = pp; rot180_all[idx] = isr

        def build_lot2_fold_Q(f_out):
            tpz = np.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f_out}_preproc_templates.npz"))
            tpl0, rot180, M_phot = tpz["tpl_grad_0"], tpz["rot_gray_180"], tpz["M_phot"]
            Q = np.zeros((N_b, R, 3, H_F, W_F), dtype=np.float32)
            for bi in range(N_b):
                isr = bool(rot180_all[bi])
                for s in range(R):
                    pr = padded_all[bi, s]
                    if not isr:
                        g_cur = grad_mag_f32(pr[PAD180:PAD180 + H_C, PAD180:PAD180 + W_C]) * hann
                        (dx, dy), _ = cv2.phaseCorrelate(tpl0[s], g_cur)
                        M_sub = np.array([[1.0, 0.0, -PAD180 + float(np.clip(-dx, -10.0, 10.0))],
                                          [0.0, 1.0, -PAD180 + float(np.clip(-dy, -10.0, 10.0))]], dtype=np.float64)
                    else:
                        res = cv2.matchTemplate(cv2.cvtColor(pr, cv2.COLOR_BGR2GRAY), rot180[s], cv2.TM_CCOEFF_NORMED)
                        _, _, _, (mx, my) = cv2.minMaxLoc(res)
                        M_sub = np.array([[1.0, 0.0, -float(mx)], [0.0, 1.0, -float(my)]], dtype=np.float64)
                    f230 = cv2.warpAffine(pr, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    q = f230[3:227, 5:425, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
                    ml = M_phot[s].mean(axis=0); ql = q.mean(axis=0)
                    vm = (ml > 0.031) & (ml < 0.667) & (ql > 0.031) & (ql < 0.667)
                    g = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55)) if int(vm.sum()) > 200 else 1.0
                    Q[bi, s] = np.clip(q * g, 0.0, 1.0)
            return Q.reshape(N_b * R, 3, H_F, W_F)

        Q_l2_folds = [build_lot2_fold_Q(f) for f in range(5)]
        l2_cx_oof, l2_cx = eval_convnext_5fold(Q_l2_folds, Ya_f, F_flat, fpr_budget=0.0165, epochs=12, bs=6, is_lot2=True)
        l2_ss_oof, l2_ss = eval_supersimplenet_5fold(Q_l2_folds, Ya_f, F_flat, fpr_budget=0.0165, epochs=16, bs=16, is_lot2=True)
        print(f"  [Lot-II Raw 5-Fold in {time.time()-tl:.1f}s] ConvNeXt-Base: AP={l2_cx['ap']} R@30={l2_cx['r30']} Lock={l2_cx['lock_rec']}% (FP={l2_cx['lock_fp']}) | SuperSimpleNet: AP={l2_ss['ap']} R@30={l2_ss['r30']} Lock={l2_ss['lock_rec']}% (FP={l2_ss['lock_fp']})", flush=True)
        del Q_l2_folds, padded_all; gc.collect()
        ext_out["lot2_raw_external_supervised"] = {"ConvNeXt_Base": l2_cx, "SuperSimpleNet_Sup": l2_ss}
        npz_dict["lot2_y"] = Ya_f
        npz_dict["lot2_convnext_oof"] = l2_cx_oof
        npz_dict["lot2_supersimplenet_oof"] = l2_ss_oof

    ext_out["elapsed_sec"] = round(time.time() - t0_all, 1)
    with open(base_json, "w", encoding="utf-8") as fp:
        json.dump(ext_out, fp, indent=2)
    np.savez_compressed(base_npz, **npz_dict)
    print(f"  Saved external baselines JSON -> {base_json} and OOFs -> {base_npz}", flush=True)

    if "--baselines-only" in sys.argv:
        return

    # 3. VisA pcb3 & pcb4 Supervised Radius (r=0,2,inf) & Q/D/S Ablation
    visa_ab = run_visa_pcb3_pcb4_radius_and_qds()

    out = {
        "experiment": "P1 External Supervised Baselines (" + ("VisA-only" if visa_only else "VisA & Lot-II") + ") + VisA pcb3/4 Radius & Q/D/S Ablation",
        "elapsed_sec": round(time.time() - t0_all, 1),
        "visa_external_supervised": visa_ext,
        "visa_pcb3_pcb4_radius_and_qds": visa_ab,
    }
    if not visa_only:
        out["lot2_raw_external_supervised"] = {"ConvNeXt_Base": l2_cx, "SuperSimpleNet_Sup": l2_ss}
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"\n=== ALL P1 VISA BASELINES & ABLATIONS DONE in {out['elapsed_sec']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
