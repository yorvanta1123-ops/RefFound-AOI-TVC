# -*- coding: utf-8 -*-
"""
P1 Controlled Core Algorithm Ablations on Industrial Lot-II (Exact Outer-Fold Isolated 5x4 Nested CV)
=====================================================================================================
Uses the exact 179 raw 20 MP Lot-II PNGs, exact per-split Stage-2 + photometric isolation, and exact
saved Branch 1 optical CNN predictions (zero_leak_5x4_cache/split_excl_*.npz) to evaluate:

  Part 1 (Supervised Radius Ablation):
    - Branch 1 (optical baseline, exact Table 3)
    - Lite-Residual (r = 0, rigid same-slot matching + supervised residual heads)
    - Lite-Residual (r = 2, boundary-masked local shift + supervised residual heads; main method)
    - Lite-Residual (r = inf, same-slot global search + supervised residual heads)
    Plus standalone ResHead_DINOv2L across r in {0, 2, inf}.

  Part 2 (Residual-Head Internal Feature Ablation at r = 2):
    - Q only:     query feature vector only (tests plain supervised classification without reference diff)
    - D only:     matched residual vector (q - r*) only (tests pure reference-residual direction)
    - S only:     8-dim spatial anomaly map statistics only (tests scalar summary sufficiency)
    - Q + D:      query + matched residual vectors (no scalar spatial stats)
    - Q + D + S:  complete residual verifier head (main method)
    Evaluated BOTH standalone (ResHead_DINOv2L) AND fused with Branch 1 (Lite-Residual, 5x4 nested CV).
"""
import os, sys, re, gc, glob, json, time, random, itertools
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import roc_auc_score, average_precision_score
import timm

BASE      = os.environ.get("DSP_BASE", "./data/lot2_meta")
V7_TOOL   = os.environ.get("V7_TOOL_DIR", os.path.join(BASE, "v7_tool"))
RAW_DIR   = os.environ.get("LOT2_RAW_DIR", "./data/lot2_raw_png")
OUT_DIR   = os.environ.get("LOT2_OUT_DIR", "./lot2_outputs")
CACHE_DIR = os.path.join(OUT_DIR, "zero_leak_5x4_cache")
OUT_JSON  = os.path.join(OUT_DIR, "p1_lot2_qds_and_radius_ablation_a5000.json")
P1_CACHE  = os.path.join(OUT_DIR, "p1_lot2_qds_radius_cache")
os.makedirs(P1_CACHE, exist_ok=True)

sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import imread_unicode, grad_mag_f32, BoardAligner

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def set_seed(sd=42):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)


def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class MainResHeadMLP(nn.Module):
    """Exact Table 3 / Table 11(b) architecture from exp_tvc_zero_leak_5x4_e2e.py (192 + 32 -> 64 -> 1)."""
    def __init__(self, d_e, d_t):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(d_e, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(224, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1))

    def forward(self, xe, xt):
        return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)


class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.d_e = d_e
        self.d_t = d_t
        if d_e > 0:
            self.emb = nn.Sequential(nn.Linear(d_e, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35),
                                     nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25))
        if d_t > 0:
            self.tab = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.2))
        d_in = (64 if d_e > 0 else 0) + (32 if d_t > 0 else 0)
        self.head = nn.Linear(d_in, 1)

    def forward(self, xe, xt):
        parts = []
        if self.d_e > 0:
            parts.append(self.emb(xe))
        if self.d_t > 0:
            parts.append(self.tab(xt))
        return self.head(torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]).squeeze(1)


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


def board_paired_bootstrap(Y_any_2d, s_new, s_ref, n_boot=2000, seed=42):
    N, R = Y_any_2d.shape
    y_flat = Y_any_2d.reshape(-1) > 0.5
    s1 = s_new.reshape(N, R)
    s0 = s_ref.reshape(N, R)
    obs_ap = 100.0 * (float(average_precision_score(y_flat, s_new)) - float(average_precision_score(y_flat, s_ref)))
    obs_r30 = tie_grouped_r30(y_flat, s_new, 30)[0] - tie_grouped_r30(y_flat, s_ref, 30)[0]
    rng = np.random.default_rng(seed)
    d_ap = np.empty(n_boot, dtype=np.float64)
    d_r30 = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bi = rng.integers(0, N, size=N)
        yb = Y_any_2d[bi].reshape(-1) > 0.5
        a = s1[bi].reshape(-1); b = s0[bi].reshape(-1)
        d_ap[i] = 100.0 * (float(average_precision_score(yb, a)) - float(average_precision_score(yb, b)))
        d_r30[i] = tie_grouped_r30(yb, a, 30)[0] - tie_grouped_r30(yb, b, 30)[0]
    def summarize(obs, arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p = float((min((arr <= 0).sum(), (arr >= 0).sum()) * 2 + 1) / (n_boot + 1))
        return {"delta": round(obs, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "p": round(min(1.0, p), 4)}
    return {"ap": summarize(obs_ap, d_ap), "r30": summarize(obs_r30, d_r30)}


def main():
    t0_all = time.time()
    print("=== P1 LOT-II CORE ABLATIONS: SUPERVISED RADIUS (r=0,2,inf) & RESHEAD FEATURES (Q,D,S,Q+D,Q+D+S) ===", flush=True)

    kr_meta = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
    valid_bnums = kr_meta["valid_bnums"].astype(np.int32)
    Y_any = kr_meta["Y_any"].astype(np.float32)
    HN    = kr_meta["HARD_NEG"].astype(np.float32)
    del kr_meta
    N, R = Y_any.shape
    n_tot = N * R
    B_flat = np.repeat(valid_bnums, R)
    F_flat = B_flat % 5
    Ya_f = Y_any.reshape(-1)
    HN_f = HN.reshape(-1)

    png_map = {}
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
        m = re.search(r"-(\d+)-BACK", os.path.basename(p))
        if m:
            png_map[int(m.group(1))] = p
    raw_paths = [png_map[int(b)] for b in valid_bnums]

    weights_dir = os.path.join(V7_TOOL, "weights")
    ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
    sites = {s["refdes"]: s for s in json.loads(str(ref_npz["sites_json"]))}
    refs = list(ref_npz["refs"])
    anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
    hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
    ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
    del ref_npz

    # Step 1: Stage-1 coarse alignment (15s)
    PAD180 = 28; H_C, W_C = 230, 430; H_F, W_F = 224, 420
    crops_coarse = np.zeros((N, R, H_C, W_C, 3), dtype=np.uint8)
    padded_all   = np.zeros((N, R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
    rot180_all   = np.zeros(N, dtype=bool)

    def stage1_one(idx):
        al = BoardAligner(anchor_path, ref_pack_dummy)
        im = imread_unicode(raw_paths[idx])
        M, is_rot, _ = al.register_board(im)
        cc = np.zeros((R, H_C, W_C, 3), dtype=np.uint8)
        pp = np.zeros((R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
        for ri, ref in enumerate(refs):
            sb = sites[ref]["box"]
            M_c = M.copy(); M_c[0, 2] -= sb[0]; M_c[1, 2] -= sb[1]
            cc[ri] = cv2.warpAffine(im, M_c, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            M_p = M.copy(); M_p[0, 2] -= (sb[0] - PAD180); M_p[1, 2] -= (sb[1] - PAD180)
            pp[ri] = cv2.warpAffine(im, M_p, (W_C + 2 * PAD180, H_C + 2 * PAD180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return idx, cc, pp, is_rot

    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, cc, pp, is_rot in ex.map(stage1_one, range(N)):
            crops_coarse[idx] = cc; padded_all[idx] = pp; rot180_all[idx] = is_rot
    print(f"  Stage-1 done in {time.time()-t0_all:.1f}s", flush=True)

    def stage2_align_slot(padded_ri, is_rot, tpl_grad, rot_gray):
        if not is_rot:
            center = padded_ri[PAD180:PAD180 + H_C, PAD180:PAD180 + W_C]
            g_cur = grad_mag_f32(center) * hann
            (dx, dy), _ = cv2.phaseCorrelate(tpl_grad, g_cur)
            sx, sy = float(np.clip(-dx, -10.0, 10.0)), float(np.clip(-dy, -10.0, 10.0))
            M_sub = np.array([[1.0, 0.0, -PAD180 + sx], [0.0, 1.0, -PAD180 + sy]], dtype=np.float64)
        else:
            pg = cv2.cvtColor(padded_ri, cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(pg, rot_gray, cv2.TM_CCOEFF_NORMED)
            _, _, _, (mx, my) = cv2.minMaxLoc(res)
            sx_f, sy_f = float(mx), float(my)
            if 1 <= mx < res.shape[1] - 1:
                denom = float(res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1])
                if abs(denom) > 1e-6:
                    sx_f += float(np.clip(0.5 * (res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
            if 1 <= my < res.shape[0] - 1:
                denom = float(res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx])
                if abs(denom) > 1e-6:
                    sy_f += float(np.clip(0.5 * (res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))
            M_sub = np.array([[1.0, 0.0, -sx_f], [0.0, 1.0, -sy_f]], dtype=np.float64)
        fine_230 = cv2.warpAffine(padded_ri, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return fine_230[3:227, 5:425, ::-1].copy()

    def build_q_norm(tr_b_mask, active_b):
        tpl_grad_0 = np.zeros((R, H_C, W_C), dtype=np.float32)
        rot_gray_180 = np.zeros((R, H_C, W_C), dtype=np.uint8)
        for s in range(R):
            nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
            med0 = np.median(crops_coarse[nrm0, s], axis=0).astype(np.uint8)
            tpl_grad_0[s] = grad_mag_f32(med0) * hann
            nrm180 = np.where(tr_b_mask & rot180_all & (Y_any[:, s] < 0.5))[0]
            if len(nrm180) >= 1:
                med180 = np.median(crops_coarse[nrm180, s], axis=0).astype(np.uint8)
            else:
                all180 = np.where(tr_b_mask & rot180_all)[0]
                med180 = np.median(crops_coarse[all180, s], axis=0).astype(np.uint8) if len(all180) >= 1 else med0
            rot_gray_180[s] = cv2.cvtColor(med180, cv2.COLOR_BGR2GRAY)
        raw_rgb = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)
        def align_b(bi):
            ob = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
            isr = bool(rot180_all[bi])
            for s in range(R):
                ob[s] = stage2_align_slot(padded_all[bi, s], isr, tpl_grad_0[s], rot_gray_180[s]).transpose(2, 0, 1).astype(np.float32) / 255.0
            return bi, ob
        with ThreadPoolExecutor(max_workers=8) as ex:
            for bi, ob in ex.map(align_b, active_b):
                raw_rgb[bi] = ob
        M_phot = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
            M_phot[s] = np.median(raw_rgb[nrm0, s], axis=0)
        Q_norm = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            ml = M_phot[s].mean(axis=0); mv = (ml > 0.031) & (ml < 0.667)
            for bi in active_b:
                q = raw_rgb[bi, s]; ql = q.mean(axis=0); vm = mv & (ql > 0.031) & (ql < 0.667)
                g = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55)) if int(vm.sum()) > 200 else 1.0
                Q_norm[bi, s] = np.clip(q * g, 0.0, 1.0)
        return Q_norm

    # Load frozen backbones on CPU, swap to GPU one at a time (<1.2 GiB VRAM!)
    dino_m = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=(336, 630)).half().eval()
    wrn_m  = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=[2]).half().eval()
    IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_feats(Q_norm, active_b):
        feats_d = torch.zeros((N, R, 1024, 24, 45), dtype=torch.float16)
        feats_w = torch.zeros((N, R, 512, 28, 53), dtype=torch.float16)
        flat_imgs = np.concatenate([Q_norm[bi] for bi in active_b], axis=0)

        dino_m.to(device)
        od = []
        for i in range(0, len(flat_imgs), 4):
            x = torch.from_numpy(flat_imgs[i:i + 4]).to(device)
            x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
            x = ((x - IM_MEAN) / IM_STD).half()
            outs = dino_m.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
            fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
            od.append(fc)
        dino_m.cpu(); torch.cuda.empty_cache()
        cat_d = torch.cat(od, dim=0).view(len(active_b), R, 1024, 24, 45)
        for k_i, bi in enumerate(active_b):
            feats_d[bi] = cat_d[k_i]
        del od, cat_d

        wrn_m.to(device)
        ow = []
        for i in range(0, len(flat_imgs), 10):
            x = ((torch.from_numpy(flat_imgs[i:i + 10]).to(device) - IM_MEAN) / IM_STD).half()
            f = wrn_m(x)[0]
            ow.append(F.normalize(f.float(), dim=1).half().cpu())
        wrn_m.cpu(); torch.cuda.empty_cache()
        cat_w = torch.cat(ow, dim=0).view(len(active_b), R, 512, 28, 53)
        for k_i, bi in enumerate(active_b):
            feats_w[bi] = cat_w[k_i]
        del ow, cat_w
        return feats_d, feats_w

    def pool_self(q_vchw, ref_vchw, dist_vhw):
        V, C, H, W = q_vchw.shape
        inner = dist_vhw[:, 1:-1, 1:-1].reshape(V, -1)
        s_sorted, _ = torch.sort(inner, dim=1)
        q95_idx = int(0.95 * (inner.shape[1] - 1))
        stats = torch.stack([
            s_sorted[:, -1], s_sorted[:, -3:].mean(dim=1), s_sorted[:, -5:].mean(dim=1),
            s_sorted[:, -10:].mean(dim=1), inner.mean(dim=1), inner.std(dim=1),
            s_sorted[:, q95_idx], s_sorted[:, -1] - inner.mean(dim=1),
        ], dim=1)
        arg_in = torch.argmax(inner, dim=1)
        sy = (arg_in // (W - 2) + 1).cpu().numpy()
        sx = (arg_in % (W - 2) + 1).cpu().numpy()
        q_self = torch.empty((V, C), device=device, dtype=torch.float16)
        d_self = torch.empty((V, C), device=device, dtype=torch.float16)
        for vi in range(V):
            y1, y2 = max(0, int(sy[vi]) - 1), min(H, int(sy[vi]) + 2)
            x1, x2 = max(0, int(sx[vi]) - 1), min(W, int(sx[vi]) + 2)
            wl = dist_vhw[vi, y1:y2, x1:x2]
            ws = torch.softmax(wl.reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
            qw = q_vchw[vi, :, y1:y2, x1:x2].float()
            dw = qw - ref_vchw[vi, :, y1:y2, x1:x2].float()
            q_self[vi] = (qw * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            d_self[vi] = (dw * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy()

    @torch.no_grad()
    def compute_residuals(feats_5d, tr_b, eval_b_lists, mode_r="r2"):
        """mode_r in ('r0', 'r2', 'rinf'). Chunked (<0.7 GiB VRAM) & fast Tensor-Core batched."""
        _, _, C, H, W = feats_5d.shape
        HW = H * W
        tr_qs = np.zeros((len(tr_b), R, C), dtype=np.float16)
        tr_ds = np.zeros((len(tr_b), R, C), dtype=np.float16)
        tr_st = np.zeros((len(tr_b), R, 8), dtype=np.float32)
        eval_out = {ef: {"qs": np.zeros((len(eb), R, C), dtype=np.float16),
                         "ds": np.zeros((len(eb), R, C), dtype=np.float16),
                         "st": np.zeros((len(eb), R, 8), dtype=np.float32)} for ef, eb in eval_b_lists.items()}
        idx_all = torch.arange(HW, device=device)
        yy_all, xx_all = idx_all // W, idx_all % W

        for sl in range(R):
            tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
            M = len(tr_nrm_sl)
            b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
            r_cpu = feats_5d[tr_nrm_sl, sl]

            if mode_r == "rinf":
                r_flat = r_cpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous().to(device)
                def query_sub(b_list, exclude_self):
                    ne = len(b_list)
                    qs_a = np.zeros((ne, C), dtype=np.float16)
                    ds_a = np.zeros((ne, C), dtype=np.float16)
                    st_a = np.zeros((ne, 8), dtype=np.float32)
                    for b0 in range(0, ne, 4):
                        b1 = min(ne, b0 + 4); sub = b_list[b0:b1]; V = len(sub)
                        q_gpu = feats_5d[sub, sl].to(device)
                        q_2d = q_gpu.permute(0, 2, 3, 1).reshape(V * HW, C).contiguous()
                        top3_sim = torch.full((V * HW, 3), -2.0, device=device, dtype=torch.float16)
                        best_sim = torch.full((V * HW,), -2.0, device=device, dtype=torch.float16)
                        best_gidx = torch.zeros((V * HW,), device=device, dtype=torch.long)
                        self_ms = [b2m.get(b, -1) if exclude_self else -1 for b in sub]
                        for m0 in range(0, M, 24):
                            m1 = min(M, m0 + 24)
                            rc = r_flat[m0 * HW:m1 * HW]
                            sims = torch.matmul(q_2d, rc.T)
                            for vi, sm in enumerate(self_ms):
                                if m0 <= sm < m1:
                                    off = (sm - m0) * HW
                                    sims[vi * HW:(vi + 1) * HW, off:off + HW] = -2.0
                            ms, am = sims.max(dim=1)
                            better = ms > best_sim
                            best_sim = torch.where(better, ms, best_sim)
                            best_gidx = torch.where(better, am + m0 * HW, best_gidx)
                            ts3 = torch.topk(sims, k=3, dim=1).values
                            top3_sim = torch.topk(torch.cat([top3_sim, ts3], dim=1), k=3, dim=1).values
                        best_ref = r_flat[best_gidx].reshape(V, H, W, C).permute(0, 3, 1, 2)
                        dist_v = (1.0 - top3_sim.float().mean(dim=1)).clamp(0.0, 2.0).reshape(V, H, W)
                        qs, ds, st = pool_self(q_gpu, best_ref, dist_v)
                        qs_a[b0:b1] = qs; ds_a[b0:b1] = ds; st_a[b0:b1] = st
                        del q_gpu, q_2d, top3_sim, best_sim, best_gidx, best_ref, dist_v
                    return qs_a, ds_a, st_a
                qs, ds, st = query_sub(tr_b, exclude_self=True)
                tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st
                for ef, eb in eval_b_lists.items():
                    qs, ds, st = query_sub(eb, exclude_self=False)
                    eval_out[ef]["qs"][:, sl] = qs; eval_out[ef]["ds"][:, sl] = ds; eval_out[ef]["st"][:, sl] = st
                del r_flat; torch.cuda.empty_cache()
                continue

            r_val = 0 if mode_r == "r0" else 2
            shifts = [(dy, dx) for dy in range(-r_val, r_val + 1) for dx in range(-r_val, r_val + 1)]
            r_hwmc = r_cpu.permute(2, 3, 0, 1).reshape(HW, M, C).contiguous().to(device)

            def query_sub_local(b_list, exclude_self):
                ne = len(b_list)
                qs_a = np.zeros((ne, C), dtype=np.float16)
                ds_a = np.zeros((ne, C), dtype=np.float16)
                st_a = np.zeros((ne, 8), dtype=np.float32)
                for b0 in range(0, ne, 32):
                    b1 = min(ne, b0 + 32); sub = b_list[b0:b1]; V = len(sub)
                    q_gpu = feats_5d[sub, sl].to(device)
                    qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
                    self_mask = None
                    if exclude_self:
                        sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                        for vi, b in enumerate(sub):
                            if b in b2m:
                                sm[vi, b2m[b]] = True
                        if sm.any():
                            self_mask = sm.unsqueeze(0)
                    best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
                    best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
                    best_m = torch.zeros((HW, V), device=device, dtype=torch.long)
                    best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)
                    for si, (dy, dx) in enumerate(shifts):
                        bad_hw = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
                        sy_i = (yy_all - dy).clamp(0, H - 1)
                        sx_i = (xx_all - dx).clamp(0, W - 1)
                        src_hw = sy_i * W + sx_i
                        for h0 in range(0, HW, 270):
                            h1 = min(HW, h0 + 270)
                            rf = r_hwmc[h0:h1] if (dy == 0 and dx == 0) else r_hwmc[src_hw[h0:h1]]
                            sims = torch.bmm(qf[h0:h1], rf.transpose(1, 2))
                            if bad_hw is not None and bad_hw[h0:h1].any():
                                sims[bad_hw[h0:h1]] = -2.0
                            if self_mask is not None:
                                sims.masked_fill_(self_mask, -2.0)
                            ms, am = sims.max(dim=2)
                            better = ms > best_sim[h0:h1]
                            best_sim[h0:h1] = torch.where(better, ms, best_sim[h0:h1])
                            best_m[h0:h1]   = torch.where(better, am, best_m[h0:h1])
                            best_sh[h0:h1]  = torch.where(better, torch.full_like(am, si), best_sh[h0:h1])
                            ts3 = torch.topk(sims, k=3, dim=2).values
                            best_top3[h0:h1] = torch.topk(torch.cat([best_top3[h0:h1], ts3], dim=2), k=3, dim=2).values
                    sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
                    sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
                    ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
                    rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
                    best_ref = r_hwmc[(ry * W + rx).reshape(-1), best_m.reshape(-1)].reshape(H, W, V, C).permute(2, 3, 0, 1)
                    dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
                    qs, ds, st = pool_self(q_gpu, best_ref, dist_top3)
                    qs_a[b0:b1] = qs; ds_a[b0:b1] = ds; st_a[b0:b1] = st
                    del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref, dist_top3
                return qs_a, ds_a, st_a

            qs, ds, st = query_sub_local(tr_b, exclude_self=True)
            tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st
            for ef, eb in eval_b_lists.items():
                qs, ds, st = query_sub_local(eb, exclude_self=False)
                eval_out[ef]["qs"][:, sl] = qs; eval_out[ef]["ds"][:, sl] = ds; eval_out[ef]["st"][:, sl] = st
            del r_hwmc; torch.cuda.empty_cache()
        return (tr_qs, tr_ds, tr_st), eval_out

    def fit_predict_head(tr_pack, y_tr, hn_tr, eval_packs, feat_mode="QDS", seeds=(101, 202, 303), epochs=34, use_main_arch=False):
        """feat_mode in ('Q', 'D', 'S', 'QS', 'QD', 'QDS')."""
        tr_qs, tr_ds, tr_st = tr_pack
        n_s = tr_qs.shape[0] * tr_qs.shape[1]; C = tr_qs.shape[2]
        use_q = "Q" in feat_mode; use_d = "D" in feat_mode; use_s = "S" in feat_mode

        def make_e(qs, ds):
            parts = []
            if use_q: parts.append(normalize(qs.reshape(-1, C).astype(np.float32), axis=1))
            if use_d: parts.append(normalize(ds.reshape(-1, C).astype(np.float32), axis=1))
            return np.hstack(parts) if parts else np.zeros((qs.shape[0] * qs.shape[1], 0), dtype=np.float32)

        Xe_tr = make_e(tr_qs, tr_ds)
        sc = StandardScaler()
        Xt_tr = np.clip(sc.fit_transform(tr_st.reshape(n_s, -1).astype(np.float32)), -5, 5) if use_s else np.zeros((n_s, 0), dtype=np.float32)
        sw = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr)

        X_lr_tr = np.hstack(([Xe_tr] if Xe_tr.shape[1] > 0 else []) + ([Xt_tr * (0.18 if Xe_tr.shape[1] > 0 else 1.0)] if use_s else []))
        lr = LogisticRegression(C=0.6, max_iter=1000).fit(X_lr_tr, y_tr, sample_weight=sw)

        xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
        y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device); sw_t = torch.from_numpy(sw.astype(np.float32)).to(device)

        mlps = []
        for sd in seeds:
            set_seed(sd)
            m = (MainResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1]) if use_main_arch else ResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1])).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
            for _ in range(epochs):
                m.train()
                perm = torch.randperm(n_s, device=device)
                for s in range(0, n_s, 64):
                    idx = perm[s:s + 64]
                    opt.zero_grad(set_to_none=True)
                    loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                    loss.backward(); opt.step()
                sched.step()
            m.eval(); mlps.append(m)

        out = {}
        for ef, ep in eval_packs.items():
            ne = ep["qs"].shape[0] * ep["qs"].shape[1]
            Xe_ev = make_e(ep["qs"], ep["ds"])
            Xt_ev = np.clip(sc.transform(ep["st"].reshape(ne, -1).astype(np.float32)), -5, 5) if use_s else np.zeros((ne, 0), dtype=np.float32)
            X_lr_ev = np.hstack(([Xe_ev] if Xe_ev.shape[1] > 0 else []) + ([Xt_ev * (0.18 if Xe_ev.shape[1] > 0 else 1.0)] if use_s else []))
            p_lr = lr.predict_proba(X_lr_ev)[:, 1]
            xe_v = torch.from_numpy(Xe_ev).to(device); xt_v = torch.from_numpy(Xt_ev).to(device)
            p_mlp = np.zeros(ne, dtype=np.float64)
            with torch.no_grad():
                for m in mlps:
                    p_mlp += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(mlps)
            out[ef] = 0.45 * p_lr + 0.55 * p_mlp
        del mlps, xe_t, xt_t; torch.cuda.empty_cache()
        return out

    # Run all 15 splits (10 inner + 5 outer)
    CONFIGS = [
        ("r0_QDS",          "r0",   "QDS", False),
        ("r2_QDS",          "r2",   "QDS", False),
        ("rinf_QDS",        "rinf", "QDS", False),
        ("r2_Q",            "r2",   "Q",   False),
        ("r2_D",            "r2",   "D",   False),
        ("r2_S",            "r2",   "S",   False),
        ("r2_QS",           "r2",   "QS",  False),
        ("r2_QD",           "r2",   "QD",  False),
        ("r2_QS_mainarch",  "r2",   "QS",  True),
        ("r2_QDS_mainarch", "r2",   "QDS", True),
    ]
    inner_store = {}
    outer_store = {}

    all_splits = list(itertools.combinations(range(5), 2)) + [(f,) for f in range(5)]
    for si, excl_folds in enumerate(all_splits, 1):
        ts = time.time()
        tag = "_".join(str(x) for x in excl_folds)
        sp_cache_p = os.path.join(P1_CACHE, f"split_{tag}.npz")
        if os.path.exists(sp_cache_p):
            zc = np.load(sp_cache_p)
            split_res = {ef: {k[len(f"f{ef}_"):]: zc[k] for k in zc.files if k.startswith(f"f{ef}_")} for ef in excl_folds}
            missing_cfgs = [(cn, mr, fm, uma) for (cn, mr, fm, uma) in CONFIGS if f"{cn}_d" not in split_res[excl_folds[0]]]
            if not missing_cfgs:
                if len(excl_folds) == 2: inner_store[excl_folds] = split_res
                else: outer_store[excl_folds[0]] = split_res[excl_folds[0]]
                print(f"  [{si:2d}/15] split excl={excl_folds} loaded from cache", flush=True)
                continue
            # Incrementally compute ONLY missing configs while preserving all existing cached predictions
            excl_set = set(excl_folds)
            tr_b_mask = np.array([(b % 5) not in excl_set for b in valid_bnums], dtype=bool)
            tr_b = np.where(tr_b_mask)[0].tolist()
            tr_idx = np.where(~np.isin(F_flat, list(excl_set)))[0]
            eval_b_lists = {ef: np.where((valid_bnums % 5) == ef)[0].tolist() for ef in excl_folds}
            active_b = sorted(list(set(tr_b) | set(sum(eval_b_lists.values(), []))))
            Q_norm = build_q_norm(tr_b_mask, active_b)
            feats_d, feats_w = extract_feats(Q_norm, active_b)
            del Q_norm
            need_mrs = sorted(list({mr for _, mr, _, _ in missing_cfgs}))
            packs_d = {mr: compute_residuals(feats_d, tr_b, eval_b_lists, mode_r=mr) for mr in need_mrs}
            packs_w = {mr: compute_residuals(feats_w, tr_b, eval_b_lists, mode_r=mr) for mr in need_mrs}
            del feats_d, feats_w; torch.cuda.empty_cache()
            for cname, mr, fm, uma in missing_cfgs:
                pd_out = fit_predict_head(packs_d[mr][0], Ya_f[tr_idx], HN_f[tr_idx], packs_d[mr][1], feat_mode=fm, use_main_arch=uma)
                pw_out = fit_predict_head(packs_w[mr][0], Ya_f[tr_idx], HN_f[tr_idx], packs_w[mr][1], feat_mode=fm, use_main_arch=uma)
                for ef in excl_folds:
                    split_res[ef][f"{cname}_d"] = pd_out[ef]
                    split_res[ef][f"{cname}_w"] = pw_out[ef]
            sv = {f"f{ef}_{k}": v for ef, rd in split_res.items() for k, v in rd.items()}
            np.savez_compressed(sp_cache_p, **sv)
            if len(excl_folds) == 2: inner_store[excl_folds] = split_res
            else: outer_store[excl_folds[0]] = split_res[excl_folds[0]]
            print(f"  [{si:2d}/15] split excl={excl_folds} added {[c[0] for c in missing_cfgs]} in {time.time()-ts:.1f}s", flush=True)
            del packs_d, packs_w; gc.collect()
            continue

        z_b1 = np.load(os.path.join(CACHE_DIR, f"split_excl_{tag}.npz"))
        excl_set = set(excl_folds)
        tr_b_mask = np.array([(b % 5) not in excl_set for b in valid_bnums], dtype=bool)
        tr_b = np.where(tr_b_mask)[0].tolist()
        tr_idx = np.where(~np.isin(F_flat, list(excl_set)))[0]
        eval_b_lists = {ef: np.where((valid_bnums % 5) == ef)[0].tolist() for ef in excl_folds}
        active_b = sorted(list(set(tr_b) | set(sum(eval_b_lists.values(), []))))

        Q_norm = build_q_norm(tr_b_mask, active_b)
        feats_d, feats_w = extract_feats(Q_norm, active_b)
        del Q_norm

        packs_d = {}
        packs_w = {}
        for mr in ("r0", "r2", "rinf"):
            packs_d[mr] = compute_residuals(feats_d, tr_b, eval_b_lists, mode_r=mr)
            packs_w[mr] = compute_residuals(feats_w, tr_b, eval_b_lists, mode_r=mr)
        del feats_d, feats_w; torch.cuda.empty_cache()

        split_res = {ef: {
            "s128_4x": z_b1[f"f{ef}_s128_4x"],
            "s192_4x": z_b1[f"f{ef}_s192_4x"],
            "hr22_4x": z_b1[f"f{ef}_hr22_4x"],
        } for ef in excl_folds}

        for cname, mr, fm, uma in CONFIGS:
            pd_out = fit_predict_head(packs_d[mr][0], Ya_f[tr_idx], HN_f[tr_idx], packs_d[mr][1], feat_mode=fm, use_main_arch=uma)
            pw_out = fit_predict_head(packs_w[mr][0], Ya_f[tr_idx], HN_f[tr_idx], packs_w[mr][1], feat_mode=fm, use_main_arch=uma)
            for ef in excl_folds:
                split_res[ef][f"{cname}_d"] = pd_out[ef]
                split_res[ef][f"{cname}_w"] = pw_out[ef]

        sv = {}
        for ef, rd in split_res.items():
            for k, v in rd.items(): sv[f"f{ef}_{k}"] = v
        np.savez_compressed(sp_cache_p, **sv)

        if len(excl_folds) == 2:
            inner_store[excl_folds] = split_res
        else:
            outer_store[excl_folds[0]] = split_res[excl_folds[0]]
        print(f"  [{si:2d}/15] split excl={excl_folds} done in {time.time()-ts:.1f}s", flush=True)
        del packs_d, packs_w; gc.collect()

    # Nested 5x4 evaluation (exact same fusion + locked 1.65% threshold + board bootstrap)
    yt = Ya_f > 0.5
    reg_grid = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)

    def eval_cfg(feat_fn):
        oof = np.zeros(n_tot, dtype=np.float64)
        lock165 = np.zeros(n_tot, dtype=bool)
        for f_out in range(5):
            va_idx = np.where(F_flat == f_out)[0]
            in_folds = [k for k in range(5) if k != f_out]
            X_in_l, y_in_l, f_in_l = [], [], []
            for f_in in in_folds:
                pair = (min(f_out, f_in), max(f_out, f_in))
                rec = inner_store[pair][f_in]
                ik = np.where(F_flat == f_in)[0]
                X_in_l.append(feat_fn(rec))
                y_in_l.append(Ya_f[ik])
                f_in_l.append(np.full(len(ik), f_in, dtype=np.int32))
            X_in = np.concatenate(X_in_l, axis=0)
            y_in = np.concatenate(y_in_l, axis=0)
            f_in_arr = np.concatenate(f_in_l, axis=0)
            X_out = feat_fn(outer_store[f_out])

            if X_in.shape[1] == 1:
                p_in = sig(X_in[:, 0]); p_out = sig(X_out[:, 0])
            else:
                best_reg, best_ap, best_in = reg_grid[0], -1.0, None
                for reg in reg_grid:
                    ip = np.zeros(len(y_in), dtype=np.float64)
                    for f_in in in_folds:
                        mt = f_in_arr != f_in; mv = f_in_arr == f_in
                        wi, bi, mui, sdi = fit_nonneg_logreg(X_in[mt], y_in[mt], reg_l2=reg)
                        ip[mv] = sig(((X_in[mv] - mui) / sdi) @ wi + bi)
                    ap_i = average_precision_score(y_in > 0.5, ip)
                    if ap_i > best_ap:
                        best_ap, best_reg, best_in = ap_i, reg, ip
                p_in = best_in
                w, b, mu, sd = fit_nonneg_logreg(X_in, y_in, reg_l2=best_reg)
                p_out = sig(((X_out - mu) / sd) @ w + b)
            thr = float(np.quantile(p_in[y_in < 0.5], 0.9835))
            oof[va_idx] = p_out
            lock165[va_idx] = (p_out >= thr)

        r30, _ = tie_grouped_r30(yt, oof, 30)
        return oof, {
            "roc": round(100.0 * float(roc_auc_score(yt, oof)), 2),
            "ap": round(100.0 * float(average_precision_score(yt, oof)), 2),
            "r30": round(r30, 2),
            "lock165_rec": round(100.0 * float(lock165[yt].sum() / yt.sum()), 2),
            "lock165_fpr": round(100.0 * float(lock165[~yt].sum() / (~yt).sum()), 2),
            "lock165_tp": int(lock165[yt].sum()),
            "lock165_fp": int(lock165[~yt].sum()),
            "lock165_glare_fp": int((lock165 & (HN_f > 0.5) & (~yt)).sum()),
        }

    oofs = {}
    results = {"fused_lite_residual": {}, "standalone_reshead_dinov2l": {}}

    oofs["Branch1"], results["fused_lite_residual"]["Branch1"] = eval_cfg(
        lambda r: np.stack([lg(r["s128_4x"]), lg(r["s192_4x"]), lg(r["hr22_4x"])], axis=1)
    )
    for cname, _, _, _ in CONFIGS:
        oofs[f"fused_{cname}"], results["fused_lite_residual"][cname] = eval_cfg(
            lambda r, c=cname: np.stack([lg(r["s128_4x"]), lg(r["s192_4x"]), lg(r["hr22_4x"]), lg(r[f"{c}_d"]), lg(r[f"{c}_w"])], axis=1)
        )
        oofs[f"solo_{cname}"], results["standalone_reshead_dinov2l"][cname] = eval_cfg(
            lambda r, c=cname: lg(r[f"{c}_d"])[:, None]
        )

    # Key paired bootstrap tests
    boots = {
        "fused_r2_vs_B1":   board_paired_bootstrap(Y_any, oofs["fused_r2_QDS"],   oofs["Branch1"]),
        "fused_r0_vs_B1":   board_paired_bootstrap(Y_any, oofs["fused_r0_QDS"],   oofs["Branch1"]),
        "fused_rinf_vs_B1": board_paired_bootstrap(Y_any, oofs["fused_rinf_QDS"], oofs["Branch1"]),
        "fused_r2_vs_r0":   board_paired_bootstrap(Y_any, oofs["fused_r2_QDS"],   oofs["fused_r0_QDS"]),
        "fused_r2_vs_rinf": board_paired_bootstrap(Y_any, oofs["fused_r2_QDS"],   oofs["fused_rinf_QDS"]),
        "solo_r2_vs_r0":    board_paired_bootstrap(Y_any, oofs["solo_r2_QDS"],    oofs["solo_r0_QDS"]),
        "solo_r2_vs_rinf":  board_paired_bootstrap(Y_any, oofs["solo_r2_QDS"],    oofs["solo_rinf_QDS"]),
        "solo_QDS_vs_Q":    board_paired_bootstrap(Y_any, oofs["solo_r2_QDS"],    oofs["solo_r2_Q"]),
        "solo_QD_vs_Q":     board_paired_bootstrap(Y_any, oofs["solo_r2_QD"],     oofs["solo_r2_Q"]),
        "solo_QS_vs_Q":     board_paired_bootstrap(Y_any, oofs["solo_r2_QS"],     oofs["solo_r2_Q"]),
        "solo_QDS_vs_QS":   board_paired_bootstrap(Y_any, oofs["solo_r2_QDS"],    oofs["solo_r2_QS"]),
        "solo_QDS_vs_S":    board_paired_bootstrap(Y_any, oofs["solo_r2_QDS"],    oofs["solo_r2_S"]),
        "fused_QDS_vs_Q":   board_paired_bootstrap(Y_any, oofs["fused_r2_QDS"],   oofs["fused_r2_Q"]),
        "fused_QS_vs_B1":   board_paired_bootstrap(Y_any, oofs["fused_r2_QS"],    oofs["Branch1"]),
        "fused_QS_vs_Q":    board_paired_bootstrap(Y_any, oofs["fused_r2_QS"],    oofs["fused_r2_Q"]),
        "fused_QDS_vs_QS":  board_paired_bootstrap(Y_any, oofs["fused_r2_QDS"],   oofs["fused_r2_QS"]),
        "mainarch_solo_QDS_vs_QS":  board_paired_bootstrap(Y_any, oofs["solo_r2_QDS_mainarch"],  oofs["solo_r2_QS_mainarch"]),
        "mainarch_fused_QDS_vs_QS": board_paired_bootstrap(Y_any, oofs["fused_r2_QDS_mainarch"], oofs["fused_r2_QS_mainarch"]),
        "mainarch_fused_QS_vs_B1":  board_paired_bootstrap(Y_any, oofs["fused_r2_QS_mainarch"],  oofs["Branch1"]),
        "mainarch_fused_QDS_vs_B1": board_paired_bootstrap(Y_any, oofs["fused_r2_QDS_mainarch"], oofs["Branch1"]),
    }

    out = {
        "experiment": "P1 Industrial Lot-II Supervised Radius (r=0,2,inf) & Residual-Head Feature (Q,D,S,Q+S,Q+D,Q+D+S) Ablation (Exact 5x4 Nested CV)",
        "elapsed_sec": round(time.time() - t0_all, 1),
        "results": results,
        "paired_bootstrap": boots,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    print("\n" + "=" * 94)
    print(f"=== P1 LOT-II ABLATIONS DONE in {out['elapsed_sec']}s -> {OUT_JSON} ===")
    print("--- Standalone ResHead_DINOv2L ---")
    for k, v in results["standalone_reshead_dinov2l"].items():
        print(f"  {k:10s}: ROC={v['roc']:5.2f} | AP={v['ap']:5.2f} | R@FP30={v['r30']:5.2f} | Lock1.65%={v['lock165_rec']:5.2f}% (FP={v['lock165_fp']})")
    print("--- Fused Lite-Residual (Branch 1 + ResHeads, 5x4 Nested CV) ---")
    for k, v in results["fused_lite_residual"].items():
        print(f"  {k:10s}: ROC={v['roc']:5.2f} | AP={v['ap']:5.2f} | R@FP30={v['r30']:5.2f} | Lock1.65%={v['lock165_rec']:5.2f}% (TP={v['lock165_tp']}, FP={v['lock165_fp']})")
    print("--- Key Paired Bootstraps ---")
    for k, v in boots.items():
        print(f"  {k:18s}: dAP={v['ap']['delta']:+.2f} CI{v['ap']['ci95']} p={v['ap']['p']} | dR30={v['r30']['delta']:+.2f} CI{v['r30']['ci95']} p={v['r30']['p']}")


if __name__ == "__main__":
    main()
