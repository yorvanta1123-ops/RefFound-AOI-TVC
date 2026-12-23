# -*- coding: utf-8 -*-
"""
Controlled Sensitivity Sweep of the Residual-Head Hard-Negative Glare Weight
(w_glare in {1.0, 2.5, 5.0, 10.0}) under Exact Outer-Fold Isolated 5x4 Nested CV
on Industrial Lot-II (holding Branch 1 & FDSS optical CNNs fixed from
zero_leak_5x4_cache) + Frozen Lot-II -> VisA Transfer Parity Check.

Sanity check: w_glare=5.0 MUST reproduce Main Table 2 Lite-Residual (Nested)
(AP=89.34%, R@FP30=77.49%, Locked 1.65% Rec=73.06%, 22 FP, 3/22 glare FP)
and Main Table 9(a) Lot-II -> VisA ResHead_DINOv2L (Ens AP=91.92%).
"""
import os, sys, re, gc, glob, json, time, random, itertools
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE      = os.environ.get("LOT2_BASE", "./lot2_base")
V7_TOOL   = os.environ.get("V7_TOOL_DIR", os.path.join(REPO_ROOT, "01_lot1_and_registration"))
RAW_DIR   = os.environ.get("LOT2_RAW_DIR", "./data/LotII_raw")
OUT_DIR   = os.environ.get("LOT2_ROOT", "./lot2_outputs")
CACHE_DIR = os.path.join(OUT_DIR, "zero_leak_5x4_cache")
P3_CACHE  = os.path.join(OUT_DIR, "p3_glare_sweep_cache")
os.makedirs(P3_CACHE, exist_ok=True)
VISA_E2E_OUT = os.environ.get("VISA_E2E_OUT", "./visa_outputs")
VISA_PACK = os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz")
OUT_JSON  = os.path.join(OUT_DIR, "p3_glare_weight_sensitivity_a5000.json")

W_GLARES = [1.0, 2.5, 5.0, 10.0]

sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import imread_unicode, grad_mag_f32, BoardAligner

device = torch.device("cuda")
assert torch.cuda.is_available(), "CUDA GPU required!"
torch.backends.cudnn.benchmark = False


def set_seed(sd=42):
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)


def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(d_e, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(224, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1))
    def forward(self, xe, xt):
        return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)


t0 = time.time()
kr_meta = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr_meta["valid_bnums"].astype(np.int32)
Y_any = kr_meta["Y_any"].astype(np.float32)
Y_dmg = kr_meta["Y_dmg"].astype(np.float32)
Y_deb = kr_meta["Y_deb"].astype(np.float32)
HN    = kr_meta["HARD_NEG"].astype(np.float32)
del kr_meta

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
F_flat = B_flat % 5
Ya_f = Y_any.reshape(-1)
Yd_f = Y_dmg.reshape(-1)
Yb_f = Y_deb.reshape(-1)
HN_f = HN.reshape(-1)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

png_map = {}
for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
    m = re.search(r"-(\d+)-BACK", os.path.basename(p))
    if m:
        png_map[int(m.group(1))] = p
raw_paths = [png_map[int(b)] for b in valid_bnums]
assert len(raw_paths) == N

weights_dir = os.path.join(V7_TOOL, "weights")
ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
sites = {s["refdes"]: s for s in json.loads(str(ref_npz["sites_json"]))}
refs = list(ref_npz["refs"])
anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
del ref_npz

print("=== P3 HARD-NEGATIVE GLARE WEIGHT SENSITIVITY SWEEP (w_glare in {1.0, 2.5, 5.0, 10.0}) ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0), "Free MiB:", round(torch.cuda.mem_get_info()[0] / 1024**2, 1), flush=True)

# Step 1: Stage-1 coarse alignment (identical to exp_tvc_zero_leak_5x4_e2e.py)
t1 = time.time()
PAD180 = 28
H_C, W_C = 230, 430
H_F, W_F = 224, 420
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
        crops_coarse[idx] = cc
        padded_all[idx] = pp
        rot180_all[idx] = is_rot
print(f"Stage-1 complete in {time.time() - t1:.1f}s", flush=True)


def stage2_align_slot(padded_ri, is_rot, tpl_grad, rot_gray):
    if not is_rot:
        center = padded_ri[PAD180:PAD180 + H_C, PAD180:PAD180 + W_C]
        g_cur = grad_mag_f32(center) * hann
        (dx, dy), _ = cv2.phaseCorrelate(tpl_grad, g_cur)
        sx = float(np.clip(-dx, -10.0, 10.0))
        sy = float(np.clip(-dy, -10.0, 10.0))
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
        sx = float(PAD180 - sx_f)
        sy = float(PAD180 - sy_f)
        M_sub = np.array([[1.0, 0.0, -PAD180 + sx], [0.0, 1.0, -PAD180 + sy]], dtype=np.float64)
    fine_230 = cv2.warpAffine(padded_ri, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return fine_230[3:227, 5:425, ::-1].copy()


def build_split_Q_norm(tr_b_mask, active_b_indices):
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
            all180_tr = np.where(tr_b_mask & rot180_all)[0]
            med180 = np.median(crops_coarse[all180_tr, s], axis=0).astype(np.uint8) if len(all180_tr) >= 1 else med0
        rot_gray_180[s] = cv2.cvtColor(med180, cv2.COLOR_BGR2GRAY)

    raw_rgb = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)
    def align_board(bi):
        out_b = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
        isr = bool(rot180_all[bi])
        for s in range(R):
            rgb = stage2_align_slot(padded_all[bi, s], isr, tpl_grad_0[s], rot_gray_180[s])
            out_b[s] = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        return bi, out_b

    with ThreadPoolExecutor(max_workers=8) as ex:
        for bi, out_b in ex.map(align_board, active_b_indices):
            raw_rgb[bi] = out_b

    M_phot = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
    for s in range(R):
        nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
        M_phot[s] = np.median(raw_rgb[nrm0, s], axis=0)

    Q_norm = np.zeros((N, R, 3, H_F, W_F), dtype=np.float32)
    for s in range(R):
        ml = M_phot[s].mean(axis=0)
        m_valid = (ml > 0.031) & (ml < 0.667)
        for bi in active_b_indices:
            q = raw_rgb[bi, s]
            ql = q.mean(axis=0)
            vm = m_valid & (ql > 0.031) & (ql < 0.667)
            if int(vm.sum()) > 200:
                gain = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55))
            else:
                gain = 1.0
            Q_norm[bi, s] = np.clip(q * gain, 0.0, 1.0)
    return Q_norm


IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
DINO_MODEL = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).eval()
WRN_MODEL  = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).eval()
for p in DINO_MODEL.parameters(): p.requires_grad = False
for p in WRN_MODEL.parameters(): p.requires_grad = False


@torch.no_grad()
def extract_split_features(Q_norm, active_b_indices):
    feats_d = torch.zeros((N, R, 1024, 24, 45), dtype=torch.float16)
    feats_w = torch.zeros((N, R, 512, 28, 53), dtype=torch.float16)
    act_flat = [(bi, s) for bi in active_b_indices for s in range(R)]
    Q_act = np.stack([Q_norm[bi, s] for bi, s in act_flat], axis=0)

    # batch=8 keeps peak VRAM ~1.7 GiB (<2.39 GiB free) while running ~1.7x faster
    DINO_MODEL.to(device)
    out_d = []
    for i in range(0, len(Q_act), 8):
        x = torch.from_numpy(Q_act[i:i + 8]).to(device)
        x = (F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            outs = DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
        out_d.append(fc)
        del x, outs
    DINO_MODEL.cpu()
    cat_d = torch.cat(out_d, dim=0)
    for k, (bi, s) in enumerate(act_flat):
        feats_d[bi, s] = cat_d[k]
    del out_d, cat_d
    torch.cuda.empty_cache()

    WRN_MODEL.to(device)
    out_w = []
    for i in range(0, len(Q_act), 16):
        x = (torch.from_numpy(Q_act[i:i + 16]).to(device) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            o = WRN_MODEL(x)[0].float()
        out_w.append(F.normalize(o, dim=1).half().cpu())
        del x, o
    WRN_MODEL.cpu()
    cat_w = torch.cat(out_w, dim=0)
    for k, (bi, s) in enumerate(act_flat):
        feats_w[bi, s] = cat_w[k]
    del out_w, cat_w
    torch.cuda.empty_cache()
    return feats_d, feats_w


@torch.no_grad()
def compute_boundary_masked_residuals(feats_5d, tr_b_mask, eval_b_lists, r=2):
    _, _, C, H, W = feats_5d.shape
    HW = H * W
    tr_b = np.where(tr_b_mask)[0].tolist()
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

    def pool_self(q_vchw, ref_vchw, dist_vhw):
        V = q_vchw.shape[0]
        inner = dist_vhw[:, 1:-1, 1:-1].reshape(V, -1)
        s_sorted, _ = torch.sort(inner, dim=1)
        q95_idx = int(0.95 * (inner.shape[1] - 1))
        stats = torch.stack([
            s_sorted[:, -1],
            s_sorted[:, -3:].mean(dim=1),
            s_sorted[:, -5:].mean(dim=1),
            s_sorted[:, -10:].mean(dim=1),
            inner.mean(dim=1),
            inner.std(dim=1),
            s_sorted[:, q95_idx],
            s_sorted[:, -1] - inner.mean(dim=1),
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
            qp = q_vchw[vi, :, y1:y2, x1:x2].float()
            rp = ref_vchw[vi, :, y1:y2, x1:x2].float()
            q_self[vi] = (qp * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            d_self[vi] = ((qp - rp) * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy()

    n_tr = len(tr_b)
    tr_qs = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_ds = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_st = np.zeros((n_tr, R, 8), dtype=np.float32)

    eval_out = {
        ef: {
            "qs": np.zeros((len(eb_list), R, C), dtype=np.float16),
            "ds": np.zeros((len(eb_list), R, C), dtype=np.float16),
            "st": np.zeros((len(eb_list), R, 8), dtype=np.float32),
        }
        for ef, eb_list in eval_b_lists.items()
    }

    for sl in range(R):
        tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
        M = len(tr_nrm_sl)
        b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
        r_gpu = feats_5d[tr_nrm_sl, sl].to(device)  # (M, C, H, W) fp16

        def query_subset(b_list, exclude_self):
            # Process in board chunks of 48 to keep peak VRAM < 0.95 GiB even on outer splits (M=142)
            qs_parts, ds_parts, st_parts = [], [], []
            for b0 in range(0, len(b_list), 48):
                b_sub = b_list[b0:b0 + 48]
                q_gpu = feats_5d[b_sub, sl].to(device)
                V = len(b_sub)
                qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
                self_mask = None
                if exclude_self:
                    sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                    for vi, b in enumerate(b_sub):
                        if b in b2m:
                            sm[vi, b2m[b]] = True
                    if sm.any():
                        self_mask = sm.unsqueeze(0)
                best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
                best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
                best_m  = torch.zeros((HW, V), device=device, dtype=torch.long)
                best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)
                for si, (dy, dx) in enumerate(shifts):
                    rs = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
                    rf = rs.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                    if dy or dx:
                        del rs
                    bad_hw = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
                    for h0 in range(0, HW, 270):
                        h1 = min(HW, h0 + 270)
                        sims = torch.bmm(qf[h0:h1], rf[h0:h1])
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
                    del rf

                sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
                sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
                ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
                rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
                bm_cpu = best_m.T.reshape(V, H, W).cpu()
                ry_cpu = ry.T.reshape(V, H, W).cpu()
                rx_cpu = rx.T.reshape(V, H, W).cpu()
                dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
                del qf, best_sim, best_top3, best_m, best_sh, sh_dy, sh_dx, ry, rx
                # Gather matched ref patches ONLY on the tiny 3x3 window around each sample's argmax (0 extra VRAM!)
                inner = dist_top3[:, 1:-1, 1:-1].reshape(V, -1)
                s_sorted, _ = torch.sort(inner, dim=1)
                q95_idx = int(0.95 * (inner.shape[1] - 1))
                st_b = torch.stack([
                    s_sorted[:, -1], s_sorted[:, -3:].mean(dim=1), s_sorted[:, -5:].mean(dim=1),
                    s_sorted[:, -10:].mean(dim=1), inner.mean(dim=1), inner.std(dim=1),
                    s_sorted[:, q95_idx], s_sorted[:, -1] - inner.mean(dim=1),
                ], dim=1).cpu().numpy()
                arg_in = torch.argmax(inner, dim=1).cpu().numpy()
                sy = arg_in // (W - 2) + 1
                sx = arg_in % (W - 2) + 1
                qs_b = np.empty((V, C), dtype=np.float16)
                ds_b = np.empty((V, C), dtype=np.float16)
                for vi in range(V):
                    y1, y2 = max(0, int(sy[vi]) - 1), min(H, int(sy[vi]) + 2)
                    x1, x2 = max(0, int(sx[vi]) - 1), min(W, int(sx[vi]) + 2)
                    wl = dist_top3[vi, y1:y2, x1:x2]
                    ws = torch.softmax(wl.reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
                    qp = q_gpu[vi, :, y1:y2, x1:x2].float()
                    bm_p = bm_cpu[vi, y1:y2, x1:x2].to(device)
                    ry_p = ry_cpu[vi, y1:y2, x1:x2].to(device)
                    rx_p = rx_cpu[vi, y1:y2, x1:x2].to(device)
                    rp = r_gpu[bm_p, :, ry_p, rx_p].permute(2, 0, 1).float()
                    qs_b[vi] = (qp * ws.unsqueeze(0)).sum(dim=(1, 2)).half().cpu().numpy()
                    ds_b[vi] = ((qp - rp) * ws.unsqueeze(0)).sum(dim=(1, 2)).half().cpu().numpy()
                qs_parts.append(qs_b); ds_parts.append(ds_b); st_parts.append(st_b)
                del q_gpu, dist_top3
                torch.cuda.empty_cache()
            return np.concatenate(qs_parts, axis=0), np.concatenate(ds_parts, axis=0), np.concatenate(st_parts, axis=0)

        qs, ds, st = query_subset(tr_b, exclude_self=True)
        tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st
        for ef, eb_list in eval_b_lists.items():
            qs, ds, st = query_subset(eb_list, exclude_self=False)
            eval_out[ef]["qs"][:, sl] = qs; eval_out[ef]["ds"][:, sl] = ds; eval_out[ef]["st"][:, sl] = st
        del r_gpu
        torch.cuda.empty_cache()
    return (tr_qs, tr_ds, tr_st), eval_out


def fit_predict_residual_head(tr_pack, y_tr, hn_tr, eval_packs, w_glare=5.0, seeds=(101, 202, 303), epochs=34, visa_packs=None):
    tr_qs, tr_ds, tr_st = tr_pack
    n_s = tr_qs.shape[0] * tr_qs.shape[1]
    C = tr_qs.shape[2]
    Xe_tr = np.hstack([normalize(tr_qs.reshape(n_s, C).astype(np.float32), axis=1), normalize(tr_ds.reshape(n_s, C).astype(np.float32), axis=1)])
    Xt_tr_raw = tr_st.reshape(n_s, -1).astype(np.float32)
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5, 5)
    sw = np.where(y_tr > 0.5, 2.5, 1.0 + (float(w_glare) - 1.0) * hn_tr)

    lr = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe_tr, Xt_tr * 0.18]), y_tr, sample_weight=sw)
    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw.astype(np.float32)).to(device)

    mlps = []
    for sd in seeds:
        set_seed(sd)
        m = ResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        mlps.append(m)

    def pred_pack(qs_arr, ds_arr, st_arr):
        ne = qs_arr.shape[0]
        Xe_ev = np.hstack([normalize(qs_arr.astype(np.float32), axis=1), normalize(ds_arr.astype(np.float32), axis=1)])
        Xt_ev = np.clip(sc.transform(st_arr.astype(np.float32)), -5, 5)
        p_lr = lr.predict_proba(np.hstack([Xe_ev, Xt_ev * 0.18]))[:, 1]
        xe_v = torch.from_numpy(Xe_ev).to(device); xt_v = torch.from_numpy(Xt_ev).to(device)
        p_mlp = np.zeros(ne, dtype=np.float64)
        with torch.no_grad():
            for m in mlps:
                p_mlp += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(mlps)
        return 0.45 * p_lr + 0.55 * p_mlp

    preds_out = {}
    for ef, ep in eval_packs.items():
        ne = ep["qs"].shape[0] * ep["qs"].shape[1]
        preds_out[ef] = pred_pack(ep["qs"].reshape(ne, C), ep["ds"].reshape(ne, C), ep["st"].reshape(ne, -1))

    visa_out = None
    if visa_packs is not None:
        visa_out = {}
        for pcb in ("pcb1", "pcb2", "pcb3", "pcb4"):
            visa_out[pcb] = {
                "cal":  pred_pack(visa_packs[f"{pcb}_cal_qs"],  visa_packs[f"{pcb}_cal_ds"],  visa_packs[f"{pcb}_cal_st"]),
                "test": pred_pack(visa_packs[f"{pcb}_test_qs"], visa_packs[f"{pcb}_test_ds"], visa_packs[f"{pcb}_test_st"]),
            }

    del mlps, xe_t, xt_t; torch.cuda.empty_cache()
    return preds_out, visa_out


# Load cached VisA target residual packs
visa_z = np.load(VISA_PACK)
visa_packs = {k: visa_z[k] for k in visa_z.files}
del visa_z

# Load cached Branch 1 / FDSS predictions for all 15 splits
inner_base = {}
for fa, fb in itertools.combinations(range(5), 2):
    z = np.load(os.path.join(CACHE_DIR, f"split_excl_{fa}_{fb}.npz"))
    inner_base[(fa, fb)] = {ef: {k[len(f"f{ef}_"):]: z[k] for k in z.files if k.startswith(f"f{ef}_")} for ef in (fa, fb)}

outer_base = {}
for f_out in range(5):
    z = np.load(os.path.join(CACHE_DIR, f"split_excl_{f_out}.npz"))
    outer_base[f_out] = {k[len(f"f{f_out}_"):]: z[k] for k in z.files if k.startswith(f"f{f_out}_")}

# Storage for swept residual-head predictions
inner_res = {wg: {} for wg in W_GLARES}
outer_res = {wg: {} for wg in W_GLARES}
visa_fold_scores = {wg: {pcb: {"cal": [], "test": []} for pcb in ("pcb1", "pcb2", "pcb3", "pcb4")} for wg in W_GLARES}

all_splits = [( (fa, fb), False ) for fa, fb in itertools.combinations(range(5), 2)] + [((f_out,), True) for f_out in range(5)]

for si, (excl_folds, is_outer) in enumerate(all_splits, 1):
    ts = time.time()
    tag = "_".join(str(x) for x in excl_folds)
    cpath = os.path.join(P3_CACHE, f"split_{tag}.npz")
    if os.path.exists(cpath):
        z = np.load(cpath)
        for wg in W_GLARES:
            wk = f"w{int(round(wg*10))}"
            if is_outer:
                f_out = excl_folds[0]
                outer_res[wg][f_out] = {"res_d": z[f"{wk}_f{f_out}_res_d"], "res_w": z[f"{wk}_f{f_out}_res_w"]}
                for pcb in ("pcb1", "pcb2", "pcb3", "pcb4"):
                    visa_fold_scores[wg][pcb]["cal"].append(z[f"{wk}_{pcb}_cal"])
                    visa_fold_scores[wg][pcb]["test"].append(z[f"{wk}_{pcb}_test"])
            else:
                inner_res[wg][excl_folds] = {ef: {"res_d": z[f"{wk}_f{ef}_res_d"], "res_w": z[f"{wk}_f{ef}_res_w"]} for ef in excl_folds}
        print(f"  [{si:2d}/15] Split excl={excl_folds} loaded from cache", flush=True)
        continue

    excl_set = set(excl_folds)
    tr_b_mask = np.array([(b % 5) not in excl_set for b in valid_bnums], dtype=bool)
    eval_b_lists = {ef: np.where((valid_bnums % 5) == ef)[0].tolist() for ef in excl_folds}
    active_b = sorted(set(np.where(tr_b_mask)[0].tolist()) | set(sum(eval_b_lists.values(), [])))

    Q_norm = build_split_Q_norm(tr_b_mask, active_b)
    feats_d, feats_w = extract_split_features(Q_norm, active_b)
    del Q_norm
    d_tr_pk, d_ev_pks = compute_boundary_masked_residuals(feats_d, tr_b_mask, eval_b_lists, r=2)
    w_tr_pk, w_ev_pks = compute_boundary_masked_residuals(feats_w, tr_b_mask, eval_b_lists, r=2)
    del feats_d, feats_w
    gc.collect()

    y_tr_b  = Y_any[tr_b_mask].reshape(-1)
    hn_tr_b = HN[tr_b_mask].reshape(-1)

    save_d = {}
    for wg in W_GLARES:
        wk = f"w{int(round(wg*10))}"
        res_d, v_out = fit_predict_residual_head(d_tr_pk, y_tr_b, hn_tr_b, d_ev_pks, w_glare=wg, visa_packs=(visa_packs if is_outer else None))
        res_w, _     = fit_predict_residual_head(w_tr_pk, y_tr_b, hn_tr_b, w_ev_pks, w_glare=wg, visa_packs=None)
        if is_outer:
            f_out = excl_folds[0]
            outer_res[wg][f_out] = {"res_d": res_d[f_out], "res_w": res_w[f_out]}
            save_d[f"{wk}_f{f_out}_res_d"] = res_d[f_out]
            save_d[f"{wk}_f{f_out}_res_w"] = res_w[f_out]
            for pcb in ("pcb1", "pcb2", "pcb3", "pcb4"):
                visa_fold_scores[wg][pcb]["cal"].append(v_out[pcb]["cal"])
                visa_fold_scores[wg][pcb]["test"].append(v_out[pcb]["test"])
                save_d[f"{wk}_{pcb}_cal"] = v_out[pcb]["cal"]
                save_d[f"{wk}_{pcb}_test"] = v_out[pcb]["test"]
            if wg == 5.0:
                md_d = float(np.max(np.abs(res_d[f_out] - outer_base[f_out]["res_d"])))
                md_w = float(np.max(np.abs(res_w[f_out] - outer_base[f_out]["res_w"])))
                print(f"    [Outer fold {f_out} w=5.0 parity vs Table 2 cache] max_diff res_d={md_d:.6f}, res_w={md_w:.6f}", flush=True)
        else:
            inner_res[wg][excl_folds] = {ef: {"res_d": res_d[ef], "res_w": res_w[ef]} for ef in excl_folds}
            for ef in excl_folds:
                save_d[f"{wk}_f{ef}_res_d"] = res_d[ef]
                save_d[f"{wk}_f{ef}_res_w"] = res_w[ef]
    np.savez_compressed(cpath, **save_d)
    print(f"  [{si:2d}/15] Split excl={excl_folds} ({'outer' if is_outer else 'inner'}) done in {time.time() - ts:.1f}s", flush=True)


# Exact evaluation & paired bootstrap matching exp_tvc_zero_leak_5x4_e2e.py
def fit_nonneg_logreg(X_tr, y_tr, reg_l2=0.5):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xn = (X_tr - mu) / sd
    d = Xn.shape[1]
    w0 = np.full(d, 1.0 / d)
    def loss_fn(params):
        w, b = params[:d], params[d]
        z = Xn @ w + b
        return float(np.mean(np.logaddexp(0.0, z) - y_tr * z) + reg_l2 * np.sum((w - w0) ** 2))
    bounds = [(0.0, 4.0)] * d + [(-10.0, 10.0)]
    res = minimize(loss_fn, np.concatenate([w0, [-1.5]]), method="L-BFGS-B", bounds=bounds)
    return res.x[:d], res.x[d], mu, sd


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


def make_feats(base_rec, res_rec, mode, tta_sfx="4x"):
    s128 = lg(base_rec[f"s128_{tta_sfx}"])
    s192 = lg(base_rec[f"s192_{tta_sfx}"])
    hr22 = lg(base_rec[f"hr22_{tta_sfx}"])
    fdss = lg(base_rec[f"fdss_{tta_sfx}"])
    rd, rw = lg(res_rec["res_d"]), lg(res_rec["res_w"])
    if mode == "Branch1":
        return np.stack([s128, s192, hr22], axis=1)
    elif mode == "Lite_Residual":
        return np.stack([s128, s192, hr22, rd, rw], axis=1)
    elif mode == "Lite_Residual_FDSS":
        return np.stack([s128, s192, hr22, rd, rw, fdss], axis=1)
    elif mode == "Standalone_ResD":
        return rd[:, None]
    raise ValueError(mode)


def eval_nested_mode(wg, mode, reg_grid=(0.05, 0.2, 0.5, 1.0, 2.5, 5.0)):
    oof_scores = np.zeros(n_tot, dtype=np.float64)
    lock165_pred = np.zeros(n_tot, dtype=bool)
    lockq85_brd_pred = np.zeros(N, dtype=bool)
    lockq85_conn_pred = np.zeros(n_tot, dtype=bool)

    for f_out in range(5):
        va_out_idx = np.where(F_flat == f_out)[0]
        va_out_brds = np.where((valid_bnums % 5) == f_out)[0]
        inner_folds = [k for k in range(5) if k != f_out]

        if mode == "Standalone_ResD":
            p_in_parts, y_in_parts, b_in_parts = [], [], []
            for f_in in inner_folds:
                pair = (min(f_out, f_in), max(f_out, f_in))
                idx_k = np.where(F_flat == f_in)[0]
                p_in_parts.append(inner_res[wg][pair][f_in]["res_d"])
                y_in_parts.append(Ya_f[idx_k])
                b_in_parts.append(B_flat[idx_k])
            p_in_oof = np.concatenate(p_in_parts)
            y_in = np.concatenate(y_in_parts)
            b_in_arr = np.concatenate(b_in_parts)
            p_out = outer_res[wg][f_out]["res_d"]
        else:
            X_in_parts, y_in_parts, f_in_parts, b_in_parts = [], [], [], []
            for f_in in inner_folds:
                pair = (min(f_out, f_in), max(f_out, f_in))
                idx_k = np.where(F_flat == f_in)[0]
                X_in_parts.append(make_feats(inner_base[pair][f_in], inner_res[wg][pair][f_in], mode))
                y_in_parts.append(Ya_f[idx_k])
                f_in_parts.append(np.full(len(idx_k), f_in, dtype=np.int32))
                b_in_parts.append(B_flat[idx_k])
            X_in = np.concatenate(X_in_parts, axis=0)
            y_in = np.concatenate(y_in_parts, axis=0)
            f_in_arr = np.concatenate(f_in_parts, axis=0)
            b_in_arr = np.concatenate(b_in_parts, axis=0)
            X_out = make_feats(outer_base[f_out], outer_res[wg][f_out], mode)

            best_reg, best_pr, best_in_p = reg_grid[0], -1.0, None
            for reg in reg_grid:
                in_p = np.zeros(len(y_in), dtype=np.float64)
                for f_in in inner_folds:
                    m_tr = f_in_arr != f_in
                    m_va = f_in_arr == f_in
                    w_i, b_i, mu_i, sd_i = fit_nonneg_logreg(X_in[m_tr], y_in[m_tr], reg_l2=reg)
                    in_p[m_va] = sig(((X_in[m_va] - mu_i) / sd_i) @ w_i + b_i)
                pr_i = average_precision_score(y_in > 0.5, in_p)
                if pr_i > best_pr:
                    best_pr, best_reg, best_in_p = pr_i, reg, in_p
            p_in_oof = best_in_p
            w, b, mu, sd = fit_nonneg_logreg(X_in, y_in, reg_l2=best_reg)
            p_out = sig(((X_out - mu) / sd) @ w + b)

        thr_165 = float(np.quantile(p_in_oof[y_in < 0.5], 0.9835))
        nrm_in_brd_max = [float(p_in_oof[b_in_arr == bn].max()) for bn in np.unique(b_in_arr) if y_in[b_in_arr == bn].sum() == 0]
        thr_q85 = float(np.quantile(nrm_in_brd_max, 0.85))

        oof_scores[va_out_idx] = p_out
        pr165_f = p_out >= thr_165
        prq85_f = p_out >= thr_q85
        lock165_pred[va_out_idx] = pr165_f
        lockq85_conn_pred[va_out_idx] = prq85_f
        lockq85_brd_pred[va_out_brds] = prq85_f.reshape(len(va_out_brds), R).any(axis=1)

    yt = Ya_f > 0.5
    p2_165_all = lock165_pred.reshape(N, R)
    p2_q85_all = lockq85_conn_pred.reshape(N, R)
    y2_all = Y_any > 0.5
    r30_val, thr_r30 = tie_grouped_r30(yt, oof_scores, 30)
    pred_r30 = oof_scores >= thr_r30
    p2_r30 = pred_r30.reshape(N, R)

    return {
        "roc": round(100.0 * float(roc_auc_score(yt, oof_scores)), 2),
        "ap": round(100.0 * float(average_precision_score(yt, oof_scores)), 2),
        "r30": round(r30_val, 2),
        "r30_slot_brds": int((p2_r30 & y2_all)[def_brds].any(axis=1).sum()),
        "r30_nrm_fa": int(p2_r30[nrm_brds].any(axis=1).sum()),
        "r30_glare_fp": int((pred_r30 & (HN_f > 0.5)).sum()),
        "lock165_rec": round(100.0 * float(lock165_pred[yt].sum() / yt.sum()), 2),
        "lock165_tp": int(lock165_pred[yt].sum()),
        "lock165_fp": int(lock165_pred[~yt].sum()),
        "lock165_fpr": round(100.0 * float(lock165_pred[~yt].sum() / (~yt).sum()), 2),
        "lock165_slot_brds": int((p2_165_all & y2_all)[def_brds].any(axis=1).sum()),
        "lock165_nrm_fa": int(p2_165_all[nrm_brds].any(axis=1).sum()),
        "lock165_glare_fp": int((lock165_pred & (HN_f > 0.5)).sum()),
        "q85_brd_rec": round(100.0 * float(lockq85_brd_pred[def_brds].sum() / len(def_brds)), 2),
        "q85_hits": int(lockq85_brd_pred[def_brds].sum()),
        "q85_loc": int((p2_q85_all & y2_all)[def_brds].any(axis=1).sum()),
        "q85_fa": int(lockq85_brd_pred[nrm_brds].sum()),
    }, oof_scores, lock165_pred


def paired_boot_lot2(sc_a, sc_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a2, b2, y2 = sc_a.reshape(N, R), sc_b.reshape(N, R), (Y_any > 0.5)
    dap, dr30 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y2[idx].reshape(-1)
        if yb.sum() == 0 or (~yb).sum() == 0:
            continue
        sa, sb = a2[idx].reshape(-1), b2[idx].reshape(-1)
        dap.append(100.0 * (average_precision_score(yb, sa) - average_precision_score(yb, sb)))
        ra, _ = tie_grouped_r30(yb, sa, 30)
        rb, _ = tie_grouped_r30(yb, sb, 30)
        dr30.append(ra - rb)
    dap, dr30 = np.array(dap), np.array(dr30)
    B = len(dap)
    yt = Ya_f > 0.5
    raw_dap = round(100.0 * float(average_precision_score(yt, sc_a) - average_precision_score(yt, sc_b)), 2)
    ra0, _ = tie_grouped_r30(yt, sc_a, 30); rb0, _ = tie_grouped_r30(yt, sc_b, 30)
    raw_dr30 = round(float(ra0 - rb0), 2)
    def ps(arr):
        m = min(int((arr <= 0).sum()), int((arr >= 0).sum()))
        return round(min(1.0, (2 * m + 1) / (B + 1)), 4)
    return {
        "delta_ap_pp": raw_dap,
        "ci95_ap": [round(float(np.quantile(dap, 0.025)), 2), round(float(np.quantile(dap, 0.975)), 2)],
        "p_ap": ps(dap),
        "delta_r30_pp": raw_dr30,
        "ci95_r30": [round(float(np.quantile(dr30, 0.025)), 2), round(float(np.quantile(dr30, 0.975)), 2)],
        "p_r30": ps(dr30),
    }


def recall_at_fpr_cap(y_true, scores, alpha=0.01):
    neg = scores[y_true == 0]
    pos = scores[y_true == 1]
    k_max = int(np.floor(alpha * len(neg)))
    if k_max <= 0:
        return 0.0
    neg_s = np.sort(neg)[::-1]
    thr = np.nextafter(neg_s[k_max], np.inf)
    return 100.0 * float((pos >= thr).mean())


b1_summ, b1_sc, _ = eval_nested_mode(5.0, "Branch1")
results = {
    "gpu": torch.cuda.get_device_name(0),
    "protocol": "Controlled sensitivity sweep of residual-head hard-negative glare weight w_glare in {1.0, 2.5, 5.0, 10.0} under outer-fold isolated 5x4 nested CV (4x TTA), holding Branch 1 (w_glare=3.0) & FDSS (w_glare=3.5) optical CNNs fixed from zero_leak_5x4_cache, plus frozen Lot-II->VisA standalone ResHead_DINOv2L transfer.",
    "branch1_ref": b1_summ,
    "lot2_nested": {},
    "lot2_vs_b1_bootstraps": {},
    "lot2_vs_w5_bootstraps": {},
    "lot2_to_visa_standalone_resd": {},
}

lres_scores = {}
for wg in W_GLARES:
    key = f"w_{wg:.1f}"
    s_solo, sc_solo, _ = eval_nested_mode(wg, "Standalone_ResD")
    s_lres, sc_lres, _ = eval_nested_mode(wg, "Lite_Residual")
    s_fdss, sc_fdss, _ = eval_nested_mode(wg, "Lite_Residual_FDSS")
    lres_scores[key] = sc_lres
    results["lot2_nested"][key] = {
        "w_glare": wg,
        "Standalone_ResD": s_solo,
        "Lite_Residual": s_lres,
        "Lite_Residual_FDSS": s_fdss,
    }
    results["lot2_vs_b1_bootstraps"][key] = paired_boot_lot2(sc_lres, b1_sc)

    # Evaluate frozen Lot-II -> VisA standalone ResHead_DINOv2L 5-fold ensemble
    per_pcb = {}
    aps, recs, fprs, caps = [], [], [], []
    tot_tp, tot_fp = 0, 0
    for pcb in ("pcb1", "pcb2", "pcb3", "pcb4"):
        cal_ens = np.mean(visa_fold_scores[wg][pcb]["cal"], axis=0)
        tst_ens = np.mean(visa_fold_scores[wg][pcb]["test"], axis=0)
        yt_v = visa_packs[f"{pcb}_y_test"].astype(int)
        ap_v = 100.0 * float(average_precision_score(yt_v, tst_ens))
        thr_v = float(np.quantile(cal_ens, 0.99))
        pred_v = tst_ens >= thr_v
        tp_v = int(pred_v[yt_v == 1].sum())
        fp_v = int(pred_v[yt_v == 0].sum())
        rec_v = 100.0 * tp_v / int((yt_v == 1).sum())
        fpr_v = 100.0 * fp_v / int((yt_v == 0).sum())
        cap_v = recall_at_fpr_cap(yt_v, tst_ens, 0.01)
        per_pcb[pcb] = {"ap": round(ap_v, 2), "regB_1pct_rec": round(rec_v, 2), "regB_1pct_fpr": round(fpr_v, 2), "tp": tp_v, "fp": fp_v, "r_cap_1pct": round(cap_v, 2)}
        aps.append(ap_v); recs.append(rec_v); fprs.append(fpr_v); caps.append(cap_v)
        tot_tp += tp_v; tot_fp += fp_v
    results["lot2_to_visa_standalone_resd"][key] = {
        "per_pcb": per_pcb,
        "macro_ap": round(float(np.mean(aps)), 2),
        "macro_regB_1pct_rec": round(float(np.mean(recs)), 2),
        "macro_regB_1pct_fpr": round(float(np.mean(fprs)), 2),
        "total_tp": tot_tp, "total_fp": tot_fp,
        "macro_r_cap_1pct": round(float(np.mean(caps)), 2),
    }

for wg in W_GLARES:
    if wg == 5.0:
        continue
    key = f"w_{wg:.1f}"
    results["lot2_vs_w5_bootstraps"][key] = paired_boot_lot2(lres_scores[key], lres_scores["w_5.0"])

results["total_seconds"] = round(time.time() - t0, 1)
with open(OUT_JSON, "w", encoding="utf-8") as fp:
    json.dump(results, fp, indent=2)

print("\n=== SUMMARY: LOT-II 5x4 NESTED CV (Lite-Residual, 4x TTA) ===", flush=True)
for wg in W_GLARES:
    key = f"w_{wg:.1f}"
    sr = results["lot2_nested"][key]["Lite_Residual"]
    ss = results["lot2_nested"][key]["Standalone_ResD"]
    vb = results["lot2_vs_b1_bootstraps"][key]
    vv = results["lot2_to_visa_standalone_resd"][key]
    print(
        f"  w={wg:4.1f} | SoloResD AP={ss['ap']:5.2f} GlFP={ss['lock165_glare_fp']}/22 | "
        f"L-Res AP={sr['ap']:5.2f} (dB1={vb['delta_ap_pp']:+5.2f}, p={vb['p_ap']:.4f}) "
        f"R30={sr['r30']:5.2f} Lock165={sr['lock165_rec']:5.2f} (FP={sr['lock165_fp']}, GlFP={sr['lock165_glare_fp']}/22) "
        f"Q85={sr['q85_brd_rec']:5.2f} (FA={sr['q85_fa']}/35) | "
        f"L2->VisA ResD AP={vv['macro_ap']:5.2f} RegB1%={vv['macro_regB_1pct_rec']:5.2f} ({vv['total_fp']} FP) Cap1%={vv['macro_r_cap_1pct']:5.2f}",
        flush=True,
    )
print(f"Saved: {OUT_JSON} ({results['total_seconds']}s)", flush=True)
