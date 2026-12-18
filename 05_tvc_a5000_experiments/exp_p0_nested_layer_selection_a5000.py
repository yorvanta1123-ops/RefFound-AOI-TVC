# -*- coding: utf-8 -*-
"""
P0-1 Reviewer Control: Strictly Fold-Internal Nested DINOv2-L Layer Selection on Industrial Lot-II
(179 boards / 1,790 connectors, outer-fold isolated 5x4 nested CV, <1.6 GiB peak VRAM).

Evaluates 6 candidate DINOv2-L depth configurations spanning early, mid, mid+deep, and final blocks:
  - b7, b11, b15, b17, b11+17 (primary fixed architecture), b23
Inside each outer fold f in {0..4}, selects the layer configuration using inner-4-fold OOF
predictions (without outer-fold test labels or scores, while retaining the pre-fixed Stage-1
geometric anchor B001-BACK) under three inner-fold AP criteria (using training-fold defect labels):
  (1) Inner-fold AP of the training-free d_t3 score (top-3 interior-cell pooling excluding a 1-cell
      border, distinct from Table S3(a)'s top-1% full-grid pooling)
  (2) Supervised inner-OOF standalone ResHead_DINOv2L AP
  (3) Supervised inner-OOF fused Lite-Residual AP
Compares all three nested-selection protocols against fixed b11+17 and Branch 1 on pooled outer-fold
ROC-AUC, AP, R@FP30, locked 1.65% recall/FPR/FP, and board-grouped paired bootstrap (B=2,000).
"""
import os, sys, gc, re, glob, json, time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", "./hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ.setdefault("TORCH_HOME", "./torch_cache")
os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")
os.environ.setdefault("LOT2_ROOT", "./lot2_outputs")
os.environ.setdefault("LOT2_RAW_DIR", "./data/lot2_raw")
os.environ.setdefault("V7_TOOL_DIR", "./01_lot1_and_registration")
os.environ.setdefault("LOT2_META_NPZ", "./lot2_outputs/lot2_meta.npz")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression

VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
LOT2_ROOT    = os.environ["LOT2_ROOT"]
RAW_DIR      = os.environ["LOT2_RAW_DIR"]
V7_TOOL      = os.environ["V7_TOOL_DIR"]
NPZ_META     = os.environ["LOT2_META_NPZ"]
LOT2_CACHE   = os.path.join(LOT2_ROOT, "zero_leak_5x4_cache")
OUT_JSON     = os.path.join(VISA_E2E_OUT, "p0_nested_layer_selection_a5000.json")

for p in (VISA_E2E_OUT, LOT2_ROOT, V7_TOOL):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import exp_visa_pcb_e2e_supervised as base
from infer_ro_back_v7 import BoardAligner, imread_unicode, grad_mag_f32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REG_GRID = [0.05, 0.2, 0.5, 1.0, 2.5, 5.0]
RAW_INDICES = [7, 11, 15, 17, 23]
CANDIDATES = [
    ("b7",     (7,)),
    ("b11",    (11,)),
    ("b15",    (15,)),
    ("b17",    (17,)),
    ("b11+17", (11, 17)),
    ("b23",    (23,)),
]


class ResHeadMLP_QDS(nn.Module):
    def __init__(self, d_emb=2048, d_st=8):
        super().__init__()
        self.emb = nn.Sequential(
            nn.Dropout(0.50), nn.Linear(d_emb, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35),
        )
        self.st = nn.Sequential(
            nn.Linear(d_st, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20),
        )
        self.head = nn.Sequential(
            nn.Linear(224, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1),
        )

    def forward(self, xe, xs):
        return self.head(torch.cat([self.emb(xe), self.st(xs)], dim=1)).squeeze(-1)


def fit_qds_reshead(qs_tr, ds_tr, st_tr, y_tr, sw_tr):
    q_n = normalize(qs_tr.astype(np.float32), axis=1)
    d_n = normalize(ds_tr.astype(np.float32), axis=1)
    xe_tr = np.concatenate([q_n, d_n], axis=1)
    scaler = StandardScaler()
    xs_tr = np.clip(scaler.fit_transform(st_tr.astype(np.float32)), -5.0, 5.0).astype(np.float32)

    X_lr = np.concatenate([xe_tr, xs_tr * 0.18], axis=1)
    lr = LogisticRegression(C=0.6, max_iter=1000, solver="lbfgs")
    lr.fit(X_lr, y_tr.astype(int), sample_weight=sw_tr)

    xe_t = torch.from_numpy(xe_tr).to(device)
    xs_t = torch.from_numpy(xs_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw_tr.astype(np.float32)).to(device)
    N = len(y_tr)
    mlps = []
    for seed in (101, 202, 303):
        torch.manual_seed(seed); np.random.seed(seed)
        m = ResHeadMLP_QDS(xe_tr.shape[1], xs_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=34, eta_min=2e-5)
        m.train()
        for _ in range(34):
            perm = torch.randperm(N, device=device)
            for i in range(0, N, 64):
                idx = perm[i:i + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xs_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward()
                opt.step()
            sched.step()
        m.eval()
        mlps.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
        del m
    del xe_t, xs_t, y_t, sw_t
    torch.cuda.empty_cache()
    return {"scaler": scaler, "lr": lr, "mlps": mlps, "d_emb": xe_tr.shape[1]}


@torch.no_grad()
def predict_qds_reshead(pkg, qs, ds, st):
    q_n = normalize(qs.astype(np.float32), axis=1)
    d_n = normalize(ds.astype(np.float32), axis=1)
    xe = np.concatenate([q_n, d_n], axis=1)
    xs = np.clip(pkg["scaler"].transform(st.astype(np.float32)), -5.0, 5.0).astype(np.float32)
    p_lr = pkg["lr"].predict_proba(np.concatenate([xe, xs * 0.18], axis=1))[:, 1]
    xe_t = torch.from_numpy(xe).to(device)
    xs_t = torch.from_numpy(xs).to(device)
    p_mlp = np.zeros(len(xe), dtype=np.float64)
    for sd in pkg["mlps"]:
        m = ResHeadMLP_QDS(pkg["d_emb"], xs.shape[1]).to(device)
        m.load_state_dict(sd, strict=True); m.eval()
        p_mlp += torch.sigmoid(m(xe_t, xs_t)).cpu().numpy() / len(pkg["mlps"])
        del m
    del xe_t, xs_t
    return (0.45 * p_lr + 0.55 * p_mlp).astype(np.float64)


def recall_at_fp(y_true, scores, max_fp=30):
    order = np.argsort(-scores, kind="mergesort")
    ys, ss = y_true[order], scores[order]
    uniq_end = np.where(np.r_[np.diff(ss) != 0, True])[0]
    tps = np.cumsum(ys)[uniq_end]
    fps = (uniq_end + 1) - tps
    ok = np.where(fps <= max_fp)[0]
    return float(tps[ok[-1]] / max(y_true.sum(), 1)) if len(ok) > 0 else 0.0


def board_paired_bootstrap(y_2d, sa_2d, sb_2d, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    N = y_2d.shape[0]
    y_f, sa_f, sb_f = y_2d.reshape(-1), sa_2d.reshape(-1), sb_2d.reshape(-1)
    obs_ap  = (average_precision_score(y_f, sa_f) - average_precision_score(y_f, sb_f)) * 100.0
    obs_r30 = (recall_at_fp(y_f, sa_f, 30) - recall_at_fp(y_f, sb_f, 30)) * 100.0
    dap, dr30 = [], []
    for _ in range(B):
        idx = rng.integers(0, N, size=N)
        yb = y_2d[idx].reshape(-1)
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        sab, sbb = sa_2d[idx].reshape(-1), sb_2d[idx].reshape(-1)
        dap.append((average_precision_score(yb, sab) - average_precision_score(yb, sbb)) * 100.0)
        dr30.append((recall_at_fp(yb, sab, 30) - recall_at_fp(yb, sbb, 30)) * 100.0)

    def _stat(obs, arr):
        a = np.array(arr, dtype=np.float64)
        m = int(min((a <= 0).sum(), (a >= 0).sum()))
        p = min(1.0, (2 * m + 1) / (len(a) + 1))
        return {"delta": round(float(obs), 2), "ci95": [round(float(np.percentile(a, 2.5)), 2), round(float(np.percentile(a, 97.5)), 2)], "p": round(float(p), 4)}

    return {"ap": _stat(obs_ap, dap), "r30": _stat(obs_r30, dr30)}


def main():
    t0 = time.time()
    print("=== P0-1: Nested Fold-Internal DINOv2-L Layer Selection Control (Lot-II 5x4) ===", flush=True)
    meta = np.load(NPZ_META, allow_pickle=True)
    Y_any = meta["Y_any"].astype(np.float32)
    HN    = meta["HARD_NEG"].astype(np.float32)
    bnums = meta["valid_bnums"].astype(int)
    N_b, R = Y_any.shape
    F_b   = np.array([int(b) % 5 for b in bnums], dtype=np.int64)
    assert int(HN.sum()) == 22, f"Expected 22 glare negatives, got {int(HN.sum())}"

    png_map = {}
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
        m = re.search(r"-(\d+)-BACK", os.path.basename(p))
        if m: png_map[int(m.group(1))] = p
    raw_paths = [png_map[int(b)] for b in bnums]

    weights_dir = os.path.join(V7_TOOL, "weights")
    ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
    sites = {s["refdes"]: s for s in json.loads(str(ref_npz["sites_json"]))}
    refs = list(ref_npz["refs"])
    anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
    hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
    ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
    del ref_npz

    PAD180 = 28; H_C, W_C = 230, 430; H_F, W_F = 224, 420
    crops_coarse = np.zeros((N_b, R, H_C, W_C, 3), dtype=np.uint8)
    padded_all   = np.zeros((N_b, R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
    rot180_all   = np.zeros(N_b, dtype=bool)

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
        for idx, cc, pp, is_rot in ex.map(stage1_one, range(N_b)):
            crops_coarse[idx] = cc; padded_all[idx] = pp; rot180_all[idx] = is_rot
    print(f"Stage-1 done for {N_b} boards ({int(rot180_all.sum())} at 180 deg) in {time.time()-t0:.1f}s", flush=True)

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

    def build_q_norm_lot2(tr_b_mask):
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
        raw_rgb = np.zeros((N_b, R, 3, H_F, W_F), dtype=np.float32)
        def align_b(bi):
            ob = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
            isr = bool(rot180_all[bi])
            for s in range(R):
                ob[s] = stage2_align_slot(padded_all[bi, s], isr, tpl_grad_0[s], rot_gray_180[s]).transpose(2, 0, 1).astype(np.float32) / 255.0
            return bi, ob
        with ThreadPoolExecutor(max_workers=8) as ex:
            for bi, ob in ex.map(align_b, range(N_b)):
                raw_rgb[bi] = ob
        M_phot = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
            M_phot[s] = np.median(raw_rgb[nrm0, s], axis=0)
        Q_norm = np.zeros((N_b, R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            ml = M_phot[s].mean(axis=0); mv = (ml > 0.031) & (ml < 0.667)
            for bi in range(N_b):
                q = raw_rgb[bi, s]; ql = q.mean(axis=0); vm = mv & (ql > 0.031) & (ql < 0.667)
                g = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55)) if int(vm.sum()) > 200 else 1.0
                Q_norm[bi, s] = np.clip(q * g, 0.0, 1.0)
        return Q_norm

    dino_m = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=(336, 630)).half().eval()
    IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_all_blocks(Q_norm):
        """Single forward pass extracting normalized FP16 feature maps for blocks [7, 11, 15, 17, 23]."""
        Q_flat = Q_norm.reshape(-1, 3, H_F, W_F)
        dino_m.to(device)
        buf = {b: [] for b in RAW_INDICES}
        for i in range(0, len(Q_flat), 4):
            x = torch.from_numpy(Q_flat[i:i + 4]).to(device)
            x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
            x = ((x - IM_MEAN) / IM_STD).half()
            outs = dino_m.forward_intermediates(x, indices=RAW_INDICES, intermediates_only=True)
            for bi_idx, o in zip(RAW_INDICES, outs):
                buf[bi_idx].append(F.normalize(o.float(), dim=1).half().cpu())
        dino_m.cpu(); torch.cuda.empty_cache()
        return {b: torch.cat(buf[b], dim=0).view(N_b, 10, 1024, 24, 45) for b in RAW_INDICES}

    @torch.no_grad()
    def compute_qds_packs(feats_5d, tr_b_mask, eval_b_lists, r=2):
        C, H, W = feats_5d.shape[2], feats_5d.shape[3], feats_5d.shape[4]
        HW = H * W
        shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        yy_all = torch.arange(H, device=device).repeat_interleave(W)
        xx_all = torch.arange(W, device=device).repeat(H)
        tr_b = np.where(tr_b_mask)[0]

        def pool_qds(q_vchw, dist_vhw, ref_vchw):
            V = q_vchw.shape[0]
            din = dist_vhw[:, 1:-1, 1:-1]
            hi, wi = din.shape[1], din.shape[2]
            flat_d = din.reshape(V, -1)
            s_desc, _ = torch.sort(flat_d, dim=1, descending=True)
            st = torch.stack([
                s_desc[:, 0], s_desc[:, :3].mean(1), s_desc[:, :5].mean(1), s_desc[:, :10].mean(1),
                flat_d.mean(1), flat_d.std(1, unbiased=False),
                torch.quantile(flat_d, 0.95, dim=1), s_desc[:, 0] - flat_d.mean(1),
            ], dim=1)
            peak_idx = flat_d.argmax(dim=1)
            py = (peak_idx // wi) + 1
            px = (peak_idx % wi) + 1
            qs_out = torch.zeros((V, C), device=device, dtype=torch.float32)
            ds_out = torch.zeros((V, C), device=device, dtype=torch.float32)
            for vi in range(V):
                y0, x0 = int(py[vi]), int(px[vi])
                patch_d = dist_vhw[vi, y0 - 1:y0 + 2, x0 - 1:x0 + 2].reshape(-1)
                w_sm = torch.softmax(patch_d * 8.0, dim=0)
                pq = q_vchw[vi, :, y0 - 1:y0 + 2, x0 - 1:x0 + 2].float().reshape(C, 9)
                pr = ref_vchw[vi, :, y0 - 1:y0 + 2, x0 - 1:x0 + 2].float().reshape(C, 9)
                qs_out[vi] = pq @ w_sm
                ds_out[vi] = (pq - pr) @ w_sm
            return qs_out.cpu().numpy(), ds_out.cpu().numpy(), st.cpu().numpy()

        tr_q = np.zeros((len(tr_b), 10, C), dtype=np.float32)
        tr_d = np.zeros((len(tr_b), 10, C), dtype=np.float32)
        tr_s = np.zeros((len(tr_b), 10, 8), dtype=np.float32)
        ev_p = {k: {"qs": np.zeros((len(bs), 10, C), dtype=np.float32),
                    "ds": np.zeros((len(bs), 10, C), dtype=np.float32),
                    "st": np.zeros((len(bs), 10, 8), dtype=np.float32)} for k, bs in eval_b_lists.items()}

        for sl in range(10):
            ref_b = np.where(tr_b_mask & (Y_any[:, sl] < 0.5))[0]
            M = len(ref_b)
            r_gpu = feats_5d[ref_b, sl].to(device)
            r_hw = r_gpu.permute(2, 3, 0, 1).reshape(HW, M, C).contiguous()
            b2m = {int(b): mi for mi, b in enumerate(ref_b)}

            def _score(b_arr, mask_self):
                V = len(b_arr)
                q_gpu = feats_5d[b_arr, sl].to(device)
                qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
                self_mask = None
                if mask_self:
                    sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                    for vi, b in enumerate(b_arr):
                        if int(b) in b2m:
                            sm[vi, b2m[int(b)]] = True
                    if sm.any():
                        self_mask = sm.unsqueeze(0)
                best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
                best_val1 = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
                best_ref1 = torch.zeros((HW, V, C), device=device, dtype=torch.float16)
                for dy, dx in shifts:
                    ny, nx = yy_all + dy, xx_all + dx
                    valid = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                    vi_all = torch.where(valid)[0]
                    if len(vi_all) == 0: continue
                    for c0 in range(0, len(vi_all), 192):
                        vi_idx = vi_all[c0:c0 + 192]
                        tp_idx = ny[vi_idx] * W + nx[vi_idx]
                        sim = torch.bmm(qf[vi_idx], r_hw[tp_idx].transpose(1, 2))
                        if self_mask is not None:
                            sim = sim.masked_fill(self_mask, -2.0)
                        k_loc = min(3, M)
                        top_loc = torch.topk(sim, k=k_loc, dim=-1)
                        vals = top_loc.values
                        if k_loc < 3:
                            vals = torch.cat([vals, torch.full((len(vi_idx), V, 3 - k_loc), -2.0, device=device, dtype=sim.dtype)], dim=-1)
                        best_top3[vi_idx] = torch.topk(torch.cat([best_top3[vi_idx], vals], dim=-1), k=3, dim=-1).values
                        # Track top-1 nearest reference vector for directional residual D
                        v1 = top_loc.values[:, :, 0]
                        i1 = top_loc.indices[:, :, 0]
                        upd = v1 > best_val1[vi_idx]
                        if upd.any():
                            best_val1[vi_idx] = torch.where(upd, v1, best_val1[vi_idx])
                            r_sel = r_hw[tp_idx]  # (chunk, M, C)
                            gathered = torch.gather(r_sel, 1, i1.unsqueeze(-1).expand(-1, -1, C))
                            best_ref1[vi_idx] = torch.where(upd.unsqueeze(-1), gathered, best_ref1[vi_idx])
                dist_vhw = (1.0 - best_top3.float().mean(dim=-1)).transpose(0, 1).view(V, H, W)
                ref_vchw = best_ref1.permute(1, 2, 0).view(V, C, H, W)
                return pool_qds(q_gpu, dist_vhw, ref_vchw)

            tr_q[:, sl], tr_d[:, sl], tr_s[:, sl] = _score(tr_b, mask_self=True)
            for k, bs in eval_b_lists.items():
                ev_p[k]["qs"][:, sl], ev_p[k]["ds"][:, sl], ev_p[k]["st"][:, sl] = _score(np.array(bs, dtype=int), mask_self=False)
            del r_gpu, r_hw
            torch.cuda.empty_cache()

        return (tr_q.reshape(-1, C), tr_d.reshape(-1, C), tr_s.reshape(-1, 8)), {
            k: (v["qs"].reshape(-1, C), v["ds"].reshape(-1, C), v["st"].reshape(-1, 8)) for k, v in ev_p.items()
        }

    # Storage: inner_cand[cfg][(f_out, f_in)] = {"dt3": ..., "res_d": ...}
    #          outer_cand[cfg][f_out]         = {"dt3": ..., "res_d": ...}
    inner_cand = {nm: {} for nm, _ in CANDIDATES}
    outer_cand = {nm: {} for nm, _ in CANDIDATES}
    inner_base = {}
    outer_base = {}

    # 10 inner splits
    for a in range(5):
        for b in range(a + 1, 5):
            ts = time.time()
            tr_mask = (F_b != a) & (F_b != b)
            va_a = np.where(F_b == a)[0].tolist()
            va_b = np.where(F_b == b)[0].tolist()
            Q_norm = build_q_norm_lot2(tr_mask)
            blks = extract_all_blocks(Q_norm)
            del Q_norm
            y_tr  = Y_any[tr_mask].reshape(-1)
            hn_tr = HN[tr_mask].reshape(-1)
            sw_tr = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr).astype(np.float32)

            cached = np.load(os.path.join(LOT2_CACHE, f"split_excl_{a}_{b}.npz"))
            for f_target, f_other in ((a, b), (b, a)):
                kf = f"f{f_target}"
                inner_base[(f_other, f_target)] = {
                    "s128_4x": cached[f"{kf}_s128_4x"], "s192_4x": cached[f"{kf}_s192_4x"],
                    "hr22_4x": cached[f"{kf}_hr22_4x"], "res_w": cached[f"{kf}_res_w"],
                    "res_d_orig": cached[f"{kf}_res_d"],
                }

            for nm, idxs in CANDIDATES:
                if len(idxs) == 1:
                    f5 = blks[idxs[0]]
                else:
                    f5 = F.normalize(0.5 * (blks[idxs[0]].float() + blks[idxs[1]].float()), dim=2).half()
                (tq, td, ts_s), ev = compute_qds_packs(f5, tr_mask, {f"f{a}": va_a, f"f{b}": va_b}, r=2)
                if len(idxs) > 1:
                    del f5
                pkg = fit_qds_reshead(tq, td, ts_s, y_tr, sw_tr)
                for f_target, f_other in ((a, b), (b, a)):
                    kf = f"f{f_target}"
                    eq, ed, es = ev[kf]
                    inner_cand[nm][(f_other, f_target)] = {
                        "dt3": es[:, 1].astype(np.float64),
                        "res_d": predict_qds_reshead(pkg, eq, ed, es),
                    }
                del pkg
            del blks; gc.collect(); torch.cuda.empty_cache()
            print(f"  [Inner ({a},{b})] 6 layer configs done in {time.time()-ts:.1f}s", flush=True)

    # 5 outer splits
    for f_out in range(5):
        ts = time.time()
        tr_mask = (F_b != f_out)
        va_o = np.where(F_b == f_out)[0].tolist()
        Q_norm = build_q_norm_lot2(tr_mask)
        blks = extract_all_blocks(Q_norm)
        del Q_norm
        y_tr  = Y_any[tr_mask].reshape(-1)
        hn_tr = HN[tr_mask].reshape(-1)
        sw_tr = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr).astype(np.float32)

        cached = np.load(os.path.join(LOT2_CACHE, f"split_excl_{f_out}.npz"))
        kf = f"f{f_out}"
        outer_base[f_out] = {
            "s128_4x": cached[f"{kf}_s128_4x"], "s192_4x": cached[f"{kf}_s192_4x"],
            "hr22_4x": cached[f"{kf}_hr22_4x"], "res_w": cached[f"{kf}_res_w"],
            "res_d_orig": cached[f"{kf}_res_d"],
        }

        for nm, idxs in CANDIDATES:
            if len(idxs) == 1:
                f5 = blks[idxs[0]]
            else:
                f5 = F.normalize(0.5 * (blks[idxs[0]].float() + blks[idxs[1]].float()), dim=2).half()
            (tq, td, ts_s), ev = compute_qds_packs(f5, tr_mask, {"out": va_o}, r=2)
            if len(idxs) > 1:
                del f5
            pkg = fit_qds_reshead(tq, td, ts_s, y_tr, sw_tr)
            eq, ed, es = ev["out"]
            outer_cand[nm][f_out] = {
                "dt3": es[:, 1].astype(np.float64),
                "res_d": predict_qds_reshead(pkg, eq, ed, es),
            }
            del pkg
        del blks; gc.collect(); torch.cuda.empty_cache()
        print(f"  [Outer {f_out}] 6 layer configs done in {time.time()-ts:.1f}s", flush=True)

    # Evaluate each fixed candidate AND the 3 strictly fold-internal nested selection protocols!
    def fit_and_eval_fold_fusion(f_out, cfg_nm, is_b1=False):
        in_folds = [fi for fi in range(5) if fi != f_out]
        def _mk(rec_b, res_d):
            cols = [base.lg(rec_b["s128_4x"]), base.lg(rec_b["s192_4x"]), base.lg(rec_b["hr22_4x"])]
            if not is_b1:
                cols += [base.lg(res_d), base.lg(rec_b["res_w"])]
            return np.stack(cols, axis=1)

        X_in = {fi: _mk(inner_base[(f_out, fi)], None if is_b1 else inner_cand[cfg_nm][(f_out, fi)]["res_d"]) for fi in in_folds}
        y_in = {fi: Y_any[F_b == fi].reshape(-1) for fi in in_folds}
        X_out = _mk(outer_base[f_out], None if is_b1 else outer_cand[cfg_nm][f_out]["res_d"])

        best_reg, best_ap, best_oof = REG_GRID[0], -1.0, None
        for reg in REG_GRID:
            sc_l, y_l = [], []
            for fi in in_folds:
                X_tr_i = np.concatenate([X_in[fj] for fj in in_folds if fj != fi], axis=0)
                y_tr_i = np.concatenate([y_in[fj] for fj in in_folds if fj != fi], axis=0)
                wi, bi_, mui, sdi = base.fit_nonneg_logreg(X_tr_i, y_tr_i, reg_l2=reg)
                sc_l.append(base.sig(((X_in[fi] - mui) / sdi) @ wi + bi_))
                y_l.append(y_in[fi])
            sc_all = np.concatenate(sc_l); yy_all = np.concatenate(y_l)
            ap_r = average_precision_score(yy_all, sc_all)
            if ap_r > best_ap:
                best_ap, best_reg, best_oof = ap_r, reg, (sc_all, yy_all)
        sc_in_all, y_in_all = best_oof
        thr_165 = float(np.percentile(sc_in_all[y_in_all < 0.5], 98.35))
        wf, bf, muf, sdf = base.fit_nonneg_logreg(
            np.concatenate([X_in[fi] for fi in in_folds], axis=0),
            np.concatenate([y_in[fi] for fi in in_folds], axis=0),
            reg_l2=best_reg,
        )
        sc_out = base.sig(((X_out - muf) / sdf) @ wf + bf)
        return sc_out, thr_165, float(best_ap)

    def summarize_oof(oof_2d, lock_2d):
        yf, sf, lf = Y_any.reshape(-1), oof_2d.reshape(-1), lock_2d.reshape(-1)
        pos, neg = (yf > 0.5), (yf < 0.5)
        tp = int((lf & pos).sum()); fp = int((lf & neg).sum())
        gl_fp = int((lf & (HN.reshape(-1) > 0.5)).sum())
        b_def = Y_any.max(axis=1) > 0.5
        slot_hit = int(((lock_2d & (Y_any > 0.5)).any(axis=1)).sum())
        fa_b = int(((lock_2d.any(axis=1)) & (~b_def)).sum())
        return {
            "roc_auc": round(float(roc_auc_score(yf, sf) * 100.0), 2),
            "ap": round(float(average_precision_score(yf, sf) * 100.0), 2),
            "r_fp30": round(float(recall_at_fp(yf, sf, 30) * 100.0), 2),
            "lock_rec": round(float(tp / pos.sum() * 100.0), 2),
            "lock_fpr": round(float(fp / neg.sum() * 100.0), 2),
            "lock_tp": tp, "lock_fp": fp,
            "lock_slot_b": slot_hit, "lock_fa_b": fa_b, "lock_glare_fp": gl_fp,
        }

    # Precompute per-fold fused outputs for all 6 fixed configs + Branch 1
    fold_cache = {nm: {} for nm, _ in CANDIDATES}
    b1_oof = np.zeros((N_b, 10)); b1_lock = np.zeros((N_b, 10), dtype=bool)
    for f_out in range(5):
        sc_b1, t_b1, _ = fit_and_eval_fold_fusion(f_out, None, is_b1=True)
        b1_oof[F_b == f_out] = sc_b1.reshape(-1, 10)
        b1_lock[F_b == f_out] = (sc_b1 >= t_b1).reshape(-1, 10)
        for nm, _ in CANDIDATES:
            sc_o, t_o, in_fus_ap = fit_and_eval_fold_fusion(f_out, nm, is_b1=False)
            in_folds = [fi for fi in range(5) if fi != f_out]
            y_in_all = np.concatenate([Y_any[F_b == fi].reshape(-1) for fi in in_folds])
            in_dt3_ap  = float(average_precision_score(y_in_all, np.concatenate([inner_cand[nm][(f_out, fi)]["dt3"] for fi in in_folds])))
            in_resd_ap = float(average_precision_score(y_in_all, np.concatenate([inner_cand[nm][(f_out, fi)]["res_d"] for fi in in_folds])))
            fold_cache[nm][f_out] = {
                "sc_out": sc_o, "thr_165": t_o,
                "in_dt3_ap": in_dt3_ap, "in_resd_ap": in_resd_ap, "in_fus_ap": in_fus_ap,
            }

    results = {"Branch1": summarize_oof(b1_oof, b1_lock)}
    oof_store = {"Branch1": b1_oof}
    # Fixed single/pair configs
    fixed_table = {}
    for nm, _ in CANDIDATES:
        oof = np.zeros((N_b, 10)); lk = np.zeros((N_b, 10), dtype=bool)
        for f_out in range(5):
            fc = fold_cache[nm][f_out]
            oof[F_b == f_out] = fc["sc_out"].reshape(-1, 10)
            lk[F_b == f_out]  = (fc["sc_out"] >= fc["thr_165"]).reshape(-1, 10)
        fixed_table[nm] = summarize_oof(oof, lk)
        oof_store[f"fixed_{nm}"] = oof

    # Nested fold-internal selection under 3 strict inner-OOF criteria
    nested_summary = {}
    for crit_name, crit_key in [
        ("Nested_Unlab_InnerAP", "in_dt3_ap"),
        ("Nested_ResHead_InnerAP", "in_resd_ap"),
        ("Nested_Fused_InnerAP", "in_fus_ap"),
    ]:
        oof = np.zeros((N_b, 10)); lk = np.zeros((N_b, 10), dtype=bool)
        chosen = []
        per_fold_inner_aps = {}
        for f_out in range(5):
            scores_c = {nm: round(fold_cache[nm][f_out][crit_key] * 100.0, 2) for nm, _ in CANDIDATES}
            best_nm = max(CANDIDATES, key=lambda kv: fold_cache[kv[0]][f_out][crit_key])[0]
            chosen.append(best_nm)
            per_fold_inner_aps[f"fold{f_out}"] = {"chosen": best_nm, "inner_aps": scores_c}
            fc = fold_cache[best_nm][f_out]
            oof[F_b == f_out] = fc["sc_out"].reshape(-1, 10)
            lk[F_b == f_out]  = (fc["sc_out"] >= fc["thr_165"]).reshape(-1, 10)
        s = summarize_oof(oof, lk)
        s["chosen_per_fold"] = chosen
        s["per_fold_detail"] = per_fold_inner_aps
        s["vs_Branch1"] = board_paired_bootstrap(Y_any, oof, b1_oof)
        s["vs_Fixed_b11_17"] = board_paired_bootstrap(Y_any, oof, oof_store["fixed_b11+17"])
        nested_summary[crit_name] = s
        oof_store[crit_name] = oof

    out = {
        "experiment": "P0-1 Strictly Fold-Internal Nested DINOv2-L Layer Selection Control (Lot-II 5x4 Nested CV)",
        "candidates": [nm for nm, _ in CANDIDATES],
        "elapsed_sec": round(time.time() - t0, 1),
        "Branch1": results["Branch1"],
        "fixed_candidates": fixed_table,
        "nested_selection": nested_summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print("Branch1:", results["Branch1"], flush=True)
    for nm, m in fixed_table.items():
        print(f"  Fixed {nm:7s}: AP={m['ap']:.2f} R@FP30={m['r_fp30']:.2f} Lock={m['lock_rec']:.2f}% ({m['lock_tp']}/271, {m['lock_fp']} FP)", flush=True)
    for nm, m in nested_summary.items():
        print(f"  {nm:24s}: chosen={m['chosen_per_fold']} | AP={m['ap']:.2f} R@FP30={m['r_fp30']:.2f} Lock={m['lock_rec']:.2f}% ({m['lock_tp']}/271, {m['lock_fp']} FP) | vs B1 dAP={m['vs_Branch1']['ap']} | vs Fixed11+17 dAP={m['vs_Fixed_b11_17']['ap']}", flush=True)
    print(f"[P0-1 NESTED LAYER SELECTION DONE in {time.time()-t0:.1f}s] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
