# -*- coding: utf-8 -*-
"""
Final Reviewer Controls on RTX A5000
====================================
1. Cross-Domain Feature Ablation (Lot-II -> VisA pcb1-pcb4):
   Trains outer-fold isolated Lot-II ResHead_DINOv2L variants on {Q, D, S, Q+D, Q+D+S}
   (exact r=2, 5 outer folds) and evaluates them frozen (zero target defect labels) on all
   4 public VisA PCB targets (visa_p0_respacks.npz), with Regime B 1%/2% recall, retrospective
   matched-FPR recall (R@FPR<=0.5%, 1.0%, 2.0%), and paired bootstrap 95% CIs vs. Q and d_t3.
2. Strictly Controlled Fair Few-Shot Warm-Start vs. Scratch Comparison (k in {5, 10, 20}, 5 seeds):
   Identical 5-MLP ensemble size, identical optimizer/lr/epochs/schedule, identical target
   StandardScaler, zero extra source-LR blending -- ONLY initial MLP weights differ
   (Lot-II outer-fold weights vs. random Kaiming init), reported for BOTH LR+5-MLP and pure 5-MLP,
   plus unified d_t3 primary baseline (and d_t1 control) and true across-seed macro SD.
3. Matched-FPR Retrospective Recall (R@FPR<=0.5%, 1.0%, 2.0%) for Full Unified Cross-Transfer
   (12 VisA->VisA pairs + 4 Lot-II->VisA targets) + Exact Nested Inner-OOF 1.00% Threshold Check
   for Lot-II Fused Models.
"""
import os, sys, gc, re, glob, json, time, argparse
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

VISA_DIR     = os.environ.get("VISA_DIR", "./data/VisA_pcb")
VISA_E2E_OUT = os.environ.get("VISA_E2E_OUT", "./visa_outputs")
LOT2_ROOT    = os.environ.get("LOT2_ROOT", "./lot2_outputs")
LOT2_WT_DIR  = os.environ.get("LOT2_WT_DIR", "./lot2_outer_weights")
RAW_DIR      = os.environ.get("LOT2_RAW_DIR", "./lot2_raw_png")
V7_TOOL      = os.environ.get("V7_TOOL_DIR", "./v7_tool")
NPZ_META     = os.environ.get("LOT2_META_NPZ", "./lot2_data/v9_local_kref_224x420.npz")
OUT_JSON     = os.path.join(VISA_E2E_OUT, "p1_final_reviewer_controls_a5000.json")

for p in (VISA_E2E_OUT, V7_TOOL):
    if p and p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
import exp_lot2_to_visa_transfer as l2mod
import exp_unified_cross_transfer_a5000 as uni
import exp_visa_fewshot_reshead_a5000 as fsmod

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
SEEDS = [42, 43, 44, 45, 46]
K_LIST = [5, 10, 20]
FEAT_MODES = ["S", "Q", "D", "QD", "QDS"]


def recall_at_fpr_cap(y_true, scores, fpr_cap):
    """Exact retrospective recall at strict test FPR <= fpr_cap (conservative tie handling)."""
    yb = (y_true > 0.5)
    n_pos = int(yb.sum())
    n_neg = int((~yb).sum())
    max_fp = int(np.floor(fpr_cap * n_neg + 1e-12))
    # Sort descending by score; thresholds are unique candidate scores
    neg_scores = np.sort(scores[~yb])[::-1]
    if max_fp >= n_neg:
        return 100.0
    if max_fp == 0:
        thr = float(neg_scores[0]) + 1e-12
    else:
        # Strict: allow at most max_fp negatives >= thr
        thr_cand = float(neg_scores[max_fp])
        # Count negatives >= thr_cand; if ties push FP > max_fp, bump strictly above thr_cand
        if int((scores[~yb] >= thr_cand).sum()) <= max_fp:
            thr = thr_cand
        else:
            thr = np.nextafter(thr_cand, np.inf)
    tp = int(((scores >= thr) & yb).sum())
    fp = int(((scores >= thr) & (~yb)).sum())
    assert fp <= max_fp, f"FP {fp} > max_fp {max_fp}"
    return round(100.0 * tp / max(n_pos, 1), 2)


def paired_bootstrap_ap(y_true, s_new, s_ref, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs = 100.0 * (float(average_precision_score(y_true, s_new)) - float(average_precision_score(y_true, s_ref)))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            diffs[b] = obs
        else:
            diffs[b] = 100.0 * (float(average_precision_score(yb, s_new[idx])) - float(average_precision_score(yb, s_ref[idx])))
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p = float((1 + min((diffs <= 0).sum(), (diffs >= 0).sum())) * 2.0 / (n_boot + 1))
    return {"diff": round(obs, 2), "ci95": [round(lo, 2), round(hi, 2)], "p": round(min(p, 1.0), 4)}


def eval_scores_full(y_true, sc_cal, sc_test):
    ap = round(100.0 * float(average_precision_score(y_true, sc_test)), 2)
    roc = round(100.0 * float(roc_auc_score(y_true, sc_test)), 2)
    yb = (y_true > 0.5)
    t1 = float(np.quantile(sc_cal, 0.99))
    t2 = float(np.quantile(sc_cal, 0.98))
    return {
        "ap": ap,
        "roc": roc,
        "B1_rec": round(100.0 * float(((sc_test >= t1) & yb).sum()) / int(yb.sum()), 2),
        "B1_fpr": round(100.0 * float(((sc_test >= t1) & (~yb)).sum()) / int((~yb).sum()), 2),
        "B2_rec": round(100.0 * float(((sc_test >= t2) & yb).sum()) / int(yb.sum()), 2),
        "B2_fpr": round(100.0 * float(((sc_test >= t2) & (~yb)).sum()) / int((~yb).sum()), 2),
        "R_fpr05": recall_at_fpr_cap(y_true, sc_test, 0.005),
        "R_fpr10": recall_at_fpr_cap(y_true, sc_test, 0.010),
        "R_fpr20": recall_at_fpr_cap(y_true, sc_test, 0.020),
    }


# ==============================================================================
# Feature-subset ResHeadMLP (EXACT architecture from exp_tvc_zero_leak_5x4_e2e)
# ==============================================================================
class FlexResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.d_e = d_e
        self.d_t = d_t
        if d_e > 0:
            self.emb = nn.Sequential(
                nn.Linear(d_e, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35),
                nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25),
            )
        if d_t > 0:
            self.tab = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))
        self.head = nn.Linear((64 if d_e > 0 else 0) + (32 if d_t > 0 else 0), 1)

    def forward(self, xe, xt):
        parts = []
        if self.d_e > 0:
            parts.append(self.emb(xe))
        if self.d_t > 0:
            parts.append(self.tab(xt))
        return self.head(torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]).squeeze(-1)


def make_feat_arrays(qs, ds, st, mode):
    qs_n = normalize(qs.astype(np.float32), axis=1)
    ds_n = normalize(ds.astype(np.float32), axis=1)
    st_f = st.astype(np.float32)
    if mode == "S":
        return np.zeros((len(st_f), 0), dtype=np.float32), st_f
    if mode == "Q":
        return qs_n, np.zeros((len(st_f), 0), dtype=np.float32)
    if mode == "D":
        return ds_n, np.zeros((len(st_f), 0), dtype=np.float32)
    if mode == "QD":
        return np.hstack([qs_n, ds_n]), np.zeros((len(st_f), 0), dtype=np.float32)
    return np.hstack([qs_n, ds_n]), st_f


def fit_flex_head(qs_tr, ds_tr, st_tr, y_tr, hn_tr, mode, seed_base=42):
    Xe_tr, Xt_tr_raw = make_feat_arrays(qs_tr, ds_tr, st_tr, mode)
    d_e, d_t = Xe_tr.shape[1], Xt_tr_raw.shape[1]
    sc = None
    if d_t > 0:
        sc = StandardScaler()
        Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5.0, 5.0).astype(np.float32)
    else:
        Xt_tr = Xt_tr_raw

    X_lin = np.hstack([Xe_tr, Xt_tr * 0.18]) if (d_e > 0 and d_t > 0) else (Xe_tr if d_e > 0 else Xt_tr)
    sw = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr).astype(np.float32)
    lr_m = LogisticRegression(C=0.6, max_iter=1000).fit(X_lin, y_tr, sample_weight=sw)

    xe_t = torch.from_numpy(Xe_tr).to(device)
    xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw).to(device)

    mlps = []
    for sd_off in (101, 202, 303):
        base.set_seed(seed_base + sd_off)
        m = FlexResHeadMLP(d_e, d_t).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=34, eta_min=2e-5)
        for _ in range(34):
            m.train()
            perm = torch.randperm(len(y_tr), device=device)
            for s in range(0, len(y_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        mlps.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        del m
    return {"mode": mode, "d_e": d_e, "d_t": d_t, "sc": sc, "lr": lr_m, "mlps": mlps}


def predict_flex_head(pkg, qs, ds, st):
    Xe, Xt_raw = make_feat_arrays(qs, ds, st, pkg["mode"])
    d_e, d_t = pkg["d_e"], pkg["d_t"]
    Xt = np.clip(pkg["sc"].transform(Xt_raw), -5.0, 5.0).astype(np.float32) if d_t > 0 else Xt_raw
    X_lin = np.hstack([Xe, Xt * 0.18]) if (d_e > 0 and d_t > 0) else (Xe if d_e > 0 else Xt)
    p_lr = pkg["lr"].predict_proba(X_lin)[:, 1]
    xe_t = torch.from_numpy(Xe).to(device)
    xt_t = torch.from_numpy(Xt).to(device)
    p_mlp = np.zeros(len(qs), dtype=np.float64)
    with torch.no_grad():
        for sd_m in pkg["mlps"]:
            m = FlexResHeadMLP(d_e, d_t).to(device)
            m.load_state_dict(sd_m, strict=True)
            m.eval()
            p_mlp += torch.sigmoid(m(xe_t, xt_t)).cpu().numpy() / len(pkg["mlps"])
            del m
    return 0.45 * p_lr + 0.55 * p_mlp


# ==============================================================================
# PART 1: Cross-Domain Q / D / S / Q+D / Q+D+S Transfer (Lot-II -> VisA)
# ==============================================================================
def run_part1_cross_domain_qds():
    from infer_ro_back_v7 import BoardAligner, imread_unicode, grad_mag_f32
    t0 = time.time()
    print("\n=== PART 1: Cross-Domain Feature Ablation (Lot-II Q/D/S/QD/QDS -> Public VisA pcb1-4) ===", flush=True)
    respacks = np.load(os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz"), allow_pickle=True)

    meta = np.load(NPZ_META, allow_pickle=True)
    Y_any = meta["Y_any"].astype(np.float32)
    HN = meta["hard_normal"].astype(np.float32) if "hard_normal" in meta else np.zeros_like(Y_any)
    valid_bnums = meta["valid_bnums"]
    N, R = Y_any.shape
    F_b = np.array([int(b) % 5 for b in valid_bnums], dtype=np.int64)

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

    dino_m = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=(336, 630)).half().eval()
    IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_lot2_dino(Q_norm, active_b):
        feats_d = torch.zeros((N, R, 1024, 24, 45), dtype=torch.float16)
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
        return feats_d

    def pool_self(q_vchw, ref_vchw, dist_vhw):
        """EXACT 3x3 peak softmax pooling & 8-dim stats order from exp_tvc_zero_leak_5x4_e2e.py (zero-copy low VRAM)."""
        V, C, H, W = q_vchw.shape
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
        q_self = torch.empty((V, C), device=device, dtype=torch.float32)
        d_self = torch.empty((V, C), device=device, dtype=torch.float32)
        for vi in range(V):
            y1, y2 = max(0, int(sy[vi]) - 1), min(H, int(sy[vi]) + 2)
            x1, x2 = max(0, int(sx[vi]) - 1), min(W, int(sx[vi]) + 2)
            wl = dist_vhw[vi, y1:y2, x1:x2]
            ws = torch.softmax(wl.reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
            qp = q_vchw[vi, :, y1:y2, x1:x2].float()
            rp = ref_vchw[vi, :, y1:y2, x1:x2].float()
            q_self[vi] = (qp * ws.unsqueeze(0)).sum(dim=(1, 2))
            d_self[vi] = ((qp - rp) * ws.unsqueeze(0)).sum(dim=(1, 2))
        return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy()

    @torch.no_grad()
    def compute_lot2_train_r2(feats_cpu, tr_b_mask):
        C, H, W = feats_cpu.shape[2], feats_cpu.shape[3], feats_cpu.shape[4]
        HW = H * W
        tr_b = np.where(tr_b_mask)[0]
        V_tr = len(tr_b)
        qs_all = np.zeros((V_tr * R, C), dtype=np.float32)
        ds_all = np.zeros((V_tr * R, C), dtype=np.float32)
        st_all = np.zeros((V_tr * R, 8), dtype=np.float32)
        y_all  = np.zeros(V_tr * R, dtype=np.float32)
        hn_all = np.zeros(V_tr * R, dtype=np.float32)

        shifts = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
        yy_all = torch.arange(H, device=device).view(H, 1).expand(H, W).reshape(-1)
        xx_all = torch.arange(W, device=device).view(1, W).expand(H, W).reshape(-1)

        for s in range(R):
            nrm_b = np.where(tr_b_mask & (Y_any[:, s] < 0.5))[0]
            r_gpu = feats_cpu[nrm_b, s].to(device)
            M = r_gpu.shape[0]
            r_hwmc = r_gpu.permute(2, 3, 0, 1).reshape(HW, M, C).contiguous()
            del r_gpu
            b_to_m = {int(b): mi for mi, b in enumerate(nrm_b)}
            q_gpu = feats_cpu[tr_b, s].to(device)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V_tr, C)
            best_sim = torch.full((HW, V_tr), -1e4, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V_tr, 3), -1e4, device=device, dtype=torch.float16)
            best_m = torch.zeros((HW, V_tr), device=device, dtype=torch.long)
            best_sh = torch.zeros((HW, V_tr), device=device, dtype=torch.long)
            self_cols = [vi for vi, bi in enumerate(tr_b) if int(bi) in b_to_m]
            self_mids = [b_to_m[int(tr_b[vi])] for vi in self_cols]
            sc_t = torch.tensor(self_cols, device=device, dtype=torch.long)
            sm_t = torch.tensor(self_mids, device=device, dtype=torch.long)

            for si, (dy, dx) in enumerate(shifts):
                ry = (yy_all - dy).clamp(0, H - 1)
                rx = (xx_all - dx).clamp(0, W - 1)
                r_sh = r_hwmc[ry * W + rx]
                sims = torch.bmm(qf, r_sh.transpose(1, 2))
                if len(self_cols) > 0:
                    sims[:, sc_t, sm_t] = -1e4
                ms, am = sims.max(dim=2)
                better = ms > best_sim
                best_sim = torch.where(better, ms, best_sim)
                best_m = torch.where(better, am, best_m)
                best_sh = torch.where(better, torch.full_like(am, si), best_sh)
                ts3 = torch.topk(sims, k=3, dim=2).values
                best_top3 = torch.topk(torch.cat([best_top3, ts3], dim=2), k=3, dim=2).values

            sh_dy = torch.tensor([sh[0] for sh in shifts], device=device)[best_sh]
            sh_dx = torch.tensor([sh[1] for sh in shifts], device=device)[best_sh]
            ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
            rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
            best_ref = r_hwmc[(ry * W + rx).reshape(-1), best_m.reshape(-1)].reshape(H, W, V_tr, C).permute(2, 3, 0, 1)
            dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V_tr, H, W)
            qs, ds, st = pool_self(q_gpu, best_ref, dist_top3)
            for vi, bi in enumerate(tr_b):
                idx = vi * R + s
                qs_all[idx] = qs[vi]; ds_all[idx] = ds[vi]; st_all[idx] = st[vi]
                y_all[idx] = Y_any[bi, s]; hn_all[idx] = HN[bi, s]
            del r_hwmc, q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref, dist_top3
        torch.cuda.empty_cache()
        return qs_all, ds_all, st_all, y_all, hn_all

    # Train 5 Lot-II outer-fold heads per feature mode and evaluate frozen on VisA pcb1-pcb4
    scores_cal  = {fm: {pcb: [] for pcb in PCBS} for fm in FEAT_MODES}
    scores_test = {fm: {pcb: [] for pcb in PCBS} for fm in FEAT_MODES}

    for f_out in range(5):
        tf = time.time()
        tr_b_mask = (F_b != f_out)
        tr_b = np.where(tr_b_mask)[0].tolist()
        Q_norm = build_q_norm(tr_b_mask, tr_b)
        feats_d = extract_lot2_dino(Q_norm, tr_b)
        del Q_norm; gc.collect()
        qs_tr, ds_tr, st_tr, y_tr, hn_tr = compute_lot2_train_r2(feats_d, tr_b_mask)
        del feats_d; gc.collect()

        for fm in FEAT_MODES:
            pkg = fit_flex_head(qs_tr, ds_tr, st_tr, y_tr, hn_tr, fm, seed_base=0)
            for pcb in PCBS:
                c_sc = predict_flex_head(pkg, respacks[f"{pcb}_cal_qs"], respacks[f"{pcb}_cal_ds"], respacks[f"{pcb}_cal_st"])
                t_sc = predict_flex_head(pkg, respacks[f"{pcb}_test_qs"], respacks[f"{pcb}_test_ds"], respacks[f"{pcb}_test_st"])
                scores_cal[fm][pcb].append(c_sc)
                scores_test[fm][pcb].append(t_sc)
        print(f"  [Part 1 Lot-II Outer Fold {f_out}] done in {time.time()-tf:.1f}s", flush=True)

    del dino_m, crops_coarse, padded_all
    torch.cuda.empty_cache(); gc.collect()

    per_target = {}
    macro = {}
    for fm in FEAT_MODES:
        m_list = []
        for pcb in PCBS:
            yt = respacks[f"{pcb}_y_test"].astype(np.float32)
            fold_evals = [eval_scores_full(yt, scores_cal[fm][pcb][f], scores_test[fm][pcb][f]) for f in range(5)]
            ens_cal = np.mean(scores_cal[fm][pcb], axis=0)
            ens_tst = np.mean(scores_test[fm][pcb], axis=0)
            ens_ev  = eval_scores_full(yt, ens_cal, ens_tst)
            entry = {
                "mean_ap": round(float(np.mean([e["ap"] for e in fold_evals])), 2),
                "std_ap": round(float(np.std([e["ap"] for e in fold_evals])), 2),
                "ens_ap": ens_ev["ap"],
                "ens_roc": ens_ev["roc"],
                "B1_mean_rec": round(float(np.mean([e["B1_rec"] for e in fold_evals])), 2),
                "B1_mean_fpr": round(float(np.mean([e["B1_fpr"] for e in fold_evals])), 2),
                "B1_ens_rec": ens_ev["B1_rec"],
                "B1_ens_fpr": ens_ev["B1_fpr"],
                "R_fpr05_ens": ens_ev["R_fpr05"],
                "R_fpr10_ens": ens_ev["R_fpr10"],
                "R_fpr20_ens": ens_ev["R_fpr20"],
                "vs_d_t3_ens": paired_bootstrap_ap(yt, ens_tst, respacks[f"{pcb}_test_t3"]),
            }
            per_target.setdefault(pcb, {})[fm] = entry
            m_list.append(entry)
        macro[fm] = {
            "mean_ap": round(float(np.mean([x["mean_ap"] for x in m_list])), 2),
            "ens_ap": round(float(np.mean([x["ens_ap"] for x in m_list])), 2),
            "ens_roc": round(float(np.mean([x["ens_roc"] for x in m_list])), 2),
            "B1_mean_rec": round(float(np.mean([x["B1_mean_rec"] for x in m_list])), 2),
            "B1_mean_fpr": round(float(np.mean([x["B1_mean_fpr"] for x in m_list])), 2),
            "B1_ens_rec": round(float(np.mean([x["B1_ens_rec"] for x in m_list])), 2),
            "B1_ens_fpr": round(float(np.mean([x["B1_ens_fpr"] for x in m_list])), 2),
            "R_fpr05_ens": round(float(np.mean([x["R_fpr05_ens"] for x in m_list])), 2),
            "R_fpr10_ens": round(float(np.mean([x["R_fpr10_ens"] for x in m_list])), 2),
            "R_fpr20_ens": round(float(np.mean([x["R_fpr20_ens"] for x in m_list])), 2),
        }

    # Direct paired bootstrap comparisons vs Q on each target PCB & pooled
    vs_Q = {}
    for fm in ("D", "S", "QD", "QDS"):
        vs_Q[fm] = {}
        for pcb in PCBS:
            yt = respacks[f"{pcb}_y_test"].astype(np.float32)
            s_fm = np.mean(scores_test[fm][pcb], axis=0)
            s_q  = np.mean(scores_test["Q"][pcb], axis=0)
            vs_Q[fm][pcb] = paired_bootstrap_ap(yt, s_fm, s_q)

    # Also evaluate d_t3 baseline with identical matched-FPR metrics for direct side-by-side table
    dt3_per_pcb = {}
    for pcb in PCBS:
        yt = respacks[f"{pcb}_y_test"].astype(np.float32)
        dt3_per_pcb[pcb] = eval_scores_full(yt, respacks[f"{pcb}_cal_t3"], respacks[f"{pcb}_test_t3"])
    dt3_macro = {k: round(float(np.mean([dt3_per_pcb[p][k] for p in PCBS])), 2) for k in dt3_per_pcb["pcb1"]}

    print(f"=== PART 1 DONE in {time.time()-t0:.1f}s ===", flush=True)
    for fm in FEAT_MODES:
        m = macro[fm]
        print(f"  [Lot-II {fm:3s} -> VisA] MeanAP={m['mean_ap']:5.2f} EnsAP={m['ens_ap']:5.2f} | B1_ens={m['B1_ens_rec']:5.2f}({m['B1_ens_fpr']:4.2f}%) | R@0.5/1/2%={m['R_fpr05_ens']:5.2f}/{m['R_fpr10_ens']:5.2f}/{m['R_fpr20_ens']:5.2f}", flush=True)
    print(f"  [Unlab d_t3      -> VisA] AP={dt3_macro['ap']:5.2f} | B1={dt3_macro['B1_rec']:5.2f}({dt3_macro['B1_fpr']:4.2f}%) | R@0.5/1/2%={dt3_macro['R_fpr05']:5.2f}/{dt3_macro['R_fpr10']:5.2f}/{dt3_macro['R_fpr20']:5.2f}", flush=True)
    return {"elapsed_sec": round(time.time() - t0, 1), "macro": macro, "per_target": per_target, "vs_Q_ens": vs_Q, "unlabeled_dt3": {"macro": dt3_macro, "per_target": dt3_per_pcb}}


# ==============================================================================
# PART 2: Strictly Controlled Fair Few-Shot (Warm-Start vs Scratch) + d_t3
# ==============================================================================
def train_fair_5mlp(Xe_tr, Xt_tr_raw, y_tr, Xe_cal, Xt_cal_raw, Xe_tst, Xt_tst_raw, init_state_dicts=None, seed=42):
    """100% strictly controlled fair comparison:
    - Identical 5-MLP ensemble size (5 MLPs)
    - Identical target StandardScaler on Xt
    - Identical AdamW(lr=5e-4, weight_decay=5e-2), CosineAnnealingLR(T_max=24, eta_min=2e-5)
    - Identical target LogisticRegression (NO extra Lot-II LR blending)
    - Returns BOTH pure 5-MLP scores AND 0.45*target_LR + 0.55*5-MLP scores!
    ONLY initial MLP weights differ (init_state_dicts=5 Lot-II fold MLPs vs None=random)."""
    sc = StandardScaler()
    Xt_tr  = np.clip(sc.fit_transform(Xt_tr_raw), -5.0, 5.0).astype(np.float32)
    Xt_cal = np.clip(sc.transform(Xt_cal_raw), -5.0, 5.0).astype(np.float32)
    Xt_tst = np.clip(sc.transform(Xt_tst_raw), -5.0, 5.0).astype(np.float32)

    pos_ratio = float((y_tr < 0.5).sum() / max((y_tr > 0.5).sum(), 1))
    sw = np.where(y_tr > 0.5, min(pos_ratio, 20.0), 1.0).astype(np.float32)
    lr = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe_tr, Xt_tr * 0.18]), y_tr, sample_weight=sw)
    p_lr_c = lr.predict_proba(np.hstack([Xe_cal, Xt_cal * 0.18]))[:, 1]
    p_lr_v = lr.predict_proba(np.hstack([Xe_tst, Xt_tst * 0.18]))[:, 1]

    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device); sw_t = torch.from_numpy(sw).to(device)
    xe_c = torch.from_numpy(Xe_cal).to(device); xt_c = torch.from_numpy(Xt_cal).to(device)
    xe_v = torch.from_numpy(Xe_tst).to(device); xt_v = torch.from_numpy(Xt_tst).to(device)

    p_mlp_c = np.zeros(len(Xe_cal), dtype=np.float64)
    p_mlp_v = np.zeros(len(Xe_tst), dtype=np.float64)
    for m_i in range(5):
        base.set_seed(seed * 100 + m_i * 17 + 7)
        m = base.ResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        if init_state_dicts is not None:
            m.load_state_dict(init_state_dicts[m_i], strict=True)
        opt = torch.optim.AdamW(m.parameters(), lr=5.0e-4, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24, eta_min=2e-5)
        for _ in range(24):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            p_mlp_c += torch.sigmoid(m(xe_c, xt_c)).cpu().numpy() / 5.0
            p_mlp_v += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / 5.0
        del m
    return (p_mlp_c, p_mlp_v), (0.45 * p_lr_c + 0.55 * p_mlp_c, 0.45 * p_lr_v + 0.55 * p_mlp_v)


def run_part2_fair_fewshot():
    t0 = time.time()
    print("\n=== PART 2: Strictly Controlled Fair Few-Shot Warm-Start vs. Scratch + Unified d_t3 ===", flush=True)
    lot2_ckpts = [
        torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), map_location="cpu", weights_only=False)
        for f in range(5)
    ]
    # Use the first MLP checkpoint from each of the 5 Lot-II outer folds (exact 5-MLP ensemble)
    lot2_init_5 = [ck["mlp_state_dicts"][0] for ck in lot2_ckpts]

    keys_all = ["k0_dino_t3", "k0_dino_t1", "k0_lot2_resd", "full_regimeC"]
    for k in K_LIST:
        keys_all += [f"k{k}_scratch_lrmlp", f"k{k}_warm_lrmlp", f"k{k}_scratch_mlp", f"k{k}_warm_mlp"]

    raw_by_pcb_seed = {pcb: {k: [] for k in keys_all} for pcb in PCBS}

    for pcb in PCBS:
        tp = time.time()
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(pcb)
        N = len(labels)
        nrm_all = np.where(labels < 0.5)[0]
        anom_all = np.where(labels > 0.5)[0]
        rem_nrm = nrm_all[1:].copy()
        rng = np.random.default_rng(42)
        rng.shuffle(rem_nrm)
        ref_nrm  = np.sort(rem_nrm[:400])
        cal_nrm  = np.sort(rem_nrm[400:600])
        test_nrm = np.sort(rem_nrm[600:])

        tr_mask = np.zeros(N, dtype=bool); tr_mask[ref_nrm] = True
        active_idx = sorted(list(set(ref_nrm.tolist()) | set(cal_nrm.tolist()) | set(test_nrm.tolist()) | set(anom_all.tolist())))
        _, Q_336, _, _, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_idx)
        feats_d = torch.zeros((N, 1024, 24, 24), dtype=torch.float16)
        base.DINO_MODEL.to(device)
        Q_act_d = Q_336[active_idx]
        od = []
        with torch.no_grad():
            for i in range(0, len(Q_act_d), 12):
                x = (torch.from_numpy(Q_act_d[i:i + 12]).to(device) - base.IM_MEAN) / base.IM_STD
                with torch.amp.autocast("cuda"):
                    outs = base.DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
                fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
                od.append(fc)
        base.DINO_MODEL.cpu()
        cat_d = torch.cat(od, dim=0)
        for ki, bi in enumerate(active_idx):
            feats_d[bi] = cat_d[ki]
        del s1_336, Q_336, Q_act_d, od, cat_d; torch.cuda.empty_cache()

        ev = fsmod.compute_residuals_chunked_with_loo(
            feats_d, ref_nrm,
            {"ref_loo": (ref_nrm.tolist(), True), "cal": (cal_nrm.tolist(), False), "test_nrm": (test_nrm.tolist(), False), "anom": (anom_all.tolist(), False)},
            r=2, chunk_v=48,
        )
        del feats_d; torch.cuda.empty_cache(); gc.collect()

        Xe_ref, Xt_ref = fsmod.pack_xy(ev["ref_loo"])
        Xe_cal, Xt_cal = fsmod.pack_xy(ev["cal"])
        Xe_tn, Xt_tn   = fsmod.pack_xy(ev["test_nrm"])
        Xe_an, Xt_an   = fsmod.pack_xy(ev["anom"])

        l2_cal = np.mean([xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), ev["cal"]) for f in range(5)], axis=0)
        l2_tn  = np.mean([xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), ev["test_nrm"]) for f in range(5)], axis=0)
        l2_an  = np.mean([xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), ev["anom"]) for f in range(5)], axis=0)

        oofs_t = np.load(os.path.join(VISA_E2E_OUT, f"visa_e2e_{pcb}_oofs.npz"))
        rc_cal = oofs_t["4x_Lite_Residual_Nested"][cal_nrm]
        rc_tn  = oofs_t["4x_Lite_Residual_Nested"][test_nrm]
        rc_an  = oofs_t["4x_Lite_Residual_Nested"][anom_all]

        for sd in SEEDS:
            rng_s = np.random.default_rng(sd)
            perm_a = rng_s.permutation(len(anom_all))
            sup_pool = perm_a[:20]
            tst_a_i  = perm_a[20:]
            y_tst = np.concatenate([np.zeros(len(test_nrm), dtype=np.float32), np.ones(len(tst_a_i), dtype=np.float32)])
            Xe_tst = np.vstack([Xe_tn, Xe_an[tst_a_i]])
            Xt_tst = np.vstack([Xt_tn, Xt_an[tst_a_i]])

            raw_by_pcb_seed[pcb]["k0_dino_t3"].append(eval_scores_full(y_tst, ev["cal"]["t3"], np.concatenate([ev["test_nrm"]["t3"], ev["anom"]["t3"][tst_a_i]])))
            raw_by_pcb_seed[pcb]["k0_dino_t1"].append(eval_scores_full(y_tst, ev["cal"]["t1"], np.concatenate([ev["test_nrm"]["t1"], ev["anom"]["t1"][tst_a_i]])))
            raw_by_pcb_seed[pcb]["k0_lot2_resd"].append(eval_scores_full(y_tst, l2_cal, np.concatenate([l2_tn, l2_an[tst_a_i]])))
            raw_by_pcb_seed[pcb]["full_regimeC"].append(eval_scores_full(y_tst, rc_cal, np.concatenate([rc_tn, rc_an[tst_a_i]])))

            for k in K_LIST:
                sup_k = sup_pool[:k]
                Xe_tr = np.vstack([Xe_ref, Xe_an[sup_k]])
                Xt_tr = np.vstack([Xt_ref, Xt_an[sup_k]])
                y_tr  = np.concatenate([np.zeros(len(ref_nrm), dtype=np.float32), np.ones(k, dtype=np.float32)])

                (sm_c, sm_v), (sl_c, sl_v) = train_fair_5mlp(Xe_tr, Xt_tr, y_tr, Xe_cal, Xt_cal, Xe_tst, Xt_tst, init_state_dicts=None, seed=sd)
                (wm_c, wm_v), (wl_c, wl_v) = train_fair_5mlp(Xe_tr, Xt_tr, y_tr, Xe_cal, Xt_cal, Xe_tst, Xt_tst, init_state_dicts=lot2_init_5, seed=sd)

                raw_by_pcb_seed[pcb][f"k{k}_scratch_mlp"].append(eval_scores_full(y_tst, sm_c, sm_v))
                raw_by_pcb_seed[pcb][f"k{k}_warm_mlp"].append(eval_scores_full(y_tst, wm_c, wm_v))
                raw_by_pcb_seed[pcb][f"k{k}_scratch_lrmlp"].append(eval_scores_full(y_tst, sl_c, sl_v))
                raw_by_pcb_seed[pcb][f"k{k}_warm_lrmlp"].append(eval_scores_full(y_tst, wl_c, wl_v))
        print(f"  [Part 2 {pcb} in {time.time()-tp:.1f}s] d_t3 AP={np.mean([r['ap'] for r in raw_by_pcb_seed[pcb]['k0_dino_t3']]):.2f} | k5 Scr/Warm(LR+5MLP)={np.mean([r['ap'] for r in raw_by_pcb_seed[pcb]['k5_scratch_lrmlp']]):.2f}/{np.mean([r['ap'] for r in raw_by_pcb_seed[pcb]['k5_warm_lrmlp']]):.2f} | Pure5MLP={np.mean([r['ap'] for r in raw_by_pcb_seed[pcb]['k5_scratch_mlp']]):.2f}/{np.mean([r['ap'] for r in raw_by_pcb_seed[pcb]['k5_warm_mlp']]):.2f}", flush=True)

    per_pcb = {}
    macro = {}
    for pcb in PCBS:
        per_pcb[pcb] = {}
        for key in keys_all:
            rows = raw_by_pcb_seed[pcb][key]
            per_pcb[pcb][key] = {
                "ap_mean": round(float(np.mean([r["ap"] for r in rows])), 2),
                "ap_std": round(float(np.std([r["ap"] for r in rows])), 2),
                "roc_mean": round(float(np.mean([r["roc"] for r in rows])), 2),
                "B1_rec_mean": round(float(np.mean([r["B1_rec"] for r in rows])), 2),
                "B1_rec_std": round(float(np.std([r["B1_rec"] for r in rows])), 2),
                "B1_fpr_mean": round(float(np.mean([r["B1_fpr"] for r in rows])), 2),
                "B2_rec_mean": round(float(np.mean([r["B2_rec"] for r in rows])), 2),
                "B2_fpr_mean": round(float(np.mean([r["B2_fpr"] for r in rows])), 2),
                "R_fpr10_mean": round(float(np.mean([r["R_fpr10"] for r in rows])), 2),
            }
    for key in keys_all:
        # True macro-across-seeds SD (compute 4-PCB macro per seed s=0..4, then take mean & std across 5 seeds!)
        seed_macro_ap = [float(np.mean([raw_by_pcb_seed[p][key][si]["ap"] for p in PCBS])) for si in range(len(SEEDS))]
        seed_macro_r1 = [float(np.mean([raw_by_pcb_seed[p][key][si]["B1_rec"] for p in PCBS])) for si in range(len(SEEDS))]
        macro[key] = {
            "ap_mean": round(float(np.mean(seed_macro_ap)), 2),
            "ap_macro_seed_std": round(float(np.std(seed_macro_ap)), 2),
            "ap_mean_layout_std": round(float(np.mean([per_pcb[p][key]["ap_std"] for p in PCBS])), 2),
            "roc_mean": round(float(np.mean([per_pcb[p][key]["roc_mean"] for p in PCBS])), 2),
            "B1_rec_mean": round(float(np.mean(seed_macro_r1)), 2),
            "B1_rec_macro_seed_std": round(float(np.std(seed_macro_r1)), 2),
            "B1_rec_mean_layout_std": round(float(np.mean([per_pcb[p][key]["B1_rec_std"] for p in PCBS])), 2),
            "B1_fpr_mean": round(float(np.mean([per_pcb[p][key]["B1_fpr_mean"] for p in PCBS])), 2),
            "B2_rec_mean": round(float(np.mean([per_pcb[p][key]["B2_rec_mean"] for p in PCBS])), 2),
            "B2_fpr_mean": round(float(np.mean([per_pcb[p][key]["B2_fpr_mean"] for p in PCBS])), 2),
            "R_fpr10_mean": round(float(np.mean([per_pcb[p][key]["R_fpr10_mean"] for p in PCBS])), 2),
            "per_pcb_ap": {p: per_pcb[p][key]["ap_mean"] for p in PCBS},
        }
    print(f"=== PART 2 DONE in {time.time()-t0:.1f}s ===", flush=True)
    for key in keys_all:
        m = macro[key]
        print(f"  [{key:18s}] AP={m['ap_mean']:5.2f}±{m['ap_macro_seed_std']:.2f}(seed) | B1={m['B1_rec_mean']:5.2f}±{m['B1_rec_macro_seed_std']:.2f}/{m['B1_fpr_mean']:.2f}% | B2={m['B2_rec_mean']:5.2f}/{m['B2_fpr_mean']:.2f}% | R@1%={m['R_fpr10_mean']:5.2f}", flush=True)
    return {"elapsed_sec": round(time.time() - t0, 1), "macro": macro, "per_pcb": per_pcb}


# ==============================================================================
# PART 3: Matched-FPR Retrospective Recall (VisA->VisA & Lot-II->VisA)
#         + Exact Unified Inner-OOF 1.00% Threshold Verification for Lot-II Fused
# ==============================================================================
# Note: The archived p1_final_reviewer_controls_a5000.json preserves an earlier
# diagnostic uncentered C=1.0 check under key "true_nested_*". Authoritative
# Table 10 thresholds use the exact equal-weight-centered L2 combiner from
# exp_tvc_zero_leak_5x4_e2e.py (archived in p0_p1_exact_unification_a5000.json).
def fit_nn_l2_lr_centered(X_tr, y_tr, reg_l2=0.5):
    """Exact equal-weight-centered L2 non-negative combiner matching exp_tvc_zero_leak_5x4_e2e.py."""
    X_tr = np.asarray(X_tr, dtype=np.float64); y_tr = np.asarray(y_tr, dtype=np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xs = (X_tr - mu) / sd
    d = Xs.shape[1]
    w0 = np.full(d, 1.0 / d)
    def loss_fn(params):
        w, b = params[:d], params[d]
        z = Xs @ w + b
        bce = np.mean(np.logaddexp(0.0, z) - y_tr * z)
        return float(bce + reg_l2 * np.sum((w - w0) ** 2))
    bounds = [(0.0, 4.0)] * d + [(-10.0, 10.0)]
    res = minimize(loss_fn, np.concatenate([w0, [-1.5]]), method="L-BFGS-B", bounds=bounds)
    return mu, sd, res.x[:d], float(res.x[d])


def run_part3_matched_fpr_and_inner_oof_thr(visa_only=False):
    t0 = time.time()
    print("\n=== PART 3: Matched-FPR Retrospective Recall + Exact Unified Inner-OOF 1.00% Threshold Audit ===", flush=True)
    lot2_pkgs = {f: json.load(open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json"))) for f in range(5)}
    mode_to_l2 = {
        "Branch1": "4x_Branch1_Nested",
        "Lite_Scalar": "4x_Lite_Scalar_Nested",
        "Lite_Residual": "4x_Lite_Residual_Nested",
        "Lite_Residual_FDSS": "4x_Lite_Residual_FDSS_Nested",
    }

    nested_inner_thr = {f: {} for f in range(5)}
    if not visa_only:
        # 3A: Exact inner-4-fold OOF thresholds (1.65% & 1.00%) matching exp_p0_p1_exact_unification_a5000.py
        oofs_l2 = np.load(os.path.join(LOT2_ROOT, "tvc_zero_leak_5x4_oofs.npz"))
        Y_any = oofs_l2["Y_any"].reshape(-1)
        valid_bnums = oofs_l2["valid_bnums"]
        F_flat = np.repeat(valid_bnums, 10) % 5
        reg_grid = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)
        for f_out in range(5):
            inner_folds = [fi for fi in range(5) if fi != f_out]
            recs = {}
            ys = {}
            for fi in inner_folds:
                tag = f"{min(f_out, fi)}_{max(f_out, fi)}"
                d = np.load(os.path.join(LOT2_ROOT, "zero_leak_5x4_cache", f"split_excl_{tag}.npz"))
                recs[fi] = {k: d[f"f{fi}_{k}"] for k in ("s128_4x", "s192_4x", "hr22_4x", "fdss_4x", "d_t1", "d_t3", "w_t1", "w_t3", "res_d", "res_w")}
                ys[fi] = Y_any[F_flat == fi]
            y_in = np.concatenate([ys[fi] for fi in inner_folds])
            f_in_arr = np.concatenate([np.full(len(ys[fi]), fi, dtype=np.int32) for fi in inner_folds])
            nrm_m = (y_in < 0.5)
            for mode, l2k in mode_to_l2.items():
                X_in = np.vstack([l2mod.make_lot2_features(recs[fi], mode) for fi in inner_folds])
                best_ap, best_in_p = -1.0, None
                for reg in reg_grid:
                    in_p = np.zeros(len(y_in), dtype=np.float64)
                    for fi in inner_folds:
                        m_tr = (f_in_arr != fi); m_va = (f_in_arr == fi)
                        mu, sd, w, b = fit_nn_l2_lr_centered(X_in[m_tr], y_in[m_tr], reg_l2=reg)
                        in_p[m_va] = base.sig(((X_in[m_va] - mu) / sd) @ w + b)
                    ap_v = float(average_precision_score(y_in, in_p))
                    if ap_v > best_ap:
                        best_ap, best_in_p = ap_v, in_p
                arr_nrm = best_in_p[nrm_m]
                nested_inner_thr[f_out][mode] = {
                    "saved_thr_165": round(float(lot2_pkgs[f_out][l2k]["thr_165"]), 6),
                    "exact_centered_165": round(float(np.quantile(arr_nrm, 1.0 - 0.0165)), 6),
                    "exact_centered_100": round(float(np.quantile(arr_nrm, 0.99)), 6),
                }

    # 3B: Re-score exact unified VisA->VisA and Lot-II->VisA targets to get R@FPR<=0.5%, 1.0%, 2.0%
    #     AND exact Lot-II Regime A 1.00% under true_nested_100!
    MODES = ["DINOv2L_Scalar_t3", "DINOv2L_Scalar_t1", "ResHead_DINOv2L_Only", "Branch1", "Lite_Scalar", "Lite_Residual", "Lite_Residual_FDSS"]
    visa_pkgs = {
        p: [json.load(open(os.path.join(VISA_E2E_OUT, "weights", p, f"outer_fold{f}_fusion_pkg.json"))) for f in range(5)]
        for p in PCBS
    }
    v2v_scores = {m: {f"{s}_to_{t}": [] for s in PCBS for t in PCBS if s != t} for m in MODES}
    l2v_scores = {m: {t: [] for t in PCBS} for m in MODES}
    y_by_tgt = {}

    for tgt in PCBS:
        tb = uni.build_bundle_and_dino_maps(tgt)
        y_by_tgt[tgt] = tb["labels"][tb["test_idx"]].astype(np.float32)
        for src in PCBS:
            if src == tgt:
                continue
            pk = f"{src}_to_{tgt}"
            for f_src in range(5):
                recs = xfer.score_target_with_source_fold(src, f_src, tb)
                pkg = visa_pkgs[src][f_src]
                for mode in MODES:
                    if mode == "DINOv2L_Scalar_t3":
                        sc_t = recs["test"]["d_t3"].astype(np.float64)
                    elif mode == "DINOv2L_Scalar_t1":
                        sc_t = recs["test"]["d_t1"].astype(np.float64)
                    elif mode == "ResHead_DINOv2L_Only":
                        sc_t = recs["test"]["res_d"].astype(np.float64)
                    else:
                        p = pkg["tta_4x"][mode]
                        mu = np.array(p["mu"], dtype=np.float64); sd = np.array(p["sd"], dtype=np.float64)
                        w  = np.array(p["w"], dtype=np.float64);  b  = float(p["b"])
                        sc_t = base.sig(((base.make_features(recs["test"], mode, "4x") - mu) / sd) @ w + b)
                    v2v_scores[mode][pk].append(sc_t)
        for f_src in range(5):
            recs = uni.score_target_with_lot2_fold_exact(f_src, tb)
            pkg = lot2_pkgs[f_src]
            for mode in MODES:
                if mode == "DINOv2L_Scalar_t3":
                    sc_t = recs["test"]["d_t3"].astype(np.float64)
                elif mode == "DINOv2L_Scalar_t1":
                    sc_t = recs["test"]["d_t1"].astype(np.float64)
                elif mode == "ResHead_DINOv2L_Only":
                    sc_t = recs["test"]["res_d"].astype(np.float64)
                else:
                    p = pkg[mode_to_l2[mode]]
                    mu = np.array(p["mu"], dtype=np.float64); sd = np.array(p["sd"], dtype=np.float64)
                    w  = np.array(p["w"], dtype=np.float64);  b  = float(p["b"])
                    sc_t = base.sig(((l2mod.make_lot2_features(recs["test"], mode) - mu) / sd) @ w + b)
                l2v_scores[mode][tgt].append(sc_t)
        del tb; torch.cuda.empty_cache(); gc.collect()

    v2v_matched = {}
    for m in MODES:
        r05_m, r10_m, r20_m, r05_e, r10_e, r20_e = [], [], [], [], [], []
        for s in PCBS:
            for t in PCBS:
                if s == t: continue
                yt = y_by_tgt[t]
                fs = v2v_scores[m][f"{s}_to_{t}"]
                r05_m.append(np.mean([recall_at_fpr_cap(yt, sc, 0.005) for sc in fs]))
                r10_m.append(np.mean([recall_at_fpr_cap(yt, sc, 0.010) for sc in fs]))
                r20_m.append(np.mean([recall_at_fpr_cap(yt, sc, 0.020) for sc in fs]))
                ens = np.mean(fs, axis=0)
                r05_e.append(recall_at_fpr_cap(yt, ens, 0.005))
                r10_e.append(recall_at_fpr_cap(yt, ens, 0.010))
                r20_e.append(recall_at_fpr_cap(yt, ens, 0.020))
        v2v_matched[m] = {
            "R05_mean": round(float(np.mean(r05_m)), 2), "R10_mean": round(float(np.mean(r10_m)), 2), "R20_mean": round(float(np.mean(r20_m)), 2),
            "R05_ens": round(float(np.mean(r05_e)), 2),  "R10_ens": round(float(np.mean(r10_e)), 2),  "R20_ens": round(float(np.mean(r20_e)), 2),
        }

    l2v_matched = {}
    l2v_true_A100 = {}
    for m in MODES:
        r05_m, r10_m, r20_m, r05_e, r10_e, r20_e = [], [], [], [], [], []
        a100_recs, a100_fprs = [], []
        for t in PCBS:
            yt = y_by_tgt[t]; yb = (yt > 0.5)
            fs = l2v_scores[m][t]
            r05_m.append(np.mean([recall_at_fpr_cap(yt, sc, 0.005) for sc in fs]))
            r10_m.append(np.mean([recall_at_fpr_cap(yt, sc, 0.010) for sc in fs]))
            r20_m.append(np.mean([recall_at_fpr_cap(yt, sc, 0.020) for sc in fs]))
            ens = np.mean(fs, axis=0)
            r05_e.append(recall_at_fpr_cap(yt, ens, 0.005))
            r10_e.append(recall_at_fpr_cap(yt, ens, 0.010))
            r20_e.append(recall_at_fpr_cap(yt, ens, 0.020))
            if (not visa_only) and (m in mode_to_l2):
                for f in range(5):
                    thr = nested_inner_thr[f][m]["exact_centered_100"]
                    a100_recs.append(100.0 * float(((fs[f] >= thr) & yb).sum()) / int(yb.sum()))
                    a100_fprs.append(100.0 * float(((fs[f] >= thr) & (~yb)).sum()) / int((~yb).sum()))
        l2v_matched[m] = {
            "R05_mean": round(float(np.mean(r05_m)), 2), "R10_mean": round(float(np.mean(r10_m)), 2), "R20_mean": round(float(np.mean(r20_m)), 2),
            "R05_ens": round(float(np.mean(r05_e)), 2),  "R10_ens": round(float(np.mean(r10_e)), 2),  "R20_ens": round(float(np.mean(r20_e)), 2),
        }
        if (not visa_only) and (m in mode_to_l2):
            l2v_true_A100[m] = {"A100_exact_centered_rec": round(float(np.mean(a100_recs)), 2), "A100_exact_centered_fpr": round(float(np.mean(a100_fprs)), 2)}

    print(f"=== PART 3 DONE in {time.time()-t0:.1f}s ===", flush=True)
    for m in MODES:
        print(f"  [V2V {m:20s}] R@0.5/1/2% Ens = {v2v_matched[m]['R05_ens']:5.2f} / {v2v_matched[m]['R10_ens']:5.2f} / {v2v_matched[m]['R20_ens']:5.2f} | L2V Ens = {l2v_matched[m]['R05_ens']:5.2f} / {l2v_matched[m]['R10_ens']:5.2f} / {l2v_matched[m]['R20_ens']:5.2f}", flush=True)
    print("  [Exact Centered Inner-OOF A100 Check]:", l2v_true_A100, flush=True)
    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "visa_to_visa_matched_fpr": v2v_matched,
        "lot2_to_visa_matched_fpr": l2v_matched,
        "lot2_fused_exact_centered_inner_oof_thr": nested_inner_thr,
        "lot2_fused_exact_centered_A100": l2v_true_A100,
    }


def main():
    parser = argparse.ArgumentParser(description="P1 Reviewer Controls (supports --visa-only for public reproduction)")
    parser.add_argument("--visa-only", action="store_true", help="Skip proprietary Lot-II raw-image/cache parts and run Part 2 (Table 12 fair few-shot) + Part 3B (public VisA matched-FPR controls) using public VisA + Release Lot-II weights.")
    args = parser.parse_args()
    t_all = time.time()
    base.DINO_MODEL.cpu(); base.WRN_MODEL.cpu(); torch.cuda.empty_cache()
    res = {
        "experiment": "P1 Final Reviewer Controls: Cross-Domain Q/D/S Transfer, Strictly Fair Few-Shot Warm-Start vs Scratch + d_t3, Matched-FPR Retrospective Recall, and Nested Inner-OOF 1% Threshold Audit",
        "visa_only": bool(args.visa_only),
    }
    if not args.visa_only:
        res["part1_cross_domain_qds_lot2_to_visa"] = run_part1_cross_domain_qds()
        with open(OUT_JSON, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)
    res["part2_fair_fewshot_with_dt3"] = run_part2_fair_fewshot()
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)
    res["part3_matched_fpr_and_nested_thr"] = run_part3_matched_fpr_and_inner_oof_thr(visa_only=args.visa_only)
    res["total_elapsed_sec"] = round(time.time() - t_all, 1)
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nALL REVIEWER CONTROLS SAVED -> {OUT_JSON} ({res['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
