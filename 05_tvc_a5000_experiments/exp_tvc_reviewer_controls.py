# -*- coding: utf-8 -*-
"""
Fast Vectorized Reviewer Controls on Lot-II (179 boards / 1,790 connectors, board-grouped 5-fold CV):
  Control A (Reviewer Major #1 — Zero Per-Slot Labeling):
      Exact Table 2(b) comparison (Other-slot r=0,2 vs Same-slot r=0,1,2,3,global) on DINOv2-Large (24x45, blk 11+17, K_nn=3)
      using ONLY the 22-31 completely defect-free training boards per fold (zero per-slot annotation!).
  Control B (Reviewer Major #3 — Board-Level Training-Locked Operating Point):
      Board-level ROC/PR, board recall (/144), correct-slot defective board localization (/144),
      and defect-free board false alarms (/35) using thresholds locked strictly on training-fold defect-free boards.
  Control C (Supervised Residual Scope Control — r=0 vs r=2 vs r=inf):
      100% GPU-vectorized residual pooling comparing rigid (r=0), bounded local (r=2), and same-slot global (r=inf)
      residuals under identical split, DINOv2-Large bank, supervised head (L2-LR + 3-seed MLP), and locked threshold.
"""
import os, json, time, random, gc
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda"
gpu_name = torch.cuda.get_device_name(0)
print(f"=== FAST VECTORIZED REVIEWER CONTROLS on {gpu_name} ===", flush=True)

BASE = r"D:\pcba_b4_inference_20261123"
kr   = np.load(os.path.join(BASE, "improved_model_v9", "v9_local_kref_224x420.npz"))
v7   = np.load(os.path.join(BASE, "improved_model_v7", "v7_grand_dualclass_oof.npz"))
v11  = np.load(os.path.join(BASE, "improved_model_v11", "v11_grand_dualclass_oof.npz"))
v13  = np.load(os.path.join(BASE, "improved_model_v13", "v13_grand_dualclass_oof.npz"))
fdss = np.load(os.path.join(BASE, "improved_model_v13", "reviewer_experiments", "a5000_repro", "dsp_part11_fdss_oof.npz"))

valid_bnums = kr["valid_bnums"]
Q_rgb = kr["Q_rgb"]
Y_any = kr["Y_any"].astype(np.float32)
HN    = kr["HARD_NEG"].astype(np.float32)
M_v7  = v7["M_v7_56x105"]
P_b1  = v7["p_any_v7"].reshape(Y_any.shape).astype(np.float64)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
Ya_f = Y_any.reshape(-1)
HN_f = HN.reshape(-1)
yt_2d = (Y_any > 0.5)
def_b_mask = yt_2d.any(axis=1)   # 144 defective boards
nrm_b_mask = ~def_b_mask         # 35 defect-free boards

def eval_conn(sc_2d):
    yt_f = yt_2d.reshape(-1); sc_f = sc_2d.reshape(-1).astype(np.float64)
    roc = round(100.0 * float(roc_auc_score(yt_f, sc_f)), 2)
    pr  = round(100.0 * float(average_precision_score(yt_f, sc_f)), 2)
    o = np.argsort(-sc_f, kind="mergesort"); yo, so = yt_f[o], sc_f[o]
    c = np.r_[np.where(so[:-1] != so[1:])[0], len(so) - 1]
    tp_c, fp_c = np.cumsum(yo)[c], np.cumsum(~yo)[c]
    v = np.where(fp_c <= 30)[0]
    thr30 = float(so[c[v[-1]]]) if len(v) else float(sc_f.max() + 1.0)
    pred30 = (sc_2d >= thr30)
    r30 = round(100.0 * int((pred30 & yt_2d).sum()) / int(yt_2d.sum()), 2)
    def_hit = int((pred30 & yt_2d).any(axis=1)[def_b_mask].sum())
    nrm_fa  = int(pred30.any(axis=1)[nrm_b_mask].sum())
    return {"roc": roc, "pr": pr, "r30": r30, "def_brds_fp30": def_hit, "nrm_fa_fp30": nrm_fa}

def paired_bootstrap_pr(sc_a, sc_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yt = (Y_any[idx].reshape(-1) > 0.5)
        diffs.append(100.0 * (average_precision_score(yt, sc_a[idx].reshape(-1)) - average_precision_score(yt, sc_b[idx].reshape(-1))))
    arr = np.array(diffs)
    p = float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))
    return {"delta_pr_pp": round(float(arr.mean()), 2), "ci95": [round(float(np.percentile(arr, 2.5)), 2), round(float(np.percentile(arr, 97.5)), 2)], "p": round(p, 4)}

# ==============================================================================
# CONTROL B: BOARD-LEVEL TRAINING-LOCKED OPERATING POINTS (TABLE 3(a) MODELS)
# ==============================================================================
print("\n=== CONTROL B: BOARD-LEVEL TRAINING-LOCKED OPERATING POINTS (5-FOLD CV) ===", flush=True)
board_models = {
    "Branch1_SOD_HR":   v7["p_any_v7"].reshape(N, R).astype(np.float64),
    "Lite_Br1_Shift":   v11["p_any_v11"].reshape(N, R).astype(np.float64),
    "Lite_plus_FDSS":   fdss["oa_lite_p"].reshape(N, R).astype(np.float64),
    "Full_no_FDSS":     v13["p_any_v13"].reshape(N, R).astype(np.float64),
    "Full_plus_FDSS":   fdss["oa_full_p"].reshape(N, R).astype(np.float64),
}
control_b = {}
for mname, sc_2d in board_models.items():
    b_sc = sc_2d.max(axis=1)
    b_roc = round(100.0 * float(roc_auc_score(def_b_mask, b_sc)), 2)
    b_pr  = round(100.0 * float(average_precision_score(def_b_mask, b_sc)), 2)
    # Lock threshold strictly on training-fold defect-free boards (22-31 boards per fold):
    # (1) 80th percentile (~20% target board FA) and (2) 85th percentile (~15% target board FA) and (3) 90th percentile (~10% target board FA)
    ops = {}
    for q_pct, tag in [(80, "tr_nrm_brd_q80"), (85, "tr_nrm_brd_q85"), (90, "tr_nrm_brd_q90")]:
        pred_2d = np.zeros((N, R), dtype=bool)
        for fold in range(5):
            va_b = (valid_bnums % 5) == fold
            tr_nrm_b = (~va_b) & nrm_b_mask
            thr = float(np.percentile(b_sc[tr_nrm_b], q_pct))
            pred_2d[va_b] = (sc_2d[va_b] >= thr)
        any_hit = int(pred_2d.any(axis=1)[def_b_mask].sum())
        corr_hit = int((pred_2d & yt_2d).any(axis=1)[def_b_mask].sum())
        nrm_fa = int(pred_2d.any(axis=1)[nrm_b_mask].sum())
        conn_rec = round(100.0 * int((pred_2d & yt_2d).sum()) / int(yt_2d.sum()), 2)
        conn_fpr = round(100.0 * int((pred_2d & (~yt_2d)).sum()) / int((~yt_2d).sum()), 2)
        ops[tag] = {
            "board_recall_pct": round(100.0 * any_hit / int(def_b_mask.sum()), 2),
            "board_recall_cnt": f"{any_hit}/144",
            "correct_slot_brd_pct": round(100.0 * corr_hit / int(def_b_mask.sum()), 2),
            "correct_slot_brd_cnt": f"{corr_hit}/144",
            "nrm_brd_fa_pct": round(100.0 * nrm_fa / int(nrm_b_mask.sum()), 2),
            "nrm_brd_fa_cnt": f"{nrm_fa}/35",
            "conn_rec": conn_rec,
            "conn_fpr": conn_fpr,
        }
    control_b[mname] = {"board_roc": b_roc, "board_pr": b_pr, "locked_ops": ops}
    o85 = ops["tr_nrm_brd_q85"]
    o80 = ops["tr_nrm_brd_q80"]
    print(f"  {mname:16s} | Brd ROC/PR={b_roc:5.2f}/{b_pr:5.2f} | Q85: BrdRec={o85['board_recall_cnt']} ({o85['board_recall_pct']}%), CorrSlot={o85['correct_slot_brd_cnt']} ({o85['correct_slot_brd_pct']}%), NormFA={o85['nrm_brd_fa_cnt']} ({o85['nrm_brd_fa_pct']}%), ConnRec={o85['conn_rec']}% | Q80: BrdRec={o80['board_recall_cnt']} CorrSlot={o80['correct_slot_brd_cnt']} NormFA={o80['nrm_brd_fa_cnt']}", flush=True)

# ==============================================================================
# EXTRACT FIXED-WEIGHT DINOv2-LARGE (24x45, BLOCKS 11+17) ONCE
# ==============================================================================
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
H, W, C = 24, 45, 1024
HW = H * W
Q_flat = Q_rgb.reshape(n_tot, 3, 224, 420)

print("\nExtracting fixed-weight DINOv2-Large-Reg4 (24x45, blocks 11+17)...", flush=True)
dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()
F_all = torch.empty((n_tot, C, H, W), dtype=torch.float16, device="cpu")
with torch.no_grad():
    for s in range(0, n_tot, 8):
        x = torch.from_numpy(Q_flat[s:s+8]).to(device).float() / 255.0
        x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        F_all[s:s+8] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
del dl; torch.cuda.empty_cache(); gc.collect()
F_all = F_all.view(N, R, C, H, W)
print(f"Extracted DINOv2-L in {time.time()-t0:.1f}s", flush=True)

# ==============================================================================
# CONTROL A: ALL-NORMAL-BOARDS-ONLY (22-31 BOARDS, ZERO PER-SLOT LABELING!)
# Exact Table 2(b) protocol (same backbone, K_nn=3, 1-cell border, top-3 cells)
# ==============================================================================
print("\n=== CONTROL A: ALL-NORMAL-BOARDS BANK ONLY (22-31 BOARDS, ZERO PER-SLOT LABELS) ===", flush=True)
fold_nrm_counts = [int((~((valid_bnums % 5) == f) & nrm_b_mask).sum()) for f in range(5)]
print(f"  Defect-free training boards per fold: {fold_nrm_counts} (min={min(fold_nrm_counts)}, max={max(fold_nrm_counts)})", flush=True)

@torch.no_grad()
def run_all_normal_boards(other_slot=False, rad=0):
    """rad >= 0: bounded local window; rad == -1: unbounded global search."""
    maps = np.zeros((N, R, H, W), dtype=np.float32)
    rng = np.random.default_rng(42)
    shifts = None if rad < 0 else [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_all_nrm = np.where(((valid_bnums % 5) != fold) & nrm_b_mask)[0]
        M = len(tr_all_nrm)
        for sl in range(R):
            if other_slot:
                # Sample M normal connectors strictly from OTHER slots (s' != s) on the same all-normal training boards
                other_sls = [o for o in range(R) if o != sl]
                cand_r = torch.cat([F_all[tr_all_nrm, o] for o in other_sls], dim=0)  # (9*M, C, H, W)
                sel = rng.choice(cand_r.shape[0], size=M, replace=False)
                r_gpu = cand_r[sel].to(device)
            else:
                r_gpu = F_all[tr_all_nrm, sl].to(device)  # (M, C, H, W)
            q_gpu = F_all[va_b, sl].to(device)
            V = q_gpu.shape[0]
            if rad >= 0:
                qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
                bk = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
                for dy, dx in shifts:
                    rs = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
                    rf = rs.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                    if dy or dx:
                        idx = torch.arange(HW, device=device)
                        yy, xx = idx // W, idx % W
                        bad_hw = ((yy - dy) < 0) | ((yy - dy) >= H) | ((xx - dx) < 0) | ((xx - dx) >= W)
                    else:
                        bad_hw = None
                    for h0 in range(0, HW, 540):
                        h1 = min(HW, h0 + 540)
                        sims = torch.bmm(qf[h0:h1], rf[h0:h1])
                        if bad_hw is not None and bad_hw[h0:h1].any():
                            sims[bad_hw[h0:h1]] = -2.0
                        ts = torch.topk(sims, k=3, dim=2).values
                        bk[h0:h1] = torch.topk(torch.cat([bk[h0:h1], ts], dim=2), k=3, dim=2).values
                maps[va_b, sl] = (1.0 - bk.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W).cpu().numpy()
                del qf, bk
            else:
                bank_T = r_gpu.permute(1, 0, 2, 3).reshape(C, -1).contiguous()
                q_2d = q_gpu.permute(0, 2, 3, 1).reshape(V * HW, C).contiguous()
                top3_all = torch.empty((V * HW, 3), device=device, dtype=torch.float16)
                for q0 in range(0, V * HW, 1080):
                    q1 = min(V * HW, q0 + 1080)
                    sims = torch.matmul(q_2d[q0:q1], bank_T)
                    top3_all[q0:q1] = torch.topk(sims, k=3, dim=1).values
                maps[va_b, sl] = (1.0 - top3_all.float().mean(dim=1)).clamp(0.0, 2.0).reshape(V, H, W).cpu().numpy()
                del bank_T, q_2d, top3_all
            del q_gpu, r_gpu
    inner = maps[:, :, 1:-1, 1:-1]
    sc_2d = np.sort(inner.reshape(N, R, -1), axis=2)[:, :, -3:].mean(axis=2)
    return eval_conn(sc_2d), sc_2d

control_a = {"boards_per_fold": fold_nrm_counts, "cells": {}}
ca_scores = {}
for tag, oth, rad in [
    ("other_slot_r0", True, 0),
    ("other_slot_r2", True, 2),
    ("same_slot_r0", False, 0),
    ("same_slot_r1", False, 1),
    ("same_slot_r2", False, 2),
    ("same_slot_r3", False, 3),
    ("same_slot_global", False, -1),
]:
    ta0 = time.time()
    res, sc = run_all_normal_boards(other_slot=oth, rad=rad)
    control_a["cells"][tag] = res
    ca_scores[tag] = sc
    print(f"  [AllNorm {tag:16s}] ROC={res['roc']:5.2f} PR={res['pr']:5.2f} R@FP30={res['r30']:5.2f} DefB={res['def_brds_fp30']}/144 NormFA={res['nrm_fa_fp30']}/35 ({time.time()-ta0:.1f}s)", flush=True)

control_a["bootstrap_r2_vs_r0"]     = paired_bootstrap_pr(ca_scores["same_slot_r2"], ca_scores["same_slot_r0"])
control_a["bootstrap_global_vs_r2"] = paired_bootstrap_pr(ca_scores["same_slot_global"], ca_scores["same_slot_r2"])
print(f"  Bootstrap AllNorm r2 vs r0:     {control_a['bootstrap_r2_vs_r0']}", flush=True)
print(f"  Bootstrap AllNorm global vs r2: {control_a['bootstrap_global_vs_r2']}", flush=True)

# ==============================================================================
# CONTROL C: 100% GPU-VECTORIZED SUPERVISED RESIDUAL COMPARISON (r=0 vs r=2 vs global)
# ==============================================================================
print("\n=== CONTROL C: GPU-VECTORIZED SUPERVISED RESIDUAL CONTROL (r=0 vs r=2 vs global) ===", flush=True)
FY = np.zeros((N, R), dtype=np.int64)
FX = np.zeros((N, R), dtype=np.int64)
for bi in range(N):
    for ri in range(R):
        m = M_v7[bi, ri]
        if m.ndim == 3: m = np.maximum(m[0], m[1])
        inner = m[4:-4, 4:-4]
        vy, vx = np.unravel_index(np.argmax(inner), inner.shape)
        FY[bi, ri] = int(np.clip(round(((vy + 4 + 0.5) / 56.0) * H - 0.5), 0, H - 1))
        FX[bi, ri] = int(np.clip(round(((vx + 4 + 0.5) / 105.0) * W - 0.5), 0, W - 1))

@torch.no_grad()
def pool_batch_on_gpu(q_vchw, ref_vchw, dist_vhw, oy_v, ox_v):
    """Pool self-peak and optical-peak 3x3 softmax tokens directly on GPU (0 large CPU copies!)."""
    V = q_vchw.shape[0]
    delta = q_vchw.float() - ref_vchw.float()
    qf = q_vchw.float()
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
    ], dim=1)  # (V, 8)

    arg_in = torch.argmax(inner, dim=1)
    sy = (arg_in // (W - 2) + 1).cpu().numpy()
    sx = (arg_in % (W - 2) + 1).cpu().numpy()

    q_self = torch.empty((V, C), device=device, dtype=torch.float16)
    d_self = torch.empty((V, C), device=device, dtype=torch.float16)
    q_opt  = torch.empty((V, C), device=device, dtype=torch.float16)
    d_opt  = torch.empty((V, C), device=device, dtype=torch.float16)
    opt_st = torch.empty((V, 2), device=device, dtype=torch.float32)

    for vi in range(V):
        # Self peak
        y1, y2 = max(0, int(sy[vi]) - 1), min(H, int(sy[vi]) + 2)
        x1, x2 = max(0, int(sx[vi]) - 1), min(W, int(sx[vi]) + 2)
        wl = dist_vhw[vi, y1:y2, x1:x2]
        ws = torch.softmax(wl.reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
        q_self[vi] = (qf[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        d_self[vi] = (delta[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        # Optical peak
        oy1, oy2 = max(0, int(oy_v[vi]) - 1), min(H, int(oy_v[vi]) + 2)
        ox1, ox2 = max(0, int(ox_v[vi]) - 1), min(W, int(ox_v[vi]) + 2)
        wo = dist_vhw[vi, oy1:oy2, ox1:ox2]
        wso = torch.softmax(wo.reshape(-1) * 8.0, dim=0).view(oy2 - oy1, ox2 - ox1)
        q_opt[vi] = (qf[vi, :, oy1:oy2, ox1:ox2] * wso.unsqueeze(0)).sum(dim=(1, 2)).half()
        d_opt[vi] = (delta[vi, :, oy1:oy2, ox1:ox2] * wso.unsqueeze(0)).sum(dim=(1, 2)).half()
        opt_st[vi, 0] = wo.max(); opt_st[vi, 1] = wo.mean()

    full_st = torch.cat([stats, opt_st], dim=1)
    return q_self.cpu().numpy(), d_self.cpu().numpy(), q_opt.cpu().numpy(), d_opt.cpu().numpy(), full_st.cpu().numpy()

@torch.no_grad()
def build_residuals_fast(mode):
    fold_data = {}
    val_sec = 0.0
    shifts = [(0, 0)] if mode == "r0" else ([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)] if mode == "r2" else None)
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_b = np.where((valid_bnums % 5) != fold)[0]
        qs_arr = np.zeros((N, R, C), dtype=np.float16)
        ds_arr = np.zeros((N, R, C), dtype=np.float16)
        qo_arr = np.zeros((N, R, C), dtype=np.float16)
        do_arr = np.zeros((N, R, C), dtype=np.float16)
        st_arr = np.zeros((N, R, 10), dtype=np.float32)

        for sl in range(R):
            tr_nrm_sl = [int(b) for b in tr_b if Y_any[b, sl] < 0.5]
            M = len(tr_nrm_sl)
            b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
            r_gpu = F_all[tr_nrm_sl, sl].to(device)  # (M, C, H, W) fp16

            if mode in ("r0", "r2"):
                for is_val, b_list in [(False, tr_b.tolist()), (True, va_b.tolist())]:
                    q_gpu = F_all[b_list, sl].to(device)
                    V = len(b_list)
                    qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
                    # Vectorized self-mask (1, V, M)
                    self_mask = None
                    if not is_val:
                        sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                        for vi, b in enumerate(b_list):
                            if b in b2m: sm[vi, b2m[b]] = True
                        if sm.any(): self_mask = sm.unsqueeze(0)

                    if is_val: torch.cuda.synchronize(); tv0 = time.time()
                    best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
                    best_m   = torch.zeros((HW, V), device=device, dtype=torch.long)
                    best_sh  = torch.zeros((HW, V), device=device, dtype=torch.long)
                    for si, (dy, dx) in enumerate(shifts):
                        rs = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
                        rf = rs.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                        bad_hw = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
                        for h0 in range(0, HW, 540):
                            h1 = min(HW, h0 + 540)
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
                    # Gather ONLY ONCE using winning (m, dy, dx) -> zero wasted gathers inside the 25-shift loop!
                    sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]  # (HW, V)
                    sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
                    ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
                    rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
                    # r_flat: (M*HW, C)
                    r_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C)
                    flat_idx = (best_m * HW + ry * W + rx).T.reshape(-1)  # (V*HW,)
                    best_ref = r_flat[flat_idx].reshape(V, H, W, C).permute(0, 3, 1, 2)  # (V, C, H, W)
                    if is_val: torch.cuda.synchronize(); val_sec += (time.time() - tv0)

                    dist_vhw = (1.0 - best_sim.float()).clamp(0.0, 2.0).T.reshape(V, H, W)
                    qs, ds, qo, do, st = pool_batch_on_gpu(q_gpu, best_ref, dist_vhw, FY[b_list, sl], FX[b_list, sl])
                    qs_arr[b_list, sl] = qs; ds_arr[b_list, sl] = ds
                    qo_arr[b_list, sl] = qo; do_arr[b_list, sl] = do; st_arr[b_list, sl] = st
                    del q_gpu, qf, best_sim, best_m, best_sh, best_ref, r_flat
            else:
                bank_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous()
                bank_T = bank_flat.T.contiguous()
                for is_val, b_list in [(False, tr_b.tolist()), (True, va_b.tolist())]:
                    q_gpu = F_all[b_list, sl].to(device)
                    V = len(b_list)
                    q_2d = q_gpu.permute(0, 2, 3, 1).reshape(V * HW, C).contiguous()
                    if is_val: torch.cuda.synchronize(); tv0 = time.time()
                    best_sim = torch.empty((V * HW,), device=device, dtype=torch.float16)
                    best_idx = torch.empty((V * HW,), device=device, dtype=torch.long)
                    # Process per board (or batch) for fast vectorized self-masking
                    if is_val:
                        for q0 in range(0, V * HW, 1080):
                            q1 = min(V * HW, q0 + 1080)
                            sims = torch.matmul(q_2d[q0:q1], bank_T)
                            ms, midx = sims.max(dim=1)
                            best_sim[q0:q1] = ms; best_idx[q0:q1] = midx
                    else:
                        for vi, b in enumerate(b_list):
                            q0, q1 = vi * HW, (vi + 1) * HW
                            sims = torch.matmul(q_2d[q0:q1], bank_T)
                            if b in b2m:
                                mi = b2m[b]
                                sims[:, mi * HW:(mi + 1) * HW] = -2.0
                            ms, midx = sims.max(dim=1)
                            best_sim[q0:q1] = ms; best_idx[q0:q1] = midx
                    best_ref = bank_flat[best_idx].reshape(V, H, W, C).permute(0, 3, 1, 2)
                    if is_val: torch.cuda.synchronize(); val_sec += (time.time() - tv0)

                    dist_vhw = (1.0 - best_sim.float()).clamp(0.0, 2.0).reshape(V, H, W)
                    qs, ds, qo, do, st = pool_batch_on_gpu(q_gpu, best_ref, dist_vhw, FY[b_list, sl], FX[b_list, sl])
                    qs_arr[b_list, sl] = qs; ds_arr[b_list, sl] = ds
                    qo_arr[b_list, sl] = qo; do_arr[b_list, sl] = do; st_arr[b_list, sl] = st
                    del q_gpu, q_2d, best_sim, best_idx, best_ref
                del bank_flat, bank_T
            del r_gpu
        fold_data[fold] = (qs_arr, ds_arr, qo_arr, do_arr, st_arr)
        torch.cuda.empty_cache()
    return fold_data, round(1000.0 * val_sec / N, 2)

class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(d_e, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(224, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1))
    def forward(self, xe, xt):
        return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)

def fit_mlp(Xe_tr, Xt_tr, y_tr, sw_tr, Xe_va, Xt_va, seeds=(101, 202, 303), epochs=34):
    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw_tr.astype(np.float32)).to(device)
    xe_v = torch.from_numpy(Xe_va).to(device); xt_v = torch.from_numpy(Xt_va).to(device)
    preds = np.zeros(len(Xe_va), dtype=np.float64)
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        m = ResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), 64):
                idx = perm[s:s+64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            preds += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(seeds)
    return preds

def eval_sup(sc_2d, lock_2d):
    base = eval_conn(sc_2d)
    lp = lock_2d.astype(bool)
    tp = int((lp & yt_2d).sum()); fp = int((lp & (~yt_2d)).sum())
    base["locked_165"] = {
        "recall": round(100.0 * tp / int(yt_2d.sum()), 2),
        "actual_fpr": round(100.0 * fp / int((~yt_2d).sum()), 2),
        "fp": fp,
        "def_brds": int((lp & yt_2d).any(axis=1)[def_b_mask].sum()),
        "nrm_fa": int(lp.any(axis=1)[nrm_b_mask].sum()),
        "glare_fp": int((lp.reshape(-1) & (HN_f > 0.5)).sum()),
    }
    return base

def run_sup_head(fd, use_opt=False):
    oof_p = np.zeros(n_tot, dtype=np.float64); oof_l = np.zeros(n_tot, dtype=bool)
    oof_f = np.zeros(n_tot, dtype=np.float64); oof_fl = np.zeros(n_tot, dtype=bool)
    b1_f = P_b1.reshape(-1)
    def logit(x):
        x = np.clip(x, 1e-4, 1.0 - 1e-4)
        return np.log(x / (1.0 - x))
    for fold in range(5):
        va_m = (B_flat % 5) == fold
        tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
        qs, ds, qo, do, st = fd[fold]
        q_u = qo if use_opt else qs; d_u = do if use_opt else ds; st_u = st if use_opt else st[:, :, :8]
        Xe = np.hstack([normalize(q_u.reshape(n_tot, C).astype(np.float32), axis=1), normalize(d_u.reshape(n_tot, C).astype(np.float32), axis=1)])
        Xt_raw = st_u.reshape(n_tot, -1).astype(np.float32)
        sc = StandardScaler()
        Xt_tr = np.clip(sc.fit_transform(Xt_raw[tr_idx]), -5, 5)
        Xt_va = np.clip(sc.transform(Xt_raw[va_idx]), -5, 5)
        sw = np.where(Ya_f[tr_idx] > 0.5, 2.5, 1.0 + 4.0 * HN_f[tr_idx])
        lr = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe[tr_idx], Xt_tr * 0.18]), Ya_f[tr_idx], sample_weight=sw)
        p_va = 0.45 * lr.predict_proba(np.hstack([Xe[va_idx], Xt_va * 0.18]))[:, 1] + 0.55 * fit_mlp(Xe[tr_idx], Xt_tr, Ya_f[tr_idx], sw, Xe[va_idx], Xt_va)
        oof_p[va_idx] = p_va

        # Inner 4-fold OOF strictly on tr_idx for locked threshold & fusion weight
        in_oof = np.zeros(len(tr_idx), dtype=np.float64)
        in_folds = np.array([int(b) % 5 for b in B_flat[tr_idx]])
        for inf in np.unique(in_folds):
            im_v = (in_folds == inf); im_t = ~im_v
            sc_i = StandardScaler()
            xtt = np.clip(sc_i.fit_transform(Xt_raw[tr_idx[im_t]]), -5, 5)
            xtv = np.clip(sc_i.transform(Xt_raw[tr_idx[im_v]]), -5, 5)
            sw_i = np.where(Ya_f[tr_idx[im_t]] > 0.5, 2.5, 1.0 + 4.0 * HN_f[tr_idx[im_t]])
            lr_i = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe[tr_idx[im_t]], xtt * 0.18]), Ya_f[tr_idx[im_t]], sample_weight=sw_i)
            in_oof[im_v] = 0.45 * lr_i.predict_proba(np.hstack([Xe[tr_idx[im_v]], xtv * 0.18]))[:, 1] + 0.55 * fit_mlp(Xe[tr_idx[im_t]], xtt, Ya_f[tr_idx[im_t]], sw_i, Xe[tr_idx[im_v]], xtv, seeds=(101, 202), epochs=28)

        thr = float(np.quantile(in_oof[Ya_f[tr_idx] < 0.5], 0.9835))
        oof_l[va_idx] = (p_va >= thr)

        best_a, best_ap = 0.25, -1.0
        for a in (0.15, 0.25, 0.35, 0.45):
            ap_i = average_precision_score(Ya_f[tr_idx] > 0.5, (1.0 - a) * logit(b1_f[tr_idx]) + a * logit(in_oof))
            if ap_i > best_ap: best_ap, best_a = ap_i, a
        s_tr = (1.0 - best_a) * logit(b1_f[tr_idx]) + best_a * logit(in_oof)
        s_va = (1.0 - best_a) * logit(b1_f[va_idx]) + best_a * logit(p_va)
        oof_f[va_idx] = s_va
        oof_fl[va_idx] = (s_va >= float(np.quantile(s_tr[Ya_f[tr_idx] < 0.5], 0.9835)))

    return eval_sup(oof_p.reshape(N, R), oof_l.reshape(N, R)), oof_p.reshape(N, R), eval_sup(oof_f.reshape(N, R), oof_fl.reshape(N, R)), oof_f.reshape(N, R)

control_c = {"modes": {}}
sa_sc, op_sc, fu_sc = {}, {}, {}
for mode in ("r0", "r2", "global"):
    tc0 = time.time()
    fd, match_ms = build_residuals_fast(mode)
    res_sa, sc_sa, res_saf, _ = run_sup_head(fd, use_opt=False)
    res_op, sc_op, res_opf, sc_opf = run_sup_head(fd, use_opt=True)
    control_c["modes"][mode] = {
        "local_gpu_match_ms_per_board": match_ms,
        "standalone_head": res_sa,
        "optical_peak_head": res_op,
        "branch1_plus_optpeak_nested": res_opf,
    }
    sa_sc[mode] = sc_sa; op_sc[mode] = sc_op; fu_sc[mode] = sc_opf
    print(f"  [{mode:6s}] ({time.time()-tc0:4.1f}s, match={match_ms:6.2f}ms/brd) | SA: PR={res_sa['pr']:5.2f} R30={res_sa['r30']:5.2f} LockRec={res_sa['locked_165']['recall']:5.2f} NormFA={res_sa['locked_165']['nrm_fa']}/35 | OptPeak: PR={res_op['pr']:5.2f} R30={res_op['r30']:5.2f} LockRec={res_op['locked_165']['recall']:5.2f} NormFA={res_op['locked_165']['nrm_fa']}/35 | Fuse: PR={res_opf['pr']:5.2f} R30={res_opf['r30']:5.2f} LockRec={res_opf['locked_165']['recall']:5.2f} NormFA={res_opf['locked_165']['nrm_fa']}/35", flush=True)
    del fd; gc.collect()

control_c["bootstrap_sa_r2_vs_global"]   = paired_bootstrap_pr(sa_sc["r2"], sa_sc["global"])
control_c["bootstrap_sa_r2_vs_r0"]       = paired_bootstrap_pr(sa_sc["r2"], sa_sc["r0"])
control_c["bootstrap_opt_r2_vs_global"]  = paired_bootstrap_pr(op_sc["r2"], op_sc["global"])
control_c["bootstrap_fuse_r2_vs_global"] = paired_bootstrap_pr(fu_sc["r2"], fu_sc["global"])
print(f"  Bootstrap SA   r2 vs global: {control_c['bootstrap_sa_r2_vs_global']}", flush=True)
print(f"  Bootstrap SA   r2 vs r0:     {control_c['bootstrap_sa_r2_vs_r0']}", flush=True)
print(f"  Bootstrap Opt  r2 vs global: {control_c['bootstrap_opt_r2_vs_global']}", flush=True)
print(f"  Bootstrap Fuse r2 vs global: {control_c['bootstrap_fuse_r2_vs_global']}", flush=True)

out = {"gpu": gpu_name, "wall_sec": round(time.time() - t0, 1), "control_a_all_normal_boards": control_a, "control_b_board_locked": control_b, "control_c_sup_local_vs_global": control_c}
out_p = os.environ.get("REFFOUND_CONTROLS_OUT", os.path.join(".", "results", "tvc_reviewer_controls.json"))
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nALL THREE REVIEWER CONTROLS DONE in {out['wall_sec']}s -> {out_p}", flush=True)
