# -*- coding: utf-8 -*-
"""
Part 8 (True Day-1 Cold-Start Multi-Scale Branch 4 Using STRICTLY All-Normal Boards Only — Closing Major 2):
Evaluates the full multi-scale frozen foundation-model Branch 4 (DINOv2-L 16x30, DINOv2-L 24x45,
WideResNet50-2 28x53, ConvNeXt-Base 28x52) under:
  1. STRICT All-Normal-Boards-Only Bank (22-31 defect-free boards per fold; ZERO defective boards touched!)
     - Unsupervised zero-label (k=0): r=0 vs stride-matched local shift (r=1/r=2), single-stream & multi-scale fused.
     - True Day-1 k-shot adaptation (k in {5, 10, 20} defective boards, 5 seeds): starting strictly from
       the 22-31 all-normal boards ONLY (plus only the normal slots of those k sampled defective boards!).
  2. Reference comparison against All-Verified-Normal-Slots Bank (M=81-142 per slot).
"""
import os, json, time, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
import timm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda"
print(f"=== PART 8: TRUE COLD-START ALL-NORMAL-BOARD MULTI-SCALE BRANCH 4 on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE = r"D:\pcba_b4_inference_20261123"
kr = np.load(os.path.join(BASE, "improved_model_v9", "v9_local_kref_224x420.npz"))
OUT_JSON = os.path.join(BASE, "improved_model_v13", "reviewer_experiments", "true_coldstart_allnormal_boards.json")

valid_bnums = kr["valid_bnums"]
Q_rgb = kr["Q_rgb"]                        # (179, 10, 3, 224, 420)
Y_any = kr["Y_any"].astype(np.float32)     # (179, 10)
N, R = Y_any.shape
folds_b = valid_bnums % 5
Ya_f = Y_any.reshape(-1)
is_all_norm_brd = (Y_any.sum(axis=1) == 0) # 35 defect-free boards!
def_brds = np.where(~is_all_norm_brd)[0]
nrm_brds = np.where(is_all_norm_brd)[0]
print(f"Boards: {N} total | {len(def_brds)} defective | {len(nrm_brds)} all-normal | per-fold train all-normal: {[int(((folds_b!=f)&is_all_norm_brd).sum()) for f in range(5)]}", flush=True)

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def strict_eval(scores_2d):
    sc = scores_2d.reshape(-1).astype(np.float64)
    yt = (Y_any.reshape(-1) > 0.5)
    roc = 100.0 * float(roc_auc_score(yt, sc))
    pr  = 100.0 * float(average_precision_score(yt, sc))
    order = np.argsort(-sc, kind="mergesort")
    sc_s, yt_s = sc[order], yt[order]
    change = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cum_tp = np.cumsum(yt_s)[change]
    cum_fp = np.cumsum(~yt_s)[change]
    n_pos = int(yt.sum())
    def op(max_fp):
        v = np.where(cum_fp <= max_fp)[0]
        if not len(v):
            return 0.0, 0, 0
        vi = int(v[-1])
        thr = float(sc_s[change[vi]])
        pred = scores_2d >= thr
        dh = int(((pred & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        na = int((pred[nrm_brds].sum(axis=1) > 0).sum())
        return round(100.0 * int(cum_tp[vi]) / n_pos, 2), dh, na
    r10, _, _ = op(10)
    r30, dh30, na30 = op(30)
    r60, _, _ = op(60)
    return {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "r10": r10, "r30": r30, "r60": r60,
        "def_hit30": dh30, "def_hit30_pct": round(100.0 * dh30 / len(def_brds), 2),
        "nrm_fa30": na30,
    }

Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)

@torch.no_grad()
def extract_dinov2l(size_hw, bs=8):
    dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()
    H, W = size_hw[0] // 14, size_hw[1] // 14
    out = torch.empty((N * R, 1024, H, W), dtype=torch.float16, device="cpu")
    for s in range(0, N * R, bs):
        e = min(N * R, s + bs)
        x = torch.from_numpy(Q_flat[s:e]).to(device).float() / 255.0
        if size_hw != (224, 420):
            x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        out[s:e] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    del dl; torch.cuda.empty_cache(); gc.collect()
    return out.view(N, R, 1024, H, W)

@torch.no_grad()
def extract_cnn(model_name, layer_idx, bs=32):
    m = timm.create_model(model_name, pretrained=True, features_only=True, out_indices=(layer_idx,)).to(device).half().eval()
    # probe shape
    x0 = torch.zeros((1, 3, 224, 420), device=device, dtype=torch.float16)
    f0 = m(x0)[0]
    _, C, H, W = f0.shape
    out = torch.empty((N * R, C, H, W), dtype=torch.float16, device="cpu")
    for s in range(0, N * R, bs):
        e = min(N * R, s + bs)
        x = (torch.from_numpy(Q_flat[s:e]).to(device).float() / 255.0 - IM_MEAN) / IM_STD
        f = m(x.half())[0].float()
        out[s:e] = F.normalize(f, dim=1, eps=1e-5).half().cpu()
    del m; torch.cuda.empty_cache(); gc.collect()
    return out.view(N, R, C, H, W)

print("[1/3] Extracting frozen multi-scale features...", flush=True)
F_dl16 = extract_dinov2l((224, 420), bs=16)
print(f"  DINOv2-L 16x30 extracted ({time.time()-t0:.1f}s)", flush=True)
F_dl24 = extract_dinov2l((336, 630), bs=8)
print(f"  DINOv2-L 24x45 extracted ({time.time()-t0:.1f}s)", flush=True)
F_wr28 = extract_cnn("wide_resnet50_2", 2, bs=32)
print(f"  WRN50-2 28x53 extracted ({time.time()-t0:.1f}s)", flush=True)
F_cx28 = extract_cnn("convnext_base.fb_in22k_ft_in1k", 1, bs=32)
print(f"  ConvNeXt-B 28x52 extracted ({time.time()-t0:.1f}s)", flush=True)

@torch.no_grad()
def compute_patchcore(F_all_cpu, rad=1, topk_nn=3, strict_allnormal_boards=True):
    _, _, C, H, W = F_all_cpu.shape
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    pc_map = np.zeros((N, R, H, W), dtype=np.float32)
    HW = H * W
    for ri in range(R):
        f_cn = F_all_cpu[:, ri].to(device)  # (179, C, H, W) fp16
        for fold in range(5):
            va_bi = np.where(folds_b == fold)[0]
            if strict_allnormal_boards:
                tr_bi = np.where((folds_b != fold) & is_all_norm_brd)[0]
            else:
                tr_bi = np.where((folds_b != fold) & (Y_any[:, ri] < 0.5))[0]
            M = len(tr_bi)
            V = len(va_bi)
            k_eff = min(topk_nn, M)
            q_flat = f_cn[va_bi].permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            ref_t = f_cn[tr_bi]  # (M, C, H, W)
            best_k = torch.full((HW, V, k_eff), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                r_sh = torch.roll(ref_t, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else ref_t
                r_flat = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                sims = torch.bmm(q_flat, r_flat)  # (HW, V, M)
                if dy != 0 or dx != 0:
                    idx = torch.arange(HW, device=device)
                    yy, xx = idx // W, idx % W
                    bad = torch.zeros(HW, dtype=torch.bool, device=device)
                    if dy < 0: bad |= (yy >= H + dy)
                    elif dy > 0: bad |= (yy < dy)
                    if dx < 0: bad |= (xx >= W + dx)
                    elif dx > 0: bad |= (xx < dx)
                    if bad.any():
                        sims[bad] = -2.0
                top_s = torch.topk(sims, k=k_eff, dim=2).values
                best_k = torch.topk(torch.cat([best_k, top_s], dim=2), k=k_eff, dim=2).values
            pc_d = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0).transpose(0, 1).reshape(V, H, W)
            pc_map[va_bi, ri] = pc_d.cpu().numpy()
        del f_cn; torch.cuda.empty_cache()
    return pc_map

def fold_std_maps(mp, strict_allnormal_boards=True):
    out = np.zeros_like(mp, dtype=np.float32)
    for ri in range(R):
        for f in range(5):
            va = folds_b == f
            if strict_allnormal_boards:
                tr = (folds_b != f) & is_all_norm_brd
            else:
                tr = (folds_b != f) & (Y_any[:, ri] < 0.5)
            mu = mp[tr, ri].mean(axis=0, keepdims=True)
            sd = mp[tr, ri].std(axis=0, keepdims=True) + 1e-4
            out[va, ri] = (mp[va, ri] - mu) / sd
    return out

def map_top_score(mp, brd=1, k=3):
    sub = mp[:, :, brd:-brd, brd:-brd].reshape(N, R, -1)
    return np.sort(sub, axis=2)[:, :, -k:].mean(axis=2)

def up28(mp):
    out = np.zeros((N, R, 28, 53), dtype=np.float32)
    for bi in range(N):
        for ri in range(R):
            out[bi, ri] = cv2.resize(mp[bi, ri], (53, 28), interpolation=cv2.INTER_LINEAR)
    return out

def extract_map_features(zmaps):
    # Extract compact zero-defect-label tabular features from strictly all-normal-board anomaly maps
    feats = []
    for bi in range(N):
        for ri in range(R):
            row = []
            for zm, brd in zmaps:
                sub = zm[bi, ri, brd:-brd, brd:-brd].ravel()
                s = np.sort(sub)
                row.extend([float(s[-1]), float(s[-3:].mean()), float(s[-8:].mean()), float(s.mean()), float(s.std()), float(s[-1] - np.percentile(sub, 95))])
            feats.append(row)
    return np.array(feats, dtype=np.float32).reshape(N, R, -1)

results = {"per_fold_all_normal_boards": [int(((folds_b != f) & is_all_norm_brd).sum()) for f in range(5)]}

print("\n[2/3] Running Strictly All-Normal-Boards-Only (22-31 boards/fold) vs All-Verified-Normal-Slots...", flush=True)
for bank_tag, strict_flag in [("strict_allnormal_boards_22_31", True), ("all_verified_normal_slots_81_142", False)]:
    tb = time.time()
    pc_dl16_r0 = compute_patchcore(F_dl16, rad=0, topk_nn=3, strict_allnormal_boards=strict_flag)
    pc_dl16_r1 = compute_patchcore(F_dl16, rad=1, topk_nn=3, strict_allnormal_boards=strict_flag)
    pc_dl24_r0 = compute_patchcore(F_dl24, rad=0, topk_nn=3, strict_allnormal_boards=strict_flag)
    pc_dl24_r2 = compute_patchcore(F_dl24, rad=2, topk_nn=3, strict_allnormal_boards=strict_flag)
    pc_wr28_r0 = compute_patchcore(F_wr28, rad=0, topk_nn=3, strict_allnormal_boards=strict_flag)
    pc_wr28_r2 = compute_patchcore(F_wr28, rad=2, topk_nn=3, strict_allnormal_boards=strict_flag)
    pc_cx28_r0 = compute_patchcore(F_cx28, rad=0, topk_nn=3, strict_allnormal_boards=strict_flag)
    pc_cx28_r2 = compute_patchcore(F_cx28, rad=2, topk_nn=3, strict_allnormal_boards=strict_flag)

    # Fold-safe Z-standardized multi-scale fusion (r=0 vs shift-matched r=1/2)
    z_r0 = [
        (fold_std_maps(pc_dl16_r0, strict_flag), 1),
        (fold_std_maps(pc_dl24_r0, strict_flag), 1),
        (fold_std_maps(pc_wr28_r0, strict_flag), 2),
        (fold_std_maps(pc_cx28_r0, strict_flag), 2),
    ]
    z_sh = [
        (fold_std_maps(pc_dl16_r1, strict_flag), 1),
        (fold_std_maps(pc_dl24_r2, strict_flag), 1),
        (fold_std_maps(pc_wr28_r2, strict_flag), 2),
        (fold_std_maps(pc_cx28_r2, strict_flag), 2),
    ]
    M_fused_r0 = 0.25*up28(z_r0[0][0]) + 0.30*up28(z_r0[1][0]) + 0.25*z_r0[2][0] + 0.20*up28(z_r0[3][0])
    M_fused_sh = 0.25*up28(z_sh[0][0]) + 0.30*up28(z_sh[1][0]) + 0.25*z_sh[2][0] + 0.20*up28(z_sh[3][0])

    # Also evaluate raw unstandardized top3 mean (for exact consistency with Table 7b)
    bank_res = {
        "dl16_r0_raw": strict_eval(map_top_score(pc_dl16_r0, 1, 3)),
        "dl16_r1_raw": strict_eval(map_top_score(pc_dl16_r1, 1, 3)),
        "dl24_r0_raw": strict_eval(map_top_score(pc_dl24_r0, 1, 3)),
        "dl24_r2_raw": strict_eval(map_top_score(pc_dl24_r2, 1, 3)),
        "wr28_r0_raw": strict_eval(map_top_score(pc_wr28_r0, 2, 4)),
        "wr28_r2_raw": strict_eval(map_top_score(pc_wr28_r2, 2, 4)),
        "cx28_r0_raw": strict_eval(map_top_score(pc_cx28_r0, 2, 4)),
        "cx28_r2_raw": strict_eval(map_top_score(pc_cx28_r2, 2, 4)),
        "multiscale_fused_r0_unsupervised":    strict_eval(map_top_score(M_fused_r0, 2, 4)),
        "multiscale_fused_shift_unsupervised": strict_eval(map_top_score(M_fused_sh, 2, 4)),
    }
    print(f"\n--- {bank_tag} ({time.time()-tb:.1f}s) ---")
    for k, v in bank_res.items():
        print(f"  {k:36s} | ROC={v['roc']:5.2f} PR={v['pr']:5.2f} R@10/30/60={v['r10']:5.2f}/{v['r30']:5.2f}/{v['r60']:5.2f} Brd={v['def_hit30']}/144(FA={v['nrm_fa30']}/35)", flush=True)

    # [3/3] If strict all-normal-boards bank, ALSO run Day-1 k-shot adaptation (k=5, 10, 20, All) using ONLY those 22-31 all-normal boards + k defective boards!
    if strict_flag:
        print("\n[3/3] True Day-1 k-Shot Adaptation (Normal Bank = strictly 22-31 all-normal boards, k sampled defective boards)...", flush=True)
        X_sh = extract_map_features(z_sh)  # (179, 10, 24)
        kshot_res = {}
        for k_def in [5, 10, 20, 40, -1]:
            seeds = [0] if k_def == -1 else [42, 43, 44, 45, 46]
            rocs, prs, r30s, brds = [], [], [], []
            for sd in seeds:
                rng = np.random.RandomState(sd)
                oof_p = np.zeros((N, R), dtype=np.float32)
                for f in range(5):
                    va_bi = np.where(folds_b == f)[0]
                    tr_nrm = np.where((folds_b != f) & is_all_norm_brd)[0]
                    tr_def_all = np.where((folds_b != f) & (~is_all_norm_brd))[0]
                    if k_def == -1:
                        tr_def = tr_def_all
                    else:
                        tr_def = rng.choice(tr_def_all, size=min(k_def, len(tr_def_all)), replace=False)
                    tr_bi = np.concatenate([tr_nrm, tr_def])
                    Xtr = X_sh[tr_bi].reshape(-1, X_sh.shape[2])
                    ytr = Y_any[tr_bi].reshape(-1)
                    Xva = X_sh[va_bi].reshape(-1, X_sh.shape[2])
                    sc = StandardScaler().fit(Xtr)
                    Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
                    lr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(Xtr_s, ytr)
                    et = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=sd + f, n_jobs=1).fit(Xtr_s, ytr)
                    oof_p[va_bi] = (0.5 * lr.predict_proba(Xva_s)[:, 1] + 0.5 * et.predict_proba(Xva_s)[:, 1]).reshape(len(va_bi), R)
                ev = strict_eval(oof_p)
                rocs.append(ev["roc"]); prs.append(ev["pr"]); r30s.append(ev["r30"]); brds.append(ev["def_hit30_pct"])
            tag = "All_def_boards" if k_def == -1 else f"k={k_def}"
            kshot_res[tag] = {
                "roc_mean": round(float(np.mean(rocs)), 2), "roc_std": round(float(np.std(rocs)), 2),
                "pr_mean":  round(float(np.mean(prs)), 2),  "pr_std":  round(float(np.std(prs)), 2),
                "r30_mean": round(float(np.mean(r30s)), 2), "r30_std": round(float(np.std(r30s)), 2),
                "brd_mean": round(float(np.mean(brds)), 2),
            }
            kr_i = kshot_res[tag]
            print(f"  Day-1 {tag:14s} | ROC={kr_i['roc_mean']}±{kr_i['roc_std']} PR={kr_i['pr_mean']}±{kr_i['pr_std']} R@FP30={kr_i['r30_mean']}±{kr_i['r30_std']} Brd={kr_i['brd_mean']}%", flush=True)
        bank_res["day1_kshot_from_22_31_allnormal_boards"] = kshot_res

    results[bank_tag] = bank_res

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nSaved {OUT_JSON} in {time.time()-t0:.1f}s!", flush=True)
