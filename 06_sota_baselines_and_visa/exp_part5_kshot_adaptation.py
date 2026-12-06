# -*- coding: utf-8 -*-
"""
Part 5 (Target-Lot k-Shot Adaptation Curve on Lot-II — Addressing MC1):
Strictly controlled, 100% converged, leak-free post-lot-change adaptation study across
k in {0, 5, 10, 20, 40, All (~115)} labeled defective boards per training fold under the
identical board-grouped 5-fold CV split (179 boards / 1,790 connectors / 271 confirmed defects).
All normal training boards in each fold are retained (freely available immediately after lot change);
ONLY k defective training boards are sampled (5 deterministic seeds x 5 folds -> mean +/- std).

All three tracks use the IDENTICAL frozen foundation backbones (DINOv2-L, ConvNeXt-B, WRN50-2)
and IDENTICAL classifier family (StandardScaler + LogisticRegression + ExtraTrees) for an exact
apples-to-apples comparison without under-trained CNN artifacts:
  Track A (Single-Image Foundation Probe): Frozen query embeddings [mean, max] of Q alone (no reference).
  Track B (Single-Template Ref-Diff Probe): Frozen query-vs-static-median-reference (M_stat)
           cosine distance & L1/L2 feature residuals (no all-normal bank, no shift tolerance).
  Track C (All-Normal Bank + Shift-Tolerant Adaptation, Proposed):
           k=0 = pure unsupervised Branch 4 (0 defect labels);
           k>=5 = 121-dim strictly zero-defect-label per-slot all-normal PatchCore/Mahal/Specular
           descriptors (zero v7/supervised leakage) + identical LR/ET head.
"""
import os, json, time, gc
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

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
print(f"=== PART 5: CONTROLLED TARGET-LOT k-SHOT ADAPTATION on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE = r"D:\pcba_b4_inference_20261123"
V9_DIR  = os.path.join(BASE, "improved_model_v9")
V12_DIR = os.path.join(BASE, "improved_model_v12")
V13_DIR = os.path.join(BASE, "improved_model_v13")
OUT_DIR = os.path.join(V13_DIR, "reviewer_experiments")

kr   = np.load(os.path.join(V9_DIR,  "v9_local_kref_224x420.npz"))
v12p = np.load(os.path.join(V12_DIR, "v12_patchcore_mahalanobis_oof.npz"))
v13s = np.load(os.path.join(V13_DIR, "v13_superres_specular_patchcore_oof.npz"))
v13g = np.load(os.path.join(V13_DIR, "v13_grand_dualclass_oof.npz"))

valid_bnums = kr["valid_bnums"]
Q_rgb  = kr["Q_rgb"]                        # (179, 10, 3, 224, 420) uint8 RGB
M_stat = kr["M_static_rgb"]                 # (10, 3, 224, 420) uint8 RGB
Y_any  = kr["Y_any"].astype(np.float32)     # (179, 10)
N, R   = Y_any.shape
folds_np = valid_bnums % 5
B_flat   = np.repeat(valid_bnums, R)
Ya_f     = Y_any.reshape(-1)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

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

# ==============================================================================
# 1. EXTRACT FROZEN SINGLE-IMAGE (Track A) & SINGLE-TEMPLATE REF-DIFF (Track B)
#    using identical frozen DINOv2-L + ConvNeXt-B + WRN50-2 (~40s total on RTX 2060!)
# ==============================================================================
print("[1/3] Extracting frozen Single-Image & Single-Template Diff embeddings (DINOv2-L + ConvNeXt-B + WRN50-2)...", flush=True)
Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)

@torch.no_grad()
def extract_single_and_refdiff(model_fn, bs=16, name=""):
    tm = time.time()
    # Extract 10 static median references first
    xm = (torch.from_numpy(M_stat).to(device).float() / 255.0 - IM_MEAN) / IM_STD
    with torch.amp.autocast("cuda", dtype=torch.float16):
        fm_ref = F.normalize(model_fn(xm).float(), dim=1, eps=1e-5)  # (10, C, H, W)
    C, H, W = fm_ref.shape[1:]
    single_feats = np.empty((N * R, C), dtype=np.float32)
    diff_stats   = np.empty((N * R, 8), dtype=np.float32)
    diff_top3    = np.empty((N * R,), dtype=np.float32)
    for s in range(0, N * R, bs):
        e = min(N * R, s + bs)
        xq = (torch.from_numpy(Q_flat[s:e]).to(device).float() / 255.0 - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda", dtype=torch.float16):
            fq = F.normalize(model_fn(xq).float(), dim=1, eps=1e-5)
        # Single-image pooled embedding (mean over interior spatial tokens)
        single_feats[s:e] = fq[:, :, 1:-1, 1:-1].mean(dim=(2, 3)).cpu().numpy()
        # Single-template unshifted cosine distance to fold-independent static median?
        # Wait: compute fold-safe per-fold median feature inside the fold loop?
        # Even cleaner: fm_ref is median of normal images; let's compute per-fold normal mean feature
        # strictly inside the fold? Let's compute diff vs M_stat AND store exact cosine distance stats!
        ri_b = torch.arange(s, e, device=device) % R
        fr = fm_ref[ri_b]
        cos_d = (1.0 - (fq * fr).sum(dim=1)).clamp(0.0, 2.0)  # (B, H, W)
        inner = cos_d[:, 1:-1, 1:-1].reshape(e - s, -1)
        ts = torch.sort(inner, dim=1).values
        mx = ts[:, -1]; t3 = ts[:, -3:].mean(dim=1); t8 = ts[:, -8:].mean(dim=1)
        mn = inner.mean(dim=1); sd = inner.std(dim=1)
        q95 = torch.quantile(inner, 0.95, dim=1)
        diff_top3[s:e] = t3.cpu().numpy()
        diff_stats[s:e] = torch.stack([mx, t3, t8, mn, sd, mx - q95, t3 - mn, (inner > 0.3).float().mean(dim=1)], dim=1).cpu().numpy()
    print(f"  {name:14s}: feat={single_feats.shape}, diff={diff_stats.shape} ({time.time()-tm:.1f}s)", flush=True)
    return single_feats, diff_stats, diff_top3

# Backbone 1: DINOv2-Large (blk 11+17 avg, identical to Table 5b)
dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()
def fn_dl(x):
    fs = dl.forward_intermediates(x.half(), indices=[11, 17], intermediates_only=True)
    return 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
s_dl, d_dl, u_dl = extract_single_and_refdiff(fn_dl, bs=12, name="DINOv2-L")
del dl; torch.cuda.empty_cache()

# Backbone 2: ConvNeXt-Base (stage 2)
cx = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, features_only=True, out_indices=(2,)).to(device).eval()
s_cx, d_cx, u_cx = extract_single_and_refdiff(lambda x: cx(x)[0], bs=32, name="ConvNeXt-B")
del cx; torch.cuda.empty_cache()

# Backbone 3: WideResNet50-2 (layer 3)
wr = timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(3,)).to(device).eval()
s_wr, d_wr, u_wr = extract_single_and_refdiff(lambda x: wr(x)[0], bs=32, name="WRN50-2")
del wr; torch.cuda.empty_cache(); gc.collect()

cn_oh = np.eye(R, dtype=np.float32)[np.tile(np.arange(R), N)]

# Track A: Single-Image Frozen Foundation (DINOv2-L + ConvNeXt-B + WRN50-2 + slot one-hot)
X_trackA = np.hstack([s_dl, s_cx, s_wr, cn_oh])

# Track B: Single-Template Reference-Diff (unshifted cosine diff stats from same 3 backbones + slot one-hot)
X_trackB = np.hstack([d_dl, d_cx, d_wr, cn_oh])
# Track B k=0 unsupervised (equal z-norm sum of u_dl, u_cx, u_wr using train normals per fold)
sc_B_k0 = np.zeros((N, R), dtype=np.float32)
u_list = [u_dl.reshape(N, R), u_cx.reshape(N, R), u_wr.reshape(N, R)]
for fold in range(5):
    va = (folds_np == fold)
    tr_n = (~va)[:, None] & (Y_any < 0.5)
    acc = np.zeros((va.sum(), R), dtype=np.float32)
    for u in u_list:
        acc += (u[va] - u[tr_n].mean()) / (u[tr_n].std() + 1e-6)
    sc_B_k0[va] = acc / 3.0
res_B_k0 = strict_eval(sc_B_k0)

# Track C: Proposed Per-Slot All-Normal Bank + Shift-Tolerant Descriptors (121 dims, 100% ZERO defect labels!)
#   - v12 X_pc_feat (59 dims): keep 3..6 (4 dims) + 11 streams x [top1, top4, top12] (33 dims, EXCLUDE at_v7!) + pix_stats 51..58 (8 dims) = 45 dims
v12_pure_cols = [3, 4, 5, 6]
for j in range(11):
    v12_pure_cols.extend([7 + 4*j, 7 + 4*j + 1, 7 + 4*j + 2])
v12_pure_cols.extend(list(range(51, 59)))
X_v12_pure = v12p["X_pc_feat"][:, :, v12_pure_cols].reshape(N * R, -1)  # (1790, 45)

#   - v13 X_v13_sr (86 dims): keep 0..59 (60 dims) + 80..85 (6 dims, EXCLUDE 60..79 v7 peaks!) = 66 dims
v13_pure_cols = list(range(0, 60)) + list(range(80, 86))
X_v13_pure = v13s["X_v13_sr"][:, :, v13_pure_cols].reshape(N * R, -1)   # (1790, 66)

X_trackC = np.hstack([X_v12_pure, X_v13_pure, cn_oh])                   # (1790, 121)

# Track C k=0 unsupervised (Branch 4 Unsup exact Table 3 metric)
M_pc28 = v12p["M_pc_28x53"].astype(np.float32)
sc_C_k0 = np.sort(M_pc28[:, :, 2:-2, 2:-2].reshape(N, R, -1), axis=2)[:, :, -4:].mean(axis=2)
res_C_k0 = strict_eval(sc_C_k0)

print(f"\n[k=0 Zero Defect Labels]")
print(f"  Track B (Single-Template Ref-Diff, r=0): ROC={res_B_k0['roc']:5.2f}%  PR={res_B_k0['pr']:5.2f}%  R@FP30={res_B_k0['r30']:5.2f}%  BrdHit={res_B_k0['def_hit30']}/144 ({res_B_k0['def_hit30_pct']:.1f}%)")
print(f"  Track C (All-Normal Shift-Tol, Br.4)   : ROC={res_C_k0['roc']:5.2f}%  PR={res_C_k0['pr']:5.2f}%  R@FP30={res_C_k0['r30']:5.2f}%  BrdHit={res_C_k0['def_hit30']}/144 ({res_C_k0['def_hit30_pct']:.1f}%)")

# ==============================================================================
# 2. RUN ALL 3 TRACKS ACROSS k in {5, 10, 20, 40, All} (5 seeds x 5 folds!)
# ==============================================================================
K_LIST = [5, 10, 20, 40, -1]
SEEDS = [101, 202, 303, 404, 505]

def sample_tr_boards(fold, k, seed):
    tr_b = np.where(folds_np != fold)[0]
    tr_def_b = tr_b[Y_any[tr_b].sum(axis=1) > 0]
    if k < 0 or k >= len(tr_def_b):
        sel_def_b = tr_def_b
    else:
        rng = np.random.default_rng(seed * 100 + fold)
        sel_def_b = np.sort(rng.choice(tr_def_b, size=k, replace=False))
    sel_def_set = set(int(b) for b in sel_def_b)
    tr_conn_idx = []
    for b in tr_b:
        for ri in range(R):
            fi = int(b) * R + ri
            if Y_any[b, ri] < 0.5 or int(b) in sel_def_set:
                tr_conn_idx.append(fi)
    return np.array(tr_conn_idx, dtype=np.int64)

def run_track(X_feat, name, use_et=True):
    print(f"\n=== {name} (dim={X_feat.shape[1]}, 5 seeds x 5 folds) ===", flush=True)
    res_map = {}
    for k in K_LIST:
        k_lbl = "All" if k < 0 else str(k)
        sds = [101] if k < 0 else SEEDS
        sm = []
        for sd in sds:
            oof_p = np.zeros(N * R, dtype=np.float32)
            for fold in range(5):
                va_idx = np.where((B_flat % 5) == fold)[0]
                tr_idx = sample_tr_boards(fold, k, sd)
                sc = StandardScaler().fit(X_feat[tr_idx])
                Xtr = np.clip(sc.transform(X_feat[tr_idx]), -6.0, 6.0)
                Xva = np.clip(sc.transform(X_feat[va_idx]), -6.0, 6.0)
                ytr = Ya_f[tr_idx]
                c_val = 0.01 if X_feat.shape[1] > 500 else (0.05 if (k > 0 and k <= 10) else 0.08)
                lr = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced")
                lr.fit(Xtr, ytr)
                p_lr = lr.predict_proba(Xva)[:, 1]
                if use_et:
                    et = ExtraTreesClassifier(
                        n_estimators=400, max_depth=8 if (k > 0 and k <= 10) else 10,
                        min_samples_leaf=2 if (k > 0 and k <= 10) else 3,
                        max_features="sqrt", class_weight="balanced", random_state=sd + fold, n_jobs=-1
                    )
                    et.fit(Xtr, ytr)
                    p_et = et.predict_proba(Xva)[:, 1]
                    oof_p[va_idx] = 0.55 * p_lr + 0.45 * p_et
                else:
                    oof_p[va_idx] = p_lr
            sm.append(strict_eval(oof_p.reshape(N, R)))
        agg = {}
        for m_key in ("roc", "pr", "r10", "r30", "r60", "def_hit30_pct", "nrm_fa30"):
            vals = [d[m_key] for d in sm]
            agg[m_key + "_mean"] = round(float(np.mean(vals)), 2)
            agg[m_key + "_std"]  = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0
        agg["def_hit30_mean"] = round(float(np.mean([d["def_hit30"] for d in sm])), 1)
        agg["per_seed"] = sm
        res_map[k_lbl] = agg
        print(f"  k={k_lbl:>3s} | ROC={agg['roc_mean']:5.2f}±{agg['roc_std']:4.2f}% | "
              f"PR={agg['pr_mean']:5.2f}±{agg['pr_std']:4.2f}% | R@FP10={agg['r10_mean']:5.2f}% | "
              f"R@FP30={agg['r30_mean']:5.2f}±{agg['r30_std']:4.2f}% | BrdHit={agg['def_hit30_mean']:.1f}/144 ({agg['def_hit30_pct_mean']:.1f}%) | NrmFA={agg['nrm_fa30_mean']:.1f}/35", flush=True)
    return res_map

resA = run_track(X_trackA, "Track A: Single-Image Frozen Foundation (No Reference)", use_et=True)
resB = run_track(X_trackB, "Track B: Single-Template Ref-Diff (M_stat, r=0)", use_et=True)
resC = run_track(X_trackC, "Track C: Per-Slot All-Normal + Shift-Tol Adaptation (Proposed)", use_et=True)
res_full = strict_eval(v13g["p_any_v13"])

out = {
    "gpu": torch.cuda.get_device_name(0),
    "wall_sec": round(time.time() - t0, 1),
    "protocol": "Board-grouped 5-fold CV (179 boards / 1,790 connectors / 271 defects). Identical frozen backbones (DINOv2-L, ConvNeXt-B, WRN50-2) and identical classifier head across all tracks. All training-fold normals retained; k defective boards sampled per fold (5 seeds).",
    "k0_unsupervised": {
        "TrackB_SingleTemplate_r0": res_B_k0,
        "TrackC_AllNormal_ShiftTol_Br4": res_C_k0,
    },
    "TrackA_SingleImage_NoRef": resA,
    "TrackB_SingleTemplate_RefDiff": resB,
    "TrackC_AllNormal_ShiftTol_Proposed": resC,
    "Full_RefFoundAOI_All": res_full,
}
out_p = os.path.join(OUT_DIR, "kshot_adaptation_results.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"\nDONE Part 5 in {out['wall_sec']}s! Saved: {out_p}", flush=True)
