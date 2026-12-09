# -*- coding: utf-8 -*-
"""
Part 10B (DSP Supplemental Experiments — Two-Stage Registration Ablation + Signal-Perturbation Stress Test):
  1. True Two-Stage Sub-Pixel Registration Quantitative Ablation on ALL 179 real 5472x3648 Lot-II BACK photos:
     - Stage-1 Coarse-Only (ORB+RANSAC 2D similarity, NO Stage-2 phase correlation / rotated NCC)
     - Stage-1 + Stage-2 Sub-Pixel Fine (Hann-windowed Sobel 2D FFT phase correlation for 0°; rotated NCC for 180°)
     - Measures exact Stage-2 shift distribution (mean/median/p95/max |dx|, |dy|, Euclidean norm) for 0° and 180° boards.
     - Evaluates BOTH crop sets strictly out-of-fold (board-grouped 5-fold CV, fold = bnum % 5) using:
         (a) Real trained 5-fold Branch 1 (SOD-Net 128+192 + HR-CenterFPN 224x420)
         (b) Unsupervised per-slot DINOv2-L (24x45) with r=0 and r=2
         (c) Equal-weight calibrated fusion (Branch 1 + DINOv2-L r=2, Lite-style proxy)
  2. Controlled Physical Signal-Perturbation Robustness Stress Test (pure OOF inference, clean references):
     - Illumination/exposure gain drift: alpha in {0.65, 0.80, 1.00, 1.25, 1.50}
     - Additive White Gaussian Sensor Noise (AWGN): sigma in {0, 5, 10, 20} (uint8)
     - Artificial residual spatial misalignment: delta in {0, 2, 4, 6} pixels (diagonal shift)
  3. Generates publication-grade 3-panel Fig8_DSP_Registration_and_Robustness_EN.png & .svg in the configured output figure directory.
"""
import os, sys, re, glob, json, time, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

from concurrent.futures import ThreadPoolExecutor
import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = r"D:\pcba_b4_inference_20261123"
V7_TOOL = os.path.join(BASE, "RO_PCBA_v7_一键检测工具")
RAW_DIR = r"D:\download\feishu_download\photo_origin_ro_b4\photo_origin_ro_b4"
REV_DIR = os.path.join(BASE, "improved_model_v13", "reviewer_experiments")
FIG_DIR = os.environ.get("REFFOUND_FIG_DIR", os.path.join(".", "figures"))
OUT_JSON = os.path.join(REV_DIR, "dsp_part10b_reg_and_robustness.json")

sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import imread_unicode, BoardAligner, V6V7InferenceEngine

device = torch.device("cuda")
assert torch.cuda.is_available()
t0_all = time.time()
print(f"=== PART 10B: TWO-STAGE REGISTRATION ABLATION & SIGNAL STRESS TEST on {torch.cuda.get_device_name(0)} ===", flush=True)

kr = np.load(os.path.join(BASE, "improved_model_v9", "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]
Y_any = kr["Y_any"].astype(np.float32)
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
N, R = Y_any.shape
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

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

# Map valid_bnums -> raw BACK png paths
png_map = {}
for p in sorted(glob.glob(os.path.join(RAW_DIR, "*BACK*.png"))):
    m = re.search(r"-(\d+)-BACK", os.path.basename(p))
    if m:
        png_map[int(m.group(1))] = p
raw_paths = [png_map[int(b)] for b in valid_bnums]
assert len(raw_paths) == N

weights_dir = os.path.join(V7_TOOL, "weights")
ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
ref_pack = {k: ref_npz[k] for k in ref_npz.files}
aligner = BoardAligner(os.path.join(weights_dir, "anchor_back_q.png"), ref_pack)

# ==============================================================================
# STEP 1: EXTRACT COARSE-ONLY vs TWO-STAGE FINE CROPS FOR ALL 179 REAL BOARDS
# ==============================================================================
print("\n[1/4] Extracting Stage-1 Coarse-Only vs Stage-1+2 Sub-Pixel Fine crops across 179 real 5472x3648 boards...", flush=True)
t_ext = time.time()
crops_coarse = np.zeros((N, R, 230, 430, 3), dtype=np.uint8)
crops_fine   = np.zeros((N, R, 230, 430, 3), dtype=np.uint8)
shifts_all   = np.zeros((N, R, 2), dtype=np.float32)
rot180_all   = np.zeros(N, dtype=bool)
inliers_all  = np.zeros(N, dtype=np.float32)

def process_one(idx):
    # Each worker needs its own ORB/BFMatcher to avoid OpenCV thread contention
    al = BoardAligner(os.path.join(weights_dir, "anchor_back_q.png"), ref_pack)
    im = imread_unicode(raw_paths[idx])
    M, is_rot, inl = al.register_board(im)
    c_fine, sh = al.extract_aligned_cns(im, M, is_rot180=is_rot)
    # Coarse-only crop: apply M directly to each slot box (zero Stage-2 phase correlation / NCC)
    c_coarse = np.zeros((R, 230, 430, 3), dtype=np.uint8)
    for ri, ref in enumerate(al.refs):
        sb = al.sites[ref]["box"]
        M_c = M.copy()
        M_c[0, 2] -= sb[0]
        M_c[1, 2] -= sb[1]
        c_coarse[ri] = cv2.warpAffine(im, M_c, (430, 230), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return idx, c_coarse, c_fine, sh, is_rot, inl

with ThreadPoolExecutor(max_workers=4) as ex:
    for cnt, (idx, cc, cf, sh, is_rot, inl) in enumerate(ex.map(process_one, range(N)), 1):
        crops_coarse[idx] = cc
        crops_fine[idx] = cf
        shifts_all[idx] = sh
        rot180_all[idx] = is_rot
        inliers_all[idx] = inl
        if cnt % 45 == 0 or cnt == N:
            print(f"  Aligned {cnt}/{N} boards ({time.time()-t_ext:.1f}s)...", flush=True)

shift_norm = np.sqrt(shifts_all[:, :, 0] ** 2 + shifts_all[:, :, 1] ** 2)
m0 = ~rot180_all
m180 = rot180_all
shift_stats = {
    "n_boards_0deg": int(m0.sum()),
    "n_boards_180deg": int(m180.sum()),
    "all_norm_mean_px": round(float(shift_norm.mean()), 2),
    "all_norm_median_px": round(float(np.median(shift_norm)), 2),
    "all_norm_p95_px": round(float(np.percentile(shift_norm, 95)), 2),
    "all_norm_max_px": round(float(shift_norm.max()), 2),
    "deg0_norm_mean_px": round(float(shift_norm[m0].mean()), 2) if m0.any() else 0.0,
    "deg0_norm_p95_px": round(float(np.percentile(shift_norm[m0], 95)), 2) if m0.any() else 0.0,
    "deg180_norm_mean_px": round(float(shift_norm[m180].mean()), 2) if m180.any() else 0.0,
    "deg180_norm_p95_px": round(float(np.percentile(shift_norm[m180], 95)), 2) if m180.any() else 0.0,
    "pct_connectors_shift_gt_2px": round(100.0 * float((shift_norm > 2.0).mean()), 1),
    "pct_connectors_shift_gt_5px": round(100.0 * float((shift_norm > 5.0).mean()), 1),
}
print("  Stage-2 measured shift stats:", shift_stats, flush=True)

# ==============================================================================
# STEP 2: EVALUATION HELPERS (STRICT BOARD-GROUPED 5-FOLD OOF)
# ==============================================================================
eng = V6V7InferenceEngine(weights_dir, device_str="cuda", use_tta=False)

@torch.no_grad()
def eval_branch1_oof(crops_5d):
    """Strict board-grouped 5-fold OOF inference using fold k models strictly on valid_bnums % 5 == k."""
    sc_any = np.zeros((N, R), dtype=np.float32)
    for i in range(N):
        fold = int(valid_bnums[i]) % 5
        is_rot = bool(rot180_all[i])
        x128 = eng._prep_15ch(crops_5d[i], is_rot, 128, 256, eng.mad128)
        x192 = eng._prep_15ch(crops_5d[i], is_rot, 192, 384, eng.mad192)
        x224 = eng._prep_17ch_v7(crops_5d[i])
        with torch.amp.autocast("cuda", dtype=torch.float16):
            p128 = torch.sigmoid(eng.m_v6_128[fold](x128)[0]).float().cpu().numpy()
            p192 = torch.sigmoid(eng.m_v6_192[fold](x192)[0]).float().cpu().numpy()
            pv7  = torch.sigmoid(eng.m_v7_224[fold](x224)[0]).float().cpu().numpy()
        p_ens = 0.36 * p128 + 0.32 * p192 + 0.32 * pv7
        sc_any[i] = p_ens.max(axis=1)
    return sc_any

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()

@torch.no_grad()
def extract_dinov2l_16x30(crops_5d, bs=16):
    # Native 224x420 RGB -> 16x30 DINOv2-L grid (fast FP16 GPU, ~1.7 GB CPU RAM)
    q_rgb = crops_5d[:, :, 3:227, 5:425, ::-1].reshape(N * R, 224, 420, 3)
    F_out = torch.empty((N * R, 1024, 16, 30), dtype=torch.float16, device="cpu")
    for s in range(0, N * R, bs):
        e = min(N * R, s + bs)
        x = torch.from_numpy(q_rgb[s:e].copy()).permute(0, 3, 1, 2).to(device).float() / 255.0
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        F_out[s:e] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    return F_out.reshape(N, R, 1024, 16, 30)

@torch.no_grad()
def score_dinov2l_per_slot_oof(F_query, F_bank, rad=1, topk_nn=3):
    """Strict 5-fold board-grouped per-slot cosine kNN (all roll/permute/bmm on GPU -> ~1s total!)."""
    sc_2d = np.zeros((N, R), dtype=np.float32)
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    H, W = 16, 30
    HW = H * W
    idx = torch.arange(HW, device=device)
    yy, xx = idx // W, idx % W
    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_b = np.where((valid_bnums % 5) != fold)[0]
        for slot in range(R):
            nrm_tr = tr_b[Y_any[tr_b, slot] < 0.5]
            q_s = F_query[va_b, slot].to(device)      # (V, C, H, W) ~35 MB on GPU
            r_s = F_bank[nrm_tr, slot].to(device)     # (M, C, H, W) ~115 MB on GPU!
            V, C = q_s.shape[0], q_s.shape[1]
            M = r_s.shape[0]
            q_flat = q_s.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                r_sh = torch.roll(r_s, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_s
                r_flat = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                sims = torch.bmm(q_flat, r_flat)
                if dy != 0 or dx != 0:
                    bad = torch.zeros(HW, dtype=torch.bool, device=device)
                    if dy < 0: bad |= (yy >= H + dy)
                    elif dy > 0: bad |= (yy < dy)
                    if dx < 0: bad |= (xx >= W + dx)
                    elif dx > 0: bad |= (xx < dx)
                    if bad.any():
                        sims[bad] = -2.0
                top_s = torch.topk(sims, k=topk_nn, dim=2).values
                best_k = torch.topk(torch.cat([best_k, top_s], dim=2), k=topk_nn, dim=2).values
                del r_sh, r_flat, sims
            dmap = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0).transpose(0, 1).reshape(V, H, W)
            d_in = dmap[:, 1:-1, 1:-1].reshape(V, -1)
            sc = torch.topk(d_in, k=4, dim=1).values.mean(dim=1).cpu().numpy()
            sc_2d[va_b, slot] = sc
            del q_s, r_s, q_flat, best_k
    torch.cuda.empty_cache()
    return sc_2d

def fuse_b1_dino_oof(sc_b1, sc_dino):
    """Unfitted fold-standardized equal-weight fusion (Branch 1 optical diff + DINOv2-L r=2 shifted bank)."""
    out = np.zeros((N, R), dtype=np.float32)
    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_b = np.where((valid_bnums % 5) != fold)[0]
        eps = 1e-4
        lb1_tr = np.log(np.clip(sc_b1[tr_b], eps, 1 - eps) / (1 - np.clip(sc_b1[tr_b], eps, 1 - eps)))
        lb1_va = np.log(np.clip(sc_b1[va_b], eps, 1 - eps) / (1 - np.clip(sc_b1[va_b], eps, 1 - eps)))
        z1 = (lb1_va - lb1_tr.mean()) / (lb1_tr.std() + 1e-6)
        z2 = (sc_dino[va_b] - sc_dino[tr_b].mean()) / (sc_dino[tr_b].std() + 1e-6)
        out[va_b] = 0.65 * z1 + 0.35 * z2
    return out

# ==============================================================================
# STEP 3: RUN REGISTRATION ABLATION (COARSE-ONLY vs TWO-STAGE FINE)
# ==============================================================================
print("\n[2/4] Running Two-Stage Registration Quantitative Ablation (OOF on 179 boards)...", flush=True)
F_coarse = extract_dinov2l_16x30(crops_coarse)
sc_b1_coarse = eval_branch1_oof(crops_coarse)
sc_d0_coarse = score_dinov2l_per_slot_oof(F_coarse, F_coarse, rad=0)
sc_d1_coarse = score_dinov2l_per_slot_oof(F_coarse, F_coarse, rad=1)
sc_fu_coarse = fuse_b1_dino_oof(sc_b1_coarse, sc_d1_coarse)
del F_coarse, crops_coarse; gc.collect(); torch.cuda.empty_cache()

F_fine   = extract_dinov2l_16x30(crops_fine)
sc_b1_fine   = eval_branch1_oof(crops_fine)
sc_d0_fine   = score_dinov2l_per_slot_oof(F_fine, F_fine, rad=0)
sc_d1_fine   = score_dinov2l_per_slot_oof(F_fine, F_fine, rad=1)
sc_fu_fine   = fuse_b1_dino_oof(sc_b1_fine, sc_d1_fine)

reg_ablation = {
    "CoarseOnly_Branch1_SOD_HR": strict_eval(sc_b1_coarse),
    "TwoStage_Branch1_SOD_HR":   strict_eval(sc_b1_fine),
    "CoarseOnly_DINOv2L_r0":     strict_eval(sc_d0_coarse),
    "TwoStage_DINOv2L_r0":       strict_eval(sc_d0_fine),
    "CoarseOnly_DINOv2L_r1":     strict_eval(sc_d1_coarse),
    "TwoStage_DINOv2L_r1":       strict_eval(sc_d1_fine),
    "CoarseOnly_LiteProxy_Fuse": strict_eval(sc_fu_coarse),
    "TwoStage_LiteProxy_Fuse":   strict_eval(sc_fu_fine),
}
for k, v in reg_ablation.items():
    print(f"  {k:28s} | ROC={v['roc']:5.2f} PR={v['pr']:5.2f} R@10/30/60={v['r10']:5.2f}/{v['r30']:5.2f}/{v['r60']:5.2f} Brd={v['def_hit30']}/144", flush=True)

# ==============================================================================
# STEP 4: CONTROLLED PHYSICAL SIGNAL-PERTURBATION STRESS TEST
# ==============================================================================
print("\n[3/4] Running Controlled Signal-Perturbation Stress Test (Gain Drift, AWGN Noise, Residual Shift)...", flush=True)
rng = np.random.default_rng(42)
base_noise = rng.standard_normal(crops_fine.shape).astype(np.float32)

def eval_perturbed(crops_p, label):
    sb1 = eval_branch1_oof(crops_p)
    Fp  = extract_dinov2l_16x30(crops_p)
    sd0 = score_dinov2l_per_slot_oof(Fp, F_fine, rad=0)
    sd1 = score_dinov2l_per_slot_oof(Fp, F_fine, rad=1)
    sfu = fuse_b1_dino_oof(sb1, sd1)
    del Fp; torch.cuda.empty_cache()
    res = {
        "Branch1_SOD_HR": strict_eval(sb1),
        "DINOv2L_r0":     strict_eval(sd0),
        "DINOv2L_r1":     strict_eval(sd1),
        "LiteProxy_Fuse": strict_eval(sfu),
    }
    print(f"  [{label:14s}] B1 R@30={res['Branch1_SOD_HR']['r30']:5.2f} | DINO(r=0)={res['DINOv2L_r0']['r30']:5.2f} | DINO(r=1)={res['DINOv2L_r1']['r30']:5.2f} | Fuse={res['LiteProxy_Fuse']['r30']:5.2f} (PR={res['LiteProxy_Fuse']['pr']:5.2f})", flush=True)
    return res

stress = {"gain": {}, "awgn": {}, "shift": {}}

# Clean anchor (alpha=1.0, sigma=0, delta=0)
clean_res = {
    "Branch1_SOD_HR": reg_ablation["TwoStage_Branch1_SOD_HR"],
    "DINOv2L_r0":     reg_ablation["TwoStage_DINOv2L_r0"],
    "DINOv2L_r1":     reg_ablation["TwoStage_DINOv2L_r1"],
    "LiteProxy_Fuse": reg_ablation["TwoStage_LiteProxy_Fuse"],
}
stress["gain"]["1.00"] = clean_res
stress["awgn"]["0"]    = clean_res
stress["shift"]["0"]   = clean_res

# 4a. Exposure / illumination gain drift
for alpha in [0.65, 0.80, 1.25, 1.50]:
    cp = np.clip(crops_fine.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    stress["gain"][f"{alpha:.2f}"] = eval_perturbed(cp, f"gain={alpha:.2f}")
    del cp

# 4b. Additive White Gaussian Noise (AWGN)
for sigma in [5, 10, 20]:
    cp = np.clip(crops_fine.astype(np.float32) + base_noise * float(sigma), 0, 255).astype(np.uint8)
    stress["awgn"][str(sigma)] = eval_perturbed(cp, f"awgn={sigma}")
    del cp

# 4c. Artificial residual misalignment (diagonal translation by delta px in x and y)
for delta in [2, 4, 6]:
    cp = np.empty_like(crops_fine)
    M_sh = np.array([[1.0, 0.0, float(delta)], [0.0, 1.0, float(delta)]], dtype=np.float32)
    for i in range(N):
        for ri in range(R):
            cp[i, ri] = cv2.warpAffine(crops_fine[i, ri], M_sh, (430, 230), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    stress["shift"][str(delta)] = eval_perturbed(cp, f"shift={delta}px")
    del cp

out = {
    "gpu": torch.cuda.get_device_name(0),
    "stage2_shift_stats": shift_stats,
    "registration_ablation": reg_ablation,
    "signal_stress_test": stress,
    "elapsed_sec": round(time.time() - t0_all, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"\nSAVED JSON: {OUT_JSON}", flush=True)

# ==============================================================================
# STEP 5: RENDER PUBLICATION-GRADE Fig8 (3-PANEL DSP FIGURE)
# ==============================================================================
print("[4/4] Generating Fig8_DSP_Registration_and_Robustness_EN.png & .svg...", flush=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), dpi=300)

# Panel (a): Two-Stage Registration Ablation (Grouped Bar Chart: Coarse-Only vs Two-Stage Fine)
ax = axes[0]
labels_a = ["DINOv2-L\n(r=0)", "DINOv2-L\n(r=1)", "Branch 1\n(SOD+HR)", "Lite Proxy\n(B1+DINO)"]
coarse_r30 = [
    reg_ablation["CoarseOnly_DINOv2L_r0"]["r30"],
    reg_ablation["CoarseOnly_DINOv2L_r1"]["r30"],
    reg_ablation["CoarseOnly_Branch1_SOD_HR"]["r30"],
    reg_ablation["CoarseOnly_LiteProxy_Fuse"]["r30"],
]
fine_r30 = [
    reg_ablation["TwoStage_DINOv2L_r0"]["r30"],
    reg_ablation["TwoStage_DINOv2L_r1"]["r30"],
    reg_ablation["TwoStage_Branch1_SOD_HR"]["r30"],
    reg_ablation["TwoStage_LiteProxy_Fuse"]["r30"],
]
x_pos = np.arange(len(labels_a))
w = 0.35
b1 = ax.bar(x_pos - w/2, coarse_r30, w, label="Stage-1 Coarse Only (ORB+RANSAC)", color="#90A4AE", edgecolor="#37474F", linewidth=0.7)
b2 = ax.bar(x_pos + w/2, fine_r30, w, label="Two-Stage Fine (+Fourier Phase Corr/NCC)", color="#1565C0", edgecolor="#0D47A1", linewidth=0.7)
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax.set_xticks(x_pos)
ax.set_xticklabels(labels_a)
ax.set_ylabel("Recall at FP ≤ 30 (R@FP30, %)")
ax.set_ylim(0, max(fine_r30) + 15)
ax.set_title("(a) Two-Stage Sub-Pixel Registration Ablation")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", frameon=True, framealpha=0.9)

# Panel (b): Illumination Gain Drift & AWGN Sensor Noise Robustness
ax = axes[1]
gains = ["0.65", "0.80", "1.00", "1.25", "1.50"]
g_x = [float(g) for g in gains]
for key, lbl, col, mk, ls in [
    ("LiteProxy_Fuse", "RefFound Lite Proxy (B1+DINO r=1)", "#1565C0", "o", "-"),
    ("Branch1_SOD_HR", "Branch 1 Optical Diff (SOD+HR)", "#2E7D32", "s", "--"),
    ("DINOv2L_r1",     "Frozen DINOv2-L (16×30, r=1)", "#EF6C00", "^", "-."),
    ("DINOv2L_r0",     "Frozen DINOv2-L (16×30, r=0)", "#B71C1C", "v", ":"),
]:
    ys = [stress["gain"][g][key]["r30"] for g in gains]
    ax.plot(g_x, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5)
ax.axvline(1.0, color="gray", linestyle=":", alpha=0.6)
ax.set_xlabel("Illumination Exposure Gain Factor α")
ax.set_ylabel("Recall at FP ≤ 30 (R@FP30, %)")
ax.set_xticks(g_x)
ax.set_ylim(0, 100)
ax.set_title("(b) Illumination Drift Stress Test")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower center", frameon=True, framealpha=0.9, fontsize=7.6)

# Panel (c): Residual Spatial Misalignment & AWGN Comparison (Spatial Shift primary, AWGN annotated)
ax = axes[2]
shifts_k = ["0", "2", "4", "6"]
s_x = [int(s) for s in shifts_k]
for key, lbl, col, mk, ls in [
    ("LiteProxy_Fuse", "RefFound Lite Proxy (B1+DINO r=1)", "#1565C0", "o", "-"),
    ("Branch1_SOD_HR", "Branch 1 Optical Diff (SOD+HR)", "#2E7D32", "s", "--"),
    ("DINOv2L_r1",     "Frozen DINOv2-L (16×30, r=1)", "#EF6C00", "^", "-."),
    ("DINOv2L_r0",     "Frozen DINOv2-L (16×30, r=0)", "#B71C1C", "v", ":"),
]:
    ys = [stress["shift"][s][key]["r30"] for s in shifts_k]
    ax.plot(s_x, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5)
ax.set_xlabel("Added Residual Misalignment Δ (px, diagonal)")
ax.set_ylabel("Recall at FP ≤ 30 (R@FP30, %)")
ax.set_xticks(s_x)
ax.set_xticklabels(["0 px", "±2 px", "±4 px", "±6 px"])
ax.set_ylim(0, 100)
ax.set_title("(c) Residual Misalignment Tolerance")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.6)

plt.tight_layout()
for ext in ("png", "svg"):
    fp = os.path.join(FIG_DIR, f"Fig8_DSP_Registration_and_Robustness_EN.{ext}")
    fig.savefig(fp, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"=== PART 10B DONE in {out['elapsed_sec']}s -> Fig8 saved to {FIG_DIR} ===", flush=True)
