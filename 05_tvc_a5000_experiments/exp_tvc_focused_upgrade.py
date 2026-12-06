# -*- coding: utf-8 -*-
"""
TVC Focused Reviewer-Driven Upgrade Script (runs in ~35s on RTX A5000):
  1. Completes the 2x2 Controlled Mechanism Matrix on DINOv2-L (24x45):
     (Cross-Slot vs Per-Slot) x (No-Shift r=0 vs Local-Shift r=2), filling the missing Cross-Slot + r=0 cell.
  2. Strict Outer-Fold Isolated Head-to-Head Comparison:
     Strong Registered Optical Baseline (Branch 1: SOD+HR-CenterFPN) vs. RefFound-AOI-Lite vs. Lite+FDSS
     vs. Unfitted Equal-Weight Lite, reporting:
       - Connector Recall & Actual Held-Out FPR (at 1.98% and 1.65% training-fold quantiles)
       - Defect-Free Normal Board False Alarms (/35)
       - Defective Board Correct-Slot Hit Rate (/144)
       - Hard-Glare Normal Connector False Positives (/22)
       - Damage (177) & Debris (108) PR-AUC and Recall
       - Board-grouped paired Bootstrap p-values vs. Branch 1 Optical Baseline
  3. Exports real Lot-II connector imagery + coarse/fine/shifted pixel & DINOv2-L (r=0 vs r=2) maps
     for the redesigned mechanism-focused Fig. 2!
"""
import os, json, time, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = os.path.expanduser("~/dsp_a5000_exp/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
import timm
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device("cuda")
assert torch.cuda.is_available()
print(f"=== TVC FOCUSED UPGRADE on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE = os.path.expanduser("~/dsp_a5000_exp")
OUT_DIR = os.path.expanduser("~/tvc_exp")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "tvc_focused_upgrade.json")
OUT_FIG2 = os.path.join(OUT_DIR, "tvc_fig2_mechanism_assets.npz")

kr = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]
Q_rgb = kr["Q_rgb"]     # (179, 10, 3, 224, 420)
M_adp = kr["M_adapt"]   # (179, 10, 3, 224, 420)
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
Y_any = kr["Y_any"].astype(np.float32)
HN    = kr["HARD_NEG"].astype(np.float32)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
S_flat = np.tile(np.arange(R), N)
Ya_f, Yd_f, Yb_f, HN_f = Y_any.reshape(-1), Y_dmg.reshape(-1), Y_deb.reshape(-1), HN.reshape(-1)
Q_flat = Q_rgb.reshape(n_tot, 3, 224, 420)
M_flat = M_adp.reshape(n_tot, 3, 224, 420)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def lg(p, eps=5e-3):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def eval_full_breakdown(pa, pd=None, pb=None):
    """Pooled + Strict training-fold locked evaluation with exact correct-slot hit & glare breakdown."""
    yt = (Ya_f > 0.5)
    sc = pa.astype(np.float64)
    roc = 100.0 * float(roc_auc_score(yt, sc))
    pr  = 100.0 * float(average_precision_score(yt, sc))
    order = np.argsort(-sc, kind="mergesort")
    sc_s, yt_s = sc[order], yt[order]
    ch = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    ctp, cfp = np.cumsum(yt_s)[ch], np.cumsum(~yt_s)[ch]
    n_pos = int(yt.sum())
    def pooled_op(max_fp):
        v = np.where(cfp <= max_fp)[0]
        if not len(v): return {"recall": 0.0, "tp": 0, "fp": 0, "correct_slot_brds": 0, "nrm_brds_fa": 0, "glare_fp": 0}
        vi = int(v[-1])
        thr = float(sc_s[ch[vi]])
        pred = (pa >= thr)
        p2 = pred.reshape(N, R)
        cs_hit = int(((p2 & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        any_hit = int((p2[def_brds].sum(axis=1) > 0).sum())
        na = int((p2[nrm_brds].sum(axis=1) > 0).sum())
        gfp = int((pred & (HN_f > 0.5)).sum())
        dmg_r = round(100.0 * float((pred & (Yd_f > 0.5)).sum()) / float((Yd_f > 0.5).sum()), 2)
        deb_r = round(100.0 * float((pred & (Yb_f > 0.5)).sum()) / float((Yb_f > 0.5).sum()), 2)
        return {
            "recall": round(100.0 * int(ctp[vi]) / n_pos, 2),
            "tp": int(ctp[vi]), "fp": int(cfp[vi]),
            "correct_slot_brds": cs_hit, "mislocated_brds": any_hit - cs_hit,
            "nrm_brds_fa": na, "glare_fp": gfp, "dmg_recall": dmg_r, "deb_recall": deb_r
        }
    def locked_op(target_fpr):
        pred = np.zeros(n_tot, dtype=bool)
        for fold in range(5):
            va = (B_flat % 5) == fold
            tr_nrm = (~va) & (Ya_f < 0.5)
            thr = float(np.quantile(pa[tr_nrm], 1.0 - target_fpr, method="higher"))
            pred[va] = pa[va] >= thr
        tp = int((pred & (Ya_f > 0.5)).sum())
        fp = int((pred & (Ya_f < 0.5)).sum())
        p2 = pred.reshape(N, R)
        cs_hit = int(((p2 & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        any_hit = int((p2[def_brds].sum(axis=1) > 0).sum())
        na = int((p2[nrm_brds].sum(axis=1) > 0).sum())
        gfp = int((pred & (HN_f > 0.5)).sum())
        dmg_r = round(100.0 * float((pred & (Yd_f > 0.5)).sum()) / float((Yd_f > 0.5).sum()), 2)
        deb_r = round(100.0 * float((pred & (Yb_f > 0.5)).sum()) / float((Yb_f > 0.5).sum()), 2)
        return {
            "target_fpr_pct": round(100.0 * target_fpr, 2),
            "tp": tp, "recall_pct": round(100.0 * tp / n_pos, 2),
            "fp": fp, "actual_fpr_pct": round(100.0 * fp / int((Ya_f < 0.5).sum()), 2),
            "correct_slot_brds": cs_hit, "mislocated_brds": any_hit - cs_hit,
            "nrm_brds_fa": na, "glare_fp": gfp, "dmg_recall": dmg_r, "deb_recall": deb_r
        }
    out = {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "pooled_fp10": pooled_op(10), "pooled_fp30": pooled_op(30),
        "locked_198": locked_op(0.0198), "locked_165": locked_op(0.0165),
    }
    if pd is not None:
        out["dmg_pr"] = round(100.0 * float(average_precision_score(Yd_f > 0.5, pd)), 2)
    if pb is not None:
        out["deb_pr"] = round(100.0 * float(average_precision_score(Yb_f > 0.5, pb)), 2)
    return out

out = {}

# ==============================================================================
# PART 1: COMPLETE 2x2 CONTROLLED MECHANISM MATRIX ON DINOv2-L (24x45)
# ==============================================================================
print("\n[1/3] Computing exact 2x2 Controlled Mechanism Matrix on DINOv2-L (24x45, blk 11+17)...", flush=True)
dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()

@torch.no_grad()
def extract_dl24(imgs_u8, bs=24):
    outs = []
    for s in range(0, len(imgs_u8), bs):
        x = torch.from_numpy(imgs_u8[s:s+bs]).to(device).float() / 255.0
        x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        outs.append(F.normalize(dm, dim=1, eps=1e-5).half().cpu())
    return torch.cat(outs, dim=0)

F_all = extract_dl24(Q_flat)  # (1790, 1024, 24, 45)
print("  Extracted DINOv2-L 24x45 features:", F_all.shape, flush=True)

@torch.no_grad()
def run_2x2_cell(per_slot, rad, topk_nn=3):
    N_tot, C, H, W = F_all.shape
    HW = H * W
    scores = np.zeros(N_tot, dtype=np.float32)
    k_agg = max(1, int(round(HW * 0.01)))
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    rng = np.random.default_rng(42)
    for fold in range(5):
        va_m = (B_flat % 5) == fold
        tr_nrm_m = (~va_m) & (Ya_f < 0.5)
        for slot in range(R):
            va_idx = np.where(va_m & (S_flat == slot))[0]
            if per_slot:
                tr_idx = np.where(tr_nrm_m & (S_flat == slot))[0]
            else:
                # Sample SAME normal count M from pooled cross-slot normals for exact sample-size control!
                m_slot = int((tr_nrm_m & (S_flat == slot)).sum())
                pool_idx = np.where(tr_nrm_m)[0]
                tr_idx = rng.choice(pool_idx, size=m_slot, replace=False)
            q_gpu = F_all[va_idx].to(device)
            r_gpu = F_all[tr_idx].to(device)
            V, M = q_gpu.shape[0], r_gpu.shape[0]
            q_flat = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                r_sh = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
                r_flat = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                for h0 in range(0, HW, 512):
                    h1 = min(HW, h0 + 512)
                    sims = torch.bmm(q_flat[h0:h1], r_flat[h0:h1])
                    if dy != 0 or dx != 0:
                        idx = torch.arange(h0, h1, device=device)
                        yy, xx = idx // W, idx % W
                        bad = ((yy - dy) < 0) | ((yy - dy) >= H) | ((xx - dx) < 0) | ((xx - dx) >= W)
                        if bad.any(): sims[bad] = -2.0
                    top_s = torch.topk(sims, k=min(topk_nn, M), dim=2).values
                    best_k[h0:h1] = torch.topk(torch.cat([best_k[h0:h1], top_s], dim=2), k=topk_nn, dim=2).values
            dist = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0)
            scores[va_idx] = torch.topk(dist, k=k_agg, dim=0).values.mean(dim=0).cpu().numpy()
            del q_gpu, r_gpu, q_flat, best_k, dist
    return scores

m2x2 = {}
for tag, ps, rd in [
    ("cross_slot_r0", False, 0),
    ("cross_slot_r2", False, 2),
    ("per_slot_r0",   True,  0),
    ("per_slot_r2",   True,  2),
]:
    sc = run_2x2_cell(ps, rd)
    ev = eval_full_breakdown(sc)
    m2x2[tag] = {"roc": ev["roc"], "pr": ev["pr"], "r30": ev["pooled_fp30"]["recall"], "boards30": ev["pooled_fp30"]["correct_slot_brds"]}
    print(f"  2x2 [{tag}]: {m2x2[tag]}", flush=True)
out["matrix_2x2_dinov2l_24x45"] = m2x2

# ==============================================================================
# PART 2: STRICT OUTER-FOLD HEAD-TO-HEAD (BRANCH 1 OPTICAL BASELINE vs LITE vs LITE+FDSS)
# ==============================================================================
print("\n[2/3] Running Strict Outer-Fold Isolated Head-to-Head Comparison...", flush=True)
v7  = np.load(os.path.join(BASE, "oof_npz", "v7_grand_dualclass_oof.npz"))
v9m = np.load(os.path.join(BASE, "oof_npz", "v9_micro_roi_verifier_oof.npz"))
v9f = np.load(os.path.join(BASE, "oof_npz", "v9_freqlab_stride2_oof.npz"))
v10 = np.load(os.path.join(BASE, "oof_npz", "v10_symdiff_anat_oof.npz"))
v11a = np.load(os.path.join(BASE, "oof_npz", "v11_2x_dinov2_wrn_oof.npz"))
v11b = np.load(os.path.join(BASE, "oof_npz", "v11_trifoundation_guided_oof.npz"))
v13 = np.load(os.path.join(BASE, "oof_npz", "v13_grand_dualclass_oof.npz"))
fd  = np.load(os.path.join(BASE, "results", "dsp_part11_fdss_oof.npz"))

print("  v7 keys:", list(v7.keys()))
print("  v13 keys:", list(v13.keys()))
print("  fd keys:", list(fd.keys()))

# Extract exact Branch 1 (SOD+HR-CenterFPN), Lite (v13/Branch1+3), Lite+FDSS, and Unfitted Equal-Weight Lite
b1_a = v7["oof_any"].reshape(-1) if "oof_any" in v7 else v7[list(v7.keys())[0]].reshape(-1)
b1_d = v7["oof_dmg"].reshape(-1) if "oof_dmg" in v7 else None
b1_b = v7["oof_deb"].reshape(-1) if "oof_deb" in v7 else None

# Also check v13 keys to get exact oa_lite / oa_v13 / individual channels
def get_arr(npz, names):
    for n in names:
        if n in npz:
            return npz[n].reshape(-1).astype(np.float32)
    return None

sod_hr_a = get_arr(v7, ["oof_any", "pa", "any"])
sod_hr_d = get_arr(v7, ["oof_dmg", "pd", "dmg"])
sod_hr_b = get_arr(v7, ["oof_deb", "pb", "deb"])

lite_a = get_arr(v13, ["oa_lite", "lite_any", "oa_v11"])
lite_d = get_arr(v13, ["od_lite", "lite_dmg", "od_v11"])
lite_b = get_arr(v13, ["ob_lite", "lite_deb", "ob_v11"])
if lite_a is None:
    # Load v11_grand_dualclass_oof which is exact Row 4 (RefFound-AOI-Lite)
    v11g = np.load(os.path.join(BASE, "oof_npz", "v11_grand_dualclass_oof.npz"))
    print("  v11g keys:", list(v11g.keys()))
    lite_a = get_arr(v11g, ["oa_v11", "oof_any", "oa_lite", "pa"])
    lite_d = get_arr(v11g, ["od_v11", "oof_dmg", "od_lite", "pd"])
    lite_b = get_arr(v11g, ["ob_v11", "oof_deb", "ob_lite", "pb"])

lite_fdss_a = fd["oa_lite_p"].reshape(-1).astype(np.float32)
lite_fdss_d = fd["od_lite_p"].reshape(-1).astype(np.float32)
lite_fdss_b = fd["ob_lite_p"].reshape(-1).astype(np.float32)
fdss_solo_a = fd["oof_fdss"][:, :, 2].reshape(-1).astype(np.float32)

# Build strictly unfitted equal-weight fusion of Branch 1 + Branch 3 (MS-FoundDiff + TriFound-Verifier) + FDSS
ms_a = get_arr(v11a, ["oof_any", "pa", "any"])
tf_a = get_arr(v11b, ["oof_any", "pa", "any"])
mr_a = get_arr(v9m,  ["oof_any", "pa", "any"])
fl_a = get_arr(v9f,  ["oof_any", "pa", "any"])
sy_a = get_arr(v10,  ["oof_any", "pa", "any"])
print("  Loaded components:", [x is not None for x in [sod_hr_a, mr_a, fl_a, sy_a, ms_a, tf_a, fdss_solo_a]])

h2h = {}
if sod_hr_a is not None:
    h2h["Branch1_SOD_HR_Optical"] = eval_full_breakdown(sod_hr_a, sod_hr_d, sod_hr_b)
if lite_a is not None:
    h2h["RefFound_AOI_Lite_OuterFold"] = eval_full_breakdown(lite_a, lite_d, lite_b)
h2h["RefFound_AOI_Lite_FDSS_OuterFold"] = eval_full_breakdown(lite_fdss_a, lite_fdss_d, lite_fdss_b)
if all(x is not None for x in [sod_hr_a, mr_a, fl_a, sy_a, ms_a, tf_a]):
    eq_lite = sig((lg(sod_hr_a) + lg(mr_a) + lg(fl_a) + lg(sy_a) + lg(ms_a) + lg(tf_a)) / 6.0)
    h2h["EqualWeight_Lite_Unfitted"] = eval_full_breakdown(eq_lite)
    eq_lite_fdss = sig((lg(sod_hr_a) + lg(mr_a) + lg(fl_a) + lg(sy_a) + lg(ms_a) + lg(tf_a) + lg(fdss_solo_a)) / 7.0)
    h2h["EqualWeight_Lite_FDSS_Unfitted"] = eval_full_breakdown(eq_lite_fdss)

# Paired board-grouped bootstrap: Lite+FDSS vs Branch 1 Optical Baseline
rng = np.random.default_rng(2026)
def boot_cmp(s_base, s_new, B_rep=2000):
    s0 = s_base.reshape(N, R); s1 = s_new.reshape(N, R)
    d_pr, d_r30 = np.empty(B_rep), np.empty(B_rep)
    for b in range(B_rep):
        bi = rng.integers(0, N, size=N)
        yb = (Y_any[bi].reshape(-1) > 0.5)
        a0, a1 = s0[bi].reshape(-1), s1[bi].reshape(-1)
        d_pr[b] = average_precision_score(yb, a1) - average_precision_score(yb, a0)
        def r30_fn(sc):
            o = np.argsort(-sc, kind="mergesort"); y_o = yb[o]; s_o = sc[o]
            c = np.r_[np.where(s_o[:-1] != s_o[1:])[0], len(s_o) - 1]
            tp, fp = np.cumsum(y_o)[c], np.cumsum(~y_o)[c]
            v = np.where(fp <= 30)[0]
            return (tp[v[-1]] / yb.sum()) if len(v) else 0.0
        d_r30[b] = r30_fn(a1) - r30_fn(a0)
    return {
        "delta_pr_pp": round(100.0 * float(average_precision_score(Ya_f > 0.5, s_new) - average_precision_score(Ya_f > 0.5, s_base)), 2),
        "p_pr": round(float(2.0 * min((d_pr <= 0).mean(), (d_pr >= 0).mean())), 4),
        "delta_r30_pp": round(100.0 * float(np.mean(d_r30)), 2),
        "p_r30": round(float(2.0 * min((d_r30 <= 0).mean(), (d_r30 >= 0).mean())), 4),
    }

if sod_hr_a is not None:
    h2h["bootstrap_LiteFDSS_vs_Branch1"] = boot_cmp(sod_hr_a, lite_fdss_a)

for k, v in h2h.items():
    print(f"  H2H [{k}]: {v}", flush=True)
out["head_to_head_strict_outer_fold"] = h2h

# ==============================================================================
# PART 3: EXPORT REAL-BOARD MECHANISM ASSETS FOR REDESIGNED FIG. 2
# ==============================================================================
print("\n[3/3] Exporting Real-Board Mechanism Assets for Redesigned Fig. 2...", flush=True)
# Two real connectors:
#   (1) Normal high-glare connector: B048-CN2 (bnum=48, slot=1)
#   (2) Real 4-6 px micro-defect connector: B087-CN6 (bnum=87, slot=5, solder ball)
fig2_assets = {}
for tag, bnum, sl in [("normal_B048_CN2", 48, 1), ("defect_B087_CN6", 87, 5)]:
    bi = int(np.where(valid_bnums == bnum)[0][0])
    idx = bi * R + sl
    fold = int(bnum % 5)
    tr_idx = np.where(((B_flat % 5) != fold) & (Ya_f < 0.5) & (S_flat == sl))[0]

    q_fine = Q_flat[idx]      # (3, 224, 420) fine-registered query
    r_ref  = M_flat[idx]      # (3, 224, 420) normal reference
    # Controlled synthetic 4-px diagonal shift representing pre-Stage-2 / residual mechanical misalignment
    q_shift4 = np.roll(np.roll(q_fine, 4, axis=1), 4, axis=2)

    # Pixel optical absolute residuals
    pix_fine   = np.abs(q_fine.astype(np.float32) - r_ref.astype(np.float32)).mean(axis=0) / 255.0
    pix_shift4 = np.abs(q_shift4.astype(np.float32) - r_ref.astype(np.float32)).mean(axis=0) / 255.0

    # DINOv2-L 24x45 patch anomaly maps on shifted query (r=0 vs r=2) against per-slot normal bank!
    f_q_sh = extract_dl24(q_shift4[None])[0]  # (1024, 24, 45)
    f_q_fn = extract_dl24(q_fine[None])[0]
    r_bank = F_all[tr_idx].to(device)         # (M, 1024, 24, 45)

    def patch_map(f_q, rad):
        C, H, W = f_q.shape; HW = H * W; M = r_bank.shape[0]
        qf = f_q.to(device).permute(1, 2, 0).reshape(HW, 1, C)
        bk = torch.full((HW, 1, 3), -2.0, device=device, dtype=torch.float16)
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                rs = torch.roll(r_bank, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_bank
                rf = rs.permute(2, 3, 1, 0).reshape(HW, C, M)
                sims = torch.bmm(qf, rf)
                if dy or dx:
                    idv = torch.arange(HW, device=device)
                    yy, xx = idv // W, idv % W
                    bad = ((yy - dy) < 0) | ((yy - dy) >= H) | ((xx - dx) < 0) | ((xx - dx) >= W)
                    if bad.any(): sims[bad] = -2.0
                ts = torch.topk(sims, k=3, dim=2).values
                bk = torch.topk(torch.cat([bk, ts], dim=2), k=3, dim=2).values
        return (1.0 - bk.float().mean(dim=2)).clamp(0.0, 2.0).reshape(H, W).cpu().numpy()

    map_sh_r0 = patch_map(f_q_sh, 0)
    map_sh_r2 = patch_map(f_q_sh, 2)
    map_fn_r2 = patch_map(f_q_fn, 2)
    del r_bank; torch.cuda.empty_cache()

    fig2_assets[f"{tag}_ref"]        = r_ref.transpose(1, 2, 0)
    fig2_assets[f"{tag}_q_fine"]     = q_fine.transpose(1, 2, 0)
    fig2_assets[f"{tag}_pix_shift4"] = pix_shift4.astype(np.float32)
    fig2_assets[f"{tag}_pix_fine"]   = pix_fine.astype(np.float32)
    fig2_assets[f"{tag}_dino_sh_r0"] = map_sh_r0.astype(np.float32)
    fig2_assets[f"{tag}_dino_sh_r2"] = map_sh_r2.astype(np.float32)
    fig2_assets[f"{tag}_dino_fn_r2"] = map_fn_r2.astype(np.float32)
    print(f"  Exported {tag}: pix_shift4_max={pix_shift4.max():.3f}, pix_fine_max={pix_fine.max():.3f}, dino_r0_max={map_sh_r0.max():.3f}, dino_r2_max={map_sh_r2.max():.3f}", flush=True)

out["elapsed_s"] = round(time.time() - t0, 1)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
np.savez_compressed(OUT_FIG2, **fig2_assets)
print(f"=== TVC FOCUSED UPGRADE COMPLETE in {out['elapsed_s']}s ===", flush=True)
