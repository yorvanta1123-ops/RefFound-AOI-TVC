# -*- coding: utf-8 -*-
"""
Part 10B-Strict (Zero-Leakage Per-Fold Training-Only Reference Pack on RTX A5000):
  - For EVERY fold f in {0, 1, 2, 3, 4}, constructs clean_meds[f], rot_meds[f], and clean_mads[f]
    STRICTLY from training-fold normal boards ((valid_bnums % 5 != f) & (Y_any[:, slot] < 0.5)).
  - Stage-2 fine alignment (Hann-windowed Sobel 2D FFT phase correlation for 0 deg; rotated NCC for 180 deg)
    and Branch 1 optical differencing (_prep_15ch / _prep_17ch_v7) for held-out fold f use ONLY fold f's
    training-only references and MADs (zero held-out boards in any template or MAD!).
  - Evaluates Stage-1 Coarse-Only vs. Two-Stage Fine + Controlled Stress Tests (Gain, AWGN, Diagonal Shift)
    under the identical board-grouped 5-fold CV and unified pooled FP<=30 protocol.
"""
import os, sys, re, glob, json, time, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

from concurrent.futures import ThreadPoolExecutor
import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = "/home/gongwl/dsp_a5000_exp"
V7_TOOL = os.path.join(BASE, "v7_tool")
RAW_DIR = "/home/gongwl/photo/RO"
OUT_JSON = os.path.join(BASE, "results", "dsp_part10b_strict_perfold_a5000.json")
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import imread_unicode, grad_mag_f32, BoardAligner, V6V7InferenceEngine

device = torch.device("cuda")
assert torch.cuda.is_available()
t0_all = time.time()
print(f"=== PART 10B-STRICT (PER-FOLD TRAINING-ONLY REFS) on {torch.cuda.get_device_name(0)} ===", flush=True)

kr = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]
Y_any = kr["Y_any"].astype(np.float32)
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

png_map = {}
for p in sorted(glob.glob(os.path.join(RAW_DIR, "*BACK*.png"))):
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

# ==============================================================================
# STEP 1: STAGE-1 COARSE ALIGNMENT & PADDED PATCH EXTRACTION (ALL 179 BOARDS)
# ==============================================================================
print("\n[1/5] Running Stage-1 coarse ORB+RANSAC & caching padded 286x486 patches...", flush=True)
t1 = time.time()
PAD0, PAD180 = 24, 28
H_C, W_C = 230, 430
crops_coarse = np.zeros((N, R, H_C, W_C, 3), dtype=np.uint8)
padded_all   = np.zeros((N, R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
rot180_all   = np.zeros(N, dtype=bool)
inliers_all  = np.zeros(N, dtype=np.float32)

ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
def stage1_one(idx):
    al = BoardAligner(anchor_path, ref_pack_dummy)
    im = imread_unicode(raw_paths[idx])
    M, is_rot, inl = al.register_board(im)
    cc = np.zeros((R, H_C, W_C, 3), dtype=np.uint8)
    pp = np.zeros((R, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8)
    for ri, ref in enumerate(refs):
        sb = sites[ref]["box"]
        M_c = M.copy(); M_c[0, 2] -= sb[0]; M_c[1, 2] -= sb[1]
        cc[ri] = cv2.warpAffine(im, M_c, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        M_p = M.copy(); M_p[0, 2] -= (sb[0] - PAD180); M_p[1, 2] -= (sb[1] - PAD180)
        pp[ri] = cv2.warpAffine(im, M_p, (W_C + 2 * PAD180, H_C + 2 * PAD180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return idx, cc, pp, is_rot, inl

with ThreadPoolExecutor(max_workers=8) as ex:
    for cnt, (idx, cc, pp, is_rot, inl) in enumerate(ex.map(stage1_one, range(N)), 1):
        crops_coarse[idx] = cc
        padded_all[idx] = pp
        rot180_all[idx] = is_rot
        inliers_all[idx] = inl
        if cnt % 60 == 0 or cnt == N:
            print(f"  Stage-1 done {cnt}/{N} ({time.time()-t1:.1f}s)", flush=True)

rot_bnums = [int(valid_bnums[i]) for i in np.where(rot180_all)[0]]
print(f"  180-deg boards (n={len(rot_bnums)}): {rot_bnums}, folds={[b%5 for b in rot_bnums]}", flush=True)

# ==============================================================================
# STEP 2: STRICT PER-FOLD TRAINING-ONLY MEDIAN TEMPLATES, MADs & STAGE-2 CROPS
# ==============================================================================
print("\n[2/5] Building strictly training-fold-only median templates, MADs & Stage-2 crops...", flush=True)
t2 = time.time()

def align_from_padded(padded_ri, is_rot, tpl_grad, rot_gray):
    if not is_rot:
        # Center crop inside PAD180-padded patch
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
        M_sub = np.array([[1.0, 0.0, -sx_f], [0.0, 1.0, -sy_f]], dtype=np.float64)
    crop = cv2.warpAffine(padded_ri, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return crop, (sx, sy)

clean_meds_f = np.zeros((5, R, H_C, W_C, 3), dtype=np.uint8)
rot_meds_f   = np.zeros((5, R, H_C, W_C, 3), dtype=np.uint8)
clean_mads_f = np.zeros((5, R, H_C, W_C), dtype=np.float32)

crops_fine_oof = np.zeros((N, R, H_C, W_C, 3), dtype=np.uint8)
shifts_oof     = np.zeros((N, R, 2), dtype=np.float32)
# Also store per-fold training fine crops for zero-leakage DINOv2-L bank
crops_fine_per_fold = {}

for fold in range(5):
    tr_b = np.where((valid_bnums % 5) != fold)[0]
    va_b = np.where((valid_bnums % 5) == fold)[0]

    # 2a. Build fold-f training-only 0-deg clean median + MAD (2-pass refinement strictly inside tr_b!)
    for ri in range(R):
        tr_nrm0 = tr_b[(~rot180_all[tr_b]) & (Y_any[tr_b, ri] < 0.5)]
        med_init = np.median(crops_coarse[tr_nrm0, ri], axis=0).astype(np.uint8)
        tg_init = grad_mag_f32(med_init) * hann
        aligned_tr0 = np.stack([align_from_padded(padded_all[bi, ri], False, tg_init, None)[0] for bi in tr_nrm0], axis=0)
        cm = np.median(aligned_tr0, axis=0).astype(np.uint8)
        clean_meds_f[fold, ri] = cm
        cm_g = cv2.cvtColor(cm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        tr_g = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in aligned_tr0], axis=0)
        clean_mads_f[fold, ri] = np.median(np.abs(tr_g - cm_g[None, :, :]), axis=0).astype(np.float32)

        # Training-only 180-deg median template (using ONLY training-fold 180-deg normal slots; fallback clean_meds)
        tr_nrm180 = tr_b[(rot180_all[tr_b]) & (Y_any[tr_b, ri] < 0.5)]
        cm_gray = cv2.cvtColor(cm, cv2.COLOR_BGR2GRAY)
        if len(tr_nrm180) > 0:
            al180 = np.stack([align_from_padded(padded_all[bi, ri], True, None, cm_gray)[0] for bi in tr_nrm180], axis=0)
            rot_meds_f[fold, ri] = np.median(al180, axis=0).astype(np.uint8)
        else:
            rot_meds_f[fold, ri] = cm

    # 2b. Align held-out va_b AND training tr_b strictly with fold f templates
    tpl_grads = [grad_mag_f32(clean_meds_f[fold, ri]) * hann for ri in range(R)]
    rot_grays = [cv2.cvtColor(rot_meds_f[fold, ri], cv2.COLOR_BGR2GRAY) for ri in range(R)]
    for bi in va_b:
        is_r = bool(rot180_all[bi])
        for ri in range(R):
            c, sh = align_from_padded(padded_all[bi, ri], is_r, tpl_grads[ri], rot_grays[ri])
            crops_fine_oof[bi, ri] = c
            shifts_oof[bi, ri] = sh
    tr_fine = np.zeros((len(tr_b), R, H_C, W_C, 3), dtype=np.uint8)
    for ti, bi in enumerate(tr_b):
        is_r = bool(rot180_all[bi])
        for ri in range(R):
            c, _ = align_from_padded(padded_all[bi, ri], is_r, tpl_grads[ri], rot_grays[ri])
            tr_fine[ti, ri] = c
    crops_fine_per_fold[fold] = (tr_b, tr_fine)

del padded_all; gc.collect()
shift_norm = np.sqrt(shifts_oof[:, :, 0] ** 2 + shifts_oof[:, :, 1] ** 2)
m0, m180 = ~rot180_all, rot180_all
shift_stats = {
    "n_boards_0deg": int(m0.sum()),
    "n_boards_180deg": int(m180.sum()),
    "all_norm_mean_px": round(float(shift_norm.mean()), 2),
    "all_norm_median_px": round(float(np.median(shift_norm)), 2),
    "all_norm_p95_px": round(float(np.percentile(shift_norm, 95)), 2),
    "all_norm_max_px": round(float(shift_norm.max()), 2),
    "deg0_norm_mean_px": round(float(shift_norm[m0].mean()), 2),
    "deg0_norm_p95_px": round(float(np.percentile(shift_norm[m0], 95)), 2),
    "deg180_norm_mean_px": round(float(shift_norm[m180].mean()), 2),
    "deg180_norm_p95_px": round(float(np.percentile(shift_norm[m180], 95)), 2),
    "pct_connectors_shift_gt_2px": round(100.0 * float((shift_norm > 2.0).mean()), 1),
    "pct_connectors_shift_gt_5px": round(100.0 * float((shift_norm > 5.0).mean()), 1),
}
print(f"  Strict per-fold Stage-2 done ({time.time()-t2:.1f}s), shift stats:", shift_stats, flush=True)

# ==============================================================================
# STEP 3: STRICT PER-FOLD BRANCH 1 & DINOV2-L EVALUATION HELPERS
# ==============================================================================
eng = V6V7InferenceEngine(weights_dir, device_str="cuda", use_tta=False)

def scale_mads_fold(mads_10, H, W, crop_roi):
    out = np.zeros((10, 1, H, W), dtype=np.float32)
    for ri in range(10):
        src = mads_10[ri, 16:214, 15:415] if crop_roi else mads_10[ri, 3:227, 5:425]
        mr = cv2.resize(src.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        out[ri, 0] = np.clip(mr * 1.4826, 6.5, 40.0) / 255.0
    return torch.from_numpy(out).to(device)

mad128_f = [scale_mads_fold(clean_mads_f[f], 128, 256, True)  for f in range(5)]
mad192_f = [scale_mads_fold(clean_mads_f[f], 192, 384, True)  for f in range(5)]
mad224_f = [scale_mads_fold(clean_mads_f[f], 224, 420, False) for f in range(5)]

def prep_15ch_strict(crops_10, is_rot180, H, W, clean_meds_10, rot_meds_10, mad_t):
    qs = np.zeros((10, 3, H, W), dtype=np.float32)
    ms = np.zeros((10, 3, H, W), dtype=np.float32)
    for ri in range(10):
        q = crops_10[ri, 16:214, 15:415].astype(np.float32)
        m_src = rot_meds_10[ri] if is_rot180 else clean_meds_10[ri]
        m = m_src[16:214, 15:415].astype(np.float32)
        qg, mg = q.mean(axis=2), m.mean(axis=2)
        vm = (qg > 8) & (qg < 170) & (mg > 8) & (mg < 170)
        gain = float(np.clip(np.median(mg[vm] / np.maximum(qg[vm], 1.0)), 0.65, 1.55)) if vm.sum() > 200 else 1.0
        qn = np.clip(q * gain, 0, 255)
        qs[ri] = cv2.resize(qn[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
        ms[ri] = cv2.resize(m[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
    qt = torch.from_numpy(qs).to(device)
    mt = torch.from_numpy(ms).to(device)
    diff = (qt - mt) * (255.0 / 42.0)
    pos_ex = torch.clamp(F.relu(diff), 0.0, 4.0)
    neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
    zdiff = torch.clamp(torch.abs(qt - mt) / mad_t / 3.0, 0.0, 4.0)
    return torch.cat([qt, mt, pos_ex, neg_def, zdiff], dim=1)

def prep_17ch_strict(crops_10, clean_meds_10, mad224_t):
    qs = np.zeros((10, 3, 224, 420), dtype=np.float32)
    ms = np.zeros((10, 3, 224, 420), dtype=np.float32)
    for ri in range(10):
        q = crops_10[ri, 3:227, 5:425].astype(np.float32)
        m = clean_meds_10[ri, 3:227, 5:425].astype(np.float32)
        qg, mg = q.mean(axis=2), m.mean(axis=2)
        vm = (qg > 8) & (qg < 170) & (mg > 8) & (mg < 170)
        gain = float(np.clip(np.median(mg[vm] / np.maximum(qg[vm], 1.0)), 0.65, 1.55)) if vm.sum() > 200 else 1.0
        qn = np.clip(q * gain, 0, 255)
        qs[ri] = qn[:, :, ::-1].transpose(2, 0, 1) / 255.0
        ms[ri] = m[:, :, ::-1].transpose(2, 0, 1) / 255.0
    qt = torch.from_numpy(qs).to(device)
    mt = torch.from_numpy(ms).to(device)
    diff = (qt - mt) * (255.0 / 42.0)
    pos_ex = torch.clamp(F.relu(diff), 0.0, 4.0)
    neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
    q_hp = qt - F.avg_pool2d(F.avg_pool2d(qt, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = mt - F.avg_pool2d(F.avg_pool2d(mt, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = torch.clamp((q_hp - m_hp) * 6.0, -3.5, 3.5)
    qg = qt.mean(dim=1, keepdim=True)
    mg = mt.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, eng.sobel_x, padding=1) ** 2 + F.conv2d(qg, eng.sobel_y, padding=1) ** 2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, eng.sobel_x, padding=1) ** 2 + F.conv2d(mg, eng.sobel_y, padding=1) ** 2 + 1e-6)
    ed_diff = torch.clamp(torch.abs(q_ed - m_ed) * 5.0, 0.0, 4.0)
    zdiff = torch.clamp(torch.abs(qt - mt).mean(dim=1, keepdim=True) / mad224_t / 3.0, 0.0, 4.0)
    return torch.cat([qt, mt, pos_ex, neg_def, hp_diff, ed_diff, zdiff], dim=1)

@torch.no_grad()
def eval_branch1_oof_strict(crops_5d, use_4flip=False):
    sc_any = np.zeros((N, R), dtype=np.float32)
    for i in range(N):
        fold = int(valid_bnums[i]) % 5
        is_rot = bool(rot180_all[i])
        x128 = prep_15ch_strict(crops_5d[i], is_rot, 128, 256, clean_meds_f[fold], rot_meds_f[fold], mad128_f[fold])
        x192 = prep_15ch_strict(crops_5d[i], is_rot, 192, 384, clean_meds_f[fold], rot_meds_f[fold], mad192_f[fold])
        x224 = prep_17ch_strict(crops_5d[i], clean_meds_f[fold], mad224_f[fold])
        def run_m(model, x):
            if not use_4flip:
                return torch.sigmoid(model(x)[0])
            p0 = torch.sigmoid(model(x)[0])
            p1 = torch.sigmoid(model(torch.flip(x, [3]))[0])
            p2 = torch.sigmoid(model(torch.flip(x, [2]))[0])
            p3 = torch.sigmoid(model(torch.flip(x, [2, 3]))[0])
            return 0.25 * (p0 + p1 + p2 + p3)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            p128 = run_m(eng.m_v6_128[fold], x128).float().cpu().numpy()
            p192 = run_m(eng.m_v6_192[fold], x192).float().cpu().numpy()
            pv7  = run_m(eng.m_v7_224[fold], x224).float().cpu().numpy()
        p_ens = 0.36 * p128 + 0.32 * p192 + 0.32 * pv7
        sc_any[i] = p_ens.max(axis=1)
    return sc_any

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()

@torch.no_grad()
def extract_dinov2l_16x30(crops_5d, bs=32):
    n_b, n_r = crops_5d.shape[:2]
    q_rgb = crops_5d[:, :, 3:227, 5:425, ::-1].reshape(n_b * n_r, 224, 420, 3)
    F_out = torch.empty((n_b * n_r, 1024, 16, 30), dtype=torch.float16, device="cpu")
    for s in range(0, n_b * n_r, bs):
        e = min(n_b * n_r, s + bs)
        x = torch.from_numpy(q_rgb[s:e].copy()).permute(0, 3, 1, 2).to(device).float() / 255.0
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        F_out[s:e] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    return F_out.reshape(n_b, n_r, 1024, 16, 30)

@torch.no_grad()
def score_dinov2l_per_fold(F_query_all, F_bank_by_fold, rad=1, topk_nn=3):
    sc_2d = np.zeros((N, R), dtype=np.float32)
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    H, W = 16, 30
    HW = H * W
    idx = torch.arange(HW, device=device)
    yy, xx = idx // W, idx % W
    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_b, F_tr = F_bank_by_fold[fold]
        for slot in range(R):
            nrm_local = np.where(Y_any[tr_b, slot] < 0.5)[0]
            q_s = F_query_all[va_b, slot].to(device)
            r_s = F_tr[nrm_local, slot].to(device)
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
            sc_2d[va_b, slot] = torch.topk(d_in, k=4, dim=1).values.mean(dim=1).cpu().numpy()
            del q_s, r_s, q_flat, best_k
    torch.cuda.empty_cache()
    return sc_2d

def fuse_b1_dino_oof(sc_b1, sc_dino):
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
# STEP 4: STRICT PER-FOLD REGISTRATION ABLATION
# ==============================================================================
print("\n[3/5] Running strict per-fold Registration Ablation (Stage-1 Coarse vs Two-Stage Fine)...", flush=True)
F_coarse_all = extract_dinov2l_16x30(crops_coarse)
F_coarse_by_fold = {f: (np.where((valid_bnums % 5) != f)[0], F_coarse_all[np.where((valid_bnums % 5) != f)[0]]) for f in range(5)}
sc_b1_coarse    = eval_branch1_oof_strict(crops_coarse, use_4flip=False)
sc_b1_coarse_4f = eval_branch1_oof_strict(crops_coarse, use_4flip=True)
sc_d0_coarse    = score_dinov2l_per_fold(F_coarse_all, F_coarse_by_fold, rad=0)
sc_d1_coarse    = score_dinov2l_per_fold(F_coarse_all, F_coarse_by_fold, rad=1)
sc_fu_coarse    = fuse_b1_dino_oof(sc_b1_coarse, sc_d1_coarse)
del F_coarse_all, F_coarse_by_fold, crops_coarse; gc.collect(); torch.cuda.empty_cache()

F_fine_oof = extract_dinov2l_16x30(crops_fine_oof)
F_fine_by_fold = {f: (crops_fine_per_fold[f][0], extract_dinov2l_16x30(crops_fine_per_fold[f][1])) for f in range(5)}
del crops_fine_per_fold; gc.collect()

sc_b1_fine    = eval_branch1_oof_strict(crops_fine_oof, use_4flip=False)
sc_b1_fine_4f = eval_branch1_oof_strict(crops_fine_oof, use_4flip=True)
sc_d0_fine    = score_dinov2l_per_fold(F_fine_oof, F_fine_by_fold, rad=0)
sc_d1_fine    = score_dinov2l_per_fold(F_fine_oof, F_fine_by_fold, rad=1)
sc_fu_fine    = fuse_b1_dino_oof(sc_b1_fine, sc_d1_fine)

reg_ablation = {
    "CoarseOnly_Branch1_SOD_HR":    strict_eval(sc_b1_coarse),
    "TwoStage_Branch1_SOD_HR":      strict_eval(sc_b1_fine),
    "CoarseOnly_Branch1_4Flip":     strict_eval(sc_b1_coarse_4f),
    "TwoStage_Branch1_4Flip":       strict_eval(sc_b1_fine_4f),
    "CoarseOnly_DINOv2L_r0":        strict_eval(sc_d0_coarse),
    "TwoStage_DINOv2L_r0":          strict_eval(sc_d0_fine),
    "CoarseOnly_DINOv2L_r1":        strict_eval(sc_d1_coarse),
    "TwoStage_DINOv2L_r1":          strict_eval(sc_d1_fine),
    "CoarseOnly_LiteProxy_Fuse":    strict_eval(sc_fu_coarse),
    "TwoStage_LiteProxy_Fuse":      strict_eval(sc_fu_fine),
}
for k, v in reg_ablation.items():
    print(f"  {k:28s} | ROC={v['roc']:5.2f} PR={v['pr']:5.2f} R@10/30/60={v['r10']:5.2f}/{v['r30']:5.2f}/{v['r60']:5.2f} Brd={v['def_hit30']}/144", flush=True)

# ==============================================================================
# STEP 5: STRICT PER-FOLD CONTROLLED PHYSICAL STRESS TESTS
# ==============================================================================
print("\n[4/5] Running strict per-fold Controlled Signal-Perturbation Stress Tests...", flush=True)
rng = np.random.default_rng(42)
base_noise = rng.standard_normal(crops_fine_oof.shape).astype(np.float32)

def eval_perturbed(crops_p, label):
    sb1 = eval_branch1_oof_strict(crops_p, use_4flip=False)
    Fp  = extract_dinov2l_16x30(crops_p)
    sd0 = score_dinov2l_per_fold(Fp, F_fine_by_fold, rad=0)
    sd1 = score_dinov2l_per_fold(Fp, F_fine_by_fold, rad=1)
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
clean_res = {
    "Branch1_SOD_HR": reg_ablation["TwoStage_Branch1_SOD_HR"],
    "DINOv2L_r0":     reg_ablation["TwoStage_DINOv2L_r0"],
    "DINOv2L_r1":     reg_ablation["TwoStage_DINOv2L_r1"],
    "LiteProxy_Fuse": reg_ablation["TwoStage_LiteProxy_Fuse"],
}
stress["gain"]["1.00"] = clean_res
stress["awgn"]["0"]    = clean_res
stress["shift"]["0"]   = clean_res

for alpha in [0.65, 0.80, 1.25, 1.50]:
    cp = np.clip(crops_fine_oof.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    stress["gain"][f"{alpha:.2f}"] = eval_perturbed(cp, f"gain={alpha:.2f}")
    del cp

for sigma in [5, 10, 20]:
    cp = np.clip(crops_fine_oof.astype(np.float32) + base_noise * float(sigma), 0, 255).astype(np.uint8)
    stress["awgn"][str(sigma)] = eval_perturbed(cp, f"awgn={sigma}")
    del cp

for delta in [2, 4, 6]:
    cp = np.empty_like(crops_fine_oof)
    M_sh = np.array([[1.0, 0.0, float(delta)], [0.0, 1.0, float(delta)]], dtype=np.float32)
    for i in range(N):
        for ri in range(R):
            cp[i, ri] = cv2.warpAffine(crops_fine_oof[i, ri], M_sh, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    stress["shift"][str(delta)] = eval_perturbed(cp, f"shift={delta}px")
    del cp

out = {
    "gpu": torch.cuda.get_device_name(0),
    "protocol": "strict_per_fold_training_only_median_and_mad_zero_leakage",
    "stage2_shift_stats": shift_stats,
    "registration_ablation": reg_ablation,
    "signal_stress_test": stress,
    "elapsed_sec": round(time.time() - t0_all, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"\n[5/5] SAVED STRICT ZERO-LEAKAGE JSON: {OUT_JSON} (elapsed {out['elapsed_sec']}s)", flush=True)
