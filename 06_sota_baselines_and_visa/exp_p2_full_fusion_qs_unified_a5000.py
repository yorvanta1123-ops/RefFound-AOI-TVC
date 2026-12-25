# -*- coding: utf-8 -*-
"""
P2 Reviewer High-Impact Experiments on RTX A5000 (<1.5 GiB peak VRAM):
  Part 1 (P2-1A): Industrial Lot-II 5x4 Nested CV replacing Q+D+S with Q+S in the COMPLETE
                  Lite-Residual & Lite-Res.+FDSS fusion pipeline (exact same Stage-1/2,
                  Branch 1 optical CNNs, FDSS-Net, ResHeadMLP 192+32->64, bounded L2 fusion,
                  and inner-OOF locked 1.65% / Q85 thresholds).
  Part 2 (P2-1B): Frozen Cross-Domain Transfer (Lot-II -> VisA pcb1-pcb4) of the COMPLETE
                  5-fold Lite-Residual (Q+S) & Lite-Res.+FDSS (Q+S) full-fusion pipelines
                  (plus standalone ResHead_DINOv2L Q+S) vs. original Q+D+S full fusion.
  Part 3 (P2-1C): Public VisA pcb1-pcb4 Independent Supervised 5x4 Nested CV (4,416 images)
                  AND all 12 Directed VisA -> VisA Frozen Full-Fusion Transfers replacing
                  Q+D+S with Q+S in Lite-Residual & Lite-Res.+FDSS.
  Part 4 (P2-2):  Multi-Anchor Stage-1 Geometric Sensitivity Audit for COMPLETE Frozen
                  Multi-Branch Fusion (Branch 1, Lite-Residual Q+D+S, Lite-Res.+FDSS Q+D+S,
                  Lite-Residual Q+S, ResHead_DINOv2L, d_t3) across 3 disjoint normal anchors
                  per VisA layout (12 runs).
"""
import os, sys, gc, re, csv, glob, math, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")
os.environ.setdefault("LOT2_WT_DIR", "./lot2_outer_weights")
os.environ.setdefault("LOT2_ROOT", "./lot2_outputs")
os.environ.setdefault("LOT2_RAW_DIR", "./lot2_raw_png")
os.environ.setdefault("V7_TOOL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "01_lot1_and_registration"))
os.environ.setdefault("LOT2_META_NPZ", "./lot2_data/v9_local_kref_224x420.npz")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
VISA_DIR     = os.environ["VISA_DIR"]
VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
LOT2_WT_DIR  = os.environ["LOT2_WT_DIR"]
LOT2_ROOT    = os.environ["LOT2_ROOT"]
RAW_DIR      = os.environ["LOT2_RAW_DIR"]
V7_TOOL      = os.environ["V7_TOOL_DIR"]
NPZ_META     = os.environ["LOT2_META_NPZ"]
LOT2_CACHE   = os.path.join(LOT2_ROOT, "zero_leak_5x4_cache")
OUT_JSON     = os.path.join(VISA_E2E_OUT, "p2_full_fusion_qs_unified_a5000.json")

for p in (SCRIPT_DIR, VISA_E2E_OUT, LOT2_ROOT, V7_TOOL):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
import exp_lot2_to_visa_transfer as l2mod
import exp_p0_p1_exact_unification_a5000 as p01
import exp_p2_final_controls_a5000 as p2c
from infer_ro_back_v7 import BoardAligner, imread_unicode, grad_mag_f32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
REG_GRID = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)

for attr in ("DINO_MODEL", "WRN_MODEL"):
    if hasattr(base, attr) and getattr(base, attr) is not None:
        try:
            getattr(base, attr).cpu()
        except Exception:
            pass
torch.cuda.empty_cache()


# ==============================================================================
# Shared Exact Primary Q+S Residual Head (192+32->64, 0.45 LR + 0.55 3-MLP)
# ==============================================================================
def fit_qs_reshead(qs_tr, st_tr, y_tr, sw_tr, seeds=(101, 202, 303), epochs=34):
    Xe_tr = normalize(qs_tr.astype(np.float32), axis=1)
    Xt_raw = st_tr.astype(np.float32)
    d_e, d_t = Xe_tr.shape[1], Xt_raw.shape[1]
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xt_raw), -5.0, 5.0).astype(np.float32)
    lr_m = LogisticRegression(C=0.6, max_iter=1000).fit(
        np.hstack([Xe_tr, Xt_tr * 0.18]), y_tr, sample_weight=sw_tr
    )
    xe_t = torch.from_numpy(Xe_tr).to(device)
    xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw_tr.astype(np.float32)).to(device)

    mlps = []
    for sd in seeds:
        base.set_seed(sd)
        m = p2c.ConfigurableResHeadMLP(d_e, d_t, h_e=192).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(y_tr), device=device)
            for s in range(0, len(y_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward()
                opt.step()
            sched.step()
        m.eval()
        mlps.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        del m
    del xe_t, xt_t, y_t, sw_t
    torch.cuda.empty_cache()
    return {"d_e": d_e, "d_t": d_t, "sc": sc, "lr": lr_m, "mlps": mlps}


def predict_qs_reshead(pkg, qs, st):
    Xe = normalize(qs.astype(np.float32), axis=1)
    Xt = np.clip(pkg["sc"].transform(st.astype(np.float32)), -5.0, 5.0).astype(np.float32)
    p_lr = pkg["lr"].predict_proba(np.hstack([Xe, Xt * 0.18]))[:, 1]
    xe_t = torch.from_numpy(Xe).to(device)
    xt_t = torch.from_numpy(Xt).to(device)
    p_mlp = np.zeros(len(qs), dtype=np.float64)
    with torch.no_grad():
        for sd_m in pkg["mlps"]:
            m = p2c.ConfigurableResHeadMLP(pkg["d_e"], pkg["d_t"], h_e=192).to(device)
            m.load_state_dict(sd_m, strict=True)
            m.eval()
            p_mlp += torch.sigmoid(m(xe_t, xt_t)).cpu().numpy() / len(pkg["mlps"])
            del m
    del xe_t, xt_t
    return 0.45 * p_lr + 0.55 * p_mlp


def paired_bootstrap_board(y_2d, sc_a_2d, sc_b_2d, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    N = y_2d.shape[0]
    da_ap, da_r30 = [], []
    obs_ap = 100.0 * (average_precision_score(y_2d.reshape(-1), sc_a_2d.reshape(-1)) -
                      average_precision_score(y_2d.reshape(-1), sc_b_2d.reshape(-1)))
    obs_r30 = (base.tie_grouped_recall_at_fp(y_2d.reshape(-1) > 0.5, sc_a_2d.reshape(-1), 30)[0] -
               base.tie_grouped_recall_at_fp(y_2d.reshape(-1) > 0.5, sc_b_2d.reshape(-1), 30)[0])
    for _ in range(n_boot):
        bi = rng.integers(0, N, size=N)
        yb = y_2d[bi].reshape(-1)
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        sa = sc_a_2d[bi].reshape(-1)
        sb = sc_b_2d[bi].reshape(-1)
        da_ap.append(100.0 * (average_precision_score(yb, sa) - average_precision_score(yb, sb)))
        da_r30.append(base.tie_grouped_recall_at_fp(yb > 0.5, sa, 30)[0] -
                      base.tie_grouped_recall_at_fp(yb > 0.5, sb, 30)[0])
    da_ap = np.array(da_ap); da_r30 = np.array(da_r30)
    def summ(obs, arr):
        p = float((2 * min(int((arr <= 0).sum()), int((arr >= 0).sum())) + 1) / (len(arr) + 1))
        return {"delta": round(float(obs), 2), "ci95": [round(float(np.percentile(arr, 2.5)), 2), round(float(np.percentile(arr, 97.5)), 2)], "p": round(min(1.0, p), 4)}
    return {"ap": summ(obs_ap, da_ap), "r30": summ(obs_r30, da_r30)}


def paired_bootstrap_imgs(y_1d, sc_a, sc_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(y_1d)
    obs = 100.0 * (average_precision_score(y_1d, sc_a) - average_precision_score(y_1d, sc_b))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y_1d[idx]
        if yb.sum() == 0 or yb.sum() == N:
            continue
        diffs.append(100.0 * (average_precision_score(yb, sc_a[idx]) - average_precision_score(yb, sc_b[idx])))
    diffs = np.array(diffs)
    p = float((2 * min(int((diffs <= 0).sum()), int((diffs >= 0).sum())) + 1) / (len(diffs) + 1))
    return {"delta": round(float(obs), 2), "ci95": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)], "p": round(min(1.0, p), 4)}


# ==============================================================================
# PART 1 (P2-1A): Industrial Lot-II 5x4 Nested CV with Full-Fusion Q+S
# ==============================================================================
def run_part1_lot2_full_fusion_qs():
    t0 = time.time()
    print("\n=== PART 1 (P2-1A): Industrial Lot-II 5x4 Nested CV (Branch 1 + Q+S Full Fusion) ===", flush=True)
    meta = np.load(NPZ_META, allow_pickle=True)
    Y_any = meta["Y_any"].astype(np.float32)
    HN = meta["HARD_NEG"].astype(np.float32)
    bnums = meta["valid_bnums"].astype(int)
    N_b, R = Y_any.shape
    F_b = np.array([int(b) % 5 for b in bnums], dtype=np.int64)
    print(f"  Lot-II cohort: {N_b} boards, {int(Y_any.sum())} def, {int(HN.sum())} glare hard negatives", flush=True)
    assert int(HN.sum()) == 22, f"Expected 22 glare negatives, got {int(HN.sum())}"

    from concurrent.futures import ThreadPoolExecutor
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
    print(f"  Stage-1 aligned {N_b} Lot-II boards ({int(rot180_all.sum())} at 180 deg) in {time.time()-t0:.1f}s", flush=True)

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

    def build_q_norm_lot2(tr_b_mask, active_b):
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
            for bi, ob in ex.map(align_b, active_b):
                raw_rgb[bi] = ob
        M_phot = np.zeros((R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            nrm0 = np.where(tr_b_mask & (~rot180_all) & (Y_any[:, s] < 0.5))[0]
            M_phot[s] = np.median(raw_rgb[nrm0, s], axis=0)
        Q_norm = np.zeros((N_b, R, 3, H_F, W_F), dtype=np.float32)
        for s in range(R):
            ml = M_phot[s].mean(axis=0); mv = (ml > 0.031) & (ml < 0.667)
            for bi in active_b:
                q = raw_rgb[bi, s]; ql = q.mean(axis=0); vm = mv & (ql > 0.031) & (ql < 0.667)
                g = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55)) if int(vm.sum()) > 200 else 1.0
                Q_norm[bi, s] = np.clip(q * g, 0.0, 1.0)
        return Q_norm

    dino_m = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=(336, 630)).half().eval()
    wrn_m  = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).eval()
    IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_lot2_both(Q_norm, active_b):
        fd = torch.zeros((N_b, 10, 1024, 24, 45), dtype=torch.float16)
        fw = torch.zeros((N_b, 10, 512, 28, 53), dtype=torch.float16)
        Q_act = Q_norm[active_b].reshape(-1, 3, 224, 420)
        dino_m.to(device)
        od = []
        for i in range(0, len(Q_act), 4):
            x = torch.from_numpy(Q_act[i:i + 4]).to(device)
            x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
            x = ((x - IM_MEAN) / IM_STD).half()
            outs = dino_m.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
            fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
            od.append(fc)
        dino_m.cpu(); torch.cuda.empty_cache()
        fd_cat = torch.cat(od, dim=0).view(len(active_b), 10, 1024, 24, 45)
        for k, bi in enumerate(active_b):
            fd[bi] = fd_cat[k]
        del od, fd_cat

        wrn_m.to(device)
        ow = []
        for i in range(0, len(Q_act), 16):
            x = (torch.from_numpy(Q_act[i:i + 16]).to(device) - IM_MEAN) / IM_STD
            with torch.amp.autocast("cuda"):
                o = wrn_m(x)[0].float()
            ow.append(F.normalize(o, dim=1).half().cpu())
        wrn_m.cpu(); torch.cuda.empty_cache()
        fw_cat = torch.cat(ow, dim=0).view(len(active_b), 10, 512, 28, 53)
        for k, bi in enumerate(active_b):
            fw[bi] = fw_cat[k]
        del ow, fw_cat
        return fd, fw

    @torch.no_grad()
    def compute_lot2_qs_packs(feats_5d, tr_b_mask, eval_b_lists, r=2):
        # Compute boundary-masked r=2 (qs, st) for train boards AND each eval board list
        C, H, W = feats_5d.shape[2], feats_5d.shape[3], feats_5d.shape[4]
        HW = H * W
        shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        yy_all = torch.arange(H, device=device).repeat_interleave(W)
        xx_all = torch.arange(W, device=device).repeat(H)
        tr_b = np.where(tr_b_mask)[0]

        def pool_qs_st(q_vchw, dist_vhw):
            V = q_vchw.shape[0]
            din = dist_vhw[:, 1:-1, 1:-1]
            hi, wi = din.shape[1], din.shape[2]
            flat_d = din.reshape(V, -1)
            s_sorted, _ = torch.sort(flat_d, dim=1)
            q95_idx = int(0.95 * (flat_d.shape[1] - 1))
            st = torch.stack([
                s_sorted[:, -1], s_sorted[:, -3:].mean(1), s_sorted[:, -5:].mean(1), s_sorted[:, -10:].mean(1),
                flat_d.mean(1), flat_d.std(1),
                s_sorted[:, q95_idx], s_sorted[:, -1] - flat_d.mean(1),
            ], dim=1)
            peak_idx = flat_d.argmax(dim=1)
            py = (peak_idx // wi) + 1
            px = (peak_idx % wi) + 1
            qs_out = torch.zeros((V, C), device=device, dtype=torch.float32)
            for vi in range(V):
                y0, x0 = int(py[vi]), int(px[vi])
                patch_d = dist_vhw[vi, y0 - 1:y0 + 2, x0 - 1:x0 + 2].reshape(-1)
                w_sm = torch.softmax(patch_d * 8.0, dim=0)
                patch_q = q_vchw[vi, :, y0 - 1:y0 + 2, x0 - 1:x0 + 2].float().reshape(C, 9)
                qs_out[vi] = (patch_q @ w_sm).half().float()
            return qs_out.cpu().numpy(), st.cpu().numpy()

        tr_qs = np.zeros((len(tr_b), 10, C), dtype=np.float32)
        tr_st = np.zeros((len(tr_b), 10, 8), dtype=np.float32)
        ev_packs = {k: {"qs": np.zeros((len(bs), 10, C), dtype=np.float32),
                        "st": np.zeros((len(bs), 10, 8), dtype=np.float32)} for k, bs in eval_b_lists.items()}

        for sl in range(10):
            ref_b = np.where(tr_b_mask & (Y_any[:, sl] < 0.5))[0]
            M = len(ref_b)
            r_gpu = feats_5d[ref_b, sl].to(device)
            r_hw = r_gpu.permute(2, 3, 0, 1).reshape(HW, M, C).contiguous()
            b2m = {int(b): mi for mi, b in enumerate(ref_b)}

            def _score_boards(b_arr, mask_self):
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
                for dy, dx in shifts:
                    ny, nx = yy_all + dy, xx_all + dx
                    valid = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                    vi_all = torch.where(valid)[0]
                    if len(vi_all) == 0: continue
                    for c0 in range(0, len(vi_all), 256):
                        vi_idx = vi_all[c0:c0 + 256]
                        tp_idx = ny[vi_idx] * W + nx[vi_idx]
                        sim = torch.bmm(qf[vi_idx], r_hw[tp_idx].transpose(1, 2))
                        if self_mask is not None:
                            sim = sim.masked_fill(self_mask, -2.0)
                        k_loc = min(3, M)
                        top_loc = torch.topk(sim, k=k_loc, dim=-1).values
                        if k_loc < 3:
                            top_loc = torch.cat([top_loc, torch.full((len(vi_idx), V, 3 - k_loc), -2.0, device=device, dtype=sim.dtype)], dim=-1)
                        best_top3[vi_idx] = torch.topk(torch.cat([best_top3[vi_idx], top_loc], dim=-1), k=3, dim=-1).values
                dist_vhw = (1.0 - best_top3.float().mean(dim=-1)).transpose(0, 1).view(V, H, W)
                return pool_qs_st(q_gpu, dist_vhw)

            tr_qs[:, sl], tr_st[:, sl] = _score_boards(tr_b, mask_self=True)
            for k, bs in eval_b_lists.items():
                ev_packs[k]["qs"][:, sl], ev_packs[k]["st"][:, sl] = _score_boards(np.array(bs, dtype=int), mask_self=False)
            del r_gpu, r_hw
            torch.cuda.empty_cache()

        tr_out = (tr_qs.reshape(-1, C), tr_st.reshape(-1, 8))
        ev_out = {k: (v["qs"].reshape(-1, C), v["st"].reshape(-1, 8)) for k, v in ev_packs.items()}
        return tr_out, ev_out

    # Run all 15 splits (10 inner pairs + 5 outer folds) for Q+S residual heads, merging with cached Branch 1 / FDSS!
    inner_recs = {}  # (f_out, f_in) -> dict of scores on f_in
    outer_recs = {}  # f_out -> dict of scores on f_out
    lot2_qs_outer_heads = {}  # f_out -> {"dino": pkg, "wrn": pkg}

    # 10 unique inner pairs (a < b)
    for a in range(5):
        for b in range(a + 1, 5):
            ts = time.time()
            tr_b_mask = (F_b != a) & (F_b != b)
            va_a = np.where(F_b == a)[0].tolist()
            va_b = np.where(F_b == b)[0].tolist()
            active_b = np.arange(N_b).tolist()
            Q_norm = build_q_norm_lot2(tr_b_mask, active_b)
            fd, fw = extract_lot2_both(Q_norm, active_b)
            del Q_norm
            y_tr = Y_any[tr_b_mask].reshape(-1)
            hn_tr = HN[tr_b_mask].reshape(-1)
            sw_tr = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr).astype(np.float32)

            (tr_qd, tr_sd), ev_d = compute_lot2_qs_packs(fd, tr_b_mask, {f"f{a}": va_a, f"f{b}": va_b}, r=2)
            del fd
            (tr_qw, tr_sw), ev_w = compute_lot2_qs_packs(fw, tr_b_mask, {f"f{a}": va_a, f"f{b}": va_b}, r=2)
            del fw; torch.cuda.empty_cache()

            pkg_d = fit_qs_reshead(tr_qd, tr_sd, y_tr, sw_tr)
            pkg_w = fit_qs_reshead(tr_qw, tr_sw, y_tr, sw_tr)

            cached = np.load(os.path.join(LOT2_CACHE, f"split_excl_{a}_{b}.npz"))
            for f_target, f_other in ((a, b), (b, a)):
                k_f = f"f{f_target}"
                rec = {
                    "s128_4x": cached[f"{k_f}_s128_4x"], "s192_4x": cached[f"{k_f}_s192_4x"],
                    "hr22_4x": cached[f"{k_f}_hr22_4x"], "fdss_4x": cached[f"{k_f}_fdss_4x"],
                    "res_d_qds": cached[f"{k_f}_res_d"], "res_w_qds": cached[f"{k_f}_res_w"],
                    "res_d_qs": predict_qs_reshead(pkg_d, ev_d[k_f][0], ev_d[k_f][1]),
                    "res_w_qs": predict_qs_reshead(pkg_w, ev_w[k_f][0], ev_w[k_f][1]),
                }
                inner_recs[(f_other, f_target)] = rec
            del pkg_d, pkg_w; gc.collect()
            print(f"  [Lot-II Inner ({a},{b})] Q+S DINO+WRN done in {time.time()-ts:.1f}s", flush=True)

    # 5 outer folds
    for f_out in range(5):
        ts = time.time()
        tr_b_mask = (F_b != f_out)
        va_o = np.where(F_b == f_out)[0].tolist()
        active_b = np.arange(N_b).tolist()
        Q_norm = build_q_norm_lot2(tr_b_mask, active_b)
        fd, fw = extract_lot2_both(Q_norm, active_b)
        del Q_norm
        y_tr = Y_any[tr_b_mask].reshape(-1)
        hn_tr = HN[tr_b_mask].reshape(-1)
        sw_tr = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr).astype(np.float32)

        (tr_qd, tr_sd), ev_d = compute_lot2_qs_packs(fd, tr_b_mask, {"out": va_o}, r=2)
        del fd
        (tr_qw, tr_sw), ev_w = compute_lot2_qs_packs(fw, tr_b_mask, {"out": va_o}, r=2)
        del fw; torch.cuda.empty_cache()

        pkg_d = fit_qs_reshead(tr_qd, tr_sd, y_tr, sw_tr)
        pkg_w = fit_qs_reshead(tr_qw, tr_sw, y_tr, sw_tr)
        lot2_qs_outer_heads[f_out] = {"dino": pkg_d, "wrn": pkg_w}

        cached = np.load(os.path.join(LOT2_CACHE, f"split_excl_{f_out}.npz"))
        k_f = f"f{f_out}"
        outer_recs[f_out] = {
            "s128_4x": cached[f"{k_f}_s128_4x"], "s192_4x": cached[f"{k_f}_s192_4x"],
            "hr22_4x": cached[f"{k_f}_hr22_4x"], "fdss_4x": cached[f"{k_f}_fdss_4x"],
            "res_d_qds": cached[f"{k_f}_res_d"], "res_w_qds": cached[f"{k_f}_res_w"],
            "res_d_qs": predict_qs_reshead(pkg_d, ev_d["out"][0], ev_d["out"][1]),
            "res_w_qs": predict_qs_reshead(pkg_w, ev_w["out"][0], ev_w["out"][1]),
        }
        print(f"  [Lot-II Outer {f_out}] Q+S DINO+WRN done in {time.time()-ts:.1f}s", flush=True)

    del dino_m, wrn_m, crops_coarse, padded_all; torch.cuda.empty_cache(); gc.collect()

    # Exact 5x4 nested fusion evaluation on Lot-II for Branch1, Lite-Residual (Q+D+S), Lite-Residual (Q+S), Lite-Res.+FDSS (Q+S)
    def mk_lot2_X(rec, mode):
        s128, s192, hr22, fdss = base.lg(rec["s128_4x"]), base.lg(rec["s192_4x"]), base.lg(rec["hr22_4x"]), base.lg(rec["fdss_4x"])
        if mode == "Branch1":
            return np.stack([s128, s192, hr22], axis=1)
        elif mode == "Lite_Residual_QDS":
            return np.stack([s128, s192, hr22, base.lg(rec["res_d_qds"]), base.lg(rec["res_w_qds"])], axis=1)
        elif mode == "Lite_Residual_QS":
            return np.stack([s128, s192, hr22, base.lg(rec["res_d_qs"]), base.lg(rec["res_w_qs"])], axis=1)
        elif mode == "Lite_Res_FDSS_QS":
            return np.stack([s128, s192, hr22, base.lg(rec["res_d_qs"]), base.lg(rec["res_w_qs"]), fdss], axis=1)
        elif mode == "ResHead_DINOv2L_QS":
            return rec["res_d_qs"][:, None]
        raise ValueError(mode)

    lot2_results = {}
    lot2_oof_2d = {}
    lot2_qs_fusion_pkgs = {}  # f_out -> {mode: {w, b, mu, sd, thr_165, thr_100}}

    for mode in ("Branch1", "Lite_Residual_QDS", "Lite_Residual_QS", "Lite_Res_FDSS_QS", "ResHead_DINOv2L_QS"):
        oof_2d = np.zeros((N_b, 10), dtype=np.float64)
        pred_lock_2d = np.zeros((N_b, 10), dtype=bool)
        pred_q85_b = np.zeros(N_b, dtype=bool)
        for f_out in range(5):
            in_folds = [fi for fi in range(5) if fi != f_out]
            X_in = {fi: mk_lot2_X(inner_recs[(f_out, fi)], mode) for fi in in_folds}
            y_in = {fi: Y_any[F_b == fi].reshape(-1) for fi in in_folds}
            X_out = mk_lot2_X(outer_recs[f_out], mode)

            if mode == "ResHead_DINOv2L_QS":
                sc_in_all = np.concatenate([X_in[fi][:, 0] for fi in in_folds])
                y_in_all  = np.concatenate([y_in[fi] for fi in in_folds])
                sc_out = X_out[:, 0]
                thr_165 = float(np.percentile(sc_in_all[y_in_all < 0.5], 98.35))
                thr_100 = float(np.percentile(sc_in_all[y_in_all < 0.5], 99.00))
                pkg_f = {"thr_165": thr_165, "thr_100": thr_100}
                # board Q85
                in_b_sc = np.concatenate([X_in[fi][:, 0].reshape(-1, 10).max(axis=1) for fi in in_folds])
                in_b_y  = np.concatenate([Y_any[F_b == fi].max(axis=1) for fi in in_folds])
                thr_q85 = float(np.percentile(in_b_sc[in_b_y < 0.5], 85.0))
            else:
                best_reg, best_ap, best_oof_sc = REG_GRID[0], -1.0, None
                for reg in REG_GRID:
                    in_sc_list, in_y_list = [], []
                    for fi in in_folds:
                        X_tr_i = np.concatenate([X_in[fj] for fj in in_folds if fj != fi], axis=0)
                        y_tr_i = np.concatenate([y_in[fj] for fj in in_folds if fj != fi], axis=0)
                        w_i, b_i, mu_i, sd_i = base.fit_nonneg_logreg(X_tr_i, y_tr_i, reg_l2=reg)
                        in_sc_list.append(base.sig(((X_in[fi] - mu_i) / sd_i) @ w_i + b_i))
                        in_y_list.append(y_in[fi])
                    sc_all = np.concatenate(in_sc_list)
                    yy_all = np.concatenate(in_y_list)
                    ap_r = average_precision_score(yy_all, sc_all)
                    if ap_r > best_ap:
                        best_ap, best_reg, best_oof_sc = ap_r, reg, (sc_all, yy_all, in_sc_list)
                sc_in_all, y_in_all, in_sc_list = best_oof_sc
                thr_165 = float(np.percentile(sc_in_all[y_in_all < 0.5], 98.35))
                thr_100 = float(np.percentile(sc_in_all[y_in_all < 0.5], 99.00))
                in_b_sc = np.concatenate([s.reshape(-1, 10).max(axis=1) for s in in_sc_list])
                in_b_y  = np.concatenate([Y_any[F_b == fi].max(axis=1) for fi in in_folds])
                thr_q85 = float(np.percentile(in_b_sc[in_b_y < 0.5], 85.0))

                X_tr_full = np.concatenate([X_in[fi] for fi in in_folds], axis=0)
                y_tr_full = np.concatenate([y_in[fi] for fi in in_folds], axis=0)
                w_f, b_f, mu_f, sd_f = base.fit_nonneg_logreg(X_tr_full, y_tr_full, reg_l2=best_reg)
                sc_out = base.sig(((X_out - mu_f) / sd_f) @ w_f + b_f)
                pkg_f = {"reg": best_reg, "w": w_f.tolist(), "b": float(b_f), "mu": mu_f[0].tolist(), "sd": sd_f[0].tolist(),
                         "thr_165": thr_165, "thr_100": thr_100}

            lot2_qs_fusion_pkgs.setdefault(f_out, {})[mode] = pkg_f
            m_out = (F_b == f_out)
            sc_2d = sc_out.reshape(-1, 10)
            oof_2d[m_out] = sc_2d
            pred_lock_2d[m_out] = (sc_2d >= thr_165)
            pred_q85_b[m_out] = (sc_2d.max(axis=1) >= thr_q85)

        y_flat = (Y_any.reshape(-1) > 0.5)
        s_flat = oof_2d.reshape(-1)
        roc = 100.0 * float(roc_auc_score(y_flat, s_flat))
        ap  = 100.0 * float(average_precision_score(y_flat, s_flat))
        r30, _ = base.tie_grouped_recall_at_fp(y_flat, s_flat, 30)
        tp_l = int((pred_lock_2d & (Y_any > 0.5)).sum())
        fp_l = int((pred_lock_2d & (Y_any < 0.5)).sum())
        gl_fp = int((pred_lock_2d & (HN > 0.5)).sum())
        def_b = (Y_any.max(axis=1) > 0.5)
        nrm_b = ~def_b
        slot_b = int(((pred_lock_2d & (Y_any > 0.5)).any(axis=1)).sum())
        fa_b   = int((pred_lock_2d[nrm_b].any(axis=1)).sum())
        q85_rec = 100.0 * float(pred_q85_b[def_b].mean())
        q85_fa  = int(pred_q85_b[nrm_b].sum())
        lot2_oof_2d[mode] = oof_2d
        lot2_results[mode] = {
            "roc_auc": round(roc, 2), "ap": round(ap, 2), "r_fp30": round(r30, 2),
            "lock_rec": round(100.0 * tp_l / int(y_flat.sum()), 2),
            "lock_fpr": round(100.0 * fp_l / int((~y_flat).sum()), 2),
            "lock_fp": fp_l, "lock_slot_b": slot_b, "lock_fa_b": fa_b, "lock_glare_fp": gl_fp,
            "q85_rec": round(q85_rec, 2), "q85_fa_b": q85_fa,
        }
        print(f"  [Lot-II 5x4 {mode:20s}] ROC={roc:.2f} AP={ap:.2f} R@30={r30:.2f} Lock={lot2_results[mode]['lock_rec']:.2f}({lot2_results[mode]['lock_fpr']:.2f}%, {fp_l} FP, gl={gl_fp}/22) Q85={q85_rec:.2f}({q85_fa}/35)", flush=True)

    lot2_boot = {
        "QS_vs_Branch1": paired_bootstrap_board(Y_any, lot2_oof_2d["Lite_Residual_QS"], lot2_oof_2d["Branch1"]),
        "QS_vs_QDS":     paired_bootstrap_board(Y_any, lot2_oof_2d["Lite_Residual_QS"], lot2_oof_2d["Lite_Residual_QDS"]),
        "QDS_vs_Branch1":paired_bootstrap_board(Y_any, lot2_oof_2d["Lite_Residual_QDS"], lot2_oof_2d["Branch1"]),
    }
    print(f"  [Lot-II Bootstrap] QS vs B1: {lot2_boot['QS_vs_Branch1']} | QS vs QDS: {lot2_boot['QS_vs_QDS']}", flush=True)
    return {"elapsed_sec": round(time.time() - t0, 1), "metrics": lot2_results, "bootstrap": lot2_boot}, lot2_qs_outer_heads, lot2_qs_fusion_pkgs


# ==============================================================================
# PART 2 (P2-1B): Frozen Cross-Domain Full-Fusion Transfer (Lot-II -> VisA)
# ==============================================================================
def eval_xfer_full(y_test, sc_cal_folds, sc_test_folds, thr_a165_folds, thr_a100_folds):
    fe_ap, a165_r, a165_f, a100_r, a100_f, b1m_r, b1m_f = [], [], [], [], [], [], []
    y_b = (y_test > 0.5)
    for f in range(5):
        sc_c, sc_t = sc_cal_folds[f], sc_test_folds[f]
        fe_ap.append(100.0 * float(average_precision_score(y_b, sc_t)))
        t165, t100 = thr_a165_folds[f], thr_a100_folds[f]
        a165_r.append(100.0 * float((sc_t[y_b] >= t165).mean()))
        a165_f.append(100.0 * float((sc_t[~y_b] >= t165).mean()))
        a100_r.append(100.0 * float((sc_t[y_b] >= t100).mean()))
        a100_f.append(100.0 * float((sc_t[~y_b] >= t100).mean()))
        tb1 = float(np.quantile(sc_c, 0.99))
        b1m_r.append(100.0 * float((sc_t[y_b] >= tb1).mean()))
        b1m_f.append(100.0 * float((sc_t[~y_b] >= tb1).mean()))
    ens_c, ens_t = np.mean(sc_cal_folds, axis=0), np.mean(sc_test_folds, axis=0)
    ev_ens = p01.eval_scores_full(y_test, ens_c, ens_t)
    return {
        "mean_ap": round(float(np.mean(fe_ap)), 2),
        "ens_ap": ev_ens["ap"],
        "ens_roc": ev_ens["roc"],
        "A165_rec": round(float(np.mean(a165_r)), 2), "A165_fpr": round(float(np.mean(a165_f)), 2),
        "A100_rec": round(float(np.mean(a100_r)), 2), "A100_fpr": round(float(np.mean(a100_f)), 2),
        "B1_mean_rec": round(float(np.mean(b1m_r)), 2), "B1_mean_fpr": round(float(np.mean(b1m_f)), 2),
        "B1_ens_rec": ev_ens["B1_rec"], "B1_ens_fpr": ev_ens["B1_fpr"],
        "B1_ens_fp": int((ens_t[~y_b] >= float(np.quantile(ens_c, 0.99))).sum()),
        "n_neg": int((~y_b).sum()),
        "B2_ens_rec": ev_ens["B2_rec"], "B2_ens_fpr": ev_ens["B2_fpr"],
        "R_fpr10_ens": ev_ens["R_fpr10"],
    }, ens_t


def run_part2_lot2_to_visa_full_fusion_qs(lot2_qs_heads, lot2_qs_fusion_pkgs):
    t0 = time.time()
    print("\n=== PART 2 (P2-1B): Frozen Lot-II -> VisA Full-Fusion Transfer (Q+S vs Q+D+S) ===", flush=True)
    respacks = np.load(os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz"), allow_pickle=True)
    lot2_qds_pkgs = {}
    for f in range(5):
        with open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json")) as fp:
            lot2_qds_pkgs[f] = json.load(fp)
    # Exact 1.00% source thresholds for Q+D+S from p0_p1_exact_unification_a5000.json
    unif_json = json.load(open(os.path.join(VISA_E2E_OUT, "p0_p1_exact_unification_a5000.json")))
    tbf_qds = unif_json["partA_exact_table10_thresholds"]["thresholds_by_fold"]

    modes = ["Lite_Residual_QDS", "Lite_Residual_QS", "Lite_Res_FDSS_QS", "ResHead_DINOv2L_QS"]
    per_pcb = {m: {} for m in modes}
    ens_scores_by_pcb = {m: {} for m in modes}
    y_by_pcb = {}

    for tgt in PCBS:
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(tgt)
        nrm_all = np.where(labels < 0.5)[0]; anom_all = np.where(labels > 0.5)[0]
        rem_nrm = nrm_all[1:].copy()
        rng = np.random.default_rng(42); rng.shuffle(rem_nrm)
        ref_nrm = np.sort(rem_nrm[:400]); cal_nrm = np.sort(rem_nrm[400:600]); test_nrm = np.sort(rem_nrm[600:])
        test_idx = np.sort(np.concatenate([test_nrm, anom_all]))
        active_all = np.sort(np.concatenate([ref_nrm, cal_nrm, test_idx]))
        tr_mask = np.zeros(len(labels), dtype=bool); tr_mask[ref_nrm] = True
        Q_norm, _, med_np, mad_np, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_all)
        feats_w = p2c.extract_wrn_only(Q_norm, active_all)
        _, wrn_ev = base.compute_boundary_masked_residuals(feats_w, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2)
        del feats_w; gc.collect()

        y_test = respacks[f"{tgt}_y_test"].astype(np.float32)
        y_by_pcb[tgt] = y_test
        med_t = torch.from_numpy(med_np[None]).to(device); mad_t = torch.from_numpy(mad_np[None]).to(device)
        cal_d_pack = {"qs": respacks[f"{tgt}_cal_qs"], "ds": respacks[f"{tgt}_cal_ds"], "st": respacks[f"{tgt}_cal_st"]}
        tst_d_pack = {"qs": respacks[f"{tgt}_test_qs"], "ds": respacks[f"{tgt}_test_ds"], "st": respacks[f"{tgt}_test_st"]}

        c_folds = {m: [] for m in modes}; t_folds = {m: [] for m in modes}
        t165_f  = {m: [] for m in modes}; t100_f  = {m: [] for m in modes}

        for f in range(5):
            # Optical CNNs + FDSS (exact Lot-II weights)
            recs_c, recs_t = {}, {}
            for nm, H, W, is17, key in [("sod128", 128, 256, False, "s128_4x"), ("sod192", 192, 384, False, "s192_4x"), ("hr224", 224, 420, True, "hr22_4x")]:
                ck = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_{nm}.pt"), map_location="cpu", weights_only=False)
                sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
                m_cnn = (l2mod.FullResCenterNetFPNV7() if is17 else l2mod.RefDiffNetV6DualClass(width=1.25)).to(device)
                m_cnn.load_state_dict(sd, strict=True)
                recs_c[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, cal_nrm, med_t, mad_t, H, W, is17)
                recs_t[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, test_idx, med_t, mad_t, H, W, is17)
                del m_cnn
            ck_fd = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fdss.pt"), map_location="cpu", weights_only=False)
            sd_fd = ck_fd["state_dict"] if isinstance(ck_fd, dict) and "state_dict" in ck_fd else ck_fd
            m_fd = l2mod.FDSSNet().to(device); m_fd.load_state_dict(sd_fd, strict=True)
            recs_c["fdss_4x"] = l2mod.eval_lot2_fdss(m_fd, Q_norm, cal_nrm, med_t, mad_t)
            recs_t["fdss_4x"] = l2mod.eval_lot2_fdss(m_fd, Q_norm, test_idx, med_t, mad_t)
            del m_fd

            # Q+D+S heads (original released checkpoints)
            rd_qds_c = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), cal_d_pack)
            rd_qds_t = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), tst_d_pack)
            rw_qds_c = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_wrn50.pt"), wrn_ev["cal"])
            rw_qds_t = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_wrn50.pt"), wrn_ev["test"])

            # Q+S heads (from Part 1)
            rd_qs_c = predict_qs_reshead(lot2_qs_heads[f]["dino"], cal_d_pack["qs"], cal_d_pack["st"])
            rd_qs_t = predict_qs_reshead(lot2_qs_heads[f]["dino"], tst_d_pack["qs"], tst_d_pack["st"])
            rw_qs_c = predict_qs_reshead(lot2_qs_heads[f]["wrn"],  wrn_ev["cal"]["qs"], wrn_ev["cal"]["st"])
            rw_qs_t = predict_qs_reshead(lot2_qs_heads[f]["wrn"],  wrn_ev["test"]["qs"], wrn_ev["test"]["st"])

            # Score Q+D+S Full Fusion
            pq = lot2_qds_pkgs[f]["4x_Lite_Residual_Nested"]
            Xc_qds = (np.stack([base.lg(recs_c["s128_4x"]), base.lg(recs_c["s192_4x"]), base.lg(recs_c["hr22_4x"]), base.lg(rd_qds_c), base.lg(rw_qds_c)], axis=1) - np.array(pq["mu"])) / np.array(pq["sd"])
            Xt_qds = (np.stack([base.lg(recs_t["s128_4x"]), base.lg(recs_t["s192_4x"]), base.lg(recs_t["hr22_4x"]), base.lg(rd_qds_t), base.lg(rw_qds_t)], axis=1) - np.array(pq["mu"])) / np.array(pq["sd"])
            c_folds["Lite_Residual_QDS"].append(base.sig(Xc_qds @ np.array(pq["w"]) + float(pq["b"])))
            t_folds["Lite_Residual_QDS"].append(base.sig(Xt_qds @ np.array(pq["w"]) + float(pq["b"])))
            t165_f["Lite_Residual_QDS"].append(float(tbf_qds[str(f)]["Lite_Residual"]["saved_thr_165"]))
            t100_f["Lite_Residual_QDS"].append(float(tbf_qds[str(f)]["Lite_Residual"]["exact_thr_100"]))

            # Score Q+S Full Fusion (Lite_Residual_QS & Lite_Res_FDSS_QS) & Standalone ResHead_DINOv2L_QS
            for m_nm, cols_c, cols_t in [
                ("Lite_Residual_QS", [base.lg(recs_c["s128_4x"]), base.lg(recs_c["s192_4x"]), base.lg(recs_c["hr22_4x"]), base.lg(rd_qs_c), base.lg(rw_qs_c)],
                                     [base.lg(recs_t["s128_4x"]), base.lg(recs_t["s192_4x"]), base.lg(recs_t["hr22_4x"]), base.lg(rd_qs_t), base.lg(rw_qs_t)]),
                ("Lite_Res_FDSS_QS", [base.lg(recs_c["s128_4x"]), base.lg(recs_c["s192_4x"]), base.lg(recs_c["hr22_4x"]), base.lg(rd_qs_c), base.lg(rw_qs_c), base.lg(recs_c["fdss_4x"])],
                                     [base.lg(recs_t["s128_4x"]), base.lg(recs_t["s192_4x"]), base.lg(recs_t["hr22_4x"]), base.lg(rd_qs_t), base.lg(rw_qs_t), base.lg(recs_t["fdss_4x"])]),
            ]:
                pf = lot2_qs_fusion_pkgs[f][m_nm]
                Xc = (np.stack(cols_c, axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
                Xt = (np.stack(cols_t, axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
                c_folds[m_nm].append(base.sig(Xc @ np.array(pf["w"]) + float(pf["b"])))
                t_folds[m_nm].append(base.sig(Xt @ np.array(pf["w"]) + float(pf["b"])))
                t165_f[m_nm].append(pf["thr_165"]); t100_f[m_nm].append(pf["thr_100"])

            c_folds["ResHead_DINOv2L_QS"].append(rd_qs_c)
            t_folds["ResHead_DINOv2L_QS"].append(rd_qs_t)
            t165_f["ResHead_DINOv2L_QS"].append(lot2_qs_fusion_pkgs[f]["ResHead_DINOv2L_QS"]["thr_165"])
            t100_f["ResHead_DINOv2L_QS"].append(lot2_qs_fusion_pkgs[f]["ResHead_DINOv2L_QS"]["thr_100"])

        for m in modes:
            per_pcb[m][tgt], ens_scores_by_pcb[m][tgt] = eval_xfer_full(y_test, c_folds[m], t_folds[m], t165_f[m], t100_f[m])
        del Q_norm, s1_336, wrn_ev; torch.cuda.empty_cache(); gc.collect()

    macro = {}
    for m in modes:
        vals = [per_pcb[m][p] for p in PCBS]
        vals_no3 = [per_pcb[m][p] for p in ("pcb1", "pcb2", "pcb4")]
        tot_fp = sum(v["B1_ens_fp"] for v in vals); tot_n = sum(v["n_neg"] for v in vals)
        macro[m] = {
            **{k: round(float(np.mean([v[k] for v in vals])), 2) for k in ("mean_ap", "ens_ap", "ens_roc", "A165_rec", "A165_fpr", "A100_rec", "A100_fpr", "B1_mean_rec", "B1_mean_fpr", "B1_ens_rec", "B2_ens_rec", "B2_ens_fpr", "R_fpr10_ens")},
            "B1_ens_fpr_exact": round(100.0 * tot_fp / tot_n, 2),
            "B1_ens_fp_count": tot_fp,
            "excl_pcb3_ens_ap": round(float(np.mean([v["ens_ap"] for v in vals_no3])), 2),
        }
        p_aps = " / ".join(f"{per_pcb[m][p]['ens_ap']:5.2f}" for p in PCBS)
        print(f"  [Lot-II->VisA {m:20s}] pcb1-4=[{p_aps}] | Macro Ens={macro[m]['ens_ap']:5.2f} (no-p3={macro[m]['excl_pcb3_ens_ap']:5.2f}) | B1={macro[m]['B1_ens_rec']:5.2f}({macro[m]['B1_ens_fpr_exact']:4.2f}%) | R@1%={macro[m]['R_fpr10_ens']:5.2f}", flush=True)

    boot_l2v = {}
    for tgt in PCBS:
        boot_l2v[tgt] = paired_bootstrap_imgs(y_by_pcb[tgt], ens_scores_by_pcb["Lite_Residual_QS"][tgt], ens_scores_by_pcb["Lite_Residual_QDS"][tgt])
    print(f"  [Lot-II->VisA Boot Lite-Res QS vs QDS]: {boot_l2v}", flush=True)
    return {"elapsed_sec": round(time.time() - t0, 1), "macro": macro, "per_pcb": per_pcb, "bootstrap_qs_vs_qds": boot_l2v}


# ==============================================================================
# PART 3 (P2-1C): VisA 5x4 Independent Supervised + 12-Dir VisA->VisA Full-Fusion Q+S
# ==============================================================================
@torch.no_grad()
def compute_visa_qs_lowvram(feats_4d, labels, tr_mask, eval_lists, r=2):
    """Low-VRAM (<1.1 GiB) exact boundary-masked r=2 (qs, st) computation for VisA splits.
    Processes queries in chunks of 128 and computes only (qs, st) without allocating full 4D residual tensor."""
    N, C, H, W = feats_4d.shape
    HW = H * W
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    yy_all = torch.arange(H, device=device).repeat_interleave(W)
    xx_all = torch.arange(W, device=device).repeat(H)
    ref_b = np.where(tr_mask & (labels < 0.5))[0]
    M = len(ref_b)
    r_hw = feats_4d[ref_b].permute(2, 3, 0, 1).reshape(HW, M, C).contiguous().to(device)
    b2m = {int(b): mi for mi, b in enumerate(ref_b)}

    def _score_list(idx_arr, mask_self):
        idx_arr = np.asarray(idx_arr, dtype=int)
        V_tot = len(idx_arr)
        qs_all = np.zeros((V_tot, C), dtype=np.float32)
        st_all = np.zeros((V_tot, 8), dtype=np.float32)
        for s0 in range(0, V_tot, 48):
            sub_b = idx_arr[s0:s0 + 48]
            V = len(sub_b)
            q_gpu = feats_4d[sub_b].to(device)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            self_mask = None
            if mask_self:
                sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                for vi, b in enumerate(sub_b):
                    if int(b) in b2m:
                        sm[vi, b2m[int(b)]] = True
                if sm.any():
                    self_mask = sm.unsqueeze(0)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                ny, nx = yy_all + dy, xx_all + dx
                valid = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                vi_all = torch.where(valid)[0]
                if len(vi_all) == 0:
                    continue
                for c0 in range(0, len(vi_all), 128):
                    vi_idx = vi_all[c0:c0 + 128]
                    tp_idx = ny[vi_idx] * W + nx[vi_idx]
                    sim = torch.bmm(qf[vi_idx], r_hw[tp_idx].transpose(1, 2))
                    if self_mask is not None:
                        sim = sim.masked_fill(self_mask, -2.0)
                    k_loc = min(3, M)
                    top_loc = torch.topk(sim, k=k_loc, dim=-1).values
                    if k_loc < 3:
                        top_loc = torch.cat([top_loc, torch.full((len(vi_idx), V, 3 - k_loc), -2.0, device=device, dtype=sim.dtype)], dim=-1)
                    best_top3[vi_idx] = torch.topk(torch.cat([best_top3[vi_idx], top_loc], dim=-1), k=3, dim=-1).values
            dist_vhw = (1.0 - best_top3.float().mean(dim=-1)).transpose(0, 1).view(V, H, W)
            din = dist_vhw[:, 1:-1, 1:-1]
            hi, wi = din.shape[1], din.shape[2]
            flat_d = din.reshape(V, -1)
            s_sorted, _ = torch.sort(flat_d, dim=1)
            q95_idx = int(0.95 * (flat_d.shape[1] - 1))
            st = torch.stack([
                s_sorted[:, -1], s_sorted[:, -3:].mean(1), s_sorted[:, -5:].mean(1), s_sorted[:, -10:].mean(1),
                flat_d.mean(1), flat_d.std(1),
                s_sorted[:, q95_idx], s_sorted[:, -1] - flat_d.mean(1),
            ], dim=1)
            peak_idx = flat_d.argmax(dim=1)
            py = (peak_idx // wi) + 1
            px = (peak_idx % wi) + 1
            qs_sub = torch.zeros((V, C), device=device, dtype=torch.float32)
            for vi in range(V):
                y0, x0 = int(py[vi]), int(px[vi])
                patch_d = dist_vhw[vi, y0 - 1:y0 + 2, x0 - 1:x0 + 2].reshape(-1)
                w_sm = torch.softmax(patch_d * 8.0, dim=0)
                patch_q = q_gpu[vi, :, y0 - 1:y0 + 2, x0 - 1:x0 + 2].float().reshape(C, 9)
                qs_sub[vi] = (patch_q @ w_sm).half().float()
            qs_all[s0:s0 + V] = qs_sub.cpu().numpy()
            st_all[s0:s0 + V] = st.cpu().numpy()
            del q_gpu, qf, best_top3, dist_vhw, din, flat_d, s_sorted, st, qs_sub
            torch.cuda.empty_cache()
        return {"qs": qs_all, "st": st_all}

    tr_b = np.where(tr_mask)[0]
    tr_res = _score_list(tr_b, mask_self=True)
    ev_res = {k: _score_list(v, mask_self=False) for k, v in eval_lists.items()}
    del r_hw
    torch.cuda.empty_cache()
    return (tr_res["qs"], tr_res["st"]), ev_res


def run_part3_visa_sup_and_v2v_full_fusion_qs():
    t0 = time.time()
    print("\n=== PART 3 (P2-1C): VisA 5x4 Independent Supervised & 12-Dir VisA->VisA Full-Fusion Q+S ===", flush=True)
    p3_ckpt_dir = os.path.join(VISA_E2E_OUT, "cache", "p3_visa_qs_unified_ckpts")
    os.makedirs(p3_ckpt_dir, exist_ok=True)
    visa_qs_outer_heads = {p: {} for p in PCBS}
    visa_qs_fusion_pkgs = {p: {} for p in PCBS}
    sup_metrics = {}
    pool_y, pool_b1, pool_qds, pool_qs = [], [], [], []

    for pcb in PCBS:
        tp = time.time()
        pcb_ckpt = os.path.join(p3_ckpt_dir, f"{pcb}_done.pt")
        if os.path.exists(pcb_ckpt):
            ckp = torch.load(pcb_ckpt, map_location="cpu", weights_only=False)
            visa_qs_outer_heads[pcb] = ckp["heads"]
            visa_qs_fusion_pkgs[pcb] = ckp["pkgs"]
            sup_metrics[pcb] = ckp["sup_metrics"]
            pool_y.append(ckp["labels"]); pool_b1.append(ckp["oofs"]["Branch1"])
            pool_qds.append(ckp["oofs"]["Lite_Residual_QDS"]); pool_qs.append(ckp["oofs"]["Lite_Residual_QS"])
            print(f"  [Resume VisA Sup {pcb}] loaded cached Q+S heads & OOFs!", flush=True)
            continue
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(pcb)
        N = len(labels)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = np.zeros(N, dtype=np.int32)
        for fi, (_, va_i) in enumerate(skf.split(np.arange(N), labels.astype(int))):
            folds[va_i] = fi
        cache_dir = os.path.join(VISA_E2E_OUT, "cache", pcb)
        inner_recs, outer_recs = {}, {}

        # 10 inner pairs
        for a in range(5):
            for b in range(a + 1, 5):
                tr_mask = (folds != a) & (folds != b)
                va_a = np.where(folds == a)[0].tolist(); va_b = np.where(folds == b)[0].tolist()
                active = np.arange(N).tolist()
                Q_norm, Q_336, _, _, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active)
                fd = p2c.extract_visa_dino_lowvram(Q_336, active)
                fw = p2c.extract_wrn_only(Q_norm, active)
                del Q_norm, Q_336
                tr_d, ev_d = compute_visa_qs_lowvram(fd, labels, tr_mask, {f"f{a}": va_a, f"f{b}": va_b}, r=2)
                del fd
                tr_w, ev_w = compute_visa_qs_lowvram(fw, labels, tr_mask, {f"f{a}": va_a, f"f{b}": va_b}, r=2)
                del fw; torch.cuda.empty_cache()

                y_tr = labels[tr_mask]
                sw_tr = np.where(y_tr > 0.5, 4.0, 1.0).astype(np.float32)
                pkg_d = fit_qs_reshead(tr_d[0], tr_d[1], y_tr, sw_tr)
                pkg_w = fit_qs_reshead(tr_w[0], tr_w[1], y_tr, sw_tr)

                cached = np.load(os.path.join(cache_dir, f"split_excl_{a}_{b}.npz"))
                for f_t, f_o in ((a, b), (b, a)):
                    kf = f"f{f_t}"
                    inner_recs[(f_o, f_t)] = {
                        "s128_4x": cached[f"{kf}_s128_4x"], "s192_4x": cached[f"{kf}_s192_4x"],
                        "hr25_4x": cached[f"{kf}_hr25_4x"], "fdss_4x": cached[f"{kf}_fdss_4x"],
                        "res_d_qds": cached[f"{kf}_res_d"], "res_w_qds": cached[f"{kf}_res_w"],
                        "res_d_qs": predict_qs_reshead(pkg_d, ev_d[kf]["qs"], ev_d[kf]["st"]),
                        "res_w_qs": predict_qs_reshead(pkg_w, ev_w[kf]["qs"], ev_w[kf]["st"]),
                    }
                del pkg_d, pkg_w

        # 5 outer folds
        for f_out in range(5):
            tr_mask = (folds != f_out)
            va_o = np.where(folds == f_out)[0].tolist()
            active = np.arange(N).tolist()
            Q_norm, Q_336, _, _, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active)
            fd = p2c.extract_visa_dino_lowvram(Q_336, active)
            fw = p2c.extract_wrn_only(Q_norm, active)
            del Q_norm, Q_336
            tr_d, ev_d = compute_visa_qs_lowvram(fd, labels, tr_mask, {"out": va_o}, r=2)
            del fd
            tr_w, ev_w = compute_visa_qs_lowvram(fw, labels, tr_mask, {"out": va_o}, r=2)
            del fw; torch.cuda.empty_cache()

            y_tr = labels[tr_mask]
            sw_tr = np.where(y_tr > 0.5, 4.0, 1.0).astype(np.float32)
            pkg_d = fit_qs_reshead(tr_d[0], tr_d[1], y_tr, sw_tr)
            pkg_w = fit_qs_reshead(tr_w[0], tr_w[1], y_tr, sw_tr)
            visa_qs_outer_heads[pcb][f_out] = {"dino": pkg_d, "wrn": pkg_w}

            cached = np.load(os.path.join(cache_dir, f"split_excl_{f_out}.npz"))
            kf = f"f{f_out}"
            outer_recs[f_out] = {
                "s128_4x": cached[f"{kf}_s128_4x"], "s192_4x": cached[f"{kf}_s192_4x"],
                "hr25_4x": cached[f"{kf}_hr25_4x"], "fdss_4x": cached[f"{kf}_fdss_4x"],
                "res_d_qds": cached[f"{kf}_res_d"], "res_w_qds": cached[f"{kf}_res_w"],
                "res_d_qs": predict_qs_reshead(pkg_d, ev_d["out"]["qs"], ev_d["out"]["st"]),
                "res_w_qs": predict_qs_reshead(pkg_w, ev_w["out"]["qs"], ev_w["out"]["st"]),
            }

        del s1_336; gc.collect()

        def mk_v_X(rec, mode):
            s128, s192, hr25, fdss = base.lg(rec["s128_4x"]), base.lg(rec["s192_4x"]), base.lg(rec["hr25_4x"]), base.lg(rec["fdss_4x"])
            if mode == "Branch1":
                return np.stack([s128, s192, hr25], axis=1)
            elif mode == "Lite_Residual_QDS":
                return np.stack([s128, s192, hr25, base.lg(rec["res_d_qds"]), base.lg(rec["res_w_qds"])], axis=1)
            elif mode == "Lite_Residual_QS":
                return np.stack([s128, s192, hr25, base.lg(rec["res_d_qs"]), base.lg(rec["res_w_qs"])], axis=1)
            elif mode == "Lite_Res_FDSS_QS":
                return np.stack([s128, s192, hr25, base.lg(rec["res_d_qs"]), base.lg(rec["res_w_qs"]), fdss], axis=1)
            elif mode == "ResHead_DINOv2L_QS":
                return rec["res_d_qs"][:, None]
            raise ValueError(mode)

        sup_metrics[pcb] = {}
        oofs_pcb = {}
        for mode in ("Branch1", "Lite_Residual_QDS", "Lite_Residual_QS", "Lite_Res_FDSS_QS", "ResHead_DINOv2L_QS"):
            oof_sc = np.zeros(N, dtype=np.float64)
            pred_l1 = np.zeros(N, dtype=bool)
            for f_out in range(5):
                in_folds = [fi for fi in range(5) if fi != f_out]
                X_in = {fi: mk_v_X(inner_recs[(f_out, fi)], mode) for fi in in_folds}
                y_in = {fi: labels[folds == fi] for fi in in_folds}
                X_out = mk_v_X(outer_recs[f_out], mode)
                if mode == "ResHead_DINOv2L_QS":
                    sc_in_all = np.concatenate([X_in[fi][:, 0] for fi in in_folds])
                    y_in_all  = np.concatenate([y_in[fi] for fi in in_folds])
                    sc_out = X_out[:, 0]
                    thr_1 = float(np.percentile(sc_in_all[y_in_all < 0.5], 99.0))
                    pkg_f = {"thr_1": thr_1}
                else:
                    best_reg, best_ap, best_sc_y = REG_GRID[0], -1.0, None
                    for reg in REG_GRID:
                        sl_i, yl_i = [], []
                        for fi in in_folds:
                            Xt_i = np.concatenate([X_in[fj] for fj in in_folds if fj != fi], axis=0)
                            yt_i = np.concatenate([y_in[fj] for fj in in_folds if fj != fi], axis=0)
                            wi, bi, mui, sdi = base.fit_nonneg_logreg(Xt_i, yt_i, reg_l2=reg)
                            sl_i.append(base.sig(((X_in[fi] - mui) / sdi) @ wi + bi))
                            yl_i.append(y_in[fi])
                        sa, ya = np.concatenate(sl_i), np.concatenate(yl_i)
                        apr = average_precision_score(ya, sa)
                        if apr > best_ap:
                            best_ap, best_reg, best_sc_y = apr, reg, (sa, ya)
                    sc_in_all, y_in_all = best_sc_y
                    thr_1 = float(np.percentile(sc_in_all[y_in_all < 0.5], 99.0))
                    Xt_f = np.concatenate([X_in[fi] for fi in in_folds], axis=0)
                    yt_f = np.concatenate([y_in[fi] for fi in in_folds], axis=0)
                    wf, bf, muf, sdf = base.fit_nonneg_logreg(Xt_f, yt_f, reg_l2=best_reg)
                    sc_out = base.sig(((X_out - muf) / sdf) @ wf + bf)
                    pkg_f = {"reg": best_reg, "w": wf.tolist(), "b": float(bf), "mu": muf[0].tolist(), "sd": sdf[0].tolist(), "thr_1": thr_1}
                visa_qs_fusion_pkgs[pcb].setdefault(f_out, {})[mode] = pkg_f
                m_o = (folds == f_out)
                oof_sc[m_o] = sc_out
                pred_l1[m_o] = (sc_out >= thr_1)
            y_b = (labels > 0.5)
            ap_v = 100.0 * float(average_precision_score(y_b, oof_sc))
            roc_v = 100.0 * float(roc_auc_score(y_b, oof_sc))
            l1_r = 100.0 * float(pred_l1[y_b].mean())
            l1_f = 100.0 * float(pred_l1[~y_b].mean())
            l1_fp = int(pred_l1[~y_b].sum())
            sup_metrics[pcb][mode] = {"ap": round(ap_v, 2), "roc": round(roc_v, 2), "l1_rec": round(l1_r, 2), "l1_fpr": round(l1_f, 2), "l1_fp": l1_fp}
            oofs_pcb[mode] = oof_sc
        pool_y.append(labels); pool_b1.append(oofs_pcb["Branch1"]); pool_qds.append(oofs_pcb["Lite_Residual_QDS"]); pool_qs.append(oofs_pcb["Lite_Residual_QS"])
        torch.save({"heads": visa_qs_outer_heads[pcb], "pkgs": visa_qs_fusion_pkgs[pcb],
                    "sup_metrics": sup_metrics[pcb], "labels": labels, "oofs": oofs_pcb}, pcb_ckpt)
        print(f"  [VisA Sup {pcb}] B1={sup_metrics[pcb]['Branch1']['ap']:.2f} | QDS={sup_metrics[pcb]['Lite_Residual_QDS']['ap']:.2f}({sup_metrics[pcb]['Lite_Residual_QDS']['l1_rec']:.1f}%) | QS={sup_metrics[pcb]['Lite_Residual_QS']['ap']:.2f}({sup_metrics[pcb]['Lite_Residual_QS']['l1_rec']:.1f}%) in {time.time()-tp:.1f}s", flush=True)

    py = np.concatenate(pool_y); pb1 = np.concatenate(pool_b1); pqds = np.concatenate(pool_qds); pqs = np.concatenate(pool_qs)
    sup_macro = {}
    for mode in ("Branch1", "Lite_Residual_QDS", "Lite_Residual_QS", "Lite_Res_FDSS_QS"):
        vs = [sup_metrics[p][mode] for p in PCBS]
        sup_macro[mode] = {
            "macro_ap": round(float(np.mean([v["ap"] for v in vs])), 2),
            "macro_roc": round(float(np.mean([v["roc"] for v in vs])), 2),
            "l1_rec": round(float(np.mean([v["l1_rec"] for v in vs])), 2),
            "l1_fp_total": int(sum(v["l1_fp"] for v in vs)),
            "l1_fpr_pool": round(100.0 * sum(v["l1_fp"] for v in vs) / int((py < 0.5).sum()), 2),
        }
    sup_boot = {
        "QS_vs_B1_pool": paired_bootstrap_imgs(py, pqs, pb1),
        "QS_vs_QDS_pool": paired_bootstrap_imgs(py, pqs, pqds),
    }
    print(f"  [VisA Sup Macro] B1={sup_macro['Branch1']} | QDS={sup_macro['Lite_Residual_QDS']} | QS={sup_macro['Lite_Residual_QS']} | boot={sup_boot}", flush=True)

    # Now 12 directed VisA -> VisA frozen full-fusion transfers for Q+S vs Q+D+S!
    print("  Running 12 directed VisA->VisA frozen full-fusion Q+S transfers...", flush=True)
    respacks = np.load(os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz"), allow_pickle=True)
    v2v_pairs = {}
    # Pre-load VisA Q+D+S fusion packages
    v_qds_pkgs = {}
    for src in PCBS:
        v_qds_pkgs[src] = {}
        for f in range(5):
            # Look in weights/{src} or visa_outputs
            cand = os.path.join(VISA_E2E_OUT, "weights", src, f"outer_fold{f}_fusion_pkg.json")
            if not os.path.exists(cand):
                cand = os.path.join(VISA_E2E_OUT, f"{src}_outer_fold{f}_fusion_pkg.json")
            if os.path.exists(cand):
                v_qds_pkgs[src][f] = json.load(open(cand))

    for tgt in PCBS:
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(tgt)
        nrm_all = np.where(labels < 0.5)[0]; anom_all = np.where(labels > 0.5)[0]
        rem_nrm = nrm_all[1:].copy()
        rng = np.random.default_rng(42); rng.shuffle(rem_nrm)
        ref_nrm = np.sort(rem_nrm[:400]); cal_nrm = np.sort(rem_nrm[400:600]); test_nrm = np.sort(rem_nrm[600:])
        test_idx = np.sort(np.concatenate([test_nrm, anom_all]))
        active_all = np.sort(np.concatenate([ref_nrm, cal_nrm, test_idx]))
        tr_mask = np.zeros(len(labels), dtype=bool); tr_mask[ref_nrm] = True
        Q_norm, _, med_np, mad_np, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_all)
        feats_w = p2c.extract_wrn_only(Q_norm, active_all)
        _, wrn_ev = base.compute_boundary_masked_residuals(feats_w, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2)
        del feats_w; gc.collect()
        y_test = respacks[f"{tgt}_y_test"].astype(np.float32)
        med_t = torch.from_numpy(med_np[None]).to(device); mad_t = torch.from_numpy(mad_np[None]).to(device)
        cal_d = {"qs": respacks[f"{tgt}_cal_qs"], "ds": respacks[f"{tgt}_cal_ds"], "st": respacks[f"{tgt}_cal_st"]}
        tst_d = {"qs": respacks[f"{tgt}_test_qs"], "ds": respacks[f"{tgt}_test_ds"], "st": respacks[f"{tgt}_test_st"]}

        for src in PCBS:
            if src == tgt: continue
            wdir = os.path.join(VISA_E2E_OUT, "weights", src)
            cf_lr, tf_lr, t1_lr = [], [], []
            cf_rd, tf_rd, t1_rd = [], [], []
            for f in range(5):
                # Evaluate src optical CNNs on tgt
                rc, rt = {}, {}
                for nm, H, W, is17, key in [("sod128", 128, 128, False, "s128_4x"), ("sod192", 192, 192, False, "s192_4x"), ("hr256", 256, 256, True, "hr25_4x")]:
                    ck = torch.load(os.path.join(wdir, f"outer_fold{f}_{nm}.pt"), map_location="cpu", weights_only=False)
                    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
                    m_cnn = (base.FullResCenterNetFPNBinary() if is17 else base.RefDiffNetV6Binary(width=1.25)).to(device)
                    m_cnn.load_state_dict(sd, strict=True)
                    rc[key] = base.eval_cnn_model(m_cnn, Q_norm, cal_nrm, med_t, mad_t, H, W, is17)[1]
                    rt[key] = base.eval_cnn_model(m_cnn, Q_norm, test_idx, med_t, mad_t, H, W, is17)[1]
                    del m_cnn
                rd_c = predict_qs_reshead(visa_qs_outer_heads[src][f]["dino"], cal_d["qs"], cal_d["st"])
                rd_t = predict_qs_reshead(visa_qs_outer_heads[src][f]["dino"], tst_d["qs"], tst_d["st"])
                rw_c = predict_qs_reshead(visa_qs_outer_heads[src][f]["wrn"], wrn_ev["cal"]["qs"], wrn_ev["cal"]["st"])
                rw_t = predict_qs_reshead(visa_qs_outer_heads[src][f]["wrn"], wrn_ev["test"]["qs"], wrn_ev["test"]["st"])
                pf = visa_qs_fusion_pkgs[src][f]["Lite_Residual_QS"]
                Xc = (np.stack([base.lg(rc["s128_4x"]), base.lg(rc["s192_4x"]), base.lg(rc["hr25_4x"]), base.lg(rd_c), base.lg(rw_c)], axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
                Xt = (np.stack([base.lg(rt["s128_4x"]), base.lg(rt["s192_4x"]), base.lg(rt["hr25_4x"]), base.lg(rd_t), base.lg(rw_t)], axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
                cf_lr.append(base.sig(Xc @ np.array(pf["w"]) + float(pf["b"])))
                tf_lr.append(base.sig(Xt @ np.array(pf["w"]) + float(pf["b"])))
                t1_lr.append(pf["thr_1"])
                cf_rd.append(rd_c); tf_rd.append(rd_t); t1_rd.append(visa_qs_fusion_pkgs[src][f]["ResHead_DINOv2L_QS"]["thr_1"])

            ev_lr, _ = eval_xfer_full(y_test, cf_lr, tf_lr, t1_lr, t1_lr)
            ev_rd, _ = eval_xfer_full(y_test, cf_rd, tf_rd, t1_rd, t1_rd)
            v2v_pairs[f"{src}_to_{tgt}"] = {"Lite_Residual_QS": ev_lr, "ResHead_DINOv2L_QS": ev_rd}
        del Q_norm, s1_336, wrn_ev; torch.cuda.empty_cache(); gc.collect()

    v2v_agg = {}
    for m in ("Lite_Residual_QS", "ResHead_DINOv2L_QS"):
        all12 = [v2v_pairs[k][m] for k in v2v_pairs]
        no3   = [v2v_pairs[k][m] for k in v2v_pairs if not k.endswith("_to_pcb3")]
        v2v_agg[m] = {
            "mean_ap": round(float(np.mean([v["mean_ap"] for v in all12])), 2),
            "ens_ap":  round(float(np.mean([v["ens_ap"]  for v in all12])), 2),
            "excl_pcb3_ens_ap": round(float(np.mean([v["ens_ap"] for v in no3])), 2),
            "A100_rec": round(float(np.mean([v["A100_rec"] for v in all12])), 2),
            "A100_fpr": round(float(np.mean([v["A100_fpr"] for v in all12])), 2),
            "B1_ens_rec": round(float(np.mean([v["B1_ens_rec"] for v in all12])), 2),
            "B1_ens_fpr": round(float(np.mean([v["B1_ens_fpr"] for v in all12])), 2),
            "R_fpr10_ens": round(float(np.mean([v["R_fpr10_ens"] for v in all12])), 2),
        }
        print(f"  [VisA->VisA 12-dir {m:20s}] Mean/Ens AP={v2v_agg[m]['mean_ap']}/{v2v_agg[m]['ens_ap']} (no-p3={v2v_agg[m]['excl_pcb3_ens_ap']}) | B1={v2v_agg[m]['B1_ens_rec']}({v2v_agg[m]['B1_ens_fpr']}%) | R@1%={v2v_agg[m]['R_fpr10_ens']}", flush=True)

    return {"elapsed_sec": round(time.time() - t0, 1), "sup_per_pcb": sup_metrics, "sup_macro": sup_macro,
            "sup_bootstrap": sup_boot, "v2v_agg": v2v_agg, "v2v_pairs": v2v_pairs}


# ==============================================================================
# PART 4 (P2-2): Multi-Anchor Stage-1 Sensitivity for FULL Multi-Branch Fusion
# ==============================================================================
def run_part4_multianchor_full_fusion(lot2_qs_heads, lot2_qs_fusion_pkgs):
    t0 = time.time()
    print("\n=== PART 4 (P2-2): Multi-Anchor Stage-1 Sensitivity for FULL Multi-Branch Fusion ===", flush=True)
    lot2_qds_pkgs = {f: json.load(open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json"))) for f in range(5)}
    anchor_pos_list = [0, 100, 250]
    models = ["d_t3", "Branch1", "ResHead_DINOv2L_QDS", "Lite_Residual_QDS", "Lite_Res_FDSS_QDS", "Lite_Residual_QS"]
    per_pcb = {}

    for tgt in PCBS:
        csv_path = os.path.join(VISA_DIR, "split_csv", "1cls.csv")
        img_paths, labels = [], []
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["object"] != tgt: continue
                img_paths.append(os.path.join(VISA_DIR, row["image"].replace("/", os.sep)))
                labels.append(0 if row["label"] == "normal" else 1)
        labels = np.array(labels, dtype=np.float32)
        nrm_all = np.where(labels < 0.5)[0]; anom_all = np.where(labels > 0.5)[0]
        cand_anchors = [int(nrm_all[p]) for p in anchor_pos_list]
        cand_set = set(cand_anchors)
        rem_nrm = np.array([idx for idx in nrm_all if idx not in cand_set], dtype=np.int64)
        rng = np.random.default_rng(42); rng.shuffle(rem_nrm)
        ref_nrm = np.sort(rem_nrm[:400]); cal_nrm = np.sort(rem_nrm[400:600]); test_nrm = np.sort(rem_nrm[600:])
        test_idx = np.sort(np.concatenate([test_nrm, anom_all]))
        active_all = np.sort(np.concatenate([ref_nrm, cal_nrm, test_idx]))
        tr_mask = np.zeros(len(labels), dtype=bool); tr_mask[ref_nrm] = True
        y_test = labels[test_idx]

        anc_runs = []
        for pos_i, anc_idx in zip(anchor_pos_list, cand_anchors):
            ta = time.time()
            s1_336, acc_pct, n180 = p2c.stage1_align_with_custom_anchor(img_paths, labels, anc_idx)
            Q_norm, Q_336, med_np, mad_np, s2_diag = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_all)
            del s1_336; gc.collect()

            feats_d = p2c.extract_visa_dino_lowvram(Q_336, active_all)
            del Q_336; gc.collect()
            _, d_ev = base.compute_boundary_masked_residuals(feats_d, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2)
            del feats_d; torch.cuda.empty_cache(); gc.collect()

            feats_w = p2c.extract_wrn_only(Q_norm, active_all)
            _, w_ev = base.compute_boundary_masked_residuals(feats_w, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2)
            del feats_w; torch.cuda.empty_cache(); gc.collect()

            med_t = torch.from_numpy(med_np[None]).to(device); mad_t = torch.from_numpy(mad_np[None]).to(device)
            sc_c = {m: [] for m in models}; sc_t = {m: [] for m in models}
            sc_c["d_t3"] = [d_ev["cal"]["t3"]]; sc_t["d_t3"] = [d_ev["test"]["t3"]]

            for f in range(5):
                rc, rt = {}, {}
                for nm, H, W, is17, key in [("sod128", 128, 256, False, "s128_4x"), ("sod192", 192, 384, False, "s192_4x"), ("hr224", 224, 420, True, "hr22_4x")]:
                    ck = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_{nm}.pt"), map_location="cpu", weights_only=False)
                    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
                    m_cnn = (l2mod.FullResCenterNetFPNV7() if is17 else l2mod.RefDiffNetV6DualClass(width=1.25)).to(device)
                    m_cnn.load_state_dict(sd, strict=True)
                    rc[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, cal_nrm, med_t, mad_t, H, W, is17)
                    rt[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, test_idx, med_t, mad_t, H, W, is17)
                    del m_cnn
                ck_fd = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fdss.pt"), map_location="cpu", weights_only=False)
                sd_fd = ck_fd["state_dict"] if isinstance(ck_fd, dict) and "state_dict" in ck_fd else ck_fd
                m_fd = l2mod.FDSSNet().to(device); m_fd.load_state_dict(sd_fd, strict=True)
                rc["fdss_4x"] = l2mod.eval_lot2_fdss(m_fd, Q_norm, cal_nrm, med_t, mad_t)
                rt["fdss_4x"] = l2mod.eval_lot2_fdss(m_fd, Q_norm, test_idx, med_t, mad_t)
                del m_fd

                rd_c = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), d_ev["cal"])
                rd_t = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), d_ev["test"])
                rw_c = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_wrn50.pt"), w_ev["cal"])
                rw_t = xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_wrn50.pt"), w_ev["test"])
                sc_c["ResHead_DINOv2L_QDS"].append(rd_c); sc_t["ResHead_DINOv2L_QDS"].append(rd_t)

                for m_nm, jkey, cols_c, cols_t in [
                    ("Branch1", "4x_Branch1_Nested", [base.lg(rc["s128_4x"]), base.lg(rc["s192_4x"]), base.lg(rc["hr22_4x"])],
                                                     [base.lg(rt["s128_4x"]), base.lg(rt["s192_4x"]), base.lg(rt["hr22_4x"])]),
                    ("Lite_Residual_QDS", "4x_Lite_Residual_Nested", [base.lg(rc["s128_4x"]), base.lg(rc["s192_4x"]), base.lg(rc["hr22_4x"]), base.lg(rd_c), base.lg(rw_c)],
                                                                     [base.lg(rt["s128_4x"]), base.lg(rt["s192_4x"]), base.lg(rt["hr22_4x"]), base.lg(rd_t), base.lg(rw_t)]),
                    ("Lite_Res_FDSS_QDS", "4x_Lite_Residual_FDSS_Nested", [base.lg(rc["s128_4x"]), base.lg(rc["s192_4x"]), base.lg(rc["hr22_4x"]), base.lg(rd_c), base.lg(rw_c), base.lg(rc["fdss_4x"])],
                                                                          [base.lg(rt["s128_4x"]), base.lg(rt["s192_4x"]), base.lg(rt["hr22_4x"]), base.lg(rd_t), base.lg(rw_t), base.lg(rt["fdss_4x"])]),
                ]:
                    pq = lot2_qds_pkgs[f][jkey]
                    Xc = (np.stack(cols_c, axis=1) - np.array(pq["mu"])) / np.array(pq["sd"])
                    Xt = (np.stack(cols_t, axis=1) - np.array(pq["mu"])) / np.array(pq["sd"])
                    sc_c[m_nm].append(base.sig(Xc @ np.array(pq["w"]) + float(pq["b"])))
                    sc_t[m_nm].append(base.sig(Xt @ np.array(pq["w"]) + float(pq["b"])))

                # Q+S full fusion on same anchor
                rd_qs_c = predict_qs_reshead(lot2_qs_heads[f]["dino"], d_ev["cal"]["qs"], d_ev["cal"]["st"])
                rd_qs_t = predict_qs_reshead(lot2_qs_heads[f]["dino"], d_ev["test"]["qs"], d_ev["test"]["st"])
                rw_qs_c = predict_qs_reshead(lot2_qs_heads[f]["wrn"],  w_ev["cal"]["qs"], w_ev["cal"]["st"])
                rw_qs_t = predict_qs_reshead(lot2_qs_heads[f]["wrn"],  w_ev["test"]["qs"], w_ev["test"]["st"])
                pf = lot2_qs_fusion_pkgs[f]["Lite_Residual_QS"]
                Xc_qs = (np.stack([base.lg(rc["s128_4x"]), base.lg(rc["s192_4x"]), base.lg(rc["hr22_4x"]), base.lg(rd_qs_c), base.lg(rw_qs_c)], axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
                Xt_qs = (np.stack([base.lg(rt["s128_4x"]), base.lg(rt["s192_4x"]), base.lg(rt["hr22_4x"]), base.lg(rd_qs_t), base.lg(rw_qs_t)], axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
                sc_c["Lite_Residual_QS"].append(base.sig(Xc_qs @ np.array(pf["w"]) + float(pf["b"])))
                sc_t["Lite_Residual_QS"].append(base.sig(Xt_qs @ np.array(pf["w"]) + float(pf["b"])))

            del Q_norm, d_ev, w_ev; torch.cuda.empty_cache(); gc.collect()
            ev_map = {m: p01.eval_scores_full(y_test, np.mean(sc_c[m], axis=0), np.mean(sc_t[m], axis=0)) for m in models}
            anc_runs.append({"anchor_pos": pos_i, "anchor_rel": os.path.relpath(img_paths[anc_idx], VISA_DIR),
                             "s1_acc": acc_pct, "n180": n180, "s2_shift": round(float(s2_diag["s2_shift_mean_px"]), 2),
                             "eval": ev_map})
            print(f"  [P2-2 {tgt} anc#{pos_i:3d}] L-Res(QDS)={ev_map['Lite_Residual_QDS']['ap']:.2f}(B1={ev_map['Lite_Residual_QDS']['B1_rec']:.1f}) | L-Res+FDSS={ev_map['Lite_Res_FDSS_QDS']['ap']:.2f} | L-Res(QS)={ev_map['Lite_Residual_QS']['ap']:.2f} | B1={ev_map['Branch1']['ap']:.2f} ({time.time()-ta:.1f}s)", flush=True)

        summary = {}
        for m in models:
            aps = [r["eval"][m]["ap"] for r in anc_runs]
            recs = [r["eval"][m]["B1_rec"] for r in anc_runs]
            summary[m] = {"aps": aps, "mean_ap": round(float(np.mean(aps)), 2), "sd_ap": round(float(np.std(aps)), 2),
                          "ap_range": round(float(max(aps) - min(aps)), 2),
                          "b1_rec_range": [round(float(min(recs)), 1), round(float(max(recs)), 1)]}
        per_pcb[tgt] = {"runs": anc_runs, "summary": summary}

    macro = {}
    for m in models:
        by_anc = {str(p): round(float(np.mean([per_pcb[t]["runs"][i]["eval"][m]["ap"] for t in PCBS])), 2)
                  for i, p in enumerate(anchor_pos_list)}
        vals = list(by_anc.values())
        macro[m] = {"macro_ap_by_anchor": by_anc, "macro_ap_range": round(float(max(vals) - min(vals)), 2),
                    "max_per_pcb_ap_range": round(float(max(per_pcb[t]["summary"][m]["ap_range"] for t in PCBS)), 2)}
        print(f"  [P2-2 MACRO {m:20s}] by_anchor={by_anc} | macro_rng={macro[m]['macro_ap_range']:.2f}pp | max_pcb_rng={macro[m]['max_per_pcb_ap_range']:.2f}pp", flush=True)
    return {"elapsed_sec": round(time.time() - t0, 1), "macro": macro, "per_pcb": per_pcb}


def main():
    global VISA_DIR, VISA_E2E_OUT, LOT2_WT_DIR, LOT2_ROOT, RAW_DIR, LOT2_CACHE, OUT_JSON
    parser = argparse.ArgumentParser(
        description="Unified matched-preprocessing full-fusion Q+S ablation and multi-anchor audit. "
                    "Pass --visa-only (or --part visa) to run public VisA supervised & 12-direction VisA->VisA Q+S "
                    "(Table 7(b)) using Step 2-3 VisA outputs plus the Step 5 VisA feature cache "
                    "(cache/visa_p0_respacks.npz, generated with released Lot-II weights; zero private industrial raw images)."
    )
    parser.add_argument("--visa-only", action="store_true",
                        help="Run ONLY Part 3 (public VisA supervised 5x4 CV & 12-direction VisA->VisA full-fusion Q+S; requires Step 2-3 VisA outputs + Step 5 cache/visa_p0_respacks.npz, zero private industrial raw images).")
    parser.add_argument("--part", choices=["all", "visa", "lot2", "lot2_to_visa", "multianchor"], default="all",
                        help="Select execution stage (default: all; 'visa' requires Step 2-3 VisA checkpoints + Step 5 cache/visa_p0_respacks.npz, zero private industrial raw images).")
    parser.add_argument("--visa-dir", default=None, help="Override VISA_DIR (default: env VISA_DIR or ./data/VisA_pcb).")
    parser.add_argument("--out-dir", default=None, help="Override VISA_E2E_OUT (default: env VISA_E2E_OUT or ./visa_outputs).")
    parser.add_argument("--out-json", default=None, help="Optional explicit output JSON path.")
    args = parser.parse_args()

    if args.visa_dir:
        VISA_DIR = args.visa_dir
        os.environ["VISA_DIR"] = VISA_DIR
        base.VISA_DIR = VISA_DIR
    if args.out_dir:
        VISA_E2E_OUT = args.out_dir
        os.environ["VISA_E2E_OUT"] = VISA_E2E_OUT
        base.OUT_DIR = VISA_E2E_OUT
    os.makedirs(os.path.join(VISA_E2E_OUT, "cache"), exist_ok=True)
    part = "visa" if args.visa_only else args.part
    if args.out_json:
        OUT_JSON = args.out_json
    elif part == "visa":
        OUT_JSON = os.path.join(VISA_E2E_OUT, "p2_full_fusion_qs_unified_visa_only.json")
    else:
        OUT_JSON = os.path.join(VISA_E2E_OUT, "p2_full_fusion_qs_unified_a5000.json")

    t_all = time.time()
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}

    if part == "visa":
        p3 = run_part3_visa_sup_and_v2v_full_fusion_qs()
        out["part3_visa_sup_and_v2v_full_fusion_qs"] = p3
        out["total_elapsed_sec"] = round(time.time() - t_all, 1)
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n[PUBLIC VISA-ONLY Q+S FULL-FUSION DONE in {round(time.time() - t_all, 1)}s] -> {OUT_JSON}", flush=True)
        return

    qs_ckpt_path = os.path.join(VISA_E2E_OUT, "cache", "lot2_qs_unified_outer_heads_and_pkgs.pt")
    lot2_qs_heads, lot2_qs_pkgs = None, None
    if part in ("all", "lot2", "lot2_to_visa", "multianchor"):
        if os.path.exists(qs_ckpt_path) and (part != "lot2" or "part1_lot2_full_fusion_qs" in out):
            ck = torch.load(qs_ckpt_path, map_location="cpu", weights_only=False)
            lot2_qs_heads, lot2_qs_pkgs = ck["heads"], ck["pkgs"]
            print("[Resume] Loaded Part 1 Lot-II Q+S heads & pkgs from cache!", flush=True)
        else:
            p1, lot2_qs_heads, lot2_qs_pkgs = run_part1_lot2_full_fusion_qs()
            out["part1_lot2_full_fusion_qs"] = p1
            torch.save({"heads": lot2_qs_heads, "pkgs": lot2_qs_pkgs}, qs_ckpt_path)
            with open(OUT_JSON, "w") as f:
                json.dump(out, f, indent=2)

    if part in ("all", "lot2_to_visa") and "part2_lot2_to_visa_full_fusion_qs" not in out:
        p2 = run_part2_lot2_to_visa_full_fusion_qs(lot2_qs_heads, lot2_qs_pkgs)
        out["part2_lot2_to_visa_full_fusion_qs"] = p2
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)

    if part == "all" and "part3_visa_sup_and_v2v_full_fusion_qs" not in out:
        p3 = run_part3_visa_sup_and_v2v_full_fusion_qs()
        out["part3_visa_sup_and_v2v_full_fusion_qs"] = p3
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)

    if part in ("all", "multianchor") and "part4_multianchor_full_fusion" not in out:
        p4 = run_part4_multianchor_full_fusion(lot2_qs_heads, lot2_qs_pkgs)
        out["part4_multianchor_full_fusion"] = p4
        out["total_elapsed_sec"] = round(time.time() - t_all, 1)
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
    print(f"\n[P2 FULL-FUSION Q+S ({part}) DONE in {round(time.time() - t_all, 1)}s] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
