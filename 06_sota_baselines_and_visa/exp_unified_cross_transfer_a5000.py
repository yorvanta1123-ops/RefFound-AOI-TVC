# -*- coding: utf-8 -*-
"""
Unified Cross-Layout (VisA -> VisA, 12 Directions) & Cross-Domain (Industrial Lot-II -> VisA, 4 Layouts)
Frozen Transfer & Normal-Only Calibration Benchmark on RTX A5000
========================================================================================================
Builds each VisA target bundle (pcb1-pcb4) ONCE with a strict 4-way disjoint partition
(1 anchor [excluded], 400 ref_nrm, 200 cal_nrm, ~403 nrm + 100 anom test) so that:
  - Table 8(a) (12-direction VisA -> VisA cross-layout transfer) and
  - Table 8(b) (4-layout Industrial Lot-II -> VisA cross-domain transfer)
share the EXACT SAME aligned target images, normal feature banks, and unlabeled DINOv2-L baseline.

Evaluates decoupled ResHead_DINOv2L_Only alongside DINOv2L_Scalar, Branch1, Lite_Scalar,
Lite_Residual, Lite_Scalar_FDSS, and Lite_Residual_FDSS under Regimes A, B (1%/2% FPR), and C,
and saves verified VisA qualitative diagnostic maps (RGB, |Q-Rm|, DINOv2-L map, scores).
"""
import os, sys, gc, json, time, csv
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

os.environ.setdefault("OMP_NUM_THREADS", "1")
VISA_DIR     = os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
VISA_E2E_OUT = os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")
LOT2_ROOT    = os.environ.get("LOT2_ROOT", "./lot2_outputs")
LOT2_WT_DIR  = os.environ.get("LOT2_WT_DIR", os.path.join(LOT2_ROOT, "zero_leak_5x4_outer_weights"))
V7_TOOL_DIR  = os.environ.get("V7_TOOL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "01_lot1_and_registration"))

for _p in (os.path.dirname(os.path.abspath(__file__)), V7_TOOL_DIR):
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
import exp_lot2_to_visa_transfer as l2mod
from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

OUT_JSON = os.path.join(VISA_E2E_OUT, "unified_cross_layout_and_lot2_transfer_a5000.json")
QUAL_NPZ = os.path.join(VISA_E2E_OUT, "visa_qualitative_cases.npz")

PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
MODES = [
    "DINOv2L_Scalar",
    "ResHead_DINOv2L_Only",
    "Branch1",
    "Lite_Scalar",
    "Lite_Residual",
    "Lite_Scalar_FDSS",
    "Lite_Residual_FDSS",
]
MODE_TO_LOT2_KEY = {
    "Branch1": "4x_Branch1_Nested",
    "Lite_Scalar": "4x_Lite_Scalar_Nested",
    "Lite_Residual": "4x_Lite_Residual_Nested",
    "Lite_Scalar_FDSS": "4x_Lite_Scalar_FDSS_Nested",
    "Lite_Residual_FDSS": "4x_Lite_Residual_FDSS_Nested",
}
MODE_TO_VISA_OOF = {
    "DINOv2L_Scalar": "4x_DINOv2L_Scalar_Unlabeled",
    "Branch1": "4x_Branch1_Nested",
    "Lite_Scalar": "4x_Lite_Scalar_Nested",
    "Lite_Residual": "4x_Lite_Residual_Nested",
    "Lite_Scalar_FDSS": "4x_Lite_Scalar_FDSS_Nested",
    "Lite_Residual_FDSS": "4x_Lite_Residual_FDSS_Nested",
}
device = base.device


@torch.no_grad()
def score_target_with_lot2_fold_exact(f_src, tgt_bundle):
    """Exact Lot-II trained spatial sizes: sod128 (128x256), sod192 (192x384), hr224 (224x420), fdss (224x420), strict=True."""
    Q_norm = tgt_bundle["Q_norm"]
    med_t = torch.from_numpy(tgt_bundle["med_np"][None]).to(device)
    mad_t = torch.from_numpy(tgt_bundle["mad_np"][None]).to(device)
    cal_idx, test_idx = tgt_bundle["cal_nrm"], tgt_bundle["test_idx"]

    recs = {"cal": {}, "test": {}}
    for nm, H, W, is17, key in [
        ("sod128", 128, 256, False, "s128_4x"),
        ("sod192", 192, 384, False, "s192_4x"),
        ("hr224",  224, 420, True,  "hr22_4x"),
    ]:
        ck = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f_src}_{nm}.pt"), map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        m = (FullResCenterNetFPNV7() if is17 else RefDiffNetV6DualClass(width=1.25)).to(device)
        m.load_state_dict(sd, strict=True)
        recs["cal"][key]  = l2mod.eval_lot2_dual_cnn(m, Q_norm, cal_idx,  med_t, mad_t, H, W, is17)
        recs["test"][key] = l2mod.eval_lot2_dual_cnn(m, Q_norm, test_idx, med_t, mad_t, H, W, is17)
        del m

    ck_f = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f_src}_fdss.pt"), map_location="cpu", weights_only=False)
    sd_f = ck_f["state_dict"] if isinstance(ck_f, dict) and "state_dict" in ck_f else ck_f
    mf = l2mod.FDSSNet().to(device)
    mf.load_state_dict(sd_f, strict=True)
    recs["cal"]["fdss_4x"]  = l2mod.eval_lot2_fdss(mf, Q_norm, cal_idx,  med_t, mad_t)
    recs["test"]["fdss_4x"] = l2mod.eval_lot2_fdss(mf, Q_norm, test_idx, med_t, mad_t)
    del mf, med_t, mad_t

    rd_path = os.path.join(LOT2_WT_DIR, f"outer_fold{f_src}_reshead_dinov2l.pt")
    rw_path = os.path.join(LOT2_WT_DIR, f"outer_fold{f_src}_reshead_wrn50.pt")
    for split_k in ("cal", "test"):
        recs[split_k]["d_t1"]  = tgt_bundle["d_ev"][split_k]["t1"]
        recs[split_k]["d_t3"]  = tgt_bundle["d_ev"][split_k]["t3"]
        recs[split_k]["w_t1"]  = tgt_bundle["w_ev"][split_k]["t1"]
        recs[split_k]["w_t3"]  = tgt_bundle["w_ev"][split_k]["t3"]
        recs[split_k]["res_d"] = xfer.predict_reshead_from_ckpt(rd_path, tgt_bundle["d_ev"][split_k])
        recs[split_k]["res_w"] = xfer.predict_reshead_from_ckpt(rw_path, tgt_bundle["w_ev"][split_k])

    torch.cuda.empty_cache()
    return recs


def eval_threshold(y_true, scores, thr):
    y_b = (y_true > 0.5)
    pos, neg = int(y_b.sum()), int((~y_b).sum())
    tp = int(((scores >= thr) & y_b).sum())
    fp = int(((scores >= thr) & (~y_b)).sum())
    return {"tp": tp, "fp": fp, "recall": round(100.0 * tp / pos, 2), "fpr": round(100.0 * fp / neg, 2)}


def eval_scores(y_true, sc_cal, sc_test, src_thr_1=None, src_thr_2=None):
    ap = round(100.0 * float(average_precision_score(y_true, sc_test)), 2)
    roc = round(100.0 * float(roc_auc_score(y_true, sc_test)), 2)
    thr_b1 = float(np.quantile(sc_cal, 0.99))
    thr_b2 = float(np.quantile(sc_cal, 0.98))
    out = {
        "ap": ap,
        "roc": roc,
        "regime_B_1pct": eval_threshold(y_true, sc_test, thr_b1),
        "regime_B_2pct": eval_threshold(y_true, sc_test, thr_b2),
    }
    if src_thr_1 is not None:
        out["regime_A_1pct"] = eval_threshold(y_true, sc_test, src_thr_1)
    if src_thr_2 is not None:
        out["regime_A_2pct"] = eval_threshold(y_true, sc_test, src_thr_2)
    return out


def compute_visa_reshead_source_thresholds():
    """Compute source 1%/2% normal OOF thresholds for VisA ResHead_DINOv2L_Only from saved inner caches."""
    out = {p: {} for p in PCBS}
    for pcb in PCBS:
        oofs = np.load(os.path.join(base.OUT_DIR, f"visa_e2e_{pcb}_oofs.npz"))
        labels, fold_ids = oofs["labels"], oofs["fold_ids"]
        cdir = os.path.join(base.OUT_DIR, "cache", pcb)
        for f_out in range(5):
            rd_list, y_list = [], []
            for f_in in range(5):
                if f_in == f_out:
                    continue
                a, b = sorted([f_out, f_in])
                z = np.load(os.path.join(cdir, f"split_excl_{a}_{b}.npz"))
                k = f"f{f_in}_res_d"
                if k in z:
                    ev_idx = np.where(fold_ids == f_in)[0]
                    rd_list.append(z[k])
                    y_list.append(labels[ev_idx])
            if rd_list:
                rd = np.concatenate(rd_list)
                yy = np.concatenate(y_list)
                nrm = rd[yy < 0.5]
                out[pcb][f_out] = {"thr_1pct": float(np.quantile(nrm, 0.99)), "thr_2pct": float(np.quantile(nrm, 0.98))}
    return out


def compute_lot2_extra_thresholds():
    """Compute Lot-II locked 1.65% source thresholds for DINOv2L_Scalar & ResHead_DINOv2L_Only from saved inner caches."""
    out = {f: {} for f in range(5)}
    cdir = os.path.join(LOT2_ROOT, "zero_leak_5x4_cache")
    oofs_l2 = np.load(os.path.join(LOT2_ROOT, "tvc_zero_leak_5x4_oofs.npz"))
    Y_l2 = oofs_l2["Y_any"].reshape(-1).astype(np.float32)
    bfolds = (oofs_l2["valid_bnums"] % 5) if "valid_bnums" in oofs_l2 else None
    if bfolds is not None and os.path.isdir(cdir):
        for f in range(5):
            d_vals, rd_vals, y_vals = [], [], []
            for f_in in range(5):
                if f_in == f:
                    continue
                a, b = sorted([f, f_in])
                zp = os.path.join(cdir, f"split_excl_{a}_{b}.npz")
                if not os.path.exists(zp):
                    continue
                z = np.load(zp)
                if f"f{f_in}_d_t1" in z and f"f{f_in}_res_d" in z:
                    ev_b = np.where(bfolds == f_in)[0]
                    d_vals.append(z[f"f{f_in}_d_t1"].reshape(-1))
                    rd_vals.append(z[f"f{f_in}_res_d"].reshape(-1))
                    y_vals.append(Y_l2[ev_b].reshape(-1))
            if d_vals:
                dv = np.concatenate(d_vals); rdv = np.concatenate(rd_vals); yv = np.concatenate(y_vals)
                out[f]["DINOv2L_Scalar"] = float(np.quantile(dv[yv < 0.5], 1.0 - 0.0165))
                out[f]["ResHead_DINOv2L_Only"] = float(np.quantile(rdv[yv < 0.5], 1.0 - 0.0165))
    return out


@torch.no_grad()
def compute_eval_residuals_chunked(feats_4d, ref_nrm, eval_lists, r=2, return_maps_key=None, chunk_v=64):
    """Exact same boundary-masked r=2 residual extraction as base.compute_boundary_masked_residuals, chunked for <1.3 GiB VRAM."""
    _, C, H, W = feats_4d.shape
    HW = H * W
    M = len(ref_nrm)
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

    r_hwmc = feats_4d[ref_nrm].permute(2, 3, 0, 1).reshape(HW, M, C).contiguous().to(device)

    def pool_self_chunk(q_vchw, ref_vchw, dist_vhw):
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
            q_self[vi] = (qf[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            d_self[vi] = (delta[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        k1 = max(1, int(round(0.01 * inner.shape[1])))
        sc_t1 = s_sorted[:, -k1:].mean(dim=1).cpu().numpy()
        sc_t3 = s_sorted[:, -3:].mean(dim=1).cpu().numpy()
        return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy(), sc_t1, sc_t3

    eval_out = {}
    saved_maps = None
    for ef, eb_list in eval_lists.items():
        ne = len(eb_list)
        qs_all = np.zeros((ne, C), dtype=np.float16)
        ds_all = np.zeros((ne, C), dtype=np.float16)
        st_all = np.zeros((ne, 8), dtype=np.float32)
        t1_all = np.zeros(ne, dtype=np.float64)
        t3_all = np.zeros(ne, dtype=np.float64)
        if ef == return_maps_key:
            saved_maps = np.zeros((ne, H, W), dtype=np.float32)

        for b0 in range(0, ne, chunk_v):
            b1 = min(ne, b0 + chunk_v)
            sub = eb_list[b0:b1]
            V = len(sub)
            q_gpu = feats_4d[sub].to(device)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            best_m = torch.zeros((HW, V), device=device, dtype=torch.long)
            best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)
            for si, (dy, dx) in enumerate(shifts):
                if dy == 0 and dx == 0:
                    rf = r_hwmc
                    bad_hw = None
                else:
                    sy_i = (yy_all - dy).clamp(0, H - 1)
                    sx_i = (xx_all - dx).clamp(0, W - 1)
                    rf = r_hwmc[sy_i * W + sx_i]
                    bad_hw = ((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)
                sims = torch.bmm(qf, rf.transpose(1, 2))
                if bad_hw is not None and bad_hw.any():
                    sims[bad_hw] = -2.0
                ms, am = sims.max(dim=2)
                better = ms > best_sim
                best_sim = torch.where(better, ms, best_sim)
                best_m = torch.where(better, am, best_m)
                best_sh = torch.where(better, torch.full_like(am, si), best_sh)
                ts3 = torch.topk(sims, k=3, dim=2).values
                best_top3 = torch.topk(torch.cat([best_top3, ts3], dim=2), k=3, dim=2).values

            sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
            sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
            ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
            rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
            hw_idx = (ry * W + rx).reshape(-1)
            m_idx = best_m.reshape(-1)
            best_ref = r_hwmc[hw_idx, m_idx].reshape(H, W, V, C).permute(2, 3, 0, 1)
            dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
            qs, ds, st, t1, t3 = pool_self_chunk(q_gpu, best_ref, dist_top3)
            qs_all[b0:b1] = qs; ds_all[b0:b1] = ds; st_all[b0:b1] = st
            t1_all[b0:b1] = t1; t3_all[b0:b1] = t3
            if saved_maps is not None and ef == return_maps_key:
                saved_maps[b0:b1] = dist_top3.cpu().numpy()
            del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref, dist_top3
        eval_out[ef] = {"qs": qs_all, "ds": ds_all, "st": st_all, "t1": t1_all, "t3": t3_all}
    del r_hwmc
    torch.cuda.empty_cache()
    return eval_out, saved_maps


@torch.no_grad()
def build_bundle_and_dino_maps(tgt_pcb):
    """Build strict 4-way disjoint target bundle ONCE, also saving test 24x24 DINOv2-L anomaly maps for qualitative plots."""
    t0 = time.time()
    csv_path = os.path.join(base.VISA_DIR, "split_csv", "1cls.csv")
    img_paths = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["object"] == tgt_pcb:
                img_paths.append(row["image"])

    _, labels, s1_336, s1_stats = base.load_and_stage1_align_pcb(tgt_pcb)
    N = len(labels)
    nrm_all = np.where(labels < 0.5)[0]
    anom_all = np.where(labels > 0.5)[0]
    anchor_idx = int(nrm_all[0])

    rem_nrm = nrm_all[1:].copy()
    rng = np.random.default_rng(42)
    rng.shuffle(rem_nrm)
    ref_nrm = np.sort(rem_nrm[:400])
    cal_nrm = np.sort(rem_nrm[400:600])
    test_nrm = np.sort(rem_nrm[600:])
    test_idx = np.sort(np.concatenate([test_nrm, anom_all]))

    s_anc, s_ref, s_cal, s_tst = {anchor_idx}, set(ref_nrm.tolist()), set(cal_nrm.tolist()), set(test_idx.tolist())
    assert len(s_anc & s_ref) == 0 and len(s_anc & s_cal) == 0 and len(s_anc & s_tst) == 0
    assert len(s_ref & s_cal) == 0 and len(s_ref & s_tst) == 0 and len(s_cal & s_tst) == 0
    assert len(s_anc) + len(s_ref) + len(s_cal) + len(s_tst) == N

    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[ref_nrm] = True
    active_idx = sorted(list(s_ref | s_cal | s_tst))

    Q_norm, Q_336, med_np, mad_np, s2_d = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_idx)
    feats_d, feats_w = base.extract_split_features(Q_norm, Q_336, active_idx)
    del s1_336, Q_336

    eval_lists = {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}
    d_ev, test_dmaps = compute_eval_residuals_chunked(feats_d, ref_nrm, eval_lists, r=2, return_maps_key="test", chunk_v=48)
    w_ev, _ = compute_eval_residuals_chunked(feats_w, ref_nrm, eval_lists, r=2, return_maps_key=None, chunk_v=48)
    del feats_d, feats_w
    torch.cuda.empty_cache(); gc.collect()

    print(
        f"  [Unified Target {tgt_pcb}] ready in {time.time()-t0:.1f}s | anchor={anchor_idx} (excl.) | "
        f"ref={len(ref_nrm)} nrm, cal={len(cal_nrm)} nrm, test={len(test_nrm)} nrm + {len(anom_all)} anom | s2={s2_d['s2_shift_mean_px']}px",
        flush=True,
    )
    return {
        "pcb": tgt_pcb, "labels": labels, "img_paths": img_paths, "anchor_idx": anchor_idx,
        "ref_nrm": ref_nrm, "cal_nrm": cal_nrm, "test_idx": test_idx,
        "Q_norm": Q_norm, "med_np": med_np, "mad_np": mad_np,
        "d_ev": d_ev, "w_ev": w_ev, "test_dmaps": test_dmaps,
        "s1_stats": s1_stats, "s2_diag": s2_d,
    }


def main():
    t_all = time.time()
    print("=== UNIFIED SERVER RTX A5000 BENCHMARK: 12-Dir VisA->VisA + 4-Layout Lot-II->VisA ===", flush=True)

    visa_pkgs = {}
    for pcb in PCBS:
        visa_pkgs[pcb] = {}
        for f in range(5):
            with open(os.path.join(base.OUT_DIR, "weights", pcb, f"outer_fold{f}_fusion_pkg.json")) as fp:
                visa_pkgs[pcb][f] = json.load(fp)["tta_4x"]
    visa_rd_thrs = compute_visa_reshead_source_thresholds()
    assert all(len(visa_rd_thrs[p]) == 5 for p in PCBS), f"Missing VisA res_d thresholds: {visa_rd_thrs}"

    lot2_pkgs = {}
    for f in range(5):
        with open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json")) as fp:
            lot2_pkgs[f] = json.load(fp)
    lot2_extra_thrs = compute_lot2_extra_thresholds()
    print(f"  Verified VisA res_d thresholds (20/20) & Lot-II extra thresholds ({sum(len(v) for v in lot2_extra_thrs.values())}/10)", flush=True)

    visa_pairs = {}
    lot2_targets = {}
    regime_C_all = {}
    qual_store = {}

    for tgt in PCBS:
        tb = build_bundle_and_dino_maps(tgt)
        y_test = tb["labels"][tb["test_idx"]]

        oofs_t = np.load(os.path.join(base.OUT_DIR, f"visa_e2e_{tgt}_oofs.npz"))
        regime_C_all[tgt] = {}
        for mode in MODES:
            oof_k = MODE_TO_VISA_OOF.get(mode)
            if oof_k and oof_k in oofs_t:
                sc_test_c = oofs_t[oof_k][tb["test_idx"]]
                sc_cal_c = oofs_t[oof_k][tb["cal_nrm"]]
                ev_c = eval_scores(y_test, sc_cal_c, sc_test_c)
                lk1 = f"{oof_k}_lock1"
                if lk1 in oofs_t:
                    pred_lk = oofs_t[lk1][tb["test_idx"]] > 0.5
                    y_b = y_test > 0.5
                    ev_c["locked_1pct_exact"] = {
                        "tp": int((pred_lk & y_b).sum()),
                        "fp": int((pred_lk & (~y_b)).sum()),
                        "recall": round(100.0 * float((pred_lk & y_b).sum()) / int(y_b.sum()), 2),
                        "fpr": round(100.0 * float((pred_lk & (~y_b)).sum()) / int((~y_b).sum()), 2),
                    }
                regime_C_all[tgt][mode] = ev_c

        # Part A: VisA -> VisA (3 unseen VisA source layouts x 5 folds)
        for src in PCBS:
            if src == tgt:
                continue
            pkey = f"{src}_to_{tgt}"
            fold_metrics = {m: [] for m in MODES}
            ens_cal = {m: np.zeros(len(tb["cal_nrm"]), dtype=np.float64) for m in MODES}
            ens_test = {m: np.zeros(len(tb["test_idx"]), dtype=np.float64) for m in MODES}

            for f_src in range(5):
                recs = xfer.score_target_with_source_fold(src, f_src, tb)
                pkg = visa_pkgs[src][f_src]
                for mode in MODES:
                    if mode == "DINOv2L_Scalar":
                        sc_cal = recs["cal"]["d_t1"].astype(np.float64)
                        sc_test = recs["test"]["d_t1"].astype(np.float64)
                        t1_s = float(pkg["DINOv2L_Scalar"]["thr_1pct"])
                        t2_s = float(pkg["DINOv2L_Scalar"]["thr_2pct"])
                    elif mode == "ResHead_DINOv2L_Only":
                        sc_cal = recs["cal"]["res_d"].astype(np.float64)
                        sc_test = recs["test"]["res_d"].astype(np.float64)
                        t1_s = visa_rd_thrs[src][f_src]["thr_1pct"]
                        t2_s = visa_rd_thrs[src][f_src]["thr_2pct"]
                    else:
                        p = pkg[mode]
                        mu = np.array(p["mu"], dtype=np.float64)
                        sd = np.array(p["sd"], dtype=np.float64)
                        w = np.array(p["w"], dtype=np.float64)
                        b = float(p["b"])
                        X_cal = (base.make_features(recs["cal"], mode, "4x") - mu) / sd
                        X_test = (base.make_features(recs["test"], mode, "4x") - mu) / sd
                        sc_cal = base.sig(X_cal @ w + b)
                        sc_test = base.sig(X_test @ w + b)
                        t1_s = float(p["thr_1pct"])
                        t2_s = float(p["thr_2pct"])
                    fold_metrics[mode].append(eval_scores(y_test, sc_cal, sc_test, t1_s, t2_s))
                    ens_cal[mode] += sc_cal / 5.0
                    ens_test[mode] += sc_test / 5.0

            pair_out = {}
            for mode in MODES:
                fms = fold_metrics[mode]
                t1_ens = float(np.mean([
                    visa_pkgs[src][f][mode]["thr_1pct"] if mode != "ResHead_DINOv2L_Only" else visa_rd_thrs[src][f]["thr_1pct"]
                    for f in range(5)
                ]))
                t2_ens = float(np.mean([
                    visa_pkgs[src][f][mode]["thr_2pct"] if mode != "ResHead_DINOv2L_Only" else visa_rd_thrs[src][f]["thr_2pct"]
                    for f in range(5)
                ]))
                pair_out[mode] = {
                    "mean_ap": round(float(np.mean([x["ap"] for x in fms])), 2),
                    "std_ap": round(float(np.std([x["ap"] for x in fms])), 2),
                    "mean_roc": round(float(np.mean([x["roc"] for x in fms])), 2),
                    "regime_A1_mean_recall": round(float(np.mean([x["regime_A_1pct"]["recall"] for x in fms])), 2),
                    "regime_A1_mean_fpr": round(float(np.mean([x["regime_A_1pct"]["fpr"] for x in fms])), 2),
                    "regime_B1_mean_recall": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in fms])), 2),
                    "regime_B1_mean_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in fms])), 2),
                    "regime_B2_mean_recall": round(float(np.mean([x["regime_B_2pct"]["recall"] for x in fms])), 2),
                    "regime_B2_mean_fpr": round(float(np.mean([x["regime_B_2pct"]["fpr"] for x in fms])), 2),
                    "ensemble_5fold": eval_scores(y_test, ens_cal[mode], ens_test[mode], t1_ens, t2_ens),
                }
            visa_pairs[pkey] = pair_out
            print(
                f"  [VisA {pkey}] AP: DINO={pair_out['DINOv2L_Scalar']['mean_ap']:5.2f} | "
                f"ResD_Only={pair_out['ResHead_DINOv2L_Only']['mean_ap']:5.2f} (B1%={pair_out['ResHead_DINOv2L_Only']['regime_B1_mean_recall']:4.1f}%) | "
                f"B1={pair_out['Branch1']['mean_ap']:5.2f} | "
                f"LiteRes={pair_out['Lite_Residual']['mean_ap']:5.2f} (B1%={pair_out['Lite_Residual']['regime_B1_mean_recall']:4.1f}%, FPR={pair_out['Lite_Residual']['regime_B1_mean_fpr']:3.1f}%)",
                flush=True,
            )

        # Part B: Industrial Lot-II -> VisA (5 Lot-II outer folds on IDENTICAL target bundle!)
        l2_fold_metrics = {m: [] for m in MODES}
        l2_ens_cal = {m: np.zeros(len(tb["cal_nrm"]), dtype=np.float64) for m in MODES}
        l2_ens_test = {m: np.zeros(len(tb["test_idx"]), dtype=np.float64) for m in MODES}
        for f_src in range(5):
            recs = score_target_with_lot2_fold_exact(f_src, tb)
            for mode in MODES:
                if mode == "DINOv2L_Scalar":
                    sc_cal = recs["cal"]["d_t1"].astype(np.float64)
                    sc_test = recs["test"]["d_t1"].astype(np.float64)
                    src_thr = lot2_extra_thrs[f_src].get(mode)
                elif mode == "ResHead_DINOv2L_Only":
                    sc_cal = recs["cal"]["res_d"].astype(np.float64)
                    sc_test = recs["test"]["res_d"].astype(np.float64)
                    src_thr = lot2_extra_thrs[f_src].get(mode)
                else:
                    p = lot2_pkgs[f_src][MODE_TO_LOT2_KEY[mode]]
                    mu = np.array(p["mu"], dtype=np.float64)
                    sd = np.array(p["sd"], dtype=np.float64)
                    w = np.array(p["w"], dtype=np.float64)
                    b = float(p["b"])
                    X_cal = (l2mod.make_lot2_features(recs["cal"], mode) - mu) / sd
                    X_test = (l2mod.make_lot2_features(recs["test"], mode) - mu) / sd
                    sc_cal = base.sig(X_cal @ w + b)
                    sc_test = base.sig(X_test @ w + b)
                    src_thr = float(p["thr_165"])
                l2_fold_metrics[mode].append(eval_scores(y_test, sc_cal, sc_test, src_thr))
                l2_ens_cal[mode] += sc_cal / 5.0
                l2_ens_test[mode] += sc_test / 5.0

        l2_out = {}
        for mode in MODES:
            fms = l2_fold_metrics[mode]
            src_thrs = [lot2_pkgs[f][MODE_TO_LOT2_KEY[mode]]["thr_165"] for f in range(5)] if mode in MODE_TO_LOT2_KEY else (
                [lot2_extra_thrs[f][mode] for f in range(5)] if all(mode in lot2_extra_thrs[f] for f in range(5)) else None
            )
            ens_src_thr = float(np.mean(src_thrs)) if src_thrs else None
            l2_out[mode] = {
                "mean_ap": round(float(np.mean([x["ap"] for x in fms])), 2),
                "std_ap": round(float(np.std([x["ap"] for x in fms])), 2),
                "mean_roc": round(float(np.mean([x["roc"] for x in fms])), 2),
                "regime_A_mean_recall": round(float(np.mean([x["regime_A_1pct"]["recall"] for x in fms])), 2) if "regime_A_1pct" in fms[0] else None,
                "regime_A_mean_fpr": round(float(np.mean([x["regime_A_1pct"]["fpr"] for x in fms])), 2) if "regime_A_1pct" in fms[0] else None,
                "regime_B1_mean_recall": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in fms])), 2),
                "regime_B1_mean_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in fms])), 2),
                "regime_B2_mean_recall": round(float(np.mean([x["regime_B_2pct"]["recall"] for x in fms])), 2),
                "regime_B2_mean_fpr": round(float(np.mean([x["regime_B_2pct"]["fpr"] for x in fms])), 2),
                "ensemble_5fold": eval_scores(y_test, l2_ens_cal[mode], l2_ens_test[mode], ens_src_thr),
            }
        lot2_targets[tgt] = l2_out
        print(
            f"  [Lot-II -> {tgt}] AP: DINO={l2_out['DINOv2L_Scalar']['mean_ap']:5.2f} | "
            f"ResD_Only={l2_out['ResHead_DINOv2L_Only']['mean_ap']:5.2f} (Ens {l2_out['ResHead_DINOv2L_Only']['ensemble_5fold']['ap']:5.2f}, B1%={l2_out['ResHead_DINOv2L_Only']['ensemble_5fold']['regime_B_1pct']['recall']:4.1f}%) | "
            f"B1={l2_out['Branch1']['mean_ap']:5.2f} | "
            f"LiteRes={l2_out['Lite_Residual']['mean_ap']:5.2f} (Ens {l2_out['Lite_Residual']['ensemble_5fold']['ap']:5.2f}) | "
            f"LiteRes+FDSS={l2_out['Lite_Residual_FDSS']['mean_ap']:5.2f} (Ens {l2_out['Lite_Residual_FDSS']['ensemble_5fold']['ap']:5.2f})",
            flush=True,
        )

        # Save real qualitative VisA cases per PCB for Fig. 11
        b1_c = oofs_t["4x_Branch1_Nested"][tb["test_idx"]]
        lr_c = oofs_t["4x_Lite_Residual_Nested"][tb["test_idx"]]
        b1_thr = float(np.quantile(oofs_t["4x_Branch1_Nested"][tb["cal_nrm"]], 0.99))
        lr_thr = float(np.quantile(oofs_t["4x_Lite_Residual_Nested"][tb["cal_nrm"]], 0.99))
        dino_s = l2_ens_test["DINOv2L_Scalar"]
        dino_thr = float(np.quantile(l2_ens_cal["DINOv2L_Scalar"], 0.99))
        l2rd_s = l2_ens_test["ResHead_DINOv2L_Only"]
        l2rd_thr = float(np.quantile(l2_ens_cal["ResHead_DINOv2L_Only"], 0.99))

        def pick_case(mask_cond, score_rank):
            idxs = np.where(mask_cond)[0]
            if len(idxs) == 0:
                return None
            best_i = int(idxs[np.argmax(score_rank[idxs])])
            g_idx = int(tb["test_idx"][best_i])
            return {
                "local_i": best_i, "global_idx": g_idx, "rel_img": tb["img_paths"][g_idx], "y": int(y_test[best_i]),
                "rgb": np.clip(tb["Q_norm"][g_idx].transpose(1, 2, 0), 0, 1).astype(np.float32),
                "ref": np.clip(tb["med_np"].transpose(1, 2, 0), 0, 1).astype(np.float32),
                "dmap": tb["test_dmaps"][best_i].astype(np.float32),
                "b1": float(b1_c[best_i]), "b1_thr": b1_thr,
                "lr": float(lr_c[best_i]), "lr_thr": lr_thr,
                "dino": float(dino_s[best_i]), "dino_thr": dino_thr,
                "l2_resd": float(l2rd_s[best_i]), "l2_resd_thr": l2rd_thr,
            }

        picks = {
            "opt_miss_recovered": pick_case((y_test > 0.5) & (b1_c < b1_thr) & (lr_c >= lr_thr), lr_c - b1_c),
            "l2_resd_recovered":  pick_case((y_test > 0.5) & (dino_s < dino_thr) & (l2rd_s >= l2rd_thr), l2rd_s - dino_s),
            "opt_fp_eliminated":  pick_case((y_test < 0.5) & (b1_c >= b1_thr) & (lr_c < lr_thr), b1_c - lr_c),
            "shared_fn":          pick_case((y_test > 0.5) & (b1_c < b1_thr) & (lr_c < lr_thr), -lr_c),
        }
        for cname, item in picks.items():
            if item is not None:
                prefix = f"{tgt}__{cname}"
                qual_store[f"{prefix}__rgb"] = item["rgb"]
                qual_store[f"{prefix}__ref"] = item["ref"]
                qual_store[f"{prefix}__dmap"] = item["dmap"]
                qual_store[f"{prefix}__meta"] = np.array([json.dumps({k: v for k, v in item.items() if k not in ("rgb", "ref", "dmap")})])

        del tb
        torch.cuda.empty_cache(); gc.collect()

    visa_macro = {}
    for mode in MODES:
        ps = [visa_pairs[k][mode] for k in visa_pairs]
        c_vals = [regime_C_all[p][mode] for p in PCBS if mode in regime_C_all[p]]
        visa_macro[mode] = {
            "in_domain_C_ap": round(float(np.mean([x["ap"] for x in c_vals])), 2) if c_vals else None,
            "in_domain_C_lock1_recall": round(float(np.mean([x["locked_1pct_exact"]["recall"] for x in c_vals if "locked_1pct_exact" in x])), 2) if c_vals else None,
            "in_domain_C_lock1_fpr": round(float(np.mean([x["locked_1pct_exact"]["fpr"] for x in c_vals if "locked_1pct_exact" in x])), 2) if c_vals else None,
            "in_domain_C_B1_recall": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in c_vals])), 2) if c_vals else None,
            "in_domain_C_B1_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in c_vals])), 2) if c_vals else None,
            "xfer_mean_ap": round(float(np.mean([x["mean_ap"] for x in ps])), 2),
            "xfer_ens_ap": round(float(np.mean([x["ensemble_5fold"]["ap"] for x in ps])), 2),
            "xfer_ens_roc": round(float(np.mean([x["ensemble_5fold"]["roc"] for x in ps])), 2),
            "regime_A1_recall": round(float(np.mean([x["regime_A1_mean_recall"] for x in ps])), 2),
            "regime_A1_fpr": round(float(np.mean([x["regime_A1_mean_fpr"] for x in ps])), 2),
            "regime_B1_recall": round(float(np.mean([x["regime_B1_mean_recall"] for x in ps])), 2),
            "regime_B1_fpr": round(float(np.mean([x["regime_B1_mean_fpr"] for x in ps])), 2),
            "regime_B2_recall": round(float(np.mean([x["regime_B2_mean_recall"] for x in ps])), 2),
            "regime_B2_fpr": round(float(np.mean([x["regime_B2_mean_fpr"] for x in ps])), 2),
            "ens_B1_recall": round(float(np.mean([x["ensemble_5fold"]["regime_B_1pct"]["recall"] for x in ps])), 2),
            "ens_B1_fpr": round(float(np.mean([x["ensemble_5fold"]["regime_B_1pct"]["fpr"] for x in ps])), 2),
            "ens_B2_recall": round(float(np.mean([x["ensemble_5fold"]["regime_B_2pct"]["recall"] for x in ps])), 2),
            "ens_B2_fpr": round(float(np.mean([x["ensemble_5fold"]["regime_B_2pct"]["fpr"] for x in ps])), 2),
        }

    lot2_macro = {}
    for mode in MODES:
        ms = [lot2_targets[p][mode] for p in PCBS]
        lot2_macro[mode] = {
            "mean_ap": round(float(np.mean([x["mean_ap"] for x in ms])), 2),
            "mean_roc": round(float(np.mean([x["mean_roc"] for x in ms])), 2),
            "ens_ap": round(float(np.mean([x["ensemble_5fold"]["ap"] for x in ms])), 2),
            "ens_roc": round(float(np.mean([x["ensemble_5fold"]["roc"] for x in ms])), 2),
            "regime_A_recall": round(float(np.mean([x["regime_A_mean_recall"] for x in ms])), 2) if ms[0]["regime_A_mean_recall"] is not None else None,
            "regime_A_fpr": round(float(np.mean([x["regime_A_mean_fpr"] for x in ms])), 2) if ms[0]["regime_A_mean_fpr"] is not None else None,
            "regime_B1_recall": round(float(np.mean([x["regime_B1_mean_recall"] for x in ms])), 2),
            "regime_B1_fpr": round(float(np.mean([x["regime_B1_mean_fpr"] for x in ms])), 2),
            "regime_B2_recall": round(float(np.mean([x["regime_B2_mean_recall"] for x in ms])), 2),
            "regime_B2_fpr": round(float(np.mean([x["regime_B2_mean_fpr"] for x in ms])), 2),
            "ens_B1_recall": round(float(np.mean([x["ensemble_5fold"]["regime_B_1pct"]["recall"] for x in ms])), 2),
            "ens_B1_fpr": round(float(np.mean([x["ensemble_5fold"]["regime_B_1pct"]["fpr"] for x in ms])), 2),
            "ens_B2_recall": round(float(np.mean([x["ensemble_5fold"]["regime_B_2pct"]["recall"] for x in ms])), 2),
            "ens_B2_fpr": round(float(np.mean([x["ensemble_5fold"]["regime_B_2pct"]["fpr"] for x in ms])), 2),
        }

    visa_per_target = {}
    for tgt in PCBS:
        t_pairs = [visa_pairs[f"{s}_to_{tgt}"] for s in PCBS if s != tgt]
        visa_per_target[tgt] = {}
        for mode in MODES:
            visa_per_target[tgt][mode] = {
                "mean_ap": round(float(np.mean([x[mode]["mean_ap"] for x in t_pairs])), 2),
                "min_ap": round(float(np.min([x[mode]["mean_ap"] for x in t_pairs])), 2),
                "max_ap": round(float(np.max([x[mode]["mean_ap"] for x in t_pairs])), 2),
                "regime_A1_recall": round(float(np.mean([x[mode]["regime_A1_mean_recall"] for x in t_pairs])), 2),
                "regime_A1_fpr": round(float(np.mean([x[mode]["regime_A1_mean_fpr"] for x in t_pairs])), 2),
                "regime_B1_recall": round(float(np.mean([x[mode]["regime_B1_mean_recall"] for x in t_pairs])), 2),
                "min_B1_recall": round(float(np.min([x[mode]["regime_B1_mean_recall"] for x in t_pairs])), 2),
                "max_B1_recall": round(float(np.max([x[mode]["regime_B1_mean_recall"] for x in t_pairs])), 2),
                "regime_B1_fpr": round(float(np.mean([x[mode]["regime_B1_mean_fpr"] for x in t_pairs])), 2),
            }

    out = {
        "experiment": "Unified RTX A5000 Cross-Layout (12-Dir VisA->VisA) & Cross-Domain (4-Layout Industrial Lot-II->VisA) Frozen Transfer",
        "shared_target_bundles": True,
        "lot2_cnn_exact_sizes": "sod128=128x256, sod192=192x384, hr224=224x420, fdss=224x420 (strict=True)",
        "elapsed_sec": round(time.time() - t_all, 1),
        "visa_12pair_macro": visa_macro,
        "visa_per_target": visa_per_target,
        "visa_pairs": visa_pairs,
        "lot2_4pcb_macro": lot2_macro,
        "lot2_per_target": lot2_targets,
        "regime_C_indomain_visa": regime_C_all,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    np.savez_compressed(QUAL_NPZ, **qual_store)

    print("\n" + "=" * 96, flush=True)
    print(f"=== UNIFIED BENCHMARK DONE in {out['elapsed_sec']}s -> {OUT_JSON} (qual cases: {len(qual_store)//4}) ===", flush=True)
    print("=" * 96, flush=True)
    print("--- TABLE 8(a): 12-DIR VISA -> VISA CROSS-LAYOUT TRANSFER (IDENTICAL TARGET BUNDLES) ---")
    for m in MODES:
        v = visa_macro[m]
        print(f"  {m:20s}: AP={v['xfer_mean_ap']:5.2f} (Ens {v['xfer_ens_ap']:5.2f}) | A1%={v['regime_A1_recall']:5.2f}/{v['regime_A1_fpr']:5.2f} | B1%={v['regime_B1_recall']:5.2f} (Ens {v['ens_B1_recall']:5.2f}) / FPR {v['regime_B1_fpr']:4.2f} | B2%={v['regime_B2_recall']:5.2f}")
    print("--- TABLE 8(b): 4-LAYOUT INDUSTRIAL LOT-II -> VISA CROSS-DOMAIN TRANSFER (IDENTICAL TARGET BUNDLES) ---")
    for m in MODES:
        v = lot2_macro[m]
        a_s = f"{v['regime_A_recall']:5.2f}/{v['regime_A_fpr']:4.2f}" if v["regime_A_recall"] is not None else "   N/A    "
        print(f"  {m:20s}: AP={v['mean_ap']:5.2f} (Ens {v['ens_ap']:5.2f}, ROC {v['ens_roc']:5.2f}) | A={a_s} | B1%={v['regime_B1_recall']:5.2f} (Ens {v['ens_B1_recall']:5.2f}) / FPR {v['regime_B1_fpr']:4.2f} | B2%={v['regime_B2_recall']:5.2f}")


if __name__ == "__main__":
    main()
