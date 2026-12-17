# -*- coding: utf-8 -*-
"""
P2 Reviewer Controls Suite on RTX A5000 (<1.5 GiB peak VRAM):
  Part 1 (P2-B): Finite-Sample Rank-Corrected Calibration vs. Empirical Linear Quantile
                 across N_cal in {50, 100, 200, 300} x 100 splits on Lot-II->VisA (d_t3, ResHead_DINOv2L, Lite_Residual).
  Part 2 (P2-A): Capacity-Matched & Zero-Padded Cross-Domain Q+S vs. Q+D+S Ablation
                 (5 outer Lot-II folds x 3 MLP seeds, 5.0x HARD_NEG weighting) on VisA pcb1-pcb4.
  Part 3 (P2-C): Multi-Anchor Stage-1 Geometric Sensitivity Audit on VisA pcb1-pcb4
                 (3 disjoint normal Stage-1 anchors per layout, full Stage-1 ORB+RANSAC + Stage-2 + DINOv2-L + frozen Lot-II ResHead_DINOv2L).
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

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from scipy.stats import beta as beta_dist
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression

VISA_DIR     = os.environ["VISA_DIR"]
VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
LOT2_WT_DIR  = os.environ["LOT2_WT_DIR"]
LOT2_ROOT    = os.environ["LOT2_ROOT"]
RAW_DIR      = os.environ["LOT2_RAW_DIR"]
V7_TOOL      = os.environ["V7_TOOL_DIR"]
NPZ_META     = os.environ["LOT2_META_NPZ"]
OUT_JSON     = os.path.join(VISA_E2E_OUT, "p2_final_controls_a5000.json")

for p in (VISA_E2E_OUT, LOT2_ROOT, V7_TOOL):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
import exp_lot2_to_visa_transfer as l2mod
import exp_p0_p1_exact_unification_a5000 as p01
from infer_ro_back_v7 import BoardAligner, imread_unicode, grad_mag_f32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]

# Ensure imported heavy backbones stay on CPU unless explicitly moved
for attr in ("DINO_MODEL", "WRN_MODEL"):
    if hasattr(base, attr) and getattr(base, attr) is not None:
        try:
            getattr(base, attr).cpu()
        except Exception:
            pass
torch.cuda.empty_cache()


# ==============================================================================
# PART 1 (P2-B): Finite-Sample Rank-Corrected Calibration vs. Empirical Quantile
# ==============================================================================
@torch.no_grad()
def extract_wrn_only(Q_norm, active_indices):
    N = Q_norm.shape[0]
    feats_w = torch.zeros((N, 512, 32, 32), dtype=torch.float16)
    Q_act_w = Q_norm[active_indices]
    base.WRN_MODEL.to(device)
    out_w = []
    for i in range(0, len(Q_act_w), 16):
        x = (torch.from_numpy(Q_act_w[i:i + 16]).to(device) - base.IM_MEAN) / base.IM_STD
        with torch.amp.autocast("cuda"):
            o = base.WRN_MODEL(x)[0].float()
        out_w.append(F.normalize(o, dim=1).half().cpu())
    base.WRN_MODEL.cpu()
    cat_w = torch.cat(out_w, dim=0)
    for k, bi in enumerate(active_indices):
        feats_w[bi] = cat_w[k]
    del out_w, cat_w
    torch.cuda.empty_cache()
    return feats_w


def conformal_rank_threshold(sc_cal, alpha=0.01):
    """Finite-sample rank-corrected (split-conformal) threshold:
    k = ceil((1 - alpha) * (N + 1))-th order statistic (1-indexed), capped at N (max) when k > N.
    Under continuous exchangeable scores, E[FPR] = (N + 1 - k)/(N + 1) <= alpha."""
    n = len(sc_cal)
    s_sorted = np.sort(sc_cal)
    k = int(math.ceil((1.0 - alpha) * (n + 1)))
    if k > n:
        return float(s_sorted[-1]), n
    return float(s_sorted[k - 1]), k


def conservative_ucb_threshold(sc_cal, alpha=0.01, delta=0.10):
    """Conservative finite-sample rank rule: smallest k in {1..N} such that
    P(Beta(N+1-k, k) > alpha) <= delta (controls P(FPR > alpha) <= delta under exchangeability),
    capped at k = N (calibration maximum) when even the maximum cannot satisfy delta."""
    n = len(sc_cal)
    s_sorted = np.sort(sc_cal)
    chosen_k = n
    for k in range(1, n + 1):
        # Exceedance probability of future draw > X_(k) follows Beta(n + 1 - k, k)
        p_exceed = float(1.0 - beta_dist.cdf(alpha, n + 1 - k, k))
        if p_exceed <= delta:
            chosen_k = k
            break
    return float(s_sorted[chosen_k - 1]), chosen_k


def eval_calibration_rules(sc_nrm_pool, sc_anom, n_cal_list=(50, 100, 200, 300), n_trials=100, seed=42):
    rng = np.random.default_rng(seed)
    N_nrm = len(sc_nrm_pool)
    out = {}
    for nc in n_cal_list:
        perms = [rng.permutation(N_nrm) for _ in range(n_trials)]
        res_nc = {}
        for rule in ("empirical_linear", "rank_conformal", "rank_conservative_d10"):
            recs, fprs, excs = [], [], []
            k_used = None
            for perm in perms:
                cal = sc_nrm_pool[perm[:nc]]
                tst = sc_nrm_pool[perm[nc:]]
                if rule == "empirical_linear":
                    thr = float(np.quantile(cal, 0.99))
                elif rule == "rank_conformal":
                    thr, k_used = conformal_rank_threshold(cal, alpha=0.01)
                else:
                    thr, k_used = conservative_ucb_threshold(cal, alpha=0.01, delta=0.10)
                rec = 100.0 * float((sc_anom >= thr).mean())
                fpr = 100.0 * float((tst >= thr).mean())
                recs.append(rec); fprs.append(fpr); excs.append(100.0 if fpr > 1.0 else 0.0)
            res_nc[rule] = {
                "k_order_stat": k_used,
                "rec_mean": round(float(np.mean(recs)), 2),
                "rec_sd": round(float(np.std(recs)), 2),
                "fpr_mean": round(float(np.mean(fprs)), 2),
                "fpr_sd": round(float(np.std(fprs)), 2),
                "exceed_1pct_rate": round(float(np.mean(excs)), 2),
            }
        out[str(nc)] = res_nc
    return out


def run_part1_rank_calibration():
    t0 = time.time()
    print("\n=== PART 1 (P2-B): Rank-Corrected vs. Empirical Linear Calibration ===", flush=True)
    respacks = np.load(os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz"), allow_pickle=True)
    lot2_pkgs = {}
    for f in range(5):
        with open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json")) as fp:
            lot2_pkgs[f] = json.load(fp)

    modes = ["DINOv2L_Scalar_t3", "ResHead_DINOv2L_Only", "Lite_Residual"]
    per_pcb_scores = {m: {} for m in modes}

    for tgt in PCBS:
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(tgt)
        nrm_all = np.where(labels < 0.5)[0]
        anom_all = np.where(labels > 0.5)[0]
        rem_nrm = nrm_all[1:].copy()
        rng = np.random.default_rng(42)
        rng.shuffle(rem_nrm)
        ref_nrm = np.sort(rem_nrm[:400])
        cal_nrm = np.sort(rem_nrm[400:600])
        test_nrm = np.sort(rem_nrm[600:])
        test_idx = np.sort(np.concatenate([test_nrm, anom_all]))
        active_all = np.sort(np.concatenate([ref_nrm, cal_nrm, test_idx]))

        tr_mask = np.zeros(len(labels), dtype=bool)
        tr_mask[ref_nrm] = True
        Q_norm, _, med_np, mad_np, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_all)
        feats_w = extract_wrn_only(Q_norm, active_all)
        _, wrn_ev = base.compute_boundary_masked_residuals(
            feats_w, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2
        )
        del feats_w; gc.collect()

        y_test = respacks[f"{tgt}_y_test"].astype(np.float32)
        nrm_m = (y_test < 0.5)
        anm_m = (y_test > 0.5)

        cal_dt3, tst_dt3 = respacks[f"{tgt}_cal_t3"], respacks[f"{tgt}_test_t3"]
        per_pcb_scores["DINOv2L_Scalar_t3"][tgt] = (np.concatenate([cal_dt3, tst_dt3[nrm_m]]), tst_dt3[anm_m])

        cal_rd_folds, tst_rd_folds = [], []
        cal_lr_folds, tst_lr_folds = [], []
        med_t = torch.from_numpy(med_np[None]).to(device)
        mad_t = torch.from_numpy(mad_np[None]).to(device)
        cal_d_pack = {"qs": respacks[f"{tgt}_cal_qs"], "ds": respacks[f"{tgt}_cal_ds"], "st": respacks[f"{tgt}_cal_st"]}
        tst_d_pack = {"qs": respacks[f"{tgt}_test_qs"], "ds": respacks[f"{tgt}_test_ds"], "st": respacks[f"{tgt}_test_st"]}

        for f in range(5):
            # Exact Lot-II ResHead_DINOv2L & WRN50-2
            rd_path = os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt")
            rw_path = os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_wrn50.pt")
            sc_rd_c = xfer.predict_reshead_from_ckpt(rd_path, cal_d_pack)
            sc_rd_t = xfer.predict_reshead_from_ckpt(rd_path, tst_d_pack)
            sc_rw_c = xfer.predict_reshead_from_ckpt(rw_path, wrn_ev["cal"])
            sc_rw_t = xfer.predict_reshead_from_ckpt(rw_path, wrn_ev["test"])
            cal_rd_folds.append(sc_rd_c); tst_rd_folds.append(sc_rd_t)

            # Exact Lot-II optical CNNs (matching exp_unified_cross_transfer_a5000.py: 128x256, 192x384, 224x420)
            recs_c, recs_t = {"res_d": sc_rd_c, "res_w": sc_rw_c}, {"res_d": sc_rd_t, "res_w": sc_rw_t}
            for nm, H, W, is17, key in [("sod128", 128, 256, False, "s128_4x"), ("sod192", 192, 384, False, "s192_4x"), ("hr224", 224, 420, True, "hr22_4x")]:
                ck = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_{nm}.pt"), map_location="cpu", weights_only=False)
                sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
                m_cnn = (l2mod.FullResCenterNetFPNV7() if is17 else l2mod.RefDiffNetV6DualClass(width=1.25)).to(device)
                m_cnn.load_state_dict(sd, strict=True)
                recs_c[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, cal_nrm, med_t, mad_t, H, W, is17)
                recs_t[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, test_idx, med_t, mad_t, H, W, is17)
                del m_cnn
            p_f = lot2_pkgs[f]["4x_Lite_Residual_Nested"]
            mu, sd_v, w, b = np.array(p_f["mu"]), np.array(p_f["sd"]), np.array(p_f["w"]), float(p_f["b"])
            Xc = (np.stack([base.lg(recs_c[k]) for k in ("s128_4x", "s192_4x", "hr22_4x", "res_d", "res_w")], axis=1) - mu) / sd_v
            Xt = (np.stack([base.lg(recs_t[k]) for k in ("s128_4x", "s192_4x", "hr22_4x", "res_d", "res_w")], axis=1) - mu) / sd_v
            cal_lr_folds.append(base.sig(Xc @ w + b))
            tst_lr_folds.append(base.sig(Xt @ w + b))

        ens_rd_c, ens_rd_t = np.mean(cal_rd_folds, axis=0), np.mean(tst_rd_folds, axis=0)
        ens_lr_c, ens_lr_t = np.mean(cal_lr_folds, axis=0), np.mean(tst_lr_folds, axis=0)
        ap_t3 = 100.0 * float(average_precision_score(y_test, tst_dt3))
        ap_rd = 100.0 * float(average_precision_score(y_test, ens_rd_t))
        ap_lr = 100.0 * float(average_precision_score(y_test, ens_lr_t))
        print(f"  [P2-B Parity {tgt}] Ens AP: d_t3={ap_t3:.2f} | ResHead_D={ap_rd:.2f} | Lite_Res={ap_lr:.2f}", flush=True)
        per_pcb_scores["ResHead_DINOv2L_Only"][tgt] = (np.concatenate([ens_rd_c, ens_rd_t[nrm_m]]), ens_rd_t[anm_m])
        per_pcb_scores["Lite_Residual"][tgt] = (np.concatenate([ens_lr_c, ens_lr_t[nrm_m]]), ens_lr_t[anm_m])
        del Q_norm, s1_336, wrn_ev; torch.cuda.empty_cache(); gc.collect()

    detail = {m: {} for m in modes}
    macro = {m: {} for m in modes}
    for m in modes:
        for tgt in PCBS:
            sc_nrm, sc_anm = per_pcb_scores[m][tgt]
            detail[m][tgt] = eval_calibration_rules(sc_nrm, sc_anm)
        for nc in ("50", "100", "200", "300"):
            macro[m][nc] = {}
            for rule in ("empirical_linear", "rank_conformal", "rank_conservative_d10"):
                vals = [detail[m][tgt][nc][rule] for tgt in PCBS]
                macro[m][nc][rule] = {
                    "k_order_stat": vals[0]["k_order_stat"],
                    "rec_mean": round(float(np.mean([v["rec_mean"] for v in vals])), 2),
                    "rec_sd": round(float(np.mean([v["rec_sd"] for v in vals])), 2),
                    "fpr_mean": round(float(np.mean([v["fpr_mean"] for v in vals])), 2),
                    "fpr_sd": round(float(np.mean([v["fpr_sd"] for v in vals])), 2),
                    "exceed_1pct_rate": round(float(np.mean([v["exceed_1pct_rate"] for v in vals])), 2),
                }
        print(f"  [P2-B {m}] N=200: emp={macro[m]['200']['empirical_linear']} | conf={macro[m]['200']['rank_conformal']} | cons={macro[m]['200']['rank_conservative_d10']}", flush=True)
        print(f"  [P2-B {m}] N=300: emp={macro[m]['300']['empirical_linear']} | conf={macro[m]['300']['rank_conformal']} | cons={macro[m]['300']['rank_conservative_d10']}", flush=True)

    return {"elapsed_sec": round(time.time() - t0, 1), "macro": macro, "detail": detail}


# ==============================================================================
# PART 2 (P2-A): Capacity-Matched & Zero-Padded Cross-Domain Q+S vs Q+D+S
# ==============================================================================
class ConfigurableResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t, h_e=192):
        super().__init__()
        self.ep = nn.Sequential(
            nn.Dropout(0.50), nn.Linear(d_e, h_e), nn.LayerNorm(h_e), nn.GELU(), nn.Dropout(0.35)
        )
        self.tp = nn.Sequential(
            nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20)
        )
        self.hd = nn.Sequential(
            nn.Linear(h_e + 32, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1)
        )

    def forward(self, xe, xt):
        return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)


CAP_CONFIGS = [
    ("QS_base",               "QS",  192, False),  # 211,649 MLP params
    ("QS_wide_matched",       "QS",  368, False),  # 408,241 MLP params (matches QDS_base 408,257)
    ("QS_zeropad_2048",       "QS",  192, True),   # 408,257 MLP params (bit-identical arch to QDS_base!)
    ("QDS_base",              "QDS", 192, False),  # 408,257 MLP params
    ("QDS_bottleneck_matched","QDS", 99,  False),  # 211,688 MLP params (matches QS_base 211,649)
]


def build_cap_arrays(qs, ds, st, feat_mode, zero_pad):
    qs_n = normalize(qs.astype(np.float32), axis=1)
    ds_n = normalize(ds.astype(np.float32), axis=1)
    st_f = st.astype(np.float32)
    if feat_mode == "QS":
        xe = np.hstack([qs_n, np.zeros_like(ds_n)]) if zero_pad else qs_n
    else:
        xe = np.hstack([qs_n, ds_n])
    return xe, st_f


def fit_cap_head(qs_tr, ds_tr, st_tr, y_tr, hn_tr, feat_mode, h_e, zero_pad):
    Xe_tr, Xt_tr_raw = build_cap_arrays(qs_tr, ds_tr, st_tr, feat_mode, zero_pad)
    d_e, d_t = Xe_tr.shape[1], Xt_tr_raw.shape[1]
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5.0, 5.0).astype(np.float32)
    X_lin = np.hstack([Xe_tr, Xt_tr * 0.18])
    sw = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr).astype(np.float32)
    lr_m = LogisticRegression(C=0.6, max_iter=1000).fit(X_lin, y_tr, sample_weight=sw)

    xe_t = torch.from_numpy(Xe_tr).to(device)
    xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw).to(device)

    mlps = []
    n_params = 0
    for sd in (101, 202, 303):
        base.set_seed(sd)
        m = ConfigurableResHeadMLP(d_e, d_t, h_e=h_e).to(device)
        n_params = sum(p.numel() for p in m.parameters())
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
    return {"feat_mode": feat_mode, "d_e": d_e, "d_t": d_t, "h_e": h_e, "zero_pad": zero_pad,
            "mlp_params": int(n_params), "sc": sc, "lr": lr_m, "mlps": mlps}


def predict_cap_head(pkg, qs, ds, st):
    Xe, Xt_raw = build_cap_arrays(qs, ds, st, pkg["feat_mode"], pkg["zero_pad"])
    Xt = np.clip(pkg["sc"].transform(Xt_raw), -5.0, 5.0).astype(np.float32)
    X_lin = np.hstack([Xe, Xt * 0.18])
    p_lr = pkg["lr"].predict_proba(X_lin)[:, 1]
    xe_t = torch.from_numpy(Xe).to(device)
    xt_t = torch.from_numpy(Xt).to(device)
    p_mlp = np.zeros(len(qs), dtype=np.float64)
    with torch.no_grad():
        for sd_m in pkg["mlps"]:
            m = ConfigurableResHeadMLP(pkg["d_e"], pkg["d_t"], h_e=pkg["h_e"]).to(device)
            m.load_state_dict(sd_m, strict=True); m.eval()
            p_mlp += torch.sigmoid(m(xe_t, xt_t)).cpu().numpy() / len(pkg["mlps"])
            del m
    return 0.45 * p_lr + 0.55 * p_mlp


def run_part2_capacity_matched_qds():
    t0 = time.time()
    print("\n=== PART 2 (P2-A): Capacity-Matched & Zero-Padded Q+S vs Q+D+S Ablation ===", flush=True)
    respacks = np.load(os.path.join(VISA_E2E_OUT, "cache", "visa_p0_respacks.npz"), allow_pickle=True)
    meta = np.load(NPZ_META, allow_pickle=True)
    Y_any = meta["Y_any"].astype(np.float32)
    HN = meta["HARD_NEG"].astype(np.float32)
    valid_bnums = meta["valid_bnums"]
    N, R = Y_any.shape
    F_b = np.array([int(b) % 5 for b in valid_bnums], dtype=np.int64)

    png_map = {}
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
        m = re.search(r"-(\d+)-BACK", os.path.basename(p))
        if m: png_map[int(m.group(1))] = p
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
    print(f"  [P2-A] Lot-II Stage-1 aligned {N} boards in {time.time()-t0:.1f}s", flush=True)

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

    @torch.no_grad()
    def compute_lot2_train_residuals(feats_5d, tr_b_mask, r=2):
        _, _, C, H, W = feats_5d.shape
        HW = H * W
        tr_b = np.where(tr_b_mask)[0].tolist()
        shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        idx_all = torch.arange(HW, device=device)
        yy_all, xx_all = idx_all // W, idx_all % W

        def pool_self(q_vchw, ref_vchw, dist_vhw):
            V = q_vchw.shape[0]
            inner = dist_vhw[:, 1:-1, 1:-1].reshape(V, -1)
            s_sorted, _ = torch.sort(inner, dim=1)
            q95_idx = int(0.95 * (inner.shape[1] - 1))
            stats = torch.stack([
                s_sorted[:, -1], s_sorted[:, -3:].mean(dim=1),
                s_sorted[:, -5:].mean(dim=1), s_sorted[:, -10:].mean(dim=1),
                inner.mean(dim=1), inner.std(dim=1),
                s_sorted[:, q95_idx], s_sorted[:, -1] - inner.mean(dim=1),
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
                qv = q_vchw[vi, :, y1:y2, x1:x2].float()
                rv = ref_vchw[vi, :, y1:y2, x1:x2].float()
                q_self[vi] = (qv * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
                d_self[vi] = ((qv - rv) * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy()

        n_tr = len(tr_b)
        tr_qs = np.zeros((n_tr, R, C), dtype=np.float16)
        tr_ds = np.zeros((n_tr, R, C), dtype=np.float16)
        tr_st = np.zeros((n_tr, R, 8), dtype=np.float32)
        for sl in range(R):
            tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
            M = len(tr_nrm_sl)
            b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
            r_gpu = feats_5d[tr_nrm_sl, sl].to(device)
            r_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous()
            q_gpu = feats_5d[tr_b, sl].to(device)
            V = len(tr_b)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            sm = torch.zeros((V, M), dtype=torch.bool, device=device)
            for vi, b in enumerate(tr_b):
                if b in b2m: sm[vi, b2m[b]] = True
            self_mask = sm.unsqueeze(0) if sm.any() else None

            best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            best_m = torch.zeros((HW, V), device=device, dtype=torch.long)
            best_p = torch.zeros((HW, V), device=device, dtype=torch.long)
            r_hw = r_gpu.permute(2, 3, 0, 1).reshape(HW, M, C).contiguous()
            for dy, dx in shifts:
                ny, nx = yy_all + dy, xx_all + dx
                valid = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                vi_all = torch.where(valid)[0]
                if len(vi_all) == 0: continue
                for c0 in range(0, len(vi_all), 256):
                    vi_idx = vi_all[c0:c0 + 256]
                    tp_idx = ny[vi_idx] * W + nx[vi_idx]
                    rv = r_hw[tp_idx]
                    sim = torch.bmm(qf[vi_idx], rv.transpose(1, 2))
                    if self_mask is not None:
                        sim = sim.masked_fill(self_mask, -2.0)
                    k_loc = min(3, M)
                    top_loc, idx_loc = torch.topk(sim, k=k_loc, dim=-1)
                    if k_loc < 3:
                        pad = torch.full((len(vi_idx), V, 3 - k_loc), -2.0, device=device, dtype=sim.dtype)
                        top_loc = torch.cat([top_loc, pad], dim=-1)
                    comb = torch.cat([best_top3[vi_idx], top_loc], dim=-1)
                    best_top3[vi_idx] = torch.topk(comb, k=3, dim=-1).values
                    loc_max, loc_arg = top_loc[:, :, 0], idx_loc[:, :, 0]
                    better = loc_max > best_sim[vi_idx]
                    best_sim[vi_idx] = torch.where(better, loc_max, best_sim[vi_idx])
                    best_m[vi_idx] = torch.where(better, loc_arg, best_m[vi_idx])
                    best_p[vi_idx] = torch.where(better, tp_idx.unsqueeze(1).expand(-1, V), best_p[vi_idx])
                    del rv, sim, top_loc, idx_loc, comb
            del r_hw
            dist_vhw = (1.0 - best_top3.float().mean(dim=-1)).transpose(0, 1).view(V, H, W)
            flat_idx = best_m.transpose(0, 1) * HW + best_p.transpose(0, 1)
            ref_vchw = r_flat[flat_idx].permute(0, 2, 1).view(V, C, H, W)
            qs, ds, st = pool_self(q_gpu, ref_vchw, dist_vhw)
            tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st
            del r_gpu, r_flat, q_gpu, qf, best_sim, best_top3, best_m, best_p, dist_vhw, ref_vchw
            torch.cuda.empty_cache()
        return tr_qs.reshape(-1, C), tr_ds.reshape(-1, C), tr_st.reshape(-1, 8)

    scores_cal  = {nm: {pcb: [] for pcb in PCBS} for nm, _, _, _ in CAP_CONFIGS}
    scores_test = {nm: {pcb: [] for pcb in PCBS} for nm, _, _, _ in CAP_CONFIGS}
    param_counts = {}

    for f_out in range(5):
        tf = time.time()
        tr_b_mask = (F_b != f_out)
        active_b = np.where(tr_b_mask)[0].tolist()
        Q_norm = build_q_norm(tr_b_mask, active_b)
        feats_d = extract_lot2_dino(Q_norm, active_b)
        qs_tr, ds_tr, st_tr = compute_lot2_train_residuals(feats_d, tr_b_mask, r=2)
        y_tr = Y_any[tr_b_mask].reshape(-1)
        hn_tr = HN[tr_b_mask].reshape(-1)
        del Q_norm, feats_d; torch.cuda.empty_cache()

        for nm, fm, h_e, zpad in CAP_CONFIGS:
            pkg = fit_cap_head(qs_tr, ds_tr, st_tr, y_tr, hn_tr, fm, h_e, zpad)
            param_counts[nm] = pkg["mlp_params"]
            for pcb in PCBS:
                scores_cal[nm][pcb].append(predict_cap_head(pkg, respacks[f"{pcb}_cal_qs"], respacks[f"{pcb}_cal_ds"], respacks[f"{pcb}_cal_st"]))
                scores_test[nm][pcb].append(predict_cap_head(pkg, respacks[f"{pcb}_test_qs"], respacks[f"{pcb}_test_ds"], respacks[f"{pcb}_test_st"]))
            del pkg
        print(f"  [P2-A Outer Fold {f_out}] finished 5 capacity-matched configs in {time.time()-tf:.1f}s", flush=True)

    del dino_m, crops_coarse, padded_all; torch.cuda.empty_cache(); gc.collect()

    per_target, macro = {}, {}
    for nm, _, _, _ in CAP_CONFIGS:
        ml = []
        for pcb in PCBS:
            yt = respacks[f"{pcb}_y_test"].astype(np.float32)
            fe = [p01.eval_scores_full(yt, scores_cal[nm][pcb][f], scores_test[nm][pcb][f]) for f in range(5)]
            ens_ev = p01.eval_scores_full(yt, np.mean(scores_cal[nm][pcb], axis=0), np.mean(scores_test[nm][pcb], axis=0))
            ent = {
                "mean_ap": round(float(np.mean([e["ap"] for e in fe])), 2),
                "ens_ap": ens_ev["ap"],
                "B1_ens_rec": ens_ev["B1_rec"],
                "B1_ens_fpr": ens_ev["B1_fpr"],
                "R_fpr05_ens": ens_ev["R_fpr05"],
                "R_fpr10_ens": ens_ev["R_fpr10"],
                "R_fpr20_ens": ens_ev["R_fpr20"],
            }
            per_target.setdefault(pcb, {})[nm] = ent
            ml.append(ent)
        macro[nm] = {
            "mlp_params": param_counts[nm],
            **{k: round(float(np.mean([x[k] for x in ml])), 2)
               for k in ("mean_ap", "ens_ap", "B1_ens_rec", "B1_ens_fpr", "R_fpr05_ens", "R_fpr10_ens", "R_fpr20_ens")}
        }
        p_aps = " / ".join(f"{per_target[p][nm]['ens_ap']:5.2f}" for p in PCBS)
        print(f"  [P2-A {nm:22s}] params={param_counts[nm]:7d} | pcb1-4=[{p_aps}] | Macro Ens={macro[nm]['ens_ap']:5.2f} | B1={macro[nm]['B1_ens_rec']:5.2f}({macro[nm]['B1_ens_fpr']:4.2f}%) | R@1%={macro[nm]['R_fpr10_ens']:5.2f}", flush=True)

    pairwise = {}
    for cname, m1, m2 in [
        ("QS_zeropad_vs_QDS_base",        "QS_zeropad_2048",        "QDS_base"),
        ("QS_wide_vs_QDS_base",           "QS_wide_matched",        "QDS_base"),
        ("QDS_bottleneck_vs_QS_base",     "QDS_bottleneck_matched", "QS_base"),
    ]:
        pairwise[cname] = {}
        for pcb in PCBS:
            yt = respacks[f"{pcb}_y_test"].astype(np.float32)
            pairwise[cname][pcb] = p01.paired_bootstrap_ap(
                yt, np.mean(scores_test[m1][pcb], axis=0), np.mean(scores_test[m2][pcb], axis=0)
            )
    return {"elapsed_sec": round(time.time() - t0, 1), "macro": macro, "per_target": per_target, "pairwise_ens": pairwise}


# ==============================================================================
# PART 3 (P2-C): Multi-Anchor Stage-1 Geometric Sensitivity on VisA pcb1-pcb4
# ==============================================================================
def stage1_align_with_custom_anchor(img_paths, labels, anchor_idx):
    N = len(img_paths)
    anchor_bgr = base.imread_unicode(img_paths[anchor_idx])
    H0, W0 = anchor_bgr.shape[:2]
    orb0 = cv2.ORB_create(nfeatures=4000)
    anc_half = cv2.cvtColor(cv2.resize(anchor_bgr, (W0 // 2, H0 // 2)), cv2.COLOR_BGR2GRAY)
    kp_r, des_r = orb0.detectAndCompute(anc_half, None)

    s1_336 = np.zeros((N, base.H_D, base.W_D, 3), dtype=np.uint8)
    accepted = np.zeros(N, dtype=bool)
    rot180 = np.zeros(N, dtype=bool)

    def _one(i):
        im = base.imread_unicode(img_paths[i])
        r336 = cv2.resize(im, (base.W_D, base.H_D), interpolation=cv2.INTER_AREA)
        if i == anchor_idx:
            return i, r336, True, False
        orb = cv2.ORB_create(nfeatures=4000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        h, w = im.shape[:2]
        g = cv2.cvtColor(cv2.resize(im, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(g, None)
        if des is None or len(kp) < 20:
            return i, r336, False, False
        ms = sorted(bf.match(des, des_r), key=lambda x: x.distance)[:450]
        if len(ms) < 15:
            return i, r336, False, False
        pts_q = np.float32([kp[m.queryIdx].pt for m in ms]) * 2.0
        pts_r = np.float32([kp_r[m.trainIdx].pt for m in ms]) * 2.0
        M, inl = cv2.estimateAffinePartial2D(pts_q, pts_r, method=cv2.RANSAC, ransacReprojThreshold=6.0, maxIters=3000)
        n_inl = int(inl.sum()) if inl is not None else 0
        if M is None or n_inl < 20:
            return i, r336, False, False
        sc = float(math.hypot(M[0, 0], M[0, 1]))
        ang = abs(math.degrees(math.atan2(M[1, 0], M[0, 0])))
        if not (0.94 <= sc <= 1.06):
            return i, r336, False, False
        warped = cv2.warpAffine(im, M, (W0, H0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return i, cv2.resize(warped, (base.W_D, base.H_D), interpolation=cv2.INTER_AREA), True, (ang > 150.0)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, im336, acc, is180 in ex.map(_one, range(N)):
            s1_336[i] = im336; accepted[i] = acc; rot180[i] = is180
    return s1_336, round(100.0 * float(accepted.mean()), 2), int(rot180.sum())


@torch.no_grad()
def extract_visa_dino_lowvram(Q_336, active_indices):
    N = Q_336.shape[0]
    feats_d = torch.zeros((N, 1024, 24, 24), dtype=torch.float16)
    Q_act = Q_336[active_indices]
    base.DINO_MODEL.to(device)
    out_d = []
    for i in range(0, len(Q_act), 4):
        x = (torch.from_numpy(Q_act[i:i + 4]).to(device) - base.IM_MEAN) / base.IM_STD
        with torch.amp.autocast("cuda"):
            outs = base.DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
        out_d.append(fc)
    base.DINO_MODEL.cpu(); torch.cuda.empty_cache()
    cat_d = torch.cat(out_d, dim=0)
    for k, bi in enumerate(active_indices):
        feats_d[bi] = cat_d[k]
    del out_d, cat_d
    return feats_d


def run_part3_multi_anchor_sensitivity():
    t0 = time.time()
    print("\n=== PART 3 (P2-C): Multi-Anchor Stage-1 Geometric Sensitivity on VisA pcb1-pcb4 ===", flush=True)
    lot2_rd_paths = [
        os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt")
        for f in range(5)
    ]
    anchor_pos_list = [0, 100, 250]  # 3 disjoint normal images per layout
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
        nrm_all = np.where(labels < 0.5)[0]
        anom_all = np.where(labels > 0.5)[0]

        cand_anchors = [int(nrm_all[p]) for p in anchor_pos_list]
        cand_set = set(cand_anchors)
        rem_nrm = np.array([idx for idx in nrm_all if idx not in cand_set], dtype=np.int64)
        rng = np.random.default_rng(42)
        rng.shuffle(rem_nrm)
        ref_nrm = np.sort(rem_nrm[:400])
        cal_nrm = np.sort(rem_nrm[400:600])
        test_nrm = np.sort(rem_nrm[600:])
        test_idx = np.sort(np.concatenate([test_nrm, anom_all]))
        active_all = np.sort(np.concatenate([ref_nrm, cal_nrm, test_idx]))
        tr_mask = np.zeros(len(labels), dtype=bool); tr_mask[ref_nrm] = True
        y_test = labels[test_idx]

        anc_runs = []
        for pos_i, anc_idx in zip(anchor_pos_list, cand_anchors):
            ta = time.time()
            s1_336, acc_pct, n180 = stage1_align_with_custom_anchor(img_paths, labels, anc_idx)
            _, Q_336, _, _, s2_diag = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_all)
            del s1_336; gc.collect()
            feats_d = extract_visa_dino_lowvram(Q_336, active_all)
            del Q_336; gc.collect()
            _, d_ev = base.compute_boundary_masked_residuals(
                feats_d, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2
            )
            del feats_d; torch.cuda.empty_cache(); gc.collect()

            cal_t3, tst_t3 = d_ev["cal"]["t3"], d_ev["test"]["t3"]
            ev_t3 = p01.eval_scores_full(y_test, cal_t3, tst_t3)

            rd_c = np.mean([xfer.predict_reshead_from_ckpt(p, d_ev["cal"]) for p in lot2_rd_paths], axis=0)
            rd_t = np.mean([xfer.predict_reshead_from_ckpt(p, d_ev["test"]) for p in lot2_rd_paths], axis=0)
            ev_rd = p01.eval_scores_full(y_test, rd_c, rd_t)

            rec = {
                "anchor_pos": pos_i,
                "anchor_rel": os.path.relpath(img_paths[anc_idx], VISA_DIR),
                "stage1_accept_pct": acc_pct,
                "n_rot180": n180,
                "s2_shift_mean_px": s2_diag["s2_shift_mean_px"],
                "d_t3_ap": ev_t3["ap"], "d_t3_B1_rec": ev_t3["B1_rec"], "d_t3_B1_fpr": ev_t3["B1_fpr"], "d_t3_cap1": ev_t3["R_fpr10"],
                "resd_ens_ap": ev_rd["ap"], "resd_B1_rec": ev_rd["B1_rec"], "resd_B1_fpr": ev_rd["B1_fpr"], "resd_cap1": ev_rd["R_fpr10"],
                "elapsed_sec": round(time.time() - ta, 1),
            }
            anc_runs.append(rec)
            print(f"  [P2-C {tgt} anc#{pos_i:3d}] S1={acc_pct:.2f}% S2={s2_diag['s2_shift_mean_px']:.2f}px | d_t3 AP={ev_t3['ap']:.2f} | L2-RD AP={ev_rd['ap']:.2f} B1={ev_rd['B1_rec']:.1f}({ev_rd['B1_fpr']:.2f}%) cap1={ev_rd['R_fpr10']:.1f} ({rec['elapsed_sec']}s)", flush=True)

        per_pcb[tgt] = {
            "n_test_normal": int(len(test_nrm)),
            "n_test_anomaly": int(len(anom_all)),
            "runs": anc_runs,
            "summary": {
                "d_t3_ap_mean": round(float(np.mean([r["d_t3_ap"] for r in anc_runs])), 2),
                "d_t3_ap_sd": round(float(np.std([r["d_t3_ap"] for r in anc_runs])), 2),
                "d_t3_ap_range": round(float(max(r["d_t3_ap"] for r in anc_runs) - min(r["d_t3_ap"] for r in anc_runs)), 2),
                "resd_ap_mean": round(float(np.mean([r["resd_ens_ap"] for r in anc_runs])), 2),
                "resd_ap_sd": round(float(np.std([r["resd_ens_ap"] for r in anc_runs])), 2),
                "resd_ap_range": round(float(max(r["resd_ens_ap"] for r in anc_runs) - min(r["resd_ens_ap"] for r in anc_runs)), 2),
                "resd_B1_rec_range": round(float(max(r["resd_B1_rec"] for r in anc_runs) - min(r["resd_B1_rec"] for r in anc_runs)), 2),
            }
        }

    macro_summary = {
        "d_t3_ap_by_anchor_pos": {str(p): round(float(np.mean([per_pcb[t]["runs"][i]["d_t3_ap"] for t in PCBS])), 2) for i, p in enumerate(anchor_pos_list)},
        "resd_ap_by_anchor_pos": {str(p): round(float(np.mean([per_pcb[t]["runs"][i]["resd_ens_ap"] for t in PCBS])), 2) for i, p in enumerate(anchor_pos_list)},
        "max_per_pcb_d_t3_ap_range": round(float(max(per_pcb[t]["summary"]["d_t3_ap_range"] for t in PCBS)), 2),
        "max_per_pcb_resd_ap_range": round(float(max(per_pcb[t]["summary"]["resd_ap_range"] for t in PCBS)), 2),
    }
    print(f"  [P2-C MACRO SUMMARY] {macro_summary}", flush=True)
    return {"elapsed_sec": round(time.time() - t0, 1), "macro": macro_summary, "per_pcb": per_pcb}


def main():
    ap = argparse.ArgumentParser(description="P2 Reviewer Controls Suite (public-only or full)")
    ap.add_argument(
        "--part",
        choices=("all", "rank", "capacity", "anchor"),
        default="all",
        help="Run a specific control part or all three parts (default: all).",
    )
    ap.add_argument(
        "--public-only",
        action="store_true",
        help="Run ONLY the public-data parts (rank calibration + multi-anchor VisA sensitivity), skipping private Lot-II capacity retraining.",
    )
    args = ap.parse_args()

    if args.public_only:
        out_path = os.path.join(VISA_E2E_OUT, "p2_final_controls_a5000_public.json")
    elif args.part != "all":
        out_path = os.path.join(VISA_E2E_OUT, f"p2_final_controls_a5000_{args.part}.json")
    else:
        out_path = OUT_JSON

    t_all = time.time()
    out = {
        "experiment": "P2 Final Reviewer Controls: Rank-Corrected Calibration + Capacity-Matched Q/S/D + Multi-Anchor VisA Sensitivity",
        "mode": "public-only" if args.public_only else args.part,
    }
    run_rank = args.public_only or args.part in ("all", "rank")
    run_cap  = (not args.public_only) and args.part in ("all", "capacity")
    run_anc  = args.public_only or args.part in ("all", "anchor")

    if run_rank:
        out["part1_rank_calibration"] = run_part1_rank_calibration()
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(out, fp, indent=2)
    if run_cap:
        out["part2_capacity_matched_qds"] = run_part2_capacity_matched_qds()
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(out, fp, indent=2)
    if run_anc:
        out["part3_multi_anchor_visa"] = run_part3_multi_anchor_sensitivity()
    out["total_elapsed_sec"] = round(time.time() - t_all, 1)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"\n[P2 CONTROLS ({out['mode']}) DONE in {out['total_elapsed_sec']:.1f}s] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
