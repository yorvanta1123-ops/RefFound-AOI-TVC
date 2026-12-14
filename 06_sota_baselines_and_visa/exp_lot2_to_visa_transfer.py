# -*- coding: utf-8 -*-
"""
Cross-Domain Frozen Transfer: Industrial Lot-II Production-Line Models -> Public VisA pcb1-pcb4
================================================================================================
Directly tests the editorial question:
  "Whether end-to-end defect decisions transfer to a different assembly layout
   or whether the gain depends on the original line calibration."

Source domain:
  5 outer-fold isolated Lot-II production-line models trained ONLY on proprietary
  PCBA connector crops (224x420, ~/tvc_exp/zero_leak_5x4_outer_weights/):
    - sod128 (RefDiffNetV6DualClass), sod192 (RefDiffNetV6DualClass),
      hr224 (FullResCenterNetFPNV7), fdss (FDSSNet),
      reshead_dinov2l, reshead_wrn50, fusion_and_thresholds.json (w, b, mu, sd, thr_165).
  Zero VisA images, zero VisA labels, zero fine-tuning, zero retraining.

Target domain:
  Public VisA pcb1-pcb4 (set via VISA_DIR), using the exact same
  strict 4-way disjoint partition as exp_visa_cross_layout_transfer.py:
    - anchor (1 normal): Stage-1 geometric reference ONLY (excluded from all banks/eval)
    - ref_nrm (400 normal): builds target Stage-2 template, Eq.(3) M_phot, med/MAD,
                            and frozen DINOv2-L / WRN50-2 normal banks
    - cal_nrm (200 normal): strictly out-of-bank unseen target normals used ONLY for
                            Regime B normal-only threshold calibration (0 defect labels)
    - test_idx (~400-405 normal + ALL 100 anomaly): held-out target evaluation set

Regimes:
  - Regime A (Frozen Lot-II Transfer): all Lot-II neural/ResHead/fusion weights AND
    Lot-II locked threshold (thr_165) frozen; only target normal reference rebuilt.
  - Regime B (Normal-Only Calibration): all Lot-II neural/ResHead/fusion weights frozen;
    only scalar threshold recalibrated on disjoint target cal_nrm (1% and 2% target FPR).
  - Regime C (In-Domain VisA Supervised): Experiment 1 zero-leakage VisA OOFs on the
    exact same held-out test_idx for reference.
"""
import os, sys, gc, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score, average_precision_score

os.environ.setdefault("OMP_NUM_THREADS", "1")
VISA_DIR     = os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
VISA_E2E_OUT = os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")
LOT2_WT_DIR  = os.environ.get("LOT2_WT_DIR", "./lot2_outer_weights")
V7_TOOL_DIR  = os.environ.get("V7_TOOL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "01_lot1_and_registration"))

for _p in (os.path.dirname(os.path.abspath(__file__)), V7_TOOL_DIR):
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

OUT_JSON = os.path.join(VISA_E2E_OUT, "lot2_to_visa_cross_domain_transfer.json")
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
    "DINOv2L_Scalar": "DINOv2L_Scalar_Unlabeled",
    "Branch1": "Branch1_Nested",
    "Lite_Scalar": "Lite_Scalar_Nested",
    "Lite_Residual": "Lite_Residual_Nested",
    "Lite_Scalar_FDSS": "Lite_Scalar_FDSS_Nested",
    "Lite_Residual_FDSS": "Lite_Residual_FDSS_Nested",
}
device = base.device


# Exact Lot-II FDSSNet architecture (3 output logits, index 2 = any-defect)
class DSPWaveletDiffuseFrontEnd(nn.Module):
    def __init__(self, H=224, W=420):
        super().__init__()
        ll = torch.tensor([[1, 1], [1, 1]], dtype=torch.float32) * 0.5
        lh = torch.tensor([[-1, -1], [1, 1]], dtype=torch.float32) * 0.5
        hl = torch.tensor([[-1, 1], [-1, 1]], dtype=torch.float32) * 0.5
        hh = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) * 0.5
        self.register_buffer("haar", torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1))
        fy = torch.fft.fftfreq(H).view(H, 1)
        fx = torch.fft.rfftfreq(W).view(1, W // 2 + 1)
        fr = torch.sqrt(fy ** 2 + fx ** 2)
        hp = 1.0 / (1.0 + (0.042 / (fr + 1e-6)) ** 4)
        lp = 1.0 / (1.0 + (fr / 0.36) ** 4)
        self.register_buffer("fft_bp", (hp * lp).unsqueeze(0).unsqueeze(0))

    def _dwt_hf(self, x1):
        return F.conv2d(x1, self.haar, stride=2)[:, 1:4]

    def _shift_min_abs_noboundwrap(self, fq, fm):
        best = (fq - fm).abs()
        _, _, H, W = fq.shape
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y0q, y1q = max(0, dy), min(H, H + dy)
            x0q, x1q = max(0, dx), min(W, W + dx)
            y0m, y1m = max(0, -dy), min(H, H - dy)
            x0m, x1m = max(0, -dx), min(W, W - dx)
            diff = (fq[:, :, y0q:y1q, x0q:x1q] - fm[:, :, y0m:y1m, x0m:x1m]).abs()
            best[:, :, y0q:y1q, x0q:x1q] = torch.minimum(best[:, :, y0q:y1q, x0q:x1q], diff)
        return best

    def forward(self, q, m, md):
        q_l = 0.299 * q[:, 0:1] + 0.587 * q[:, 1:2] + 0.114 * q[:, 2:3]
        m_l = 0.299 * m[:, 0:1] + 0.587 * m[:, 1:2] + 0.114 * m[:, 2:3]
        valid = ((q_l > 0.04) & (q_l < 0.72) & (m_l > 0.04) & (m_l < 0.72)).float()
        gain = ((m_l * valid).sum(dim=(2, 3), keepdim=True) / (q_l * valid).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
        qn = (q * gain).clamp(0.0, 1.0); qn_l = (q_l * gain).clamp(0.0, 1.0)
        q_min = qn.min(dim=1, keepdim=True).values; m_min = m.min(dim=1, keepdim=True).values
        q_sf = qn - q_min; m_sf = m - m_min
        sf_diff = (q_sf - m_sf).abs() * 3.5
        q_sat = (qn.max(dim=1, keepdim=True).values - q_min) / (qn.max(dim=1, keepdim=True).values + 1e-3)
        spec_gate = torch.sigmoid((qn_l - 0.62) * 10.0) * torch.sigmoid((0.20 - q_sat) * 14.0)
        lum_pos = F.relu(qn_l - m_l) * (1.0 - 0.80 * spec_gate) * 4.0
        lum_neg = F.relu(m_l - qn_l) * 4.0
        spatial_7 = torch.cat([sf_diff, lum_pos, lum_neg, spec_gate, md * 3.5], dim=1).clamp(0.0, 5.0)
        dwt_lum = self._shift_min_abs_noboundwrap(self._dwt_hf(qn_l), self._dwt_hf(m_l)) * 5.0
        dwt_sf = self._shift_min_abs_noboundwrap(self._dwt_hf(q_sf.mean(dim=1, keepdim=True)), self._dwt_hf(m_sf.mean(dim=1, keepdim=True))) * 6.0
        fft_q = torch.fft.irfft2(torch.fft.rfft2(qn_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_m = torch.fft.irfft2(torch.fft.rfft2(m_l) * self.fft_bp, s=(qn.shape[2], qn.shape[3]))
        fft_res = self._shift_min_abs_noboundwrap(fft_q, fft_m) * (1.0 - 0.65 * spec_gate) * 6.0
        freq_7 = torch.cat([dwt_lum, dwt_sf, F.avg_pool2d(fft_res, 2, 2)], dim=1).clamp(0.0, 5.0)
        return spatial_7, freq_7


class SELayer(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, max(8, ch // r), 1), nn.SiLU(), nn.Conv2d(max(8, ch // r), ch, 1), nn.Sigmoid())
    def forward(self, x):
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SELayer(cout)
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)) if (stride != 1 or cin != cout) else nn.Identity()
    def forward(self, x):
        return F.silu(self.se(self.bn2(self.conv2(F.silu(self.bn1(self.conv1(x)))))) + self.skip(x))


class FDSSNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fe = DSPWaveletDiffuseFrontEnd(224, 420)
        self.sp_stem = nn.Sequential(nn.Conv2d(7, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(), ResSEBlock(24, 36, stride=2))
        self.fr_stem = nn.Sequential(nn.Conv2d(7, 28, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(28), nn.SiLU(), ResSEBlock(28, 36, stride=2))
        self.gate_sp = nn.Sequential(nn.Conv2d(72, 36, 1), nn.Sigmoid())
        self.gate_fr = nn.Sequential(nn.Conv2d(72, 36, 1), nn.Sigmoid())
        self.body1 = ResSEBlock(72, 96, stride=2)
        self.body2 = ResSEBlock(96, 128, stride=1, dilation=2)
        self.body3 = ResSEBlock(128, 128, stride=1)
        self.head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(), nn.Dropout2d(0.20), nn.Conv2d(64, 3, 1))
    def forward(self, q, m, md):
        sp7, fr7 = self.fe(q, m, md)
        sp = self.sp_stem(sp7); fr = self.fr_stem(fr7)
        cat = torch.cat([sp, fr], dim=1)
        fused = torch.cat([sp * (0.5 + self.gate_sp(cat)), fr * (0.5 + self.gate_fr(cat))], dim=1)
        hmap = self.head(self.body3(self.body2(self.body1(fused))))
        flat = hmap.view(hmap.shape[0], hmap.shape[1], -1)
        return 0.55 * flat.max(dim=2).values + 0.30 * flat.topk(4, dim=2).values.mean(dim=2) + 0.15 * flat.topk(10, dim=2).values.mean(dim=2)



@torch.no_grad()
def eval_lot2_dual_cnn(model, Q_norm, idx_arr, med_t, mad_t, H, W, is_17ch):
    model.eval()
    p4 = np.zeros(len(idx_arr), dtype=np.float64)
    bs = 32 if is_17ch else 48
    for i in range(0, len(idx_arr), bs):
        bi = idx_arr[i:i + bs]
        qb = torch.from_numpy(Q_norm[bi]).to(device)
        mb = med_t.expand(len(bi), -1, -1, -1)
        mdb = mad_t.expand(len(bi), -1, -1, -1)
        probs = []
        for flips in ([], [3], [2], [2, 3]):
            q_t = torch.flip(qb, dims=flips) if flips else qb
            m_t = torch.flip(mb, dims=flips) if flips else mb
            md_t = torch.flip(mdb, dims=flips) if flips else mdb
            with torch.amp.autocast("cuda"):
                if is_17ch:
                    q_r = F.interpolate(q_t, size=(H, W), mode="bilinear", align_corners=False)
                    m_r = F.interpolate(m_t, size=(H, W), mode="bilinear", align_corners=False)
                    md_r = F.interpolate(md_t, size=(H, W), mode="bilinear", align_corners=False)
                    x = base.build_17ch_gpu(q_r, m_r, md_r)
                else:
                    x = base.build_15ch_gpu(q_t, m_t, md_t, H, W)
                logits, _ = model(x)
            pr = torch.sigmoid(logits).float()
            pa = 1.0 - (1.0 - pr[:, 0]) * (1.0 - pr[:, 1])
            probs.append(pa)
        p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
    return p4


@torch.no_grad()
def eval_lot2_fdss(model, Q_norm, idx_arr, med_t, mad_t):
    model.eval()
    p4 = np.zeros(len(idx_arr), dtype=np.float64)
    for i in range(0, len(idx_arr), 48):
        bi = idx_arr[i:i + 48]
        qb = torch.from_numpy(Q_norm[bi]).to(device)
        mb = med_t.expand(len(bi), -1, -1, -1)
        mdb = mad_t.expand(len(bi), -1, -1, -1)
        probs = []
        for flips in ([], [3], [2], [2, 3]):
            q_t = torch.flip(qb, dims=flips) if flips else qb
            m_t = torch.flip(mb, dims=flips) if flips else mb
            md_t = torch.flip(mdb, dims=flips) if flips else mdb
            q_r = F.interpolate(q_t, size=(224, 420), mode="bilinear", align_corners=False)
            m_r = F.interpolate(m_t, size=(224, 420), mode="bilinear", align_corners=False)
            md_r = F.interpolate(md_t, size=(224, 420), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda"):
                logits = model(q_r, m_r, md_r)
            probs.append(torch.sigmoid(logits[:, 2]).float())
        p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
    return p4


def score_target_with_lot2_fold(f_src, tgt_bundle):
    Q_norm = tgt_bundle["Q_norm"]
    med_t = torch.from_numpy(tgt_bundle["med_np"][None]).to(device)
    mad_t = torch.from_numpy(tgt_bundle["mad_np"][None]).to(device)
    cal_idx, test_idx = tgt_bundle["cal_nrm"], tgt_bundle["test_idx"]

    recs = {"cal": {}, "test": {}}
    for nm, H, W, is17, key in [
        ("sod128", 128, 240, False, "s128_4x"),
        ("sod192", 192, 360, False, "s192_4x"),
        ("hr224",  224, 420, True,  "hr22_4x"),
    ]:
        ck = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f_src}_{nm}.pt"), map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        m = (FullResCenterNetFPNV7() if is17 else RefDiffNetV6DualClass(width=1.25)).to(device)
        m.load_state_dict(sd, strict=True)
        recs["cal"][key]  = eval_lot2_dual_cnn(m, Q_norm, cal_idx,  med_t, mad_t, H, W, is17)
        recs["test"][key] = eval_lot2_dual_cnn(m, Q_norm, test_idx, med_t, mad_t, H, W, is17)
        del m

    ck_f = torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f_src}_fdss.pt"), map_location="cpu", weights_only=False)
    sd_f = ck_f["state_dict"] if isinstance(ck_f, dict) and "state_dict" in ck_f else ck_f
    mf = FDSSNet().to(device)
    mf.load_state_dict(sd_f, strict=True)
    recs["cal"]["fdss_4x"]  = eval_lot2_fdss(mf, Q_norm, cal_idx,  med_t, mad_t)
    recs["test"]["fdss_4x"] = eval_lot2_fdss(mf, Q_norm, test_idx, med_t, mad_t)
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


def make_lot2_features(rec, mode):
    s128 = base.lg(rec["s128_4x"])
    s192 = base.lg(rec["s192_4x"])
    hr22 = base.lg(rec["hr22_4x"])
    fdss = base.lg(rec["fdss_4x"])
    dt1, dt3, wt1, wt3 = rec["d_t1"], rec["d_t3"], rec["w_t1"], rec["w_t3"]
    rd, rw = base.lg(rec["res_d"]), base.lg(rec["res_w"])
    if mode == "Branch1":
        return np.stack([s128, s192, hr22], axis=1)
    elif mode == "Lite_Scalar":
        return np.stack([s128, s192, hr22, dt1, dt3, wt1, wt3], axis=1)
    elif mode == "Lite_Residual":
        return np.stack([s128, s192, hr22, rd, rw], axis=1)
    elif mode == "Lite_Scalar_FDSS":
        return np.stack([s128, s192, hr22, dt1, dt3, wt1, wt3, fdss], axis=1)
    elif mode == "Lite_Residual_FDSS":
        return np.stack([s128, s192, hr22, rd, rw, fdss], axis=1)
    raise ValueError(mode)


def eval_threshold(y_true, scores, thr):
    y_b = (y_true > 0.5)
    pos, neg = int(y_b.sum()), int((~y_b).sum())
    tp = int(((scores >= thr) & y_b).sum())
    fp = int(((scores >= thr) & (~y_b)).sum())
    return {"tp": tp, "fp": fp, "recall": round(100.0 * tp / pos, 2), "fpr": round(100.0 * fp / neg, 2)}


def eval_scores(y_true, sc_cal, sc_test, src_thr):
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
    if src_thr is not None:
        out["regime_A_lot2_thr165"] = eval_threshold(y_true, sc_test, src_thr)
    return out


def main():
    t_all = time.time()
    print("=== Cross-Domain Frozen Transfer: Industrial Lot-II (5 Folds) -> Public VisA pcb1-pcb4 ===", flush=True)

    # Load all 5 Lot-II fusion/threshold JSONs + compute Lot-II source DINOv2-L & ResHead_DINOv2L locked 1.65% thresholds
    lot2_pkgs = {}
    for f in range(5):
        with open(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_fusion_and_thresholds.json")) as fp:
            lot2_pkgs[f] = json.load(fp)
    print(f"  Loaded 5 Lot-II outer-fold fusion packages from {LOT2_WT_DIR}", flush=True)

    # Compute Lot-II source DINOv2L_Scalar & ResHead_DINOv2L 1.65% thresholds from Lot-II outer_fold caches if available
    lot2_cache_dir = os.environ.get("LOT2_CACHE_DIR", "./08_results_json/zero_leak_5x4_cache")
    lot2_meta_path = os.environ.get("LOT2_META_NPZ", "./lot2_data/v9_local_kref_224x420.npz")
    lot2_oofs_path = os.environ.get("LOT2_OOFS_NPZ", "./08_results_json/tvc_zero_leak_5x4_oofs.npz")
    lot2_extra_thr = {f: {} for f in range(5)}
    if os.path.isdir(lot2_cache_dir) and os.path.isfile(lot2_meta_path) and os.path.isfile(lot2_oofs_path):
        lot2_meta = np.load(lot2_meta_path)
        Y_lot2 = lot2_meta["Y_any"].astype(np.float32)  # (179, 10)
        oofs_l2 = np.load(lot2_oofs_path)
        bfolds_l2 = oofs_l2["bfolds"] if "bfolds" in oofs_l2 else None
        if bfolds_l2 is not None:
            for f in range(5):
                # Aggregate inner-fold OOFs of Lot-II training boards for outer fold f
                d_vals, rd_vals, y_vals = [], [], []
                for f_in in range(5):
                    if f_in == f:
                        continue
                    a, b_idx = sorted([f, f_in])
                    z = np.load(os.path.join(lot2_cache_dir, f"split_excl_{a}_{b_idx}.npz"))
                    # keys stored per eval fold
                    k_dt1 = f"ef{f_in}_d_t1"
                    k_rd  = f"ef{f_in}_res_d"
                    if k_dt1 in z and k_rd in z:
                        ev_b = np.where(bfolds_l2 == f_in)[0]
                        d_vals.append(z[k_dt1].reshape(-1))
                        rd_vals.append(z[k_rd].reshape(-1))
                        y_vals.append(Y_lot2[ev_b].reshape(-1))
                if d_vals:
                    dv = np.concatenate(d_vals); rdv = np.concatenate(rd_vals); yv = np.concatenate(y_vals)
                    lot2_extra_thr[f]["DINOv2L_Scalar"] = float(np.quantile(dv[yv < 0.5], 1.0 - 0.0165))
                    lot2_extra_thr[f]["ResHead_DINOv2L_Only"] = float(np.quantile(rdv[yv < 0.5], 1.0 - 0.0165))

    per_target = {}
    for tgt in PCBS:
        tb = xfer.build_disjoint_target_bundle(tgt)
        y_test = tb["labels"][tb["test_idx"]]

        # In-domain VisA Regime C on exact same test_idx
        oofs_t = np.load(os.path.join(base.OUT_DIR, f"visa_e2e_{tgt}_oofs.npz"))
        regime_C = {}
        for mode in MODES:
            oof_k = MODE_TO_VISA_OOF.get(mode)
            if oof_k and oof_k in oofs_t:
                sc_test_c = oofs_t[oof_k][tb["test_idx"]]
                sc_cal_c  = oofs_t[oof_k][tb["cal_nrm"]]
                regime_C[mode] = eval_scores(y_test, sc_cal_c, sc_test_c, None)

        fold_metrics = {m: [] for m in MODES}
        ens_cal = {m: np.zeros(len(tb["cal_nrm"]), dtype=np.float64) for m in MODES}
        ens_test = {m: np.zeros(len(tb["test_idx"]), dtype=np.float64) for m in MODES}

        for f_src in range(5):
            recs = score_target_with_lot2_fold(f_src, tb)
            for mode in MODES:
                if mode == "DINOv2L_Scalar":
                    sc_cal = recs["cal"]["d_t1"].astype(np.float64)
                    sc_test = recs["test"]["d_t1"].astype(np.float64)
                    src_thr = lot2_extra_thr[f_src].get(mode)
                elif mode == "ResHead_DINOv2L_Only":
                    sc_cal = recs["cal"]["res_d"].astype(np.float64)
                    sc_test = recs["test"]["res_d"].astype(np.float64)
                    src_thr = lot2_extra_thr[f_src].get(mode)
                else:
                    p = lot2_pkgs[f_src][MODE_TO_LOT2_KEY[mode]]
                    mu = np.array(p["mu"], dtype=np.float64)
                    sd = np.array(p["sd"], dtype=np.float64)
                    w = np.array(p["w"], dtype=np.float64)
                    b = float(p["b"])
                    X_cal = (make_lot2_features(recs["cal"], mode) - mu) / sd
                    X_test = (make_lot2_features(recs["test"], mode) - mu) / sd
                    sc_cal = base.sig(X_cal @ w + b)
                    sc_test = base.sig(X_test @ w + b)
                    src_thr = float(p["thr_165"])

                fold_metrics[mode].append(eval_scores(y_test, sc_cal, sc_test, src_thr))
                ens_cal[mode] += sc_cal / 5.0
                ens_test[mode] += sc_test / 5.0

        tgt_summary = {"regime_C_indomain_visa": regime_C, "per_mode": {}}
        for mode in MODES:
            fms = fold_metrics[mode]
            # Source ensemble threshold = mean of 5 source thresholds if present
            src_thrs = [lot2_pkgs[f][MODE_TO_LOT2_KEY[mode]]["thr_165"] for f in range(5)] if mode in MODE_TO_LOT2_KEY else (
                [lot2_extra_thr[f][mode] for f in range(5)] if all(mode in lot2_extra_thr[f] for f in range(5)) else None
            )
            ens_src_thr = float(np.mean(src_thrs)) if src_thrs else None
            ens_res = eval_scores(y_test, ens_cal[mode], ens_test[mode], ens_src_thr)
            tgt_summary["per_mode"][mode] = {
                "mean_ap": round(float(np.mean([x["ap"] for x in fms])), 2),
                "std_ap": round(float(np.std([x["ap"] for x in fms])), 2),
                "mean_roc": round(float(np.mean([x["roc"] for x in fms])), 2),
                "regime_A_mean_recall": round(float(np.mean([x["regime_A_lot2_thr165"]["recall"] for x in fms])), 2) if "regime_A_lot2_thr165" in fms[0] else None,
                "regime_A_mean_fpr": round(float(np.mean([x["regime_A_lot2_thr165"]["fpr"] for x in fms])), 2) if "regime_A_lot2_thr165" in fms[0] else None,
                "regime_B1_mean_recall": round(float(np.mean([x["regime_B_1pct"]["recall"] for x in fms])), 2),
                "regime_B1_mean_fpr": round(float(np.mean([x["regime_B_1pct"]["fpr"] for x in fms])), 2),
                "regime_B2_mean_recall": round(float(np.mean([x["regime_B_2pct"]["recall"] for x in fms])), 2),
                "regime_B2_mean_fpr": round(float(np.mean([x["regime_B_2pct"]["fpr"] for x in fms])), 2),
                "ensemble_5fold": ens_res,
                "per_fold": fms,
            }

        per_target[tgt] = tgt_summary
        pm = tgt_summary["per_mode"]
        print(
            f"  [Lot-II -> {tgt}] AP: DINO={pm['DINOv2L_Scalar']['mean_ap']:5.2f} | "
            f"ResD_Only={pm['ResHead_DINOv2L_Only']['mean_ap']:5.2f} | "
            f"B1={pm['Branch1']['mean_ap']:5.2f} | "
            f"LiteSc={pm['Lite_Scalar']['mean_ap']:5.2f} | "
            f"LiteRes={pm['Lite_Residual']['mean_ap']:5.2f} (Ens {pm['Lite_Residual']['ensemble_5fold']['ap']:5.2f}) | "
            f"LiteRes+FDSS={pm['Lite_Residual_FDSS']['mean_ap']:5.2f} | "
            f"LiteRes A={pm['Lite_Residual']['regime_A_mean_recall']:5.1f}% (FPR {pm['Lite_Residual']['regime_A_mean_fpr']:4.1f}%) -> "
            f"B1%={pm['Lite_Residual']['regime_B1_mean_recall']:5.1f}% (FPR {pm['Lite_Residual']['regime_B1_mean_fpr']:4.1f}%)",
            flush=True,
        )
        del tb
        torch.cuda.empty_cache(); gc.collect()

    # 4-PCB macro-average
    macro = {}
    for mode in MODES:
        ms = [per_target[p]["per_mode"][mode] for p in PCBS]
        macro[mode] = {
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

    out = {
        "experiment": "Cross-Domain Frozen Transfer: Proprietary Industrial Lot-II (5 Outer Folds) -> Public VisA pcb1-pcb4",
        "source_weights_dir": LOT2_WT_DIR,
        "target_dataset": os.environ.get("VISA_DIR", "./data/VisA_pcb"),
        "zero_target_defect_labels": True,
        "zero_retraining": True,
        "input_sizing_note": "Optical CNNs & FDSSNet run at their exact frozen Lot-II trained sizes (128x240, 192x360, 224x420) with strict=True checkpoint loading; frozen DINOv2-L (336x336) and WRN50-2 (256x256) run at native square VisA resolution.",
        "elapsed_sec": round(time.time() - t_all, 1),
        "macro_4pcb": macro,
        "per_target": per_target,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    print("\n" + "=" * 88, flush=True)
    print(f"=== LOT-II -> VISA CROSS-DOMAIN TRANSFER DONE in {out['elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
    print("=" * 88, flush=True)
    for mode in MODES:
        m = macro[mode]
        a_str = f"{m['regime_A_recall']:5.2f}% (FPR {m['regime_A_fpr']:5.2f}%)" if m["regime_A_recall"] is not None else "   N/A            "
        print(
            f"  {mode:20s}: AP={m['mean_ap']:5.2f}% (Ens {m['ens_ap']:5.2f}%, ROC {m['ens_roc']:5.2f}%) | "
            f"Regime A={a_str} | Regime B(1%)={m['regime_B1_recall']:5.2f}% (FPR {m['regime_B1_fpr']:4.2f}%) | "
            f"Ens B(1%)={m['ens_B1_recall']:5.2f}% (FPR {m['ens_B1_fpr']:4.2f}%) | B(2%)={m['regime_B2_recall']:5.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
