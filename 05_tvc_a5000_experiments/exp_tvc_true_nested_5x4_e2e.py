# -*- coding: utf-8 -*-
"""
TVC TRULY OUTER-FOLD ISOLATED 5x4 END-TO-END NESTED CV VERIFICATION ON RTX A5000
=================================================================================
Addresses ALL nested-CV leakage and implementation discrepancies:
  1. ZERO outer-fold leakage end-to-end:
     - For each outer held-out fold f_out in {0..4}:
       * ALL inner models (sod128, sod192, hr224, fdss), median/MAD templates,
         same-slot normal feature banks, residual verifier heads (LR + 3-seed MLP),
         fusion weights (reg_l2 + non-negative L2 logreg), and locked operating
         thresholds (upper-1.65% connector quantile + Q85 defect-free board quantile)
         are computed STRICTLY inside the 4 remaining folds (tr_out = fold != f_out).
       * Specifically, inner-OOF scores for each inner fold f_in != f_out come from
         models, templates, banks, and residual heads trained STRICTLY on the 3 folds
         disjoint from {f_out, f_in} (C(5,2)=10 distinct 3-fold splits, mathematically
         identical to retraining per outer fold with zero access to f_out).
       * Outer models are refit on all 4 folds of tr_out and evaluated ONCE on f_out
         using the pre-fitted fusion weights and pre-locked thresholds from tr_out.
  2. ZERO boundary wrap-around in local-shift matching:
     - Explicit coordinate-bounds masking / slice-based shifting at r=2 (no torch.roll
       wrap-around onto opposite borders).
  3. Explicit TTA separation:
     - Evaluates and logs BOTH 1x (no-TTA) and 4-flip TTA separately for every model.
  4. Evaluates BOTH scalar local-shift fusion AND real residual verifier head fusion
     (DINOv2-L + WRN50-2 self-peak residual vectors -> L2 LR + 3-seed MLP).
  5. Logs exact board IDs per outer fold, per-fold metrics, pooled metrics, and
     2,000-draw board-grouped paired bootstrap CIs & p-values.
"""
import os, sys, gc, json, time, random, itertools
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/home/gongwl/.cache/torch"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import roc_auc_score, average_precision_score
import timm

BASE = "/home/gongwl/dsp_a5000_exp"
OUT_DIR = "/home/gongwl/tvc_exp"
CACHE_DIR = os.path.join(OUT_DIR, "nested_5x4_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "tvc_true_nested_5x4_e2e.json")
OUT_NPZ  = os.path.join(OUT_DIR, "tvc_true_nested_5x4_oofs.npz")

sys.path.insert(0, os.path.join(BASE, "v7_tool"))
from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True

def set_seed(sd=42):
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)

# ==============================================================================
# LOAD DATA (179 boards x 10 slots = 1,790 connectors)
# ==============================================================================
t0 = time.time()
kr = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"].astype(np.int32)
Q_rgb = kr["Q_rgb"]  # (179, 10, 3, 224, 420) uint8 RGB
Y_any = kr["Y_any"].astype(np.float32)
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
HN    = kr["HARD_NEG"].astype(np.float32)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
F_flat = B_flat % 5
S_flat = np.tile(np.arange(R), N)
Ya_f = Y_any.reshape(-1)
Yd_f = Y_dmg.reshape(-1)
Yb_f = Y_deb.reshape(-1)
HN_f = HN.reshape(-1)
Q_f32 = Q_rgb.astype(np.float32) / 255.0
Q_flat = Q_f32.reshape(n_tot, 3, 224, 420)

def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]
outer_fold_board_ids = {
    f"fold_{f}": {
        "board_ids": [int(b) for b in valid_bnums[(valid_bnums % 5) == f]],
        "n_boards": int(((valid_bnums % 5) == f).sum()),
        "n_defective_boards": int((((valid_bnums % 5) == f) & (Y_any.sum(axis=1) > 0)).sum()),
        "n_normal_boards": int((((valid_bnums % 5) == f) & (Y_any.sum(axis=1) == 0)).sum()),
        "n_defective_connectors": int(Ya_f[F_flat == f].sum()),
    }
    for f in range(5)
}
print("=== TRUE 5x4 OUTER-FOLD ISOLATED END-TO-END NESTED CV ===", flush=True)
print("Fold board distribution:", json.dumps(outer_fold_board_ids), flush=True)

def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

# ==============================================================================
# MODEL FRONT-ENDS & FDSS-NET
# ==============================================================================
sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0
sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0

def build_15ch_gpu(q, m, mad, H, W):
    ql = q.mean(dim=1, keepdim=True)
    ml = m.mean(dim=1, keepdim=True)
    vm = ((ql > 0.031) & (ql < 0.667) & (ml > 0.031) & (ml < 0.667)).float()
    gain = ((ml * vm).sum(dim=(2, 3), keepdim=True) / (ql * vm).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
    qn = (q * gain).clamp(0.0, 1.0)
    if H != 224 or W != 420:
        qn = F.interpolate(qn, size=(H, W), mode="area")
        mn = F.interpolate(m, size=(H, W), mode="area")
        mdn = F.interpolate(mad, size=(H, W), mode="area")
    else:
        mn, mdn = m, mad
    diff = (qn - mn) * (255.0 / 42.0)
    return torch.cat([qn, mn, F.relu(diff).clamp(0.0, 4.0), F.relu(-diff).clamp(0.0, 4.0), ((qn - mn).abs() / mdn / 3.0).clamp(0.0, 4.0)], dim=1)

def build_17ch_gpu(q, m, mad):
    ql = q.mean(dim=1, keepdim=True)
    ml = m.mean(dim=1, keepdim=True)
    vm = ((ql > 0.031) & (ql < 0.667) & (ml > 0.031) & (ml < 0.667)).float()
    gain = ((ml * vm).sum(dim=(2, 3), keepdim=True) / (ql * vm).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
    qn = (q * gain).clamp(0.0, 1.0)
    diff = (qn - m) * (255.0 / 42.0)
    q_hp = qn - F.avg_pool2d(F.avg_pool2d(qn, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = m - F.avg_pool2d(F.avg_pool2d(m, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = ((q_hp - m_hp) * 6.0).clamp(-3.5, 3.5)
    qg = qn.mean(dim=1, keepdim=True); mg = m.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, sobel_x, padding=1) ** 2 + F.conv2d(qg, sobel_y, padding=1) ** 2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, sobel_x, padding=1) ** 2 + F.conv2d(mg, sobel_y, padding=1) ** 2 + 1e-6)
    ed_diff = ((q_ed - m_ed).abs() * 5.0).clamp(0.0, 4.0)
    zdiff = ((qn - m).abs().mean(dim=1, keepdim=True) / mad / 3.0).clamp(0.0, 4.0)
    return torch.cat([qn, m, F.relu(diff).clamp(0.0, 4.0), F.relu(-diff).clamp(0.0, 4.0), hp_diff, ed_diff, zdiff], dim=1)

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
        # Slice-based +-1 shift (zero boundary wrap-around)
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

class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.ep = nn.Sequential(nn.Dropout(0.50), nn.Linear(d_e, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35))
        self.tp = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.20))
        self.hd = nn.Sequential(nn.Linear(224, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, 1))
    def forward(self, xe, xt):
        return self.hd(torch.cat([self.ep(xe), self.tp(xt)], dim=1)).squeeze(1)

# ==============================================================================
# STEP 1: EXTRACT FROZEN BACKBONE FEATURES ONCE (ZERO Lot-II TRAINING/STATS)
# ==============================================================================
print("\n[Step 1] Extracting strictly frozen DINOv2-L (24x45) and WRN50-2 (28x53) features...", flush=True)
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

with torch.no_grad():
    dino = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval()
    feats_d = []
    for i in range(0, n_tot, 16):
        x = torch.from_numpy(Q_flat[i:i + 16]).to(device)
        x = (F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            outs = dino.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
        feats_d.append(fc)
    FEATS_D = torch.cat(feats_d, dim=0).view(N, R, 1024, 24, 45)
    del dino, feats_d; torch.cuda.empty_cache()

    wrn = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).to(device).eval()
    feats_w = []
    for i in range(0, n_tot, 32):
        x = (torch.from_numpy(Q_flat[i:i + 32]).to(device) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            o = wrn(x)[0].float()
        feats_w.append(F.normalize(o, dim=1).half().cpu())
    FEATS_W = torch.cat(feats_w, dim=0).view(N, R, 512, 28, 53)
    del wrn, feats_w; torch.cuda.empty_cache()
print(f"  Frozen features ready in {time.time() - t0:.1f}s: DINO {tuple(FEATS_D.shape)}, WRN {tuple(FEATS_W.shape)}", flush=True)

# ==============================================================================
# HELPER FUNCTIONS FOR BOUNDARY-MASKED LOCAL SHIFT & RESIDUAL HEAD
# ==============================================================================
@torch.no_grad()
def compute_boundary_masked_residuals(feats_5d, tr_b_mask, eval_b_lists, r=2):
    """
    Strictly boundary-masked local shift matching (ZERO torch.roll wrap-around!).
    Builds normal bank ONLY from boards in tr_b_mask.
    For training boards (self-exclusion), masks out each board's own normal slot.
    Returns:
      - tr_pack: (q_self, d_self, stats8) for boards in tr_b_mask
      - eval_packs[f]: (q_self, d_self, stats8, sc_top1, sc_top3) for each eval fold f
    """
    _, _, C, H, W = feats_5d.shape
    HW = H * W
    tr_b = np.where(tr_b_mask)[0].tolist()
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

    def pool_self(q_vchw, ref_vchw, dist_vhw):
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

    n_tr = len(tr_b)
    tr_qs = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_ds = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_st = np.zeros((n_tr, R, 8), dtype=np.float32)

    eval_out = {}
    for ef, eb_list in eval_b_lists.items():
        ne = len(eb_list)
        eval_out[ef] = {
            "qs": np.zeros((ne, R, C), dtype=np.float16),
            "ds": np.zeros((ne, R, C), dtype=np.float16),
            "st": np.zeros((ne, R, 8), dtype=np.float32),
            "t1": np.zeros((ne, R), dtype=np.float64),
            "t3": np.zeros((ne, R), dtype=np.float64),
        }

    for sl in range(R):
        tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
        M = len(tr_nrm_sl)
        b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
        r_gpu = feats_5d[tr_nrm_sl, sl].to(device)  # (M, C, H, W)
        r_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous()

        def query_subset(b_list, exclude_self):
            q_gpu = feats_5d[b_list, sl].to(device)
            V = len(b_list)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            self_mask = None
            if exclude_self:
                sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                for vi, b in enumerate(b_list):
                    if b in b2m:
                        sm[vi, b2m[b]] = True
                if sm.any():
                    self_mask = sm.unsqueeze(0)
            best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            best_m  = torch.zeros((HW, V), device=device, dtype=torch.long)
            best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)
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
                    # Track best single reference for residual vector AND top-3 for scalar retrieval
                    ms, am = sims.max(dim=2)
                    better = ms > best_sim[h0:h1]
                    best_sim[h0:h1] = torch.where(better, ms, best_sim[h0:h1])
                    best_m[h0:h1]   = torch.where(better, am, best_m[h0:h1])
                    best_sh[h0:h1]  = torch.where(better, torch.full_like(am, si), best_sh[h0:h1])
                    ts3 = torch.topk(sims, k=3, dim=2).values
                    best_top3[h0:h1] = torch.topk(torch.cat([best_top3[h0:h1], ts3], dim=2), k=3, dim=2).values

            sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
            sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
            ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
            rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
            flat_idx = (best_m * HW + ry * W + rx).T.reshape(-1)
            best_ref = r_flat[flat_idx].reshape(V, H, W, C).permute(0, 3, 1, 2)
            dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
            qs, ds, st, t1, t3 = pool_self(q_gpu, best_ref, dist_top3)
            del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref
            return qs, ds, st, t1, t3

        qs, ds, st, _, _ = query_subset(tr_b, exclude_self=True)
        tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st

        for ef, eb_list in eval_b_lists.items():
            qs, ds, st, t1, t3 = query_subset(eb_list, exclude_self=False)
            eval_out[ef]["qs"][:, sl] = qs; eval_out[ef]["ds"][:, sl] = ds
            eval_out[ef]["st"][:, sl] = st; eval_out[ef]["t1"][:, sl] = t1; eval_out[ef]["t3"][:, sl] = t3

        del r_gpu, r_flat
    return (tr_qs, tr_ds, tr_st), eval_out

def fit_predict_residual_head(tr_pack, y_tr, hn_tr, eval_packs, seeds=(101, 202, 303), epochs=34):
    tr_qs, tr_ds, tr_st = tr_pack
    n_s = tr_qs.shape[0] * tr_qs.shape[1]
    C = tr_qs.shape[2]
    Xe_tr = np.hstack([normalize(tr_qs.reshape(n_s, C).astype(np.float32), axis=1), normalize(tr_ds.reshape(n_s, C).astype(np.float32), axis=1)])
    Xt_tr_raw = tr_st.reshape(n_s, -1).astype(np.float32)
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5, 5)
    sw = np.where(y_tr > 0.5, 2.5, 1.0 + 4.0 * hn_tr)

    lr = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe_tr, Xt_tr * 0.18]), y_tr, sample_weight=sw)
    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw.astype(np.float32)).to(device)

    mlps = []
    for sd in seeds:
        set_seed(sd)
        m = ResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        mlps.append(m)

    preds_out = {}
    for ef, ep in eval_packs.items():
        ne = ep["qs"].shape[0] * ep["qs"].shape[1]
        Xe_ev = np.hstack([normalize(ep["qs"].reshape(ne, C).astype(np.float32), axis=1), normalize(ep["ds"].reshape(ne, C).astype(np.float32), axis=1)])
        Xt_ev = np.clip(sc.transform(ep["st"].reshape(ne, -1).astype(np.float32)), -5, 5)
        p_lr = lr.predict_proba(np.hstack([Xe_ev, Xt_ev * 0.18]))[:, 1]
        xe_v = torch.from_numpy(Xe_ev).to(device); xt_v = torch.from_numpy(Xt_ev).to(device)
        p_mlp = np.zeros(ne, dtype=np.float64)
        with torch.no_grad():
            for m in mlps:
                p_mlp += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(mlps)
        preds_out[ef] = 0.45 * p_lr + 0.55 * p_mlp
    del mlps, xe_t, xt_t; torch.cuda.empty_cache()
    return preds_out

# ==============================================================================
# HELPER: TRAIN ALL UPSTREAM MODELS ON ONE STRICT TRAINING SPLIT (3 or 4 FOLDS)
# ==============================================================================
def build_templates_strict(tr_b_mask):
    meds = np.zeros((R, 3, 224, 420), dtype=np.float32)
    mads = np.zeros((R, 1, 224, 420), dtype=np.float32)
    for s in range(R):
        nrm_mask = tr_b_mask & (Y_any[:, s] < 0.5)
        stack = Q_f32[nrm_mask, s]
        med = np.median(stack, axis=0)
        mad = np.median(np.abs(stack - med[None]), axis=0).mean(axis=0, keepdims=True)
        meds[s] = med
        mads[s] = np.clip(mad, 0.015, 0.25)
    return torch.from_numpy(meds).to(device), torch.from_numpy(mads).to(device)

def train_cnn_split(tr_idx, eval_idx_map, med_t, mad_t, H, W, is_17ch, epochs, lr, seed):
    set_seed(seed)
    model = (FullResCenterNetFPNV7() if is_17ch else RefDiffNetV6DualClass(width=1.25)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    w_tr = np.ones(len(tr_idx), dtype=np.float32)
    w_tr[HN_f[tr_idx] > 0.5] = 3.0
    pos_d = float((Yd_f[tr_idx] < 0.5).sum() / max((Yd_f[tr_idx] > 0.5).sum(), 1))
    pos_b = float((Yb_f[tr_idx] < 0.5).sum() / max((Yb_f[tr_idx] > 0.5).sum(), 1))
    pw = torch.tensor([min(pos_d, 6.0), min(pos_b, 8.0)], device=device)
    bs = 48 if is_17ch else 64
    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_idx))
        for i in range(0, len(perm), bs):
            bi = tr_idx[perm[i:i + bs]]
            qb = torch.from_numpy(Q_flat[bi]).to(device, non_blocking=True)
            sb = torch.from_numpy(S_flat[bi]).long().to(device, non_blocking=True)
            mb = med_t[sb]; mdb = mad_t[sb]
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[3]); mb = torch.flip(mb, dims=[3]); mdb = torch.flip(mdb, dims=[3])
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[2]); mb = torch.flip(mb, dims=[2]); mdb = torch.flip(mdb, dims=[2])
            yb = torch.stack([torch.from_numpy(Yd_f[bi]), torch.from_numpy(Yb_f[bi])], dim=1).to(device)
            wb = torch.from_numpy(w_tr[perm[i:i + bs]]).to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                x = build_17ch_gpu(qb, mb, mdb) if is_17ch else build_15ch_gpu(qb, mb, mdb, H, W)
                logits, _ = model(x)
                loss = (F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw, reduction="none") * wb).mean()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()

    model.eval()
    out_1x, out_4x = {}, {}
    with torch.no_grad():
        for ef, va_idx in eval_idx_map.items():
            p1 = np.zeros(len(va_idx), dtype=np.float64)
            p4 = np.zeros(len(va_idx), dtype=np.float64)
            for i in range(0, len(va_idx), 64):
                bi = va_idx[i:i + 64]
                qb = torch.from_numpy(Q_flat[bi]).to(device)
                sb = torch.from_numpy(S_flat[bi]).long().to(device)
                mb = med_t[sb]; mdb = mad_t[sb]
                probs = []
                for flips in ([], [3], [2], [2, 3]):
                    q_t = torch.flip(qb, dims=flips) if flips else qb
                    m_t = torch.flip(mb, dims=flips) if flips else mb
                    md_t = torch.flip(mdb, dims=flips) if flips else mdb
                    with torch.amp.autocast("cuda"):
                        x = build_17ch_gpu(q_t, m_t, md_t) if is_17ch else build_15ch_gpu(q_t, m_t, md_t, H, W)
                        logits, _ = model(x)
                    pr = torch.sigmoid(logits).float()
                    pa = 1.0 - (1.0 - pr[:, 0]) * (1.0 - pr[:, 1])
                    probs.append(pa)
                p1[i:i + len(bi)] = probs[0].cpu().numpy()
                p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
            out_1x[ef] = p1
            out_4x[ef] = p4
    del model; torch.cuda.empty_cache()
    return out_1x, out_4x

def train_fdss_split(tr_idx, eval_idx_map, med_t, mad_t, epochs=30, lr=1.2e-3, seed=101):
    set_seed(seed)
    model = FDSSNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    w_tr = np.ones(len(tr_idx), dtype=np.float32)
    w_tr[HN_f[tr_idx] > 0.5] = 3.5
    pw = torch.tensor([5.0, 7.0, 4.0], device=device)
    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_idx))
        for i in range(0, len(perm), 48):
            bi = tr_idx[perm[i:i + 48]]
            qb = torch.from_numpy(Q_flat[bi]).to(device, non_blocking=True)
            sb = torch.from_numpy(S_flat[bi]).long().to(device, non_blocking=True)
            mb = med_t[sb]; mdb = mad_t[sb]
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[3]); mb = torch.flip(mb, dims=[3]); mdb = torch.flip(mdb, dims=[3])
            if np.random.rand() < 0.5:
                qb = torch.flip(qb, dims=[2]); mb = torch.flip(mb, dims=[2]); mdb = torch.flip(mdb, dims=[2])
            yb = torch.stack([torch.from_numpy(Yd_f[bi]), torch.from_numpy(Yb_f[bi]), torch.from_numpy(Ya_f[bi])], dim=1).to(device)
            wb = torch.from_numpy(w_tr[perm[i:i + 48]]).to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(qb, mb, mdb)
                loss = (F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw, reduction="none") * wb).mean()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()

    model.eval()
    out_1x, out_4x = {}, {}
    with torch.no_grad():
        for ef, va_idx in eval_idx_map.items():
            p1 = np.zeros(len(va_idx), dtype=np.float64)
            p4 = np.zeros(len(va_idx), dtype=np.float64)
            for i in range(0, len(va_idx), 64):
                bi = va_idx[i:i + 64]
                qb = torch.from_numpy(Q_flat[bi]).to(device)
                sb = torch.from_numpy(S_flat[bi]).long().to(device)
                mb = med_t[sb]; mdb = mad_t[sb]
                probs = []
                for flips in ([], [3], [2], [2, 3]):
                    q_t = torch.flip(qb, dims=flips) if flips else qb
                    m_t = torch.flip(mb, dims=flips) if flips else mb
                    md_t = torch.flip(mdb, dims=flips) if flips else mdb
                    with torch.amp.autocast("cuda"):
                        logits = model(q_t, m_t, md_t)
                    probs.append(torch.sigmoid(logits[:, 2]).float())
                p1[i:i + len(bi)] = probs[0].cpu().numpy()
                p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
            out_1x[ef] = p1
            out_4x[ef] = p4
    del model; torch.cuda.empty_cache()
    return out_1x, out_4x

def run_split_bundle(excl_folds):
    """
    Train all upstream components STRICTLY on folds NOT in excl_folds,
    and evaluate on every fold in excl_folds. Caches per-split outputs safely.
    """
    tag = "_".join(str(x) for x in excl_folds)
    cache_path = os.path.join(CACHE_DIR, f"split_excl_{tag}.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        bundle = {}
        for ef in excl_folds:
            bundle[ef] = {k[len(f"f{ef}_"):]: z[k] for k in z.files if k.startswith(f"f{ef}_")}
        print(f"  [Split excl={excl_folds}] loaded from cache {cache_path}", flush=True)
        return bundle

    ts = time.time()
    excl_set = set(excl_folds)
    tr_b_mask = np.array([(b % 5) not in excl_set for b in valid_bnums], dtype=bool)
    tr_idx = np.where(~np.isin(F_flat, list(excl_set)))[0]
    eval_b_lists = {ef: np.where((valid_bnums % 5) == ef)[0].tolist() for ef in excl_folds}
    eval_idx_map = {ef: np.where(F_flat == ef)[0] for ef in excl_folds}
    # Assert strict disjointness
    for ef, va_idx in eval_idx_map.items():
        assert len(np.intersect1d(tr_idx, va_idx)) == 0

    med_t, mad_t = build_templates_strict(tr_b_mask)
    s128_1x, s128_4x = train_cnn_split(tr_idx, eval_idx_map, med_t, mad_t, 128, 256, False, 28, 1.2e-3, 42)
    s192_1x, s192_4x = train_cnn_split(tr_idx, eval_idx_map, med_t, mad_t, 192, 384, False, 28, 1.0e-3, 77)
    hr22_1x, hr22_4x = train_cnn_split(tr_idx, eval_idx_map, med_t, mad_t, 224, 420, True,  28, 1.0e-3, 123)
    fdss_1x, fdss_4x = train_fdss_split(tr_idx, eval_idx_map, med_t, mad_t, 30, 1.2e-3, 101)

    # Boundary-masked local-shift banks & residual verifier heads (DINOv2-L + WRN50-2)
    y_tr_b  = Y_any[tr_b_mask].reshape(-1)
    hn_tr_b = HN[tr_b_mask].reshape(-1)
    d_tr_pk, d_ev_pks = compute_boundary_masked_residuals(FEATS_D, tr_b_mask, eval_b_lists, r=2)
    w_tr_pk, w_ev_pks = compute_boundary_masked_residuals(FEATS_W, tr_b_mask, eval_b_lists, r=2)
    res_d = fit_predict_residual_head(d_tr_pk, y_tr_b, hn_tr_b, d_ev_pks)
    res_w = fit_predict_residual_head(w_tr_pk, y_tr_b, hn_tr_b, w_ev_pks)

    bundle = {}
    save_dict = {}
    for ef in excl_folds:
        rec = {
            "s128_1x": s128_1x[ef], "s128_4x": s128_4x[ef],
            "s192_1x": s192_1x[ef], "s192_4x": s192_4x[ef],
            "hr22_1x": hr22_1x[ef], "hr22_4x": hr22_4x[ef],
            "fdss_1x": fdss_1x[ef], "fdss_4x": fdss_4x[ef],
            "d_t1": d_ev_pks[ef]["t1"].reshape(-1),
            "d_t3": d_ev_pks[ef]["t3"].reshape(-1),
            "w_t1": w_ev_pks[ef]["t1"].reshape(-1),
            "w_t3": w_ev_pks[ef]["t3"].reshape(-1),
            "res_d": res_d[ef],
            "res_w": res_w[ef],
        }
        bundle[ef] = rec
        for k, v in rec.items():
            save_dict[f"f{ef}_{k}"] = v
    np.savez_compressed(cache_path, **save_dict)
    print(f"  [Split excl={excl_folds}] finished in {time.time() - ts:.1f}s (cached)", flush=True)
    del med_t, mad_t; torch.cuda.empty_cache(); gc.collect()
    return bundle

# ==============================================================================
# STEP 2: RUN ALL 10 INNER 3-FOLD SPLITS + 5 OUTER 4-FOLD SPLITS
# ==============================================================================
print("\n[Step 2a] Running 10 distinct 3-fold inner splits C(5,2) = 10...", flush=True)
inner_cache = {}
for fa, fb in itertools.combinations(range(5), 2):
    inner_cache[(fa, fb)] = run_split_bundle((fa, fb))

print("\n[Step 2b] Running 5 outer 4-fold splits...", flush=True)
outer_cache = {}
for f_out in range(5):
    outer_cache[f_out] = run_split_bundle((f_out,))[f_out]

# ==============================================================================
# STEP 3: STRICTLY ISOLATED OUTER FUSION & THRESHOLD LOCKING
# ==============================================================================
def fit_nonneg_logreg(X_tr, y_tr, reg_l2=0.5):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xn = (X_tr - mu) / sd
    d = Xn.shape[1]
    w0 = np.full(d, 1.0 / d)
    def loss_fn(params):
        w, b = params[:d], params[d]
        z = Xn @ w + b
        bce = np.mean(np.logaddexp(0.0, z) - y_tr * z)
        return float(bce + reg_l2 * np.sum((w - w0) ** 2))
    bounds = [(0.0, 4.0)] * d + [(-10.0, 10.0)]
    res = minimize(loss_fn, np.concatenate([w0, [-1.5]]), method="L-BFGS-B", bounds=bounds)
    return res.x[:d], res.x[d], mu, sd

def make_features(rec, mode, tta_sfx):
    s128 = lg(rec[f"s128_{tta_sfx}"])
    s192 = lg(rec[f"s192_{tta_sfx}"])
    hr22 = lg(rec[f"hr22_{tta_sfx}"])
    fdss = lg(rec[f"fdss_{tta_sfx}"])
    dt1, dt3, wt1, wt3 = rec["d_t1"], rec["d_t3"], rec["w_t1"], rec["w_t3"]
    rd, rw = lg(rec["res_d"]), lg(rec["res_w"])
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

def evaluate_outer_isolated(mode, tta_sfx, equal_weight=False, reg_grid=(0.05, 0.2, 0.5, 1.0, 2.5, 5.0)):
    """
    For each outer fold f_out:
      - Assemble genuine inner-OOF matrix X_in on folds != f_out using inner_cache[(min,max)][f_in]
        (ZERO access to f_out!)
      - Select reg_l2 via inner 4-fold CV strictly on X_in, compute inner-OOF fused scores p_in_oof
      - Lock thresholds (1.65% connector quantile AND Q85 defect-free board quantile) STRICTLY on p_in_oof
      - Fit final weights on X_in, evaluate ONCE on outer_cache[f_out] using locked thresholds!
    """
    oof_scores = np.zeros(n_tot, dtype=np.float64)
    lock165_pred = np.zeros(n_tot, dtype=bool)
    lockq85_brd_pred = np.zeros(N, dtype=bool)
    lockq85_conn_pred = np.zeros(n_tot, dtype=bool)
    per_fold_report = []

    for f_out in range(5):
        va_out_idx = np.where(F_flat == f_out)[0]
        va_out_brds = np.where((valid_bnums % 5) == f_out)[0]
        inner_folds = [k for k in range(5) if k != f_out]

        # Assemble genuine inner-OOF matrix strictly without f_out
        X_in_parts, y_in_parts, f_in_parts, b_in_parts = [], [], [], []
        for f_in in inner_folds:
            pair = (min(f_out, f_in), max(f_out, f_in))
            rec = inner_cache[pair][f_in]
            idx_k = np.where(F_flat == f_in)[0]
            X_in_parts.append(make_features(rec, mode, tta_sfx))
            y_in_parts.append(Ya_f[idx_k])
            f_in_parts.append(np.full(len(idx_k), f_in, dtype=np.int32))
            b_in_parts.append(B_flat[idx_k])

        X_in = np.concatenate(X_in_parts, axis=0)
        y_in = np.concatenate(y_in_parts, axis=0)
        f_in_arr = np.concatenate(f_in_parts, axis=0)
        b_in_arr = np.concatenate(b_in_parts, axis=0)
        X_out = make_features(outer_cache[f_out], mode, tta_sfx)

        if equal_weight:
            # Equal-weight standardization strictly inside tr_out
            p_in_oof = np.zeros(len(y_in), dtype=np.float64)
            for f_in in inner_folds:
                m_tr = f_in_arr != f_in
                m_va = f_in_arr == f_in
                mu_i = X_in[m_tr].mean(axis=0, keepdims=True)
                sd_i = np.maximum(X_in[m_tr].std(axis=0, keepdims=True), 1e-4)
                p_in_oof[m_va] = sig(((X_in[m_va] - mu_i) / sd_i).mean(axis=1))
            mu = X_in.mean(axis=0, keepdims=True)
            sd = np.maximum(X_in.std(axis=0, keepdims=True), 1e-4)
            p_out = sig(((X_out - mu) / sd).mean(axis=1))
            sel_reg, w_norm = None, [round(1.0 / X_in.shape[1], 3)] * X_in.shape[1]
        else:
            best_reg, best_pr, best_in_p = reg_grid[0], -1.0, None
            for reg in reg_grid:
                in_p = np.zeros(len(y_in), dtype=np.float64)
                for f_in in inner_folds:
                    m_tr = f_in_arr != f_in
                    m_va = f_in_arr == f_in
                    w_i, b_i, mu_i, sd_i = fit_nonneg_logreg(X_in[m_tr], y_in[m_tr], reg_l2=reg)
                    in_p[m_va] = sig(((X_in[m_va] - mu_i) / sd_i) @ w_i + b_i)
                pr_i = average_precision_score(y_in > 0.5, in_p)
                if pr_i > best_pr:
                    best_pr, best_reg, best_in_p = pr_i, reg, in_p
            p_in_oof = best_in_p
            w, b, mu, sd = fit_nonneg_logreg(X_in, y_in, reg_l2=best_reg)
            p_out = sig(((X_out - mu) / sd) @ w + b)
            sel_reg = best_reg
            w_norm = (w / max(w.sum(), 1e-8)).round(3).tolist()

        # Lock connector upper-1.65% threshold STRICTLY on p_in_oof normals
        thr_165 = float(np.quantile(p_in_oof[y_in < 0.5], 0.9835))

        # Lock board-level Q85 threshold STRICTLY on defect-free boards in tr_out
        nrm_in_brd_max = []
        for bn in np.unique(b_in_arr):
            m_b = (b_in_arr == bn)
            if y_in[m_b].sum() == 0:
                nrm_in_brd_max.append(float(p_in_oof[m_b].max()))
        thr_q85 = float(np.quantile(nrm_in_brd_max, 0.85))

        # Apply ONCE to untouched outer fold f_out
        oof_scores[va_out_idx] = p_out
        pr165_f = p_out >= thr_165
        prq85_f = p_out >= thr_q85
        lock165_pred[va_out_idx] = pr165_f
        lockq85_conn_pred[va_out_idx] = prq85_f
        lockq85_brd_pred[va_out_brds] = prq85_f.reshape(len(va_out_brds), R).any(axis=1)

        # Per-fold stats
        yt_f = Ya_f[va_out_idx] > 0.5
        p2_165 = pr165_f.reshape(len(va_out_brds), R)
        y2_f = Y_any[va_out_brds] > 0.5
        def_f = y2_f.any(axis=1)
        nrm_f = ~def_f
        per_fold_report.append({
            "outer_fold": f_out,
            "board_ids": [int(x) for x in valid_bnums[va_out_brds]],
            "selected_reg": sel_reg,
            "norm_weights": w_norm,
            "locked_thr_165": round(thr_165, 5),
            "locked_thr_q85": round(thr_q85, 5),
            "roc": round(100.0 * float(roc_auc_score(yt_f, p_out)), 2),
            "ap": round(100.0 * float(average_precision_score(yt_f, p_out)), 2),
            "locked165_rec": round(100.0 * float(pr165_f[yt_f].sum() / yt_f.sum()), 2),
            "locked165_fpr": round(100.0 * float(pr165_f[~yt_f].sum() / (~yt_f).sum()), 2),
            "locked165_fp": int(pr165_f[~yt_f].sum()),
            "locked165_def_brds": f"{int((p2_165 & y2_f)[def_f].any(axis=1).sum())}/{int(def_f.sum())}",
            "locked165_nrm_fa": f"{int(p2_165[nrm_f].any(axis=1).sum())}/{int(nrm_f.sum())}",
            "locked165_glare_fp": int((pr165_f & (HN_f[va_out_idx] > 0.5)).sum()),
        })

    # Aggregate across all 5 untouched outer folds
    yt = Ya_f > 0.5
    p2_165_all = lock165_pred.reshape(N, R)
    p2_q85_all = lockq85_conn_pred.reshape(N, R)
    y2_all = Y_any > 0.5

    # Retrospective pooled FP<=30 (explicitly labeled retrospective!)
    order = np.argsort(-oof_scores, kind="mergesort")
    sc_s, yt_s = oof_scores[order], yt[order]
    ch = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cfp = np.cumsum(~yt_s)[ch]
    vi = int(np.where(cfp <= 30)[0][-1])
    pred_r30 = oof_scores >= float(sc_s[ch[vi]])
    p2_r30 = pred_r30.reshape(N, R)

    summary = {
        "roc": round(100.0 * float(roc_auc_score(yt, oof_scores)), 2),
        "ap": round(100.0 * float(average_precision_score(yt, oof_scores)), 2),
        "retrospective_pooled_fp30": {
            "recall": round(100.0 * float(pred_r30[yt].sum() / yt.sum()), 2),
            "tp": int(pred_r30[yt].sum()),
            "fp": int(pred_r30[~yt].sum()),
            "correct_slot_brds": int((p2_r30 & y2_all)[def_brds].any(axis=1).sum()),
            "nrm_brds_fa": int(p2_r30[nrm_brds].any(axis=1).sum()),
            "glare_fp": int((pred_r30 & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((pred_r30 & (Yd_f > 0.5)).sum() / (Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((pred_r30 & (Yb_f > 0.5)).sum() / (Yb_f > 0.5).sum()), 2),
        },
        "true_isolated_locked_165": {
            "recall": round(100.0 * float(lock165_pred[yt].sum() / yt.sum()), 2),
            "tp": int(lock165_pred[yt].sum()),
            "fp": int(lock165_pred[~yt].sum()),
            "actual_fpr": round(100.0 * float(lock165_pred[~yt].sum() / (~yt).sum()), 2),
            "correct_slot_brds": int((p2_165_all & y2_all)[def_brds].any(axis=1).sum()),
            "nrm_brds_fa": int(p2_165_all[nrm_brds].any(axis=1).sum()),
            "glare_fp": int((lock165_pred & (HN_f > 0.5)).sum()),
            "dmg_recall": round(100.0 * float((lock165_pred & (Yd_f > 0.5)).sum() / (Yd_f > 0.5).sum()), 2),
            "deb_recall": round(100.0 * float((lock165_pred & (Yb_f > 0.5)).sum() / (Yb_f > 0.5).sum()), 2),
        },
        "true_isolated_board_q85": {
            "board_recall": round(100.0 * float(lockq85_brd_pred[def_brds].sum() / len(def_brds)), 2),
            "board_hits": int(lockq85_brd_pred[def_brds].sum()),
            "correct_slot_brds": int((p2_q85_all & y2_all)[def_brds].any(axis=1).sum()),
            "nrm_brds_fa": int(lockq85_brd_pred[nrm_brds].sum()),
            "nrm_brds_fa_pct": round(100.0 * float(lockq85_brd_pred[nrm_brds].sum() / len(nrm_brds)), 2),
            "conn_recall": round(100.0 * float(lockq85_conn_pred[yt].sum() / yt.sum()), 2),
            "conn_fpr": round(100.0 * float(lockq85_conn_pred[~yt].sum() / (~yt).sum()), 2),
        },
        "per_fold": per_fold_report,
    }
    return summary, oof_scores

def paired_bootstrap_vs(sc_a, sc_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a2, b2, y2 = sc_a.reshape(N, R), sc_b.reshape(N, R), (Y_any > 0.5)
    dap, dr30 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y2[idx].reshape(-1)
        if yb.sum() == 0 or (~yb).sum() == 0:
            continue
        sa, sb = a2[idx].reshape(-1), b2[idx].reshape(-1)
        dap.append(100.0 * (average_precision_score(yb, sa) - average_precision_score(yb, sb)))
        def r30(s):
            o = np.argsort(-s, kind="mergesort")
            ys = yb[o]
            v = np.where(np.cumsum(~ys) <= 30)[0]
            return 100.0 * float(ys[:v[-1] + 1].sum() / yb.sum()) if len(v) > 0 else 0.0
        dr30.append(r30(sa) - r30(sb))
    dap, dr30 = np.array(dap), np.array(dr30)
    raw_dap = round(100.0 * float(average_precision_score(Y_any.reshape(-1) > 0.5, sc_a) - average_precision_score(Y_any.reshape(-1) > 0.5, sc_b)), 2)
    return {
        "raw_delta_ap_pp": raw_dap,
        "boot_mean_delta_ap_pp": round(float(dap.mean()), 2),
        "p_ap": round(float(2.0 * min((dap <= 0).mean(), (dap >= 0).mean())), 4),
        "ci95_ap": [round(float(np.quantile(dap, 0.025)), 2), round(float(np.quantile(dap, 0.975)), 2)],
        "boot_mean_delta_r30_pp": round(float(dr30.mean()), 2),
        "p_r30": round(float(2.0 * min((dr30 <= 0).mean(), (dr30 >= 0).mean())), 4),
    }

results = {
    "gpu": torch.cuda.get_device_name(0),
    "protocol": "Truly outer-fold isolated 5x4 end-to-end nested CV (templates, CNNs, FDSS, boundary-masked r=2 banks, residual verifier heads, fusion weights, and thresholds strictly inside outer training folds)",
    "outer_fold_board_ids": outer_fold_board_ids,
    "tta_4x": {},
    "no_tta_1x": {},
    "bootstraps": {},
}
oof_save = {"valid_bnums": valid_bnums, "Y_any": Y_any, "Y_dmg": Y_dmg, "Y_deb": Y_deb, "HN": HN}

for tta_key, tta_sfx in [("tta_4x", "4x"), ("no_tta_1x", "1x")]:
    scores_map = {}
    for mode, eqw, label in [
        ("Branch1",            False, "Branch1_Nested"),
        ("Lite_Scalar",        False, "Lite_Scalar_Nested"),
        ("Lite_Residual",      False, "Lite_Residual_Nested"),
        ("Lite_Scalar_FDSS",   False, "Lite_Scalar_FDSS_Nested"),
        ("Lite_Residual_FDSS", False, "Lite_Residual_FDSS_Nested"),
        ("Branch1",            True,  "Branch1_EqualWt"),
        ("Lite_Residual_FDSS", True,  "Lite_Residual_FDSS_EqualWt"),
    ]:
        summ, sc = evaluate_outer_isolated(mode, tta_sfx, equal_weight=eqw)
        results[tta_key][label] = summ
        scores_map[label] = sc
        oof_save[f"{tta_sfx}_{label}"] = sc.reshape(N, R).astype(np.float32)
        l165 = summ["true_isolated_locked_165"]
        r30 = summ["retrospective_pooled_fp30"]
        bq = summ["true_isolated_board_q85"]
        print(
            f"  [{tta_key:9s}] {label:28s}: ROC={summ['roc']:5.2f} AP={summ['ap']:5.2f} | "
            f"RetroR30={r30['recall']:5.2f} (B={r30['correct_slot_brds']}/144, FA={r30['nrm_brds_fa']}/35) | "
            f"TrueLock165={l165['recall']:5.2f} (FPR={l165['actual_fpr']:4.2f}%, B={l165['correct_slot_brds']}/144, FA={l165['nrm_brds_fa']}/35, Gl={l165['glare_fp']}/22) | "
            f"TrueQ85={bq['board_recall']:5.2f} ({bq['correct_slot_brds']}/144, FA={bq['nrm_brds_fa']}/35)",
            flush=True,
        )
    results["bootstraps"][f"{tta_key}_LiteScalar_vs_B1"]       = paired_bootstrap_vs(scores_map["Lite_Scalar_Nested"], scores_map["Branch1_Nested"])
    results["bootstraps"][f"{tta_key}_LiteResidual_vs_B1"]     = paired_bootstrap_vs(scores_map["Lite_Residual_Nested"], scores_map["Branch1_Nested"])
    results["bootstraps"][f"{tta_key}_LiteScalarFDSS_vs_B1"]   = paired_bootstrap_vs(scores_map["Lite_Scalar_FDSS_Nested"], scores_map["Branch1_Nested"])
    results["bootstraps"][f"{tta_key}_LiteResidualFDSS_vs_B1"] = paired_bootstrap_vs(scores_map["Lite_Residual_FDSS_Nested"], scores_map["Branch1_Nested"])

results["total_seconds"] = round(time.time() - t0, 1)
with open(OUT_JSON, "w", encoding="utf-8") as fp:
    json.dump(results, fp, indent=2)
np.savez_compressed(OUT_NPZ, **oof_save)
print(f"\n=== TRUE 5x4 ISOLATED E2E COMPLETE in {results['total_seconds']}s -> {OUT_JSON} ===", flush=True)
print("Bootstraps:", json.dumps(results["bootstraps"], indent=2), flush=True)
