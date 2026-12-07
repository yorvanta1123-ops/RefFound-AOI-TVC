# -*- coding: utf-8 -*-
"""
TVC TRUE END-TO-END RAM-TO-SCORE FULL-BOARD LATENCY BENCHMARK ON RTX A5000
==========================================================================
Eliminates ALL synthetic/random-tensor timing approximations:
  - Uses the EXACT saved Outer Fold 0 checkpoints (sod128, sod192, hr224, fdss,
    reshead_dinov2l, reshead_wrn50, preproc_templates, fusion_and_thresholds)
    produced by exp_tvc_zero_leak_5x4_e2e.py.
  - Builds the REAL Fold 0 training-only normal feature banks on GPU from the
    actual 144 Fold 0 training boards (zero torch.randn tensors!).
  - Preloads all 35 REAL 20 MP Lot-II Outer Fold 0 test board PNGs into RAM,
    warms up on 5 distinct boards, and measures true end-to-end RAM-to-score
    wall-clock latency across 30 distinct real test boards from raw 20 MP image
    in host RAM -> Stage-1 ORB+RANSAC -> Stage-2 10-slot fine alignment + Eq.(3)
    photometric gain -> Optical CNNs + FDSS (both 1x and 4-flip TTA) -> frozen
    DINOv2-L & WRN50-2 extraction -> boundary-masked r=2 local-shift matching
    against real banks -> real residual verifier heads (LR + 3-seed MLP) ->
    logit fusion + locked threshold decision -> final per-connector & board score!
  - Verifies numerical agreement of the timed outputs against the published
    zero-leakage 1,790-row CSV (Fold 0 boards).
"""
import os, sys, re, gc, glob, json, time, csv
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/home/gongwl/.cache/torch"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize
import timm

BASE    = "/home/gongwl/dsp_a5000_exp"
V7_TOOL = os.path.join(BASE, "v7_tool")
RAW_DIR = "/home/gongwl/photo/RO"
OUT_DIR = "/home/gongwl/tvc_exp"
WT_DIR  = os.path.join(OUT_DIR, "zero_leak_5x4_outer_weights")
OUT_JS  = os.path.join(OUT_DIR, "tvc_real_ram_to_score_timing.json")
CSV_IN  = os.path.join(OUT_DIR, "tvc_zero_leak_5x4_per_connector_scores.csv")

sys.path.insert(0, V7_TOOL)
sys.path.insert(0, OUT_DIR)
from infer_ro_back_v7 import (
    imread_unicode, grad_mag_f32, BoardAligner,
    RefDiffNetV6DualClass, FullResCenterNetFPNV7,
)

device = torch.device("cuda")
assert torch.cuda.is_available()
torch.backends.cudnn.benchmark = True

# Re-declare lightweight modules identically to exp_tvc_zero_leak_5x4_e2e.py
sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0
sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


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


print("=== REAL END-TO-END RAM-TO-SCORE FULL-BOARD TIMING (OUTER FOLD 0) ===", flush=True)
t0 = time.time()

# 1. Load metadata, Fold 0 templates, exact Fold 0 weights, and Fold 0 fusion/thresholds
kr_meta = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr_meta["valid_bnums"].astype(np.int32)
Y_any = kr_meta["Y_any"].astype(np.float32)
del kr_meta

weights_dir = os.path.join(V7_TOOL, "weights")
ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
sites = {s["refdes"]: s for s in json.loads(str(ref_npz["sites_json"]))}
refs = list(ref_npz["refs"])
anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
del ref_npz
aligner = BoardAligner(anchor_path, ref_pack_dummy)

pre0 = np.load(os.path.join(WT_DIR, "outer_fold0_preproc_templates.npz"))
tpl_grad_0 = pre0["tpl_grad_0"]
rot_gray_180 = pre0["rot_gray_180"]
M_phot = pre0["M_phot"]
med_t = torch.from_numpy(pre0["med_t"]).to(device)
mad_t = torch.from_numpy(pre0["mad_t"]).to(device)
tr_bnums = set(int(x) for x in pre0["tr_bnums"])
ev_bnums = [int(x) for x in pre0["eval_bnums"]]
fusion0 = json.load(open(os.path.join(WT_DIR, "outer_fold0_fusion_and_thresholds.json")))

hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
PAD180, H_C, W_C, H_F, W_F = 28, 230, 430, 224, 420

png_map = {}
for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
    m = re.search(r"-(\d+)-BACK", os.path.basename(p))
    if m:
        png_map[int(m.group(1))] = p

# Load exact Fold 0 models onto GPU
def load_cnn(fn, is17):
    ck = torch.load(os.path.join(WT_DIR, fn), map_location="cpu", weights_only=False)
    m = (FullResCenterNetFPNV7() if is17 else RefDiffNetV6DualClass(width=1.25)).to(device)
    m.load_state_dict(ck["state_dict"], strict=True); m.eval()
    return m

m_s128 = load_cnn("outer_fold0_sod128.pt", False)
m_s192 = load_cnn("outer_fold0_sod192.pt", False)
m_hr22 = load_cnn("outer_fold0_hr224.pt", True)
ck_fdss = torch.load(os.path.join(WT_DIR, "outer_fold0_fdss.pt"), map_location="cpu", weights_only=False)
m_fdss = FDSSNet().to(device); m_fdss.load_state_dict(ck_fdss["state_dict"], strict=True); m_fdss.eval()

def load_reshead(fn):
    ck = torch.load(os.path.join(WT_DIR, fn), map_location="cpu", weights_only=False)
    mlps = []
    for sd in ck["mlp_state_dicts"]:
        mm = ResHeadMLP(ck["d_e"], ck["d_t"]).to(device)
        mm.load_state_dict(sd, strict=True); mm.eval()
        mlps.append(mm)
    return {
        "scaler_mean": ck["scaler_mean"], "scaler_scale": ck["scaler_scale"],
        "lr_coef": ck["lr_coef"].ravel(), "lr_intercept": float(ck["lr_intercept"].ravel()[0]),
        "mlps": mlps,
    }

rh_dino = load_reshead("outer_fold0_reshead_dinov2l.pt")
rh_wrn  = load_reshead("outer_fold0_reshead_wrn50.pt")

dino = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval()
wrn  = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2,)).to(device).eval()

M_phot_lum = [M_phot[s].mean(axis=0) for s in range(10)]
M_phot_vld = [(l > 0.031) & (l < 0.667) for l in M_phot_lum]


def preprocess_raw_board(raw_bgr):
    """Exact Stage-1 + Stage-2 + Eq.(3) photometric gain from a 20 MP image already in RAM."""
    t_s1 = time.perf_counter()
    M, is_rot, _ = aligner.register_board(raw_bgr)
    padded_b = []
    for ri, ref in enumerate(refs):
        sb = sites[ref]["box"]
        M_p = M.copy(); M_p[0, 2] -= (sb[0] - PAD180); M_p[1, 2] -= (sb[1] - PAD180)
        padded_b.append(cv2.warpAffine(raw_bgr, M_p, (W_C + 2 * PAD180, H_C + 2 * PAD180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    dt_s1 = (time.perf_counter() - t_s1) * 1000.0

    t_s2 = time.perf_counter()
    Q10 = np.zeros((10, 3, H_F, W_F), dtype=np.float32)
    for s in range(10):
        pp = padded_b[s]
        if not is_rot:
            center = pp[PAD180:PAD180 + H_C, PAD180:PAD180 + W_C]
            g_cur = grad_mag_f32(center) * hann
            (dx, dy), _ = cv2.phaseCorrelate(tpl_grad_0[s], g_cur)
            sx = float(np.clip(-dx, -10.0, 10.0))
            sy = float(np.clip(-dy, -10.0, 10.0))
            M_sub = np.array([[1.0, 0.0, -PAD180 + sx], [0.0, 1.0, -PAD180 + sy]], dtype=np.float64)
        else:
            pg = cv2.cvtColor(pp, cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(pg, rot_gray_180[s], cv2.TM_CCOEFF_NORMED)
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
            M_sub = np.array([[1.0, 0.0, -PAD180 + float(PAD180 - sx_f)], [0.0, 1.0, -PAD180 + float(PAD180 - sy_f)]], dtype=np.float64)
        fine_230 = cv2.warpAffine(pp, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        q = fine_230[3:227, 5:425, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        ql = q.mean(axis=0)
        vm = M_phot_vld[s] & (ql > 0.031) & (ql < 0.667)
        gain = float(np.clip(float((M_phot_lum[s] * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55)) if int(vm.sum()) > 200 else 1.0
        Q10[s] = np.clip(q * gain, 0.0, 1.0)
    dt_s2 = (time.perf_counter() - t_s2) * 1000.0
    return Q10, dt_s1, dt_s2


# 2. Build REAL Fold 0 training normal feature banks on GPU from the 144 real Fold 0 training boards
print("Building REAL Fold 0 training-only normal feature banks from 144 training boards...", flush=True)
bank_d_list = [[] for _ in range(10)]
bank_w_list = [[] for _ in range(10)]
with torch.no_grad():
    for bi, bn in enumerate(valid_bnums):
        if int(bn) not in tr_bnums:
            continue
        im = imread_unicode(png_map[int(bn)])
        Q10, _, _ = preprocess_raw_board(im)
        qt = torch.from_numpy(Q10).to(device)
        xd = (F.interpolate(qt, size=(336, 630), mode="bilinear", align_corners=False) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            od = dino.forward_intermediates(xd, indices=[11, 17], intermediates_only=True)
            ow = wrn((qt - IM_MEAN) / IM_STD)[0].float()
        fd = F.normalize(0.5 * (F.normalize(od[0].float(), dim=1) + F.normalize(od[1].float(), dim=1)), dim=1).half()
        fw = F.normalize(ow, dim=1).half()
        for s in range(10):
            if Y_any[bi, s] < 0.5:
                bank_d_list[s].append(fd[s].cpu())
                bank_w_list[s].append(fw[s].cpu())

# Pre-organize real normal banks resident on GPU in static (HW, C, M) layout (zero per-board bank copies)
def pack_hwcm(blist):
    out = []
    for s in range(10):
        t = torch.stack(blist[s], dim=0).to(device)  # (M, C, H, W)
        M, C, H, W = t.shape
        out.append(t.permute(2, 3, 1, 0).reshape(H * W, C, M).contiguous())
    return out

bank_d_hwcm = pack_hwcm(bank_d_list)
bank_w_hwcm = pack_hwcm(bank_w_list)
del bank_d_list, bank_w_list
bank_sizes = [int(b.shape[2]) for b in bank_d_hwcm]
print(f"Real Fold 0 normal banks ready in {time.time() - t0:.1f}s | per-slot M_s = {bank_sizes}", flush=True)

# Pre-compute coordinate masks for boundary-masked r=2 local shift matching (query-shifted bmm against static bank)
shifts_r2 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]


def build_shift_meta(H, W):
    HW = H * W
    idx = torch.arange(HW, device=device)
    yy, xx = idx // W, idx % W
    sh_dy_t = torch.tensor([s[0] for s in shifts_r2], device=device)
    sh_dx_t = torch.tensor([s[1] for s in shifts_r2], device=device)
    ry_all = yy.unsqueeze(1) - sh_dy_t.unsqueeze(0)  # (HW, 25)
    rx_all = xx.unsqueeze(1) - sh_dx_t.unsqueeze(0)  # (HW, 25)
    bad_mask = (ry_all < 0) | (ry_all >= H) | (rx_all < 0) | (rx_all >= W)
    src_idx = (ry_all % H) * W + (rx_all % W)  # (HW, 25)
    arange_25 = torch.arange(len(shifts_r2), device=device).unsqueeze(0).expand(HW, -1)
    return HW, H, W, yy, xx, src_idx, arange_25, bad_mask, sh_dy_t, sh_dx_t


META_D = build_shift_meta(24, 45)
META_W = build_shift_meta(28, 53)


@torch.no_grad()
def match_and_reshead_10slots(q_10chw, bank_hwcm_list, meta, rh_bundle):
    HW, H, W, yy, xx, src_idx, arange_25, bad_mask, sh_dy_t, sh_dx_t = meta
    _, C, _, _ = q_10chw.shape
    qs_all = np.zeros((10, C), dtype=np.float32)
    ds_all = np.zeros((10, C), dtype=np.float32)
    st_all = np.zeros((10, 8), dtype=np.float32)
    t1_all = np.zeros(10, dtype=np.float64)
    t3_all = np.zeros(10, dtype=np.float64)
    k1 = max(1, int(round(0.01 * (H - 2) * (W - 2))))

    t_match = time.perf_counter()
    for s in range(10):
        b_hwcm = bank_hwcm_list[s]  # (HW, C, M) static contiguous fp16 bank
        M = b_hwcm.shape[2]
        q_s = q_10chw[s]  # (C, H, W)
        q25 = torch.stack([
            torch.roll(q_s, shifts=(-dy, -dx), dims=(1, 2)) if (dy or dx) else q_s
            for dy, dx in shifts_r2
        ], dim=0).permute(2, 3, 0, 1).reshape(HW, 25, C).contiguous()
        sims_r = torch.bmm(q25, b_hwcm)  # (HW, 25, M)
        sims_q = sims_r[src_idx, arange_25]  # (HW, 25, M)
        sims_q[bad_mask] = -2.0
        sims_flat = sims_q.reshape(HW, 25 * M)
        top3_vals, top3_idx = torch.topk(sims_flat, k=3, dim=1)
        best_idx = top3_idx[:, 0]
        best_sh = best_idx // M
        best_m = best_idx % M
        ry = (yy - sh_dy_t[best_sh]).clamp(0, H - 1)
        rx = (xx - sh_dx_t[best_sh]).clamp(0, W - 1)
        best_ref = b_hwcm[ry * W + rx, :, best_m].reshape(H, W, C).permute(2, 0, 1)
        dist = (1.0 - top3_vals.float().mean(dim=1)).clamp(0.0, 2.0).reshape(H, W)
        inner = dist[1:-1, 1:-1].reshape(-1)
        s_sorted, _ = torch.sort(inner)
        q95_idx = int(0.95 * (inner.shape[0] - 1))
        st_all[s] = torch.stack([
            s_sorted[-1], s_sorted[-3:].mean(), s_sorted[-5:].mean(), s_sorted[-10:].mean(),
            inner.mean(), inner.std(), s_sorted[q95_idx], s_sorted[-1] - inner.mean(),
        ]).cpu().numpy()
        t1_all[s] = float(s_sorted[-k1:].mean().item())
        t3_all[s] = float(s_sorted[-3:].mean().item())
        arg_in = int(torch.argmax(inner).item())
        sy, sx = arg_in // (W - 2) + 1, arg_in % (W - 2) + 1
        y1, y2 = max(0, sy - 1), min(H, sy + 2)
        x1, x2 = max(0, sx - 1), min(W, sx + 2)
        ws = torch.softmax(dist[y1:y2, x1:x2].reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
        qf32 = q_s.float()
        delta = qf32 - best_ref.float()
        qs_all[s] = (qf32[:, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).cpu().numpy()
        ds_all[s] = (delta[:, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).cpu().numpy()
    torch.cuda.synchronize()
    dt_match = (time.perf_counter() - t_match) * 1000.0

    t_rh = time.perf_counter()
    Xe = np.hstack([normalize(qs_all, axis=1), normalize(ds_all, axis=1)]).astype(np.float32)
    Xt = np.clip((st_all - rh_bundle["scaler_mean"]) / rh_bundle["scaler_scale"], -5, 5).astype(np.float32)
    p_lr = sig(np.hstack([Xe, Xt * 0.18]) @ rh_bundle["lr_coef"] + rh_bundle["lr_intercept"])
    xe_v = torch.from_numpy(Xe).to(device); xt_v = torch.from_numpy(Xt).to(device)
    p_mlp = np.zeros(10, dtype=np.float64)
    for mm in rh_bundle["mlps"]:
        p_mlp += torch.sigmoid(mm(xe_v, xt_v)).cpu().numpy() / len(rh_bundle["mlps"])
    torch.cuda.synchronize()
    dt_rh = (time.perf_counter() - t_rh) * 1000.0
    return 0.45 * p_lr + 0.55 * p_mlp, t1_all, t3_all, dt_match, dt_rh


@torch.no_grad()
def run_optical_and_fdss(qt, use_4x):
    flips_list = ([], [3], [2], [2, 3]) if use_4x else ([],)
    t_b1 = time.perf_counter()
    s128_l, s192_l, hr22_l = [], [], []
    for flips in flips_list:
        q_t = torch.flip(qt, dims=flips) if flips else qt
        m_t = torch.flip(med_t, dims=flips) if flips else med_t
        md_t = torch.flip(mad_t, dims=flips) if flips else mad_t
        with torch.amp.autocast("cuda"):
            l1, _ = m_s128(build_15ch_gpu(q_t, m_t, md_t, 128, 256))
            l2, _ = m_s192(build_15ch_gpu(q_t, m_t, md_t, 192, 384))
            l3, _ = m_hr22(build_17ch_gpu(q_t, m_t, md_t))
        for ll, dst in ((l1, s128_l), (l2, s192_l), (l3, hr22_l)):
            pr = torch.sigmoid(ll).float()
            dst.append(1.0 - (1.0 - pr[:, 0]) * (1.0 - pr[:, 1]))
    p128 = torch.stack(s128_l, dim=0).mean(dim=0).cpu().numpy()
    p192 = torch.stack(s192_l, dim=0).mean(dim=0).cpu().numpy()
    phr  = torch.stack(hr22_l, dim=0).mean(dim=0).cpu().numpy()
    torch.cuda.synchronize()
    dt_b1 = (time.perf_counter() - t_b1) * 1000.0

    t_fd = time.perf_counter()
    fd_l = []
    for flips in flips_list:
        q_t = torch.flip(qt, dims=flips) if flips else qt
        m_t = torch.flip(med_t, dims=flips) if flips else med_t
        md_t = torch.flip(mad_t, dims=flips) if flips else mad_t
        with torch.amp.autocast("cuda"):
            lf = m_fdss(q_t, m_t, md_t)
        fd_l.append(torch.sigmoid(lf[:, 2]).float())
    pfd = torch.stack(fd_l, dim=0).mean(dim=0).cpu().numpy()
    torch.cuda.synchronize()
    dt_fd = (time.perf_counter() - t_fd) * 1000.0
    return p128, p192, phr, pfd, dt_b1, dt_fd


def apply_fusion(X, cfg):
    w = np.array(cfg["w"], dtype=np.float64)
    mu = np.array(cfg["mu"], dtype=np.float64)
    sd = np.array(cfg["sd"], dtype=np.float64)
    sc = sig(((X - mu) / sd) @ w + cfg["b"])
    flag_165 = sc >= cfg["thr_165"]
    flag_q85 = bool(sc.max() >= cfg["thr_q85"])
    return sc, flag_165, flag_q85


# 3. Preload all 35 real 20 MP Fold 0 test boards into host RAM
print(f"Preloading all {len(ev_bnums)} real 20 MP Outer Fold 0 test boards into host RAM...", flush=True)
ram_boards = [(bn, imread_unicode(png_map[bn])) for bn in ev_bnums]
csv_ref = {}
with open(CSV_IN, "r", encoding="utf-8") as fp:
    for row in csv.DictReader(fp):
        if int(row["outer_fold"]) == 0:
            csv_ref[(int(row["board_id"][1:]), int(row["slot_idx"]))] = {
                k: float(row[k]) for k in row.keys() if k.startswith(("4x_", "1x_"))
            }

# 4. Run 5 warmup boards + 30 timed boards for BOTH 1x and 4x TTA
#    (a) Stage-level breakdown + score/alarm parity against published 1,790-row CSV
#    (b) Separate UNBROKEN single-stopwatch RAM-to-alarm wall-clock passes per configuration
#        (including Stage 1, Stage 2 + photometric gain, H2D transfer, GPU inference/bank match,
#        logit fusion, and locked threshold alarm decision)
timing_summary = {
    "gpu": torch.cuda.get_device_name(0),
    "outer_fold_benchmarked": 0,
    "n_warmup_boards": 5,
    "n_timed_boards": len(ram_boards) - 5,
    "timed_board_ids": [bn for bn, _ in ram_boards[5:]],
    "real_bank_sizes_per_slot": bank_sizes,
    "configurations": {},
    "parity_vs_published_csv_max_abs_diff": {},
    "alarm_flips_vs_published_csv": {},
}

def run_single_config_e2e(raw_bgr, cfg_name, use_4x, tta_sfx):
    Q10, _, _ = preprocess_raw_board(raw_bgr)
    qt = torch.from_numpy(Q10).to(device)
    flips_list = ([], [3], [2], [2, 3]) if use_4x else ([],)
    s128_l, s192_l, hr22_l = [], [], []
    with torch.no_grad():
        for flips in flips_list:
            q_t = torch.flip(qt, dims=flips) if flips else qt
            m_t = torch.flip(med_t, dims=flips) if flips else med_t
            md_t = torch.flip(mad_t, dims=flips) if flips else mad_t
            with torch.amp.autocast("cuda"):
                l1, _ = m_s128(build_15ch_gpu(q_t, m_t, md_t, 128, 256))
                l2, _ = m_s192(build_15ch_gpu(q_t, m_t, md_t, 192, 384))
                l3, _ = m_hr22(build_17ch_gpu(q_t, m_t, md_t))
            for ll, dst in ((l1, s128_l), (l2, s192_l), (l3, hr22_l)):
                pr = torch.sigmoid(ll).float()
                dst.append(1.0 - (1.0 - pr[:, 0]) * (1.0 - pr[:, 1]))
        p128 = torch.stack(s128_l, dim=0).mean(dim=0).cpu().numpy()
        p192 = torch.stack(s192_l, dim=0).mean(dim=0).cpu().numpy()
        phr  = torch.stack(hr22_l, dim=0).mean(dim=0).cpu().numpy()
        s128_l, s192_l, hr22_l = lg(p128), lg(p192), lg(phr)

        if cfg_name == "Branch1_Nested":
            return apply_fusion(np.stack([s128_l, s192_l, hr22_l], axis=1), fusion0[f"{tta_sfx}_Branch1_Nested"])

        pfd = None
        if cfg_name == "Lite_Residual_FDSS_Nested":
            fd_l = []
            for flips in flips_list:
                q_t = torch.flip(qt, dims=flips) if flips else qt
                m_t = torch.flip(med_t, dims=flips) if flips else med_t
                md_t = torch.flip(mad_t, dims=flips) if flips else mad_t
                with torch.amp.autocast("cuda"):
                    lf = m_fdss(q_t, m_t, md_t)
                fd_l.append(torch.sigmoid(lf[:, 2]).float())
            pfd = torch.stack(fd_l, dim=0).mean(dim=0).cpu().numpy()

        xd = (F.interpolate(qt, size=(336, 630), mode="bilinear", align_corners=False) - IM_MEAN) / IM_STD
        with torch.amp.autocast("cuda"):
            od = dino.forward_intermediates(xd, indices=[11, 17], intermediates_only=True)
            ow = wrn((qt - IM_MEAN) / IM_STD)[0].float()
        fd = F.normalize(0.5 * (F.normalize(od[0].float(), dim=1) + F.normalize(od[1].float(), dim=1)), dim=1).half()
        fw = F.normalize(ow, dim=1).half()

        rd, dt1, dt3, _, _ = match_and_reshead_10slots(fd, bank_d_hwcm, META_D, rh_dino)
        rw, wt1, wt3, _, _ = match_and_reshead_10slots(fw, bank_w_hwcm, META_W, rh_wrn)

        if cfg_name == "Lite_Scalar_Nested":
            return apply_fusion(np.stack([s128_l, s192_l, hr22_l, dt1, dt3, wt1, wt3], axis=1), fusion0[f"{tta_sfx}_Lite_Scalar_Nested"])
        rd_l, rw_l = lg(rd), lg(rw)
        if cfg_name == "Lite_Residual_Nested":
            return apply_fusion(np.stack([s128_l, s192_l, hr22_l, rd_l, rw_l], axis=1), fusion0[f"{tta_sfx}_Lite_Residual_Nested"])
        return apply_fusion(np.stack([s128_l, s192_l, hr22_l, rd_l, rw_l, lg(pfd)], axis=1), fusion0[f"{tta_sfx}_Lite_Residual_FDSS_Nested"])

torch.cuda.reset_peak_memory_stats(device)
cfg_names = ["Branch1_Nested", "Lite_Scalar_Nested", "Lite_Residual_Nested", "Lite_Residual_FDSS_Nested"]
for tta_sfx, use_4x in [("1x", False), ("4x", True)]:
    stages = {k: [] for k in ["stage1_cpu_ms", "stage2_phot_cpu_ms", "h2d_ms", "branch1_gpu_ms", "fdss_gpu_ms", "found_extract_gpu_ms", "bank_match_gpu_ms", "reshead_gpu_ms", "fusion_thr_cpu_ms"]}
    sum_totals = {k: [] for k in cfg_names}
    wall_totals = {k: [] for k in cfg_names}
    max_diffs = {k: 0.0 for k in cfg_names}
    slot_flips_165 = {k: 0 for k in cfg_names}
    brd_flips_165 = {k: 0 for k in cfg_names}
    brd_flips_q85 = {k: 0 for k in cfg_names}

    # Pass A: Stage breakdown + exact score & alarm-flip parity across all 35 Fold 0 boards (350 slots)
    for idx_b, (bn, raw_bgr) in enumerate(ram_boards):
        Q10, dt_s1, dt_s2 = preprocess_raw_board(raw_bgr)
        t_h2d = time.perf_counter()
        qt = torch.from_numpy(Q10).to(device)
        torch.cuda.synchronize()
        dt_h2d = (time.perf_counter() - t_h2d) * 1000.0
        p128, p192, phr, pfd, dt_b1, dt_fd = run_optical_and_fdss(qt, use_4x)

        t_fe = time.perf_counter()
        with torch.no_grad():
            xd = (F.interpolate(qt, size=(336, 630), mode="bilinear", align_corners=False) - IM_MEAN) / IM_STD
            with torch.amp.autocast("cuda"):
                od = dino.forward_intermediates(xd, indices=[11, 17], intermediates_only=True)
                ow = wrn((qt - IM_MEAN) / IM_STD)[0].float()
            fd = F.normalize(0.5 * (F.normalize(od[0].float(), dim=1) + F.normalize(od[1].float(), dim=1)), dim=1).half()
            fw = F.normalize(ow, dim=1).half()
        torch.cuda.synchronize()
        dt_fe = (time.perf_counter() - t_fe) * 1000.0

        rd, dt1, dt3, dt_md, dt_rhd = match_and_reshead_10slots(fd, bank_d_hwcm, META_D, rh_dino)
        rw, wt1, wt3, dt_mw, dt_rhw = match_and_reshead_10slots(fw, bank_w_hwcm, META_W, rh_wrn)
        dt_match = dt_md + dt_mw
        dt_rh = dt_rhd + dt_rhw

        t_fus = time.perf_counter()
        s128_l, s192_l, hr22_l, fdss_l = lg(p128), lg(p192), lg(phr), lg(pfd)
        rd_l, rw_l = lg(rd), lg(rw)
        out_map = {
            "Branch1_Nested": apply_fusion(np.stack([s128_l, s192_l, hr22_l], axis=1), fusion0[f"{tta_sfx}_Branch1_Nested"]),
            "Lite_Scalar_Nested": apply_fusion(np.stack([s128_l, s192_l, hr22_l, dt1, dt3, wt1, wt3], axis=1), fusion0[f"{tta_sfx}_Lite_Scalar_Nested"]),
            "Lite_Residual_Nested": apply_fusion(np.stack([s128_l, s192_l, hr22_l, rd_l, rw_l], axis=1), fusion0[f"{tta_sfx}_Lite_Residual_Nested"]),
            "Lite_Residual_FDSS_Nested": apply_fusion(np.stack([s128_l, s192_l, hr22_l, rd_l, rw_l, fdss_l], axis=1), fusion0[f"{tta_sfx}_Lite_Residual_FDSS_Nested"]),
        }
        dt_fus = (time.perf_counter() - t_fus) * 1000.0

        for k in cfg_names:
            sc_arr, flg_165, flg_q85 = out_map[k]
            thr_165 = fusion0[f"{tta_sfx}_{k}"]["thr_165"]
            thr_q85 = fusion0[f"{tta_sfx}_{k}"]["thr_q85"]
            ref_arr = np.array([csv_ref[(bn, s)][f"{tta_sfx}_{k}"] for s in range(10)], dtype=np.float64)
            max_diffs[k] = max(max_diffs[k], float(np.max(np.abs(sc_arr - ref_arr))))
            ref_flg_165 = ref_arr >= thr_165
            slot_flips_165[k] += int(np.sum(flg_165 != ref_flg_165))
            if bool(flg_165.any()) != bool(ref_flg_165.any()):
                brd_flips_165[k] += 1
            if bool(flg_q85) != bool(ref_arr.max() >= thr_q85):
                brd_flips_q85[k] += 1

        if idx_b >= 5:
            stages["stage1_cpu_ms"].append(dt_s1)
            stages["stage2_phot_cpu_ms"].append(dt_s2)
            stages["h2d_ms"].append(dt_h2d)
            stages["branch1_gpu_ms"].append(dt_b1)
            stages["fdss_gpu_ms"].append(dt_fd)
            stages["found_extract_gpu_ms"].append(dt_fe)
            stages["bank_match_gpu_ms"].append(dt_match)
            stages["reshead_gpu_ms"].append(dt_rh)
            stages["fusion_thr_cpu_ms"].append(dt_fus)
            sum_totals["Branch1_Nested"].append(dt_s1 + dt_s2 + dt_h2d + dt_b1 + dt_fus)
            sum_totals["Lite_Scalar_Nested"].append(dt_s1 + dt_s2 + dt_h2d + dt_b1 + dt_fe + dt_match + dt_fus)
            sum_totals["Lite_Residual_Nested"].append(dt_s1 + dt_s2 + dt_h2d + dt_b1 + dt_fe + dt_match + dt_rh + dt_fus)
            sum_totals["Lite_Residual_FDSS_Nested"].append(dt_s1 + dt_s2 + dt_h2d + dt_b1 + dt_fd + dt_fe + dt_match + dt_rh + dt_fus)

    # Pass B: Unbroken single-stopwatch RAM-to-alarm wall-clock timing separately per configuration
    for k in cfg_names:
        for idx_b, (_, raw_bgr) in enumerate(ram_boards):
            torch.cuda.synchronize()
            t0_w = time.perf_counter()
            _, _, _ = run_single_config_e2e(raw_bgr, k, use_4x, tta_sfx)
            torch.cuda.synchronize()
            dt_w = (time.perf_counter() - t0_w) * 1000.0
            if idx_b >= 5:
                wall_totals[k].append(dt_w)

    def summarize(arr):
        a = np.array(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(a.mean()), 2),
            "std_ms": round(float(a.std()), 2),
            "median_ms": round(float(np.median(a)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
        }

    timing_summary["configurations"][tta_sfx] = {
        "stages_ms": {k: summarize(v) for k, v in stages.items()},
        "sum_of_stages_ms": {k: summarize(v) for k, v in sum_totals.items()},
        "unbroken_wall_clock_ram_to_alarm_ms": {k: summarize(v) for k, v in wall_totals.items()},
    }
    timing_summary["parity_vs_published_csv_max_abs_diff"][tta_sfx] = {k: round(v, 6) for k, v in max_diffs.items()}
    timing_summary["alarm_flips_vs_published_csv"][tta_sfx] = {
        k: {
            "slot_flips_at_thr165_of_350": slot_flips_165[k],
            "board_flips_at_thr165_of_35": brd_flips_165[k],
            "board_flips_at_thrq85_of_35": brd_flips_q85[k],
        }
        for k in cfg_names
    }

timing_summary["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3)
with open(OUT_JS, "w", encoding="utf-8") as fp:
    json.dump(timing_summary, fp, indent=2)
print(json.dumps(timing_summary, indent=2), flush=True)
print(f"\n=== REAL RAM-TO-SCORE TIMING COMPLETE -> {OUT_JS} ===", flush=True)
