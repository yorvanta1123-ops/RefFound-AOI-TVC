# -*- coding: utf-8 -*-
"""
Export and verify the exact trained checkpoints for all 5 outer folds of the
outer-isolated 5x4 end-to-end nested CV (Table 5 & Online Resource 1 Table S5).
Saves:
  - 20 CNN/FDSS checkpoints: outer_fold{0..4}_{sod128,sod192,hr224,fdss}.pt
  - 10 residual verifier head bundles: outer_fold{0..4}_reshead_{dinov2l,wrn50}.pt
Verifies numerical parity against /home/gongwl/tvc_exp/nested_5x4_cache/split_excl_{0..4}.npz,
packs tvc_true_nested_5x4_outer_weights.tar.gz, and writes WEIGHTS_INVENTORY_5x4.txt.
"""
import os, sys, gc, time, json, random, hashlib, tarfile
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/home/gongwl/.cache/torch"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
import timm

BASE = "/home/gongwl/dsp_a5000_exp"
OUT_DIR = "/home/gongwl/tvc_exp"
CACHE_DIR = os.path.join(OUT_DIR, "nested_5x4_cache")
W_DIR = os.path.join(OUT_DIR, "true_nested_5x4_outer_weights")
os.makedirs(W_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(BASE, "v7_tool"))
from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True

def set_seed(sd=42):
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)

t0 = time.time()
kr = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"].astype(np.int32)
Q_rgb = kr["Q_rgb"]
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

print("[Step 1] Extracting frozen DINOv2-L and WRN50-2 features (offline cache)...", flush=True)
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
print(f"  Frozen features ready in {time.time() - t0:.1f}s", flush=True)

@torch.no_grad()
def compute_boundary_masked_residuals(feats_5d, tr_b_mask, eval_b_lists, r=2):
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
            s_sorted[:, -1], s_sorted[:, -3:].mean(dim=1), s_sorted[:, -5:].mean(dim=1),
            s_sorted[:, -10:].mean(dim=1), inner.mean(dim=1), inner.std(dim=1),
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
            q_self[vi] = (qf[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            d_self[vi] = (delta[vi, :, y1:y2, x1:x2] * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy()

    n_tr = len(tr_b)
    tr_qs = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_ds = np.zeros((n_tr, R, C), dtype=np.float16)
    tr_st = np.zeros((n_tr, R, 8), dtype=np.float32)
    eval_out = {ef: {"qs": np.zeros((len(eb), R, C), dtype=np.float16), "ds": np.zeros((len(eb), R, C), dtype=np.float16), "st": np.zeros((len(eb), R, 8), dtype=np.float32)} for ef, eb in eval_b_lists.items()}

    for sl in range(R):
        tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
        M = len(tr_nrm_sl)
        b2m = {b: mi for mi, b in enumerate(tr_nrm_sl)}
        r_gpu = feats_5d[tr_nrm_sl, sl].to(device)
        r_flat = r_gpu.permute(0, 2, 3, 1).reshape(M * HW, C).contiguous()

        def query_subset(b_list, exclude_self):
            q_gpu = feats_5d[b_list, sl].to(device)
            V = len(b_list)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            self_mask = None
            if exclude_self:
                sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                for vi, b in enumerate(b_list):
                    if b in b2m: sm[vi, b2m[b]] = True
                if sm.any(): self_mask = sm.unsqueeze(0)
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
                    if bad_hw is not None and bad_hw[h0:h1].any(): sims[bad_hw[h0:h1]] = -2.0
                    if self_mask is not None: sims.masked_fill_(self_mask, -2.0)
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
            qs, ds, st = pool_self(q_gpu, best_ref, dist_top3)
            del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref
            return qs, ds, st

        qs, ds, st = query_subset(tr_b, exclude_self=True)
        tr_qs[:, sl] = qs; tr_ds[:, sl] = ds; tr_st[:, sl] = st
        for ef, eb_list in eval_b_lists.items():
            qs, ds, st = query_subset(eb_list, exclude_self=False)
            eval_out[ef]["qs"][:, sl] = qs; eval_out[ef]["ds"][:, sl] = ds; eval_out[ef]["st"][:, sl] = st
        del r_gpu, r_flat
    return (tr_qs, tr_ds, tr_st), eval_out

def fit_save_residual_head(tr_pack, y_tr, hn_tr, eval_packs, save_path, seeds=(101, 202, 303), epochs=34):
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

    torch.save({
        "seeds": list(seeds),
        "d_e": int(Xe_tr.shape[1]),
        "d_t": int(Xt_tr.shape[1]),
        "scaler_mean": sc.mean_.astype(np.float32),
        "scaler_scale": sc.scale_.astype(np.float32),
        "lr_coef": lr.coef_.astype(np.float32),
        "lr_intercept": lr.intercept_.astype(np.float32),
        "mlp_state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in mlps],
    }, save_path)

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

def train_save_cnn(tr_idx, eval_idx_map, med_t, mad_t, H, W, is_17ch, epochs, lr, seed, save_path):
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
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, save_path)
    model.eval()
    out_4x = {}
    with torch.no_grad():
        for ef, va_idx in eval_idx_map.items():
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
                    probs.append(1.0 - (1.0 - pr[:, 0]) * (1.0 - pr[:, 1]))
                p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
            out_4x[ef] = p4
    del model; torch.cuda.empty_cache()
    return out_4x

def train_save_fdss(tr_idx, eval_idx_map, med_t, mad_t, save_path, epochs=30, lr=1.2e-3, seed=101):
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
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, save_path)
    model.eval()
    out_4x = {}
    with torch.no_grad():
        for ef, va_idx in eval_idx_map.items():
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
                p4[i:i + len(bi)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
            out_4x[ef] = p4
    del model; torch.cuda.empty_cache()
    return out_4x

print("\n[Step 2] Training, saving, and parity-checking all 5 outer folds (30 checkpoints)...", flush=True)
parity_log = {}
for f_out in range(5):
    tf = time.time()
    tr_b_mask = np.array([(b % 5) != f_out for b in valid_bnums], dtype=bool)
    tr_idx = np.where(F_flat != f_out)[0]
    eval_b_lists = {f_out: np.where((valid_bnums % 5) == f_out)[0].tolist()}
    eval_idx_map = {f_out: np.where(F_flat == f_out)[0]}

    med_t, mad_t = build_templates_strict(tr_b_mask)
    s128 = train_save_cnn(tr_idx, eval_idx_map, med_t, mad_t, 128, 256, False, 28, 1.2e-3, 42,  os.path.join(W_DIR, f"outer_fold{f_out}_sod128.pt"))
    s192 = train_save_cnn(tr_idx, eval_idx_map, med_t, mad_t, 192, 384, False, 28, 1.0e-3, 77,  os.path.join(W_DIR, f"outer_fold{f_out}_sod192.pt"))
    hr22 = train_save_cnn(tr_idx, eval_idx_map, med_t, mad_t, 224, 420, True,  28, 1.0e-3, 123, os.path.join(W_DIR, f"outer_fold{f_out}_hr224.pt"))
    fdss = train_save_fdss(tr_idx, eval_idx_map, med_t, mad_t, os.path.join(W_DIR, f"outer_fold{f_out}_fdss.pt"), 30, 1.2e-3, 101)

    y_tr_b = Y_any[tr_b_mask].reshape(-1)
    hn_tr_b = HN[tr_b_mask].reshape(-1)
    d_tr_pk, d_ev_pks = compute_boundary_masked_residuals(FEATS_D, tr_b_mask, eval_b_lists, r=2)
    w_tr_pk, w_ev_pks = compute_boundary_masked_residuals(FEATS_W, tr_b_mask, eval_b_lists, r=2)
    res_d = fit_save_residual_head(d_tr_pk, y_tr_b, hn_tr_b, d_ev_pks, os.path.join(W_DIR, f"outer_fold{f_out}_reshead_dinov2l.pt"))
    res_w = fit_save_residual_head(w_tr_pk, y_tr_b, hn_tr_b, w_ev_pks, os.path.join(W_DIR, f"outer_fold{f_out}_reshead_wrn50.pt"))

    # Parity check against cached outer fold split_excl_{f_out}.npz
    zc = np.load(os.path.join(CACHE_DIR, f"split_excl_{f_out}.npz"))
    p_chk = {
        "sod128_max_diff": round(float(np.max(np.abs(s128[f_out] - zc[f"f{f_out}_s128_4x"]))), 6),
        "sod192_max_diff": round(float(np.max(np.abs(s192[f_out] - zc[f"f{f_out}_s192_4x"]))), 6),
        "hr224_max_diff":  round(float(np.max(np.abs(hr22[f_out] - zc[f"f{f_out}_hr22_4x"]))), 6),
        "fdss_max_diff":   round(float(np.max(np.abs(fdss[f_out] - zc[f"f{f_out}_fdss_4x"]))), 6),
        "res_d_max_diff":  round(float(np.max(np.abs(res_d[f_out] - zc[f"f{f_out}_res_d"]))), 6),
        "res_w_max_diff":  round(float(np.max(np.abs(res_w[f_out] - zc[f"f{f_out}_res_w"]))), 6),
    }
    parity_log[f"fold_{f_out}"] = p_chk
    print(f"  [Outer Fold {f_out}] saved 6 checkpoints in {time.time() - tf:.1f}s | parity max_diff: {p_chk}", flush=True)
    del med_t, mad_t; torch.cuda.empty_cache(); gc.collect()

# Pack tar.gz and write inventory
tar_path = os.path.join(OUT_DIR, "tvc_true_nested_5x4_outer_weights.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf_out:
    for fn in sorted(os.listdir(W_DIR)):
        tf_out.add(os.path.join(W_DIR, fn), arcname=f"true_nested_5x4_outer_weights/{fn}")

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

tar_sz = os.path.getsize(tar_path)
tar_h  = sha256_file(tar_path)
inv_lines = [
    "# RefFound-AOI Outer-Isolated 5x4 Nested CV Trained Checkpoint Inventory",
    "# Release Archive: tvc_true_nested_5x4_outer_weights.tar.gz",
    f"# Archive Size (bytes): {tar_sz}",
    f"# Archive SHA-256: {tar_h}",
    "# Protocol: Table 5 & Online Resource 1 Table S5 (exp_tvc_true_nested_5x4_e2e.py)",
    "# Contents: 20 outer-fold CNN/FDSS checkpoints + 10 residual verifier head bundles (DINOv2-L & WRN50-2)",
    "",
]
for fn in sorted(os.listdir(W_DIR)):
    fp = os.path.join(W_DIR, fn)
    inv_lines.append(f"{sha256_file(fp)}  {os.path.getsize(fp):10d}  true_nested_5x4_outer_weights/{fn}")

inv_path = os.path.join(OUT_DIR, "WEIGHTS_INVENTORY_5x4.txt")
with open(inv_path, "w", encoding="utf-8", newline="\n") as fp:
    fp.write("\n".join(inv_lines) + "\n")
with open(os.path.join(OUT_DIR, "tvc_true_nested_5x4_weights_parity.json"), "w", encoding="utf-8") as fp:
    json.dump({"archive": tar_path, "size_bytes": tar_sz, "sha256": tar_h, "parity": parity_log, "wall_sec": round(time.time() - t0, 1)}, fp, indent=2)

print(f"\n=== ALL 30 OUTER-FOLD CHECKPOINTS SAVED & PACKED in {time.time() - t0:.1f}s ===", flush=True)
print(f"Archive: {tar_path} ({tar_sz/(1024*1024):.2f} MB, SHA256={tar_h})", flush=True)
