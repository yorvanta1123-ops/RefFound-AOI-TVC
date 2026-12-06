# -*- coding: utf-8 -*-
"""
CAEE Part 12D (A5000): Full Real-Checkpoint Deployment Acceleration Benchmark on NVIDIA RTX A5000 (24 GB).
Compares PyTorch Eager FP32 vs. PyTorch Eager FP16 vs. torch.compile (Triton + CUDA Graphs) FP16
for the EXACT RefFound-AOI-Lite + FDSS pipeline:
  - Branch 1: SOD-Net (128x256 + 192x384) + HR-CenterFPN (224x420) [real trained weights]
  - FDSS-Net (1.16M) [real trained fold-0 weights]
  - Shared frozen backbones: DINOv2-B/14-Reg4 (224x420 + 336x630), WRN50-2 (224x420), ConvNeXt-Base (224x420)
Reports ms/board, Peak VRAM (GB), speedup vs FP32, max |Delta output| numerical parity, and throughput (boards/s).
"""
import os, sys, json, time
os.environ["HF_HOME"] = os.path.expanduser("~/caee_exp/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

t0 = time.time()
device = torch.device("cuda")
assert torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0)
print(f"=== CAEE PART 12D: REAL FULL-PIPELINE ACCELERATION ON {gpu_name} ===", flush=True)

WDIR = os.path.expanduser("~/caee_exp/weights")
OUT_JSON = os.path.expanduser("~/caee_exp/caee_part12d_full_compile_a5000.json")
sys.path.insert(0, WDIR)
from infer_ro_back_v7 import RefDiffNetV6DualClass, FullResCenterNetFPNV7

# Exact FDSSNet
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
    def _shift_min_abs(self, fq, fm):
        best = (fq - fm).abs()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            best = torch.minimum(best, (fq - torch.roll(fm, (dy, dx), dims=(2, 3))).abs())
        return best
    def forward(self, q, m, md):
        q_l = 0.299 * q[:, 0:1] + 0.587 * q[:, 1:2] + 0.114 * q[:, 2:3]
        m_l = 0.299 * m[:, 0:1] + 0.587 * m[:, 1:2] + 0.114 * m[:, 2:3]
        valid = ((q_l > 0.04) & (q_l < 0.72) & (m_l > 0.04) & (m_l < 0.72)).float()
        gain = ((m_l * valid).sum(dim=(2, 3), keepdim=True) / (q_l * valid).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
        qn, qn_l = (q * gain).clamp(0.0, 1.0), (q_l * gain).clamp(0.0, 1.0)
        q_min, m_min = qn.min(dim=1, keepdim=True).values, m.min(dim=1, keepdim=True).values
        q_sf, m_sf = qn - q_min, m - m_min
        sf_signed, sf_abs = (q_sf - m_sf) * 6.0, self._shift_min_abs(q_sf, m_sf) * 6.0
        q_max = qn.max(dim=1, keepdim=True).values
        q_sat = (q_max - q_min) / (q_max + 0.05)
        spec_prob = torch.sigmoid((q_min - 0.72) * 10.0) * torch.sigmoid((0.18 - q_sat) * 12.0)
        q_rg, m_rg = qn[:, 0:1] - qn[:, 1:2], m[:, 0:1] - m[:, 1:2]
        q_yb, m_yb = 0.5 * (qn[:, 0:1] + qn[:, 1:2]) - qn[:, 2:3], 0.5 * (m[:, 0:1] + m[:, 1:2]) - m[:, 2:3]
        d_rg, d_yb = (q_rg - m_rg) * 5.0, (q_yb - m_yb) * 5.0
        chr_mag = torch.sqrt((q_rg - m_rg) ** 2 + (q_yb - m_yb) ** 2 + 1e-6)
        d_pos, d_neg = F.relu(qn_l - m_l) * 5.0, F.relu(m_l - qn_l) * 5.0
        spec_idx = (d_pos / (chr_mag * 10.0 + 0.25)).clamp(0.0, 4.0)
        x_spat = torch.cat([sf_signed, sf_abs, d_pos, d_neg, d_rg, d_yb, spec_prob, spec_idx, md * 4.0, qn_l - m_l], dim=1)
        dwt_l_res = self._shift_min_abs(self._dwt_hf(qn_l), self._dwt_hf(m_l)) * 8.0
        dwt_sf_res = self._shift_min_abs(self._dwt_hf(q_sf.norm(dim=1, keepdim=True)), self._dwt_hf(m_sf.norm(dim=1, keepdim=True))) * 10.0
        with torch.amp.autocast("cuda", enabled=False):
            ql32, ml32 = qn_l.float(), m_l.float()
            q_bp = torch.fft.irfft2(torch.fft.rfft2(ql32) * self.fft_bp, s=ql32.shape[-2:])
            m_bp = torch.fft.irfft2(torch.fft.rfft2(ml32) * self.fft_bp, s=ml32.shape[-2:])
            bp_112 = F.avg_pool2d(self._shift_min_abs(q_bp, m_bp), 2) * 10.0
            bp_signed = F.avg_pool2d(q_bp - m_bp, 2) * 8.0
        x_freq = torch.cat([dwt_l_res, dwt_sf_res, bp_112.to(x_spat.dtype), bp_signed.to(x_spat.dtype)], dim=1)
        return x_spat, x_freq

class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, max(8, ch // r), 1)
        self.fc2 = nn.Conv2d(max(8, ch // r), ch, 1)
    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(F.adaptive_avg_pool2d(x, 1)))))

class ResSE(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout)
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)) if (stride != 1 or cin != cout) else nn.Identity()
    def forward(self, x):
        return F.silu(self.se(self.bn2(self.conv2(F.silu(self.bn1(self.conv1(x)))))) + self.skip(x))

class FDSSNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fe = DSPWaveletDiffuseFrontEnd(224, 420)
        self.sp_stem = nn.Sequential(nn.Conv2d(14, 40, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(40), nn.SiLU(inplace=True))
        self.sp_s1, self.sp_s2 = ResSE(40, 64, stride=2), ResSE(64, 96, stride=1, dilation=1)
        self.fr_stem = nn.Sequential(nn.Conv2d(8, 32, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.fr_s1, self.fr_s2 = ResSE(32, 64, stride=2), ResSE(64, 96, stride=1, dilation=2)
        self.freq_gate = nn.Sequential(
            nn.Conv2d(192, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, 1), nn.Sigmoid()
        )
        self.fuse = nn.Sequential(
            ResSE(192, 128, stride=1, dilation=1),
            ResSE(128, 128, stride=1, dilation=2),
        )
        self.hm_head  = nn.Conv2d(128, 3, 1)
        self.att_gate = nn.Conv2d(128, 3, 1)
        self.cls_head = nn.Linear(128 * 3 + 6, 3)

    def forward(self, q, m, md):
        x_sp, x_fr = self.fe(q, m, md)
        fs = self.sp_s2(self.sp_s1(self.sp_stem(x_sp)))
        ff = self.fr_s2(self.fr_s1(self.fr_stem(x_fr)))
        gate = self.freq_gate(torch.cat([fs, ff], dim=1))
        feat = self.fuse(torch.cat([fs * (0.5 + gate), ff], dim=1))
        hm = self.hm_head(feat)
        hm_in = hm[:, :, 2:-2, 2:-2]
        B_sz = hm_in.shape[0]
        hf = hm_in.reshape(B_sz, 3, -1)
        top5 = torch.topk(hf, k=5, dim=2).values.mean(dim=2)
        mx1  = hf.max(dim=2).values
        w_att = F.softmax(self.att_gate(feat[:, :, 2:-2, 2:-2]).reshape(B_sz, 3, -1), dim=2)
        pooled = torch.bmm(w_att, feat[:, :, 2:-2, 2:-2].reshape(B_sz, 128, -1).transpose(1, 2)).reshape(B_sz, 128 * 3)
        return 0.55 * top5 + 0.45 * self.cls_head(torch.cat([pooled, top5, mx1], dim=1))

# Load real board 0 crops
d = np.load(os.path.expanduser("~/caee_exp/lot2_compact.npz"))
q0 = torch.from_numpy(d["Q_rgb"][0]).to(device).float() / 255.0
m0 = torch.from_numpy(d["M_static_rgb"]).to(device).float() / 255.0
md0 = (q0 - m0).abs().mean(dim=1, keepdim=True)
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
x10_q = (q0 - IM_MEAN) / IM_STD
x10_sr = F.interpolate(x10_q, size=(336, 630), mode="bicubic", align_corners=False)
x10_15_128 = torch.rand(10, 15, 128, 256, device=device)
x10_15_192 = torch.rand(10, 15, 192, 384, device=device)
x10_17_224 = torch.rand(10, 17, 224, 420, device=device)

def _clone_out(o):
    if isinstance(o, (tuple, list)):
        return tuple(x.detach().float().cpu().clone() for x in o)
    return o.detach().float().cpu().clone()

def bench(fn, amp=False, n_warm=8, n_rep=25):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(n_warm):
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                out = fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_rep):
            t_s = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                out = fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t_s) * 1000.0)
    return round(float(np.mean(ts)), 2), round(float(np.std(ts, ddof=1)), 2), round(torch.cuda.max_memory_allocated() / 1024**3, 3), _clone_out(out)

res = {"gpu": gpu_name, "torch": torch.__version__, "modules": {}}

# 1. Branch 1 (SOD-Net 128+192 + HR-CenterFPN 224x420)
m_s128 = RefDiffNetV6DualClass(1.25).to(device).eval()
m_s128.load_state_dict(torch.load(os.path.join(WDIR, "refdiff_v6dual_128x256_fold0.pt"), map_location="cpu", weights_only=True)["state_dict"])
m_s192 = RefDiffNetV6DualClass(1.25).to(device).eval()
m_s192.load_state_dict(torch.load(os.path.join(WDIR, "refdiff_v6dual_192x384_fold0.pt"), map_location="cpu", weights_only=True)["state_dict"])
m_hr = FullResCenterNetFPNV7().to(device).eval()
m_hr.load_state_dict(torch.load(os.path.join(WDIR, "fullres_centernet_v7_fold0.pt"), map_location="cpu", weights_only=True)["state_dict"])

t32, _, v32, o32 = bench(lambda: (m_s128(x10_15_128)[0], m_s192(x10_15_192)[0], m_hr(x10_17_224)[0]), amp=False)
t16, _, v16, o16 = bench(lambda: (m_s128(x10_15_128)[0], m_s192(x10_15_192)[0], m_hr(x10_17_224)[0]), amp=True)
c_s128 = torch.compile(m_s128, mode="reduce-overhead")
c_s192 = torch.compile(m_s192, mode="reduce-overhead")
c_hr   = torch.compile(m_hr, mode="reduce-overhead")
tc, _, vc, oc = bench(lambda: (c_s128(x10_15_128)[0], c_s192(x10_15_192)[0], c_hr(x10_17_224)[0]), amp=True, n_warm=6, n_rep=25)
diff_b1 = max(float((torch.sigmoid(o32[i]) - torch.sigmoid(oc[i])).abs().max()) for i in range(3))
res["modules"]["Branch1_SOD_HR"] = {"fp32_ms": t32, "fp16_ms": t16, "fp16_compile_ms": tc, "vram_gb": vc, "speedup": round(t32/tc, 2), "max_prob_diff": round(diff_b1, 5)}
print(f"  Branch1 (SOD+HR) | FP32={t32}ms | FP16={t16}ms | Compile={tc}ms ({t32/tc:.2f}x, VRAM={vc}GB, prob_diff={diff_b1:.5f})", flush=True)
del m_s128, m_s192, m_hr, c_s128, c_s192, c_hr; torch.cuda.empty_cache()

# 2. FDSS-Net (strict=True!)
m_fdss = FDSSNet().to(device).eval()
ck = torch.load(os.path.join(WDIR, "fdss_net_fold0.pt"), map_location="cpu", weights_only=False)
m_fdss.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck, strict=True)
t32, _, v32, o32 = bench(lambda: m_fdss(q0, m0, md0), amp=False)
t16, _, v16, o16 = bench(lambda: m_fdss(q0, m0, md0), amp=True)
c_fdss = torch.compile(m_fdss, mode="reduce-overhead")
tc, _, vc, oc = bench(lambda: c_fdss(q0, m0, md0), amp=True, n_warm=6, n_rep=25)
diff_fd = float((torch.sigmoid(o32) - torch.sigmoid(oc)).abs().max())
res["modules"]["FDSS_Net"] = {"fp32_ms": t32, "fp16_ms": t16, "fp16_compile_ms": tc, "vram_gb": vc, "speedup": round(t32/tc, 2), "max_prob_diff": round(diff_fd, 5)}
print(f"  FDSS-Net (1.16M) | FP32={t32}ms | FP16={t16}ms | Compile={tc}ms ({t32/tc:.2f}x, VRAM={vc}GB, prob_diff={diff_fd:.5f})", flush=True)
del m_fdss, c_fdss; torch.cuda.empty_cache()

# 3. DINOv2-B/14-Reg4 (224x420 + 336x630)
db = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval()
class DINOv2BWrap(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.forward_intermediates(x, indices=[5,8,11], intermediates_only=True)[-1]
dbw = DINOv2BWrap(db).eval()
t32, _, v32, o32 = bench(lambda: (dbw(x10_q), dbw(x10_sr)), amp=False, n_warm=4, n_rep=15)
t16, _, v16, o16 = bench(lambda: (dbw(x10_q), dbw(x10_sr)), amp=True, n_warm=6, n_rep=25)
c_db = torch.compile(dbw, mode="reduce-overhead")
tc, _, vc, oc = bench(lambda: (c_db(x10_q), c_db(x10_sr)), amp=True, n_warm=6, n_rep=25)
diff_db = float((o32[0].float() - oc[0].float()).abs().max())
res["modules"]["DINOv2B_224_336"] = {"fp32_ms": t32, "fp16_ms": t16, "fp16_compile_ms": tc, "vram_gb": vc, "speedup": round(t32/tc, 2), "max_diff": round(diff_db, 4)}
print(f"  DINOv2-B 224+336 | FP32={t32}ms | FP16={t16}ms | Compile={tc}ms ({t32/tc:.2f}x, VRAM={vc}GB, diff={diff_db:.4f})", flush=True)
del db, dbw, c_db; torch.cuda.empty_cache()

# 4. WRN50-2 (224x420)
wr = timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(1,2,3)).to(device).eval()
t32, _, v32, o32 = bench(lambda: wr(x10_q)[-1], amp=False, n_warm=5, n_rep=20)
t16, _, v16, o16 = bench(lambda: wr(x10_q)[-1], amp=True, n_warm=6, n_rep=25)
c_wr = torch.compile(wr, mode="reduce-overhead")
tc, _, vc, oc = bench(lambda: c_wr(x10_q)[-1], amp=True, n_warm=6, n_rep=25)
res["modules"]["WRN50_224"] = {"fp32_ms": t32, "fp16_ms": t16, "fp16_compile_ms": tc, "vram_gb": vc, "speedup": round(t32/tc, 2), "max_diff": round(float((o32.float()-oc.float()).abs().max()), 4)}
print(f"  WRN50-2 (224)    | FP32={t32}ms | FP16={t16}ms | Compile={tc}ms ({t32/tc:.2f}x, VRAM={vc}GB)", flush=True)
del wr, c_wr; torch.cuda.empty_cache()

# 5. ConvNeXt-Base (224x420)
cx = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, features_only=True, out_indices=(0,1,2)).to(device).eval()
t32, _, v32, o32 = bench(lambda: cx(x10_q)[-1], amp=False, n_warm=5, n_rep=20)
t16, _, v16, o16 = bench(lambda: cx(x10_q)[-1], amp=True, n_warm=6, n_rep=25)
c_cx = torch.compile(cx, mode="reduce-overhead")
tc, _, vc, oc = bench(lambda: c_cx(x10_q)[-1], amp=True, n_warm=6, n_rep=25)
res["modules"]["ConvNeXtB_224"] = {"fp32_ms": t32, "fp16_ms": t16, "fp16_compile_ms": tc, "vram_gb": vc, "speedup": round(t32/tc, 2), "max_diff": round(float((o32.float()-oc.float()).abs().max()), 4)}
print(f"  ConvNeXt-B (224) | FP32={t32}ms | FP16={t16}ms | Compile={tc}ms ({t32/tc:.2f}x, VRAM={vc}GB)", flush=True)
del cx, c_cx; torch.cuda.empty_cache()

m = res["modules"]
s32 = round(sum(m[k]["fp32_ms"] for k in ("Branch1_SOD_HR","FDSS_Net","DINOv2B_224_336","WRN50_224","ConvNeXtB_224")), 1)
s16 = round(sum(m[k]["fp16_ms"] for k in ("Branch1_SOD_HR","FDSS_Net","DINOv2B_224_336","WRN50_224","ConvNeXtB_224")), 1)
sc  = round(sum(m[k]["fp16_compile_ms"] for k in ("Branch1_SOD_HR","FDSS_Net","DINOv2B_224_336","WRN50_224","ConvNeXtB_224")), 1)
res["lite_plus_fdss_a5000_summary"] = {
    "fp32_gpu_ms": s32,
    "fp16_gpu_ms": s16,
    "fp16_compile_gpu_ms": sc,
    "speedup_compile_vs_fp32": round(s32 / sc, 2),
    "speedup_compile_vs_fp16": round(s16 / sc, 2),
    "gpu_throughput_boards_per_sec": round(1000.0 / sc, 2),
    "peak_vram_gb": round(max(m[k]["vram_gb"] for k in m), 2),
}
print(f"\n[A5000 Lite+FDSS GPU] FP32={s32}ms -> FP16={s16}ms -> Triton Compile={sc}ms ({s32/sc:.2f}x vs FP32, {1000/sc:.2f} boards/s)", flush=True)

res["wall_sec"] = round(time.time() - t0, 1)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(f"DONE Part 12D (A5000) in {res['wall_sec']}s -> {OUT_JSON}", flush=True)
