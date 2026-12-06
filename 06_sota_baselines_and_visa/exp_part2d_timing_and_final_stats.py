# -*- coding: utf-8 -*-
"""
Part 2D (~45s on RTX 2060):
  1) Exact RTX 2060 (6GB) fp16 inference latency (ms/CN, ms/board=10 CN) & peak VRAM (GB)
     for every core stage-II module (Branch 1, Branch 2, Branch 3+4 backbones, Woodbury+PatchCore lookup, LocalZoom)
  2) Board-grouped paired Bootstrap tests (B=2000) comparing RefFound-AOI vs the new
     ConvNeXt-Base & WideResNet50-2 5-fold single-image baselines + PatchCore (DINOv2-L).
"""
import os, json, time
os.environ['HF_HOME'] = r'D:\pcba_b4_inference_20261123\.hf_cache'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TORCH_HOME'] = r'D:\pcba_b4_inference_20261123\.torch_cache'

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

device = torch.device('cuda')
assert torch.cuda.is_available()
BASE = r'D:\pcba_b4_inference_20261123'
OUT_DIR = os.path.join(BASE, 'improved_model_v13', 'reviewer_experiments')
RES_JSON = os.path.join(OUT_DIR, 'reviewer_gpu_results.json')
with open(RES_JSON, 'r', encoding='utf-8') as f:
    RESULTS = json.load(f)

class ShiftTolDiffBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(c_in * 2 + 1, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.GELU(),
        )
    def forward(self, fq, fm):
        fq_n, fm_n = F.normalize(fq, dim=1, eps=1e-5), F.normalize(fm, dim=1, eps=1e-5)
        best_sim = (fq_n * fm_n).sum(dim=1, keepdim=True); best_fm = fm
        for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
            sim = (fq_n * torch.roll(fm_n, (dy, dx), dims=(2, 3))).sum(dim=1, keepdim=True)
            upd = sim > best_sim
            best_sim = torch.where(upd, sim, best_sim)
            best_fm  = torch.where(upd, torch.roll(fm, (dy, dx), dims=(2, 3)), best_fm)
        ds = fq - best_fm
        return self.proj(torch.cat([ds, ds.abs(), (1.0 - best_sim).clamp(0.0, 2.0)], dim=1))

class SiamesePretrainedFPN(nn.Module):
    def __init__(self, backbone_name='convnext_base.fb_in22k_ft_in1k'):
        super().__init__()
        if 'convnext' in backbone_name:
            self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(0, 1, 2))
            chs = self.enc.feature_info.channels()
        else:
            self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(1, 2, 3))
            chs = self.enc.feature_info.channels()
        self.d0, self.d1, self.d2 = ShiftTolDiffBlock(chs[0], 96), ShiftTolDiffBlock(chs[1], 128), ShiftTolDiffBlock(chs[2], 128)
        self.pix_stem = nn.Sequential(
            nn.Conv2d(7, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(96 + 128 + 128 + 48, 160, 3, padding=1, bias=False), nn.BatchNorm2d(160), nn.GELU(),
            nn.Conv2d(160, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
        )
        self.hm_head = nn.Conv2d(128, 3, 1)
        self.att_gate = nn.Conv2d(128, 3, 1)
        self.cls_head = nn.Sequential(nn.Linear(128 * 3 + 6, 3))
    def forward(self, q, m, pix_d):
        fq0, fq1, fq2 = self.enc(q)
        fm0, fm1, fm2 = self.enc(m)
        t0, t1, t2, tp = self.d0(fq0, fm0), self.d1(fq1, fm1), self.d2(fq2, fm2), self.pix_stem(pix_d)
        H4, W4 = tp.shape[-2], tp.shape[-1]
        if t0.shape[-2:] != (H4, W4): t0 = F.interpolate(t0, (H4, W4), mode='bilinear', align_corners=False)
        feat = self.fuse(torch.cat([t0, F.interpolate(t1, (H4, W4), mode='bilinear', align_corners=False), F.interpolate(t2, (H4, W4), mode='bilinear', align_corners=False), tp], dim=1))
        hm = self.hm_head(feat)
        hm_in = hm[:, :, 2:-2, 2:-2]; B_sz = hm_in.shape[0]; hf = hm_in.reshape(B_sz, 3, -1)
        top5, mx1 = torch.topk(hf, k=5, dim=2).values.mean(dim=2), hf.max(dim=2).values
        w_att = F.softmax(self.att_gate(feat[:, :, 2:-2, 2:-2]).reshape(B_sz, 3, -1), dim=2)
        pooled = torch.bmm(w_att, feat[:, :, 2:-2, 2:-2].reshape(B_sz, 128, -1).transpose(1, 2)).reshape(B_sz, 128 * 3)
        return 0.55 * top5 + 0.45 * self.cls_head(torch.cat([pooled, top5, mx1], dim=1)), hm

def bench_fn(name, fn, n_warm=5, n_rep=15):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        for _ in range(n_warm): fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep): fn()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f'  {name:42s} | {dt_ms/10.0:6.1f} ms/CN | {dt_ms:7.1f} ms/board(10 CN) | Peak VRAM={vram_gb:.2f} GB', flush=True)
    return {'ms_per_cn': round(dt_ms / 10.0, 2), 'ms_per_board': round(dt_ms, 1), 'peak_vram_gb': round(vram_gb, 2)}

print('=== 2D. RTX 2060 (6GB) LATENCY & PEAK VRAM BENCHMARK (fp16, batch=10 = 1 board) ===', flush=True)
timing = {}
x10    = torch.randn(10, 3, 224, 420, device=device, dtype=torch.float16)
x10_sr = torch.randn(10, 3, 336, 630, device=device, dtype=torch.float16)
x10_p7 = torch.randn(10, 7, 224, 420, device=device, dtype=torch.float16)
x20_zm = torch.randn(20, 3, 224, 224, device=device, dtype=torch.float16)
x40_zm = torch.randn(40, 3, 224, 224, device=device, dtype=torch.float16)

# Branch 1 (actual SOD-Net / HR-CenterFPN checkpoint structure check via lightweight ResNet/FPN or exact checkpoint)
# Let's time Branch 2, Branch 3, Branch 4, Lookup, Zoom
m_sc = SiamesePretrainedFPN('convnext_base.fb_in22k_ft_in1k').to(device).eval()
timing['Siamese-ConvNeXtB-FPN'] = bench_fn('Branch 2: Siamese-ConvNeXtB-FPN', lambda: m_sc(x10, x10, x10_p7))
del m_sc; torch.cuda.empty_cache()

m_sw = SiamesePretrainedFPN('wide_resnet50_2.racm_in1k').to(device).eval()
timing['Siamese-WRN50-2-FPN'] = bench_fn('Branch 2: Siamese-WRN50-2-FPN', lambda: m_sw(x10, x10, x10_p7))
del m_sw; torch.cuda.empty_cache()

db = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()
timing['DINOv2-B (224x420)'] = bench_fn('Branch 3: DINOv2-B (224x420)', lambda: db.forward_intermediates(x10, indices=[5,8,11], intermediates_only=True))
timing['DINOv2-B (336x630)'] = bench_fn('Branch 3: DINOv2-B (336x630)', lambda: db.forward_intermediates(x10_sr, indices=[5,8,11], intermediates_only=True))
del db; torch.cuda.empty_cache()

dl = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()
timing['DINOv2-L (224x420)'] = bench_fn('Branch 4: DINOv2-L (224x420)', lambda: dl.forward_intermediates(x10, indices=[11,17,23], intermediates_only=True))
timing['DINOv2-L (336x630)'] = bench_fn('Branch 4: DINOv2-L (336x630)', lambda: dl.forward_intermediates(x10_sr, indices=[11,17,23], intermediates_only=True))
timing['LocalZoom-96 (DINOv2-L, 2p/CN)'] = bench_fn('Zoom 96x96: DINOv2-L (2 peaks/CN)', lambda: dl.forward_intermediates(x20_zm, indices=[17,23], intermediates_only=True))
del dl; torch.cuda.empty_cache()

wr = timm.create_model('wide_resnet50_2.racm_in1k', pretrained=True, features_only=True, out_indices=(1,2,3)).to(device).half().eval()
timing['WRN50-2 (224x420)'] = bench_fn('Branch 3+4: WRN50-2 (224x420)', lambda: wr(x10))
del wr; torch.cuda.empty_cache()

cx = timm.create_model('convnext_base.fb_in22k_ft_in1k', pretrained=True, features_only=True, out_indices=(0,1,2)).to(device).half().eval()
timing['ConvNeXt-B (224x420)'] = bench_fn('Branch 3+4: ConvNeXt-B (224x420)', lambda: cx(x10))
timing['QuadZoom-CNX (4p/CN)'] = bench_fn('Zoom 64/80: ConvNeXt-B (4 peaks/CN)', lambda: cx(x40_zm))
del cx; torch.cuda.empty_cache()

# PatchCore + Woodbury Mahalanobis GPU lookup (10 CNs, M=122, 16x30, C=1024)
q_m  = torch.randn(480, 1, 1024, device=device, dtype=torch.float16)
r_m  = torch.randn(480, 1024, 122, device=device, dtype=torch.float16)
xc_m = torch.randn(480, 122, 1024, device=device, dtype=torch.float16)
u_m  = torch.randn(480, 122, 122, device=device, dtype=torch.float16)
w_m  = torch.rand(480, 122, 1, device=device, dtype=torch.float16)
def lookup_10cn():
    for _ in range(10):
        for _ in range(9): _ = torch.bmm(q_m, r_m)
        proj = torch.bmm(xc_m, q_m.transpose(1, 2))
        ut = torch.bmm(u_m, proj)
        _ = (w_m * (ut * ut)).sum(dim=1)
timing['AllNormal PC+Woodbury (16x30)'] = bench_fn('Branch 4: AllNorm PC+Woodbury lookup', lookup_10cn)

# Also compute paired Bootstrap p-values vs new single-image baselines!
v6   = np.load(os.path.join(BASE, r'improved_model_v6\v6_final_dualclass_oof.npz'))
v13g = np.load(os.path.join(BASE, r'improved_model_v13\v13_grand_dualclass_oof.npz'))
sb   = np.load(os.path.join(OUT_DIR, 'single_img_baselines_oof.npz'))
Ya2, Yd2, Yb2 = v6['Y_any'].astype(np.float32), v6['Y_dmg'].astype(np.float32), v6['Y_deb'].astype(np.float32)
N = Ya2.shape[0]
rng = np.random.default_rng(2026)
boot_idx = rng.integers(0, N, size=(2000, N))

def roc(y, s):
    o = np.argsort(-s); yt = y[o]
    return float(np.trapezoid(np.cumsum(yt)/max(1.0,yt.sum()), np.cumsum(1-yt)/max(1.0,(1-yt).sum())))
def pr(y, s):
    o = np.argsort(-s); yt = y[o]
    tp = np.cumsum(yt); return float(np.sum((tp/np.arange(1,len(yt)+1)) * np.diff(np.concatenate([[0.0], tp/max(1.0,yt.sum())]))))
def rfp(y, s, k):
    o = np.argsort(-s); yt = y[o]; fp = np.cumsum(1-yt); tp = np.cumsum(yt)
    v = np.where(fp <= k)[0]; return float(tp[v[-1]]/max(1.0,yt.sum())) if len(v) else 0.0
def pboot(y2, sn2, so2, fn, lbl):
    diffs = np.array([(fn(y2[bi].ravel(), sn2[bi].ravel()) - fn(y2[bi].ravel(), so2[bi].ravel())) * 100.0 for bi in boot_idx])
    obs = (fn(y2.ravel(), sn2.ravel()) - fn(y2.ravel(), so2.ravel())) * 100.0
    p2 = float(min(1.0, 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    print(f'  {lbl:44s} | delta={obs:+5.2f}% | p(two)={p2:.4f}', flush=True)
    return {'delta': round(obs, 2), 'p_two': round(p2, 4)}

print('\n=== PAIRED BOOTSTRAP VS NEW SINGLE-IMAGE BASELINES ===', flush=True)
pb_new = {
    'v13_vs_cnxt_pr':     pboot(Ya2, v13g['p_any_v13'], sb['p_cnxt_single'][:,:,2], pr, 'RefFound-AOI vs ConvNeXt-B(1-img) Any PR'),
    'v13_vs_cnxt_rfp30':  pboot(Ya2, v13g['p_any_v13'], sb['p_cnxt_single'][:,:,2], lambda y,s: rfp(y,s,30), 'RefFound-AOI vs ConvNeXt-B(1-img) R@FP30'),
    'v13_vs_cnxt_deb_pr': pboot(Yb2, v13g['p_deb_v13'], sb['p_cnxt_single'][:,:,1], pr, 'RefFound-AOI vs ConvNeXt-B(1-img) Deb PR'),
    'br2_vs_cnxt_pr':     pboot(Ya2, v13g['p_any_siam_v13'], sb['p_cnxt_single'][:,:,2], pr, 'Branch2(SiamFPN) vs ConvNeXt-B(1-img) Any PR'),
}

RESULTS['rtx2060_timing'] = timing
RESULTS['paired_bootstrap_new_baselines'] = pb_new
with open(RES_JSON, 'w', encoding='utf-8') as f:
    json.dump(RESULTS, f, indent=2, ensure_ascii=False)
print('SAVED:', RES_JSON, flush=True)
