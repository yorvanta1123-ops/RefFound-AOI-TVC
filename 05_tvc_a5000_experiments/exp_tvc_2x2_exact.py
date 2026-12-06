# -*- coding: utf-8 -*-
"""Exact 15-second 2x2 cell completion matching exp_part3_mechanisms_and_slot_prior.py (map_top3_score, brd=1, top-3 cells)."""
import os, json
os.environ["HF_HOME"] = os.path.expanduser("~/dsp_a5000_exp/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, torch.nn.functional as F, timm
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda")
kr = np.load(os.path.expanduser("~/dsp_a5000_exp/v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]; Q_rgb = kr["Q_rgb"]; Y_any = kr["Y_any"].astype(np.float32)
N, R = Y_any.shape; n_tot = N * R
B_flat = np.repeat(valid_bnums, R); S_flat = np.tile(np.arange(R), N); Ya_f = Y_any.reshape(-1)
Q_flat = Q_rgb.reshape(n_tot, 3, 224, 420)
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()
outs = []
with torch.no_grad():
    for s in range(0, n_tot, 24):
        x = torch.from_numpy(Q_flat[s:s+24]).to(device).float() / 255.0
        x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        outs.append(F.normalize(dm, dim=1, eps=1e-5).half().cpu())
F_all = torch.cat(outs, dim=0).reshape(N, R, 1024, 24, 45)
del dl; torch.cuda.empty_cache()

def eval_2d(sc_2d):
    yt = (Ya_f > 0.5); sc = sc_2d.reshape(-1).astype(np.float64)
    roc = 100.0 * float(roc_auc_score(yt, sc)); pr = 100.0 * float(average_precision_score(yt, sc))
    o = np.argsort(-sc, kind="mergesort"); yo, so = yt[o], sc[o]
    c = np.r_[np.where(so[:-1] != so[1:])[0], len(so) - 1]
    tp, fp = np.cumsum(yo)[c], np.cumsum(~yo)[c]
    v = np.where(fp <= 30)[0]
    r30 = round(100.0 * int(tp[v[-1]]) / int(yt.sum()), 2) if len(v) else 0.0
    return {"roc": round(roc, 2), "pr": round(pr, 2), "r30": r30}

def run_cell(per_slot, rad):
    H, W, C = 24, 45, 1024; HW = H * W
    maps = np.zeros((N, R, H, W), dtype=np.float32)
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    rng = np.random.default_rng(42)
    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_b = np.where((valid_bnums % 5) != fold)[0]
        for sl in range(R):
            tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
            M = len(tr_nrm_sl)
            if per_slot:
                r_gpu = F_all[tr_nrm_sl, sl].to(device)
            else:
                # Cross-slot pooled from OTHER slots (strictly mismatched slot pool as in exp_part3!)
                pool = [(b, s2) for b in tr_b for s2 in range(R) if s2 != sl and Y_any[b, s2] < 0.5]
                sel = rng.choice(len(pool), size=M, replace=False)
                r_gpu = torch.stack([F_all[pool[i][0], pool[i][1]] for i in sel], dim=0).to(device)
            q_gpu = F_all[va_b, sl].to(device)
            V = q_gpu.shape[0]
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            bk = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            for dy, dx in shifts:
                rs = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
                rf = rs.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
                for h0 in range(0, HW, 512):
                    h1 = min(HW, h0 + 512)
                    sims = torch.bmm(qf[h0:h1], rf[h0:h1])
                    if dy or dx:
                        idx = torch.arange(h0, h1, device=device)
                        yy, xx = idx // W, idx % W
                        bad = ((yy - dy) < 0) | ((yy - dy) >= H) | ((xx - dx) < 0) | ((xx - dx) >= W)
                        if bad.any(): sims[bad] = -2.0
                    ts = torch.topk(sims, k=3, dim=2).values
                    bk[h0:h1] = torch.topk(torch.cat([bk[h0:h1], ts], dim=2), k=3, dim=2).values
            dist = (1.0 - bk.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W).cpu().numpy()
            maps[va_b, sl] = dist
            del q_gpu, r_gpu, qf, bk
    # Exact map_top3_score (interior brd=1, mean of top-3 cells)
    inner = maps[:, :, 1:-1, 1:-1]
    sc_2d = np.sort(inner.reshape(N, R, -1), axis=2)[:, :, -3:].mean(axis=2)
    return eval_2d(sc_2d)

res = {}
for tag, ps, rd in [("cross_other_r0", False, 0), ("cross_other_r2", False, 2), ("per_slot_r0", True, 0), ("per_slot_r2", True, 2)]:
    res[tag] = run_cell(ps, rd)
    print(f"EXACT 2x2 [{tag}]: {res[tag]}", flush=True)
with open(os.path.expanduser("~/tvc_exp/tvc_2x2_exact.json"), "w") as f:
    json.dump(res, f, indent=2)
