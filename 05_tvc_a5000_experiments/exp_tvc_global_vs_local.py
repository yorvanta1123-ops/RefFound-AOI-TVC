# -*- coding: utf-8 -*-
"""Controlled same-slot comparison on Lot-II: No-Shift (r=0) vs. Bounded Local Shift (r=1,2,3) vs. Unbounded Global Search.
Exact same features, 5-fold split, M_s normal bank, K_nn=3 cosine matching, interior brd=1 top-3 pooling as exp_tvc_2x2_exact.py.
Runtime on NVIDIA RTX A5000: ~30 seconds.
"""
import os, json, time
os.environ["HF_HOME"] = os.path.expanduser("~/dsp_a5000_exp/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, torch.nn.functional as F, timm
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device("cuda")
kr = np.load(os.path.expanduser("~/dsp_a5000_exp/v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]; Q_rgb = kr["Q_rgb"]; Y_any = kr["Y_any"].astype(np.float32)
N, R = Y_any.shape; n_tot = N * R
Ya_f = Y_any.reshape(-1)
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

def paired_bootstrap_boards(sc_a, sc_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    diffs_pr, diffs_r30 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yt = (Y_any[idx].reshape(-1) > 0.5)
        sa = sc_a[idx].reshape(-1).astype(np.float64)
        sb = sc_b[idx].reshape(-1).astype(np.float64)
        diffs_pr.append(100.0 * (average_precision_score(yt, sa) - average_precision_score(yt, sb)))
    arr = np.array(diffs_pr)
    p = float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))
    return {"delta_pr_pp": round(float(arr.mean()), 2), "ci95_pr": [round(float(np.percentile(arr, 2.5)), 2), round(float(np.percentile(arr, 97.5)), 2)], "p_pr": round(p, 4)}

def run_local(rad):
    H, W, C = 24, 45, 1024; HW = H * W
    maps = np.zeros((N, R, H, W), dtype=np.float32)
    shifts = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_b = np.where((valid_bnums % 5) != fold)[0]
        for sl in range(R):
            tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
            M = len(tr_nrm_sl)
            r_gpu = F_all[tr_nrm_sl, sl].to(device)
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
            maps[va_b, sl] = (1.0 - bk.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W).cpu().numpy()
            del q_gpu, r_gpu, qf, bk
    inner = maps[:, :, 1:-1, 1:-1]
    sc_2d = np.sort(inner.reshape(N, R, -1), axis=2)[:, :, -3:].mean(axis=2)
    return eval_2d(sc_2d), sc_2d

def run_global_same_slot():
    H, W, C = 24, 45, 1024; HW = H * W
    maps = np.zeros((N, R, H, W), dtype=np.float32)
    torch.cuda.synchronize(); tg0 = time.time()
    for fold in range(5):
        va_b = np.where((valid_bnums % 5) == fold)[0]
        tr_b = np.where((valid_bnums % 5) != fold)[0]
        for sl in range(R):
            tr_nrm_sl = [b for b in tr_b if Y_any[b, sl] < 0.5]
            r_gpu = F_all[tr_nrm_sl, sl].to(device)
            q_gpu = F_all[va_b, sl].to(device)
            V = q_gpu.shape[0]
            bank_T = r_gpu.permute(1, 0, 2, 3).reshape(C, -1).contiguous()
            q_flat = q_gpu.permute(0, 2, 3, 1).reshape(V * HW, C).contiguous()
            top3_all = torch.empty((V * HW, 3), device=device, dtype=torch.float16)
            for q0 in range(0, V * HW, 1024):
                q1 = min(V * HW, q0 + 1024)
                sims = torch.matmul(q_flat[q0:q1], bank_T)
                top3_all[q0:q1] = torch.topk(sims, k=3, dim=1).values
            maps[va_b, sl] = (1.0 - top3_all.float().mean(dim=1)).clamp(0.0, 2.0).reshape(V, H, W).cpu().numpy()
            del q_gpu, r_gpu, bank_T, q_flat, top3_all
    torch.cuda.synchronize(); ms_per_board = round(1000.0 * (time.time() - tg0) / N, 2)
    inner = maps[:, :, 1:-1, 1:-1]
    sc_2d = np.sort(inner.reshape(N, R, -1), axis=2)[:, :, -3:].mean(axis=2)
    out = eval_2d(sc_2d); out["match_ms_per_board"] = ms_per_board
    return out, sc_2d

res, scores = {}, {}
for rd in (0, 1, 2, 3):
    tag = f"per_slot_r{rd}"
    torch.cuda.synchronize(); tl0 = time.time()
    out, sc = run_local(rd)
    torch.cuda.synchronize(); out["match_ms_per_board"] = round(1000.0 * (time.time() - tl0) / N, 2)
    res[tag] = out; scores[tag] = sc
    print(f"SAME-SLOT [{tag}]: {res[tag]}", flush=True)

res["per_slot_global"], scores["per_slot_global"] = run_global_same_slot()
print(f"SAME-SLOT [per_slot_global]: {res['per_slot_global']}", flush=True)
res["bootstrap_r2_vs_global"] = paired_bootstrap_boards(scores["per_slot_r2"], scores["per_slot_global"])
res["bootstrap_r2_vs_r0"] = paired_bootstrap_boards(scores["per_slot_r2"], scores["per_slot_r0"])
print(f"BOOTSTRAP r2 vs global: {res['bootstrap_r2_vs_global']}", flush=True)
print(f"BOOTSTRAP r2 vs r0: {res['bootstrap_r2_vs_r0']}", flush=True)
print(f"DONE in {time.time() - t0:.1f}s", flush=True)

os.makedirs(os.path.expanduser("~/tvc_exp"), exist_ok=True)
with open(os.path.expanduser("~/tvc_exp/tvc_global_vs_local.json"), "w") as f:
    json.dump(res, f, indent=2)
