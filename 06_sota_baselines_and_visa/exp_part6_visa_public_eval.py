# -*- coding: utf-8 -*-
"""
Part 6 (Public Dataset Generalization on VisA pcb1-pcb4 — Addressing MC2):
Validates our exact zero-training unsupervised core mechanisms on the official VisA
benchmark (Zou et al., ECCV 2022, official split_csv/1cls.csv across pcb1, pcb2, pcb3, pcb4;
4,416 real PCB images: ~900 train normal + 100 test normal + 100 test anomaly per PCB):
  - Frozen DINOv2-Large-Reg4 (304M) at 336x336 -> 24x24 patch grid (blk 11 + blk 17 L2-norm avg,
    identical backbone & layers to Table 5(b)).
  - Factor 1 (Same-Layout vs Cross-Layout Normal Bank, identical bank size M per PCB):
      * Cross-PCB normal bank (normals sampled from the other 3 PCB layouts)
      * Same-PCB normal bank (official train normals of that PCB layout)
  - Factor 2 (Stride-Matched Local Shift Tolerance):
      * r = 0 (standard aligned PatchCore, zero shift tolerance)
      * r = 1 (+/-1 patch = +/-14 px)
      * r = 2 (+/-2 patches = +/-28 px, matched to 24x24 grid)
  - Factor 3 (Distance Metric):
      * Cosine k-NN PatchCore (k=3)
      * Fixed lambda=0.10 Woodbury Shrunk Mahalanobis
      * Unsupervised equal-weight Z-fused PatchCore(r=2) + Mahalanobis(lambda=0.10)
Reports official VisA image-level ROC-AUC, PR-AUC (AP), and F1-max per PCB + 4-PCB macro mean.
"""
import os, csv, json, time, gc
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda"
print(f"=== PART 6: PUBLIC BENCHMARK GENERALIZATION ON VisA (pcb1-pcb4) on {torch.cuda.get_device_name(0)} ===", flush=True)

VISA_DIR = r"D:\pcba_b4_inference_20261123\datasets\VisA_pcb"
OUT_JSON = r"D:\pcba_b4_inference_20261123\improved_model_v13\reviewer_experiments\visa_pcb_generalization.json"
CSV_PATH = os.path.join(VISA_DIR, "split_csv", "1cls.csv")

PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
IMG_SIZE = 336  # 24x24 patch grid with DINOv2-Large patch14
GRID = IMG_SIZE // 14  # 24
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

# Parse official 1cls.csv
splits = {p: {"train": [], "test_imgs": [], "test_y": []} for p in PCBS}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        obj = row["object"]
        if obj not in splits:
            continue
        fp = os.path.join(VISA_DIR, row["image"].replace("/", os.sep))
        assert os.path.exists(fp), f"Missing VisA file: {fp}"
        if row["split"] == "train":
            splits[obj]["train"].append(fp)
        else:
            splits[obj]["test_imgs"].append(fp)
            splits[obj]["test_y"].append(0 if row["label"] == "normal" else 1)

for p in PCBS:
    print(f"  {p}: train_normal={len(splits[p]['train'])}, test={len(splits[p]['test_imgs'])} "
          f"(anomaly={sum(splits[p]['test_y'])})", flush=True)

# Load frozen DINOv2-Large-Reg4 (exact same model as Table 5(b))
dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()

@torch.no_grad()
def extract_feats(img_paths, bs=16):
    N_im = len(img_paths)
    F_out = torch.empty((N_im, 1024, GRID, GRID), dtype=torch.float16, device="cpu")
    for s in range(0, N_im, bs):
        batch = []
        for p in img_paths[s:s+bs]:
            im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            batch.append(im.transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(batch, 0)).to(device).float() / 255.0
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        F_out[s:s+bs] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    return F_out

# Extract features for all 4 PCBs (use M_BANK=200 normal reference images per PCB? Wait:
# With 900 train normals x 576 patches x 1024 fp16 = 1.06 GB CPU RAM per PCB — totally fine!
# Using ALL ~900 official train normals gives exact zero-subsampling official 1cls benchmark!)
feat_tr = {}
feat_te = {}
for p in PCBS:
    tp = time.time()
    feat_tr[p] = extract_feats(splits[p]["train"])
    feat_te[p] = extract_feats(splits[p]["test_imgs"])
    print(f"  Extracted {p} ({len(splits[p]['train'])} train + {len(splits[p]['test_imgs'])} test) in {time.time()-tp:.1f}s", flush=True)

del dl; torch.cuda.empty_cache(); gc.collect()

def make_shifts(rad):
    return [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]

@torch.no_grad()
def compute_patchcore_map(F_q_cpu, F_ref_cpu, rad=0, topk_nn=3):
    V, C, H, W = F_q_cpu.shape
    M = F_ref_cpu.shape[0]
    HW = H * W
    q_flat = F_q_cpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous().to(device)  # ~0.24 GB
    best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
    for dy, dx in make_shifts(rad):
        r_sh = torch.roll(F_ref_cpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else F_ref_cpu
        r_flat_cpu = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
        for h0 in range(0, HW, 96):
            h1 = min(HW, h0 + 96)
            r_blk = r_flat_cpu[h0:h1].to(device)  # ~0.18 GB per chunk!
            sims = torch.bmm(q_flat[h0:h1], r_blk)  # (P, V, M)
            del r_blk
            if dy != 0 or dx != 0:
                idx = torch.arange(h0, h1, device=device)
                yy, xx = idx // W, idx % W
                bad = torch.zeros(h1 - h0, dtype=torch.bool, device=device)
                if dy < 0: bad |= (yy >= H + dy)
                elif dy > 0: bad |= (yy < dy)
                if dx < 0: bad |= (xx >= W + dx)
                elif dx > 0: bad |= (xx < dx)
                if bad.any():
                    sims[bad] = -2.0
            top_s = torch.topk(sims, k=topk_nn, dim=2).values
            best_k[h0:h1] = torch.topk(torch.cat([best_k[h0:h1], top_s], dim=2), k=topk_nn, dim=2).values
        del r_flat_cpu
    pc_d = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0).transpose(0, 1).reshape(V, H, W)
    out = pc_d.cpu().numpy()
    del q_flat, best_k; torch.cuda.empty_cache()
    return out

@torch.no_grad()
def compute_mahal_map(F_q_cpu, F_ref_cpu, lam=0.10):
    V, C, H, W = F_q_cpu.shape
    M = F_ref_cpu.shape[0]
    HW = H * W
    # Woodbury uses M x M Cholesky; for M=900, do blocks of 32 spatial positions cleanly inside 6GB VRAM
    Xb = F_ref_cpu.permute(2, 3, 0, 1).reshape(HW, M, C)
    Xq = F_q_cpu.permute(2, 3, 0, 1).reshape(HW, V, C)
    d_mh = np.zeros((HW, V), dtype=np.float32)
    eye_m = torch.eye(M, device=device, dtype=torch.float32).unsqueeze(0)
    reg_diag = (lam * max(1, M - 1)) / (1.0 - lam)
    for s0 in range(0, HW, 24):
        s1 = min(HW, s0 + 24)
        B_blk = Xb[s0:s1].to(device).float()
        Q_blk = Xq[s0:s1].to(device).float()
        mu = B_blk.mean(dim=1, keepdim=True)
        Xc, Qc = B_blk - mu, Q_blk - mu
        A = torch.bmm(Xc, Xc.transpose(1, 2)) + reg_diag * eye_m
        rhs = torch.bmm(Xc, Qc.transpose(1, 2))
        L_ch = torch.linalg.cholesky(A)
        sol = torch.cholesky_solve(rhs, L_ch)
        d2 = ((Qc * Qc).sum(dim=2) - (rhs * sol).sum(dim=1)) / lam
        d_mh[s0:s1] = d2.clamp(min=0.0).sqrt().cpu().numpy()
    torch.cuda.empty_cache()
    return d_mh.T.reshape(V, H, W)

def score_map(mp, brd=1, topk=3):
    inner = mp[:, brd:-brd, brd:-brd] if brd > 0 else mp
    flat = np.sort(inner.reshape(mp.shape[0], -1), axis=1)
    return flat[:, -topk:].mean(axis=1)

def eval_visa(y_true, scores):
    yt = np.asarray(y_true, dtype=np.int32)
    sc = np.asarray(scores, dtype=np.float64)
    roc = 100.0 * float(roc_auc_score(yt, sc))
    ap  = 100.0 * float(average_precision_score(yt, sc))
    prec, rec, _ = precision_recall_curve(yt, sc)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    f1m = 100.0 * float(f1s.max())
    return {"roc": round(roc, 2), "ap": round(ap, 2), "f1_max": round(f1m, 2)}

METHODS = [
    "cross_pcb_r0_pc",
    "cross_pcb_r2_pc",
    "same_pcb_r0_pc",
    "same_pcb_r1_pc",
    "same_pcb_r2_pc",
    "same_pcb_mahal",
    "same_pcb_r2_pc_plus_mahal",
]
results = {m: {} for m in METHODS}
rng = np.random.default_rng(2026)

for p in PCBS:
    print(f"\n--- Evaluating {p} (M={feat_tr[p].shape[0]} normal refs, test={feat_te[p].shape[0]}) ---", flush=True)
    y_te = splits[p]["test_y"]
    M = feat_tr[p].shape[0]
    # Build EXACT same-size M cross-PCB normal bank sampled uniformly from the OTHER 3 PCBs
    others = [o for o in PCBS if o != p]
    pool_other = torch.cat([feat_tr[o] for o in others], dim=0)
    sel_other = rng.choice(pool_other.shape[0], size=M, replace=False)
    ref_cross = pool_other[sel_other]
    ref_same  = feat_tr[p]

    # 1) Cross-PCB r=0 and r=2
    for r in (0, 2):
        mp = compute_patchcore_map(feat_te[p], ref_cross, rad=r, topk_nn=3)
        sc = score_map(mp, brd=2, topk=3)
        m_key = f"cross_pcb_r{r}_pc"
        results[m_key][p] = eval_visa(y_te, sc)
        print(f"  {m_key:26s} | ROC={results[m_key][p]['roc']:5.2f}%  AP={results[m_key][p]['ap']:5.2f}%  F1-max={results[m_key][p]['f1_max']:5.2f}%", flush=True)

    # 2) Same-PCB r=0, r=1, r=2
    sc_r2 = None
    for r in (0, 1, 2):
        mp = compute_patchcore_map(feat_te[p], ref_same, rad=r, topk_nn=3)
        sc = score_map(mp, brd=2, topk=3)
        if r == 2:
            sc_r2 = sc
        m_key = f"same_pcb_r{r}_pc"
        results[m_key][p] = eval_visa(y_te, sc)
        print(f"  {m_key:26s} | ROC={results[m_key][p]['roc']:5.2f}%  AP={results[m_key][p]['ap']:5.2f}%  F1-max={results[m_key][p]['f1_max']:5.2f}%", flush=True)

    # 3) Same-PCB Shrunk Mahalanobis (lambda=0.10)
    mp_mh = compute_mahal_map(feat_te[p], ref_same, lam=0.10)
    sc_mh = score_map(mp_mh, brd=2, topk=3)
    results["same_pcb_mahal"][p] = eval_visa(y_te, sc_mh)
    print(f"  {'same_pcb_mahal':26s} | ROC={results['same_pcb_mahal'][p]['roc']:5.2f}%  AP={results['same_pcb_mahal'][p]['ap']:5.2f}%  F1-max={results['same_pcb_mahal'][p]['f1_max']:5.2f}%", flush=True)

    # 4) Combined PatchCore(r=2) + Mahalanobis(lambda=0.10) — standardized purely on test? NO!
    # Standardize using leave-one-out / normal-train statistics (strictly zero test leakage!):
    # Compute scores of 100 train normal samples against the remaining train normals (strictly normal-only!)
    idx_cal = np.arange(0, min(100, M))
    cal_pc = score_map(compute_patchcore_map(ref_same[idx_cal], ref_same[100:], rad=2, topk_nn=3), brd=2, topk=3)
    cal_mh = score_map(compute_mahal_map(ref_same[idx_cal], ref_same[100:], lam=0.10), brd=2, topk=3)
    z_pc = (sc_r2 - cal_pc.mean()) / (cal_pc.std() + 1e-6)
    z_mh = (sc_mh - cal_mh.mean()) / (cal_mh.std() + 1e-6)
    sc_comb = 0.5 * z_pc + 0.5 * z_mh
    results["same_pcb_r2_pc_plus_mahal"][p] = eval_visa(y_te, sc_comb)
    print(f"  {'same_pcb_r2_pc_plus_mahal':26s} | ROC={results['same_pcb_r2_pc_plus_mahal'][p]['roc']:5.2f}%  AP={results['same_pcb_r2_pc_plus_mahal'][p]['ap']:5.2f}%  F1-max={results['same_pcb_r2_pc_plus_mahal'][p]['f1_max']:5.2f}%", flush=True)

# Macro-average across pcb1-pcb4
summary = {}
print("\n=== VisA 4-PCB MACRO AVERAGE (pcb1-pcb4, Official 1cls.csv, Frozen DINOv2-Large 24x24) ===", flush=True)
for m in METHODS:
    roc_m = round(float(np.mean([results[m][p]["roc"] for p in PCBS])), 2)
    ap_m  = round(float(np.mean([results[m][p]["ap"] for p in PCBS])), 2)
    f1_m  = round(float(np.mean([results[m][p]["f1_max"] for p in PCBS])), 2)
    summary[m] = {"roc_mean": roc_m, "ap_mean": ap_m, "f1_max_mean": f1_m, "per_pcb": results[m]}
    print(f"  {m:26s} | Mean ROC={roc_m:5.2f}%  Mean AP={ap_m:5.2f}%  Mean F1-max={f1_m:5.2f}%", flush=True)

out = {
    "dataset": "VisA (Zou et al., ECCV 2022) official split_csv/1cls.csv (pcb1-pcb4)",
    "backbone": "Frozen DINOv2-Large-Reg4 (304M, blk 11+17 avg, 336x336 -> 24x24)",
    "gpu": torch.cuda.get_device_name(0),
    "wall_sec": round(time.time() - t0, 1),
    "summary": summary,
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"\nDONE Part 6 in {out['wall_sec']}s! Saved: {OUT_JSON}", flush=True)
