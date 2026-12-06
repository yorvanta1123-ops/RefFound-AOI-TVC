# -*- coding: utf-8 -*-
"""
CAEE Part 12A (A5000): Official VisA (pcb1-pcb4) Pixel-Level Localization Metrics (Pixel-AUROC, Pixel-AP, PRO@30).
Runs 100% on remote NVIDIA RTX A5000 (24 GB) using frozen DINOv2-Large-Reg4 (blk 11 + blk 17 avg, 336x336 -> 24x24).
"""
import os, csv, json, time, gc
os.environ["HF_HOME"] = os.path.expanduser("~/caee_exp/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
import timm
from scipy.ndimage import gaussian_filter, label as cc_label
from sklearn.metrics import roc_auc_score, average_precision_score, auc

t0 = time.time()
device = torch.device("cuda")
assert torch.cuda.is_available()
print(f"=== CAEE PART 12A: VisA pcb1-pcb4 PIXEL-AUROC & PRO on {torch.cuda.get_device_name(0)} ===", flush=True)

VISA_DIR = os.path.expanduser("~/caee_exp/VisA_pcb")
OUT_JSON = os.path.expanduser("~/caee_exp/caee_part12a_visa_pixel_pro.json")
CSV_PATH = os.path.join(VISA_DIR, "split_csv", "1cls.csv")

PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
IMG_SIZE = 336
GRID = IMG_SIZE // 14  # 24
EVAL_SIZE = 256
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

splits = {p: {"train": [], "test_imgs": [], "test_masks": [], "test_y": []} for p in PCBS}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        obj = row["object"]
        if obj not in splits:
            continue
        fp = os.path.join(VISA_DIR, row["image"])
        assert os.path.exists(fp), f"Missing image: {fp}"
        if row["split"] == "train":
            splits[obj]["train"].append(fp)
        else:
            splits[obj]["test_imgs"].append(fp)
            is_anom = 0 if row["label"] == "normal" else 1
            splits[obj]["test_y"].append(is_anom)
            mp = os.path.join(VISA_DIR, row["mask"]) if (is_anom and row.get("mask")) else ""
            if is_anom:
                assert os.path.exists(mp), f"Missing mask: {mp}"
            splits[obj]["test_masks"].append(mp)

dl = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()

@torch.no_grad()
def extract_feats(img_paths, bs=48):
    N_im = len(img_paths)
    F_out = torch.empty((N_im, 1024, GRID, GRID), dtype=torch.float16, device="cpu")
    for s in range(0, N_im, bs):
        batch = []
        for p in img_paths[s:s+bs]:
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            batch.append(im.transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(batch, 0)).to(device).float() / 255.0
        x = ((x - IM_MEAN) / IM_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        F_out[s:s+bs] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
    return F_out

def make_shifts(rad):
    return [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]

@torch.no_grad()
def compute_patchcore_map(F_q_cpu, F_ref_cpu, rad=0, topk_nn=3):
    V, C, H, W = F_q_cpu.shape
    M = F_ref_cpu.shape[0]
    HW = H * W
    q_flat = F_q_cpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous().to(device)
    best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
    for dy, dx in make_shifts(rad):
        r_sh = torch.roll(F_ref_cpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else F_ref_cpu
        r_flat = r_sh.permute(2, 3, 1, 0).reshape(HW, C, M).contiguous()
        for h0 in range(0, HW, 192):
            h1 = min(HW, h0 + 192)
            r_blk = r_flat[h0:h1].to(device)
            sims = torch.bmm(q_flat[h0:h1], r_blk)
            del r_blk
            if dy != 0 or dx != 0:
                idx = torch.arange(h0, h1, device=device)
                yy, xx = idx // W, idx % W
                bad = ((yy - dy) < 0) | ((yy - dy) >= H) | ((xx - dx) < 0) | ((xx - dx) >= W)
                if bad.any():
                    sims[bad] = -2.0
            top_s = torch.topk(sims, k=topk_nn, dim=2).values
            best_k[h0:h1] = torch.topk(torch.cat([best_k[h0:h1], top_s], dim=2), k=topk_nn, dim=2).values
            del sims, top_s
        del r_flat
    dist = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0)
    del q_flat, best_k
    torch.cuda.empty_cache()
    return dist.T.reshape(V, H, W).cpu().numpy()

def compute_pixel_metrics(amaps_24, mask_paths, y_img, sigma=4.0, n_steps=200, fpr_limit=0.30):
    V = len(mask_paths)
    gt_masks = np.zeros((V, EVAL_SIZE, EVAL_SIZE), dtype=np.uint8)
    pred_maps = np.zeros((V, EVAL_SIZE, EVAL_SIZE), dtype=np.float32)
    for i in range(V):
        up = cv2.resize(amaps_24[i].astype(np.float32), (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_LINEAR)
        pred_maps[i] = gaussian_filter(up, sigma=sigma)
        if mask_paths[i]:
            mk = cv2.imread(mask_paths[i], cv2.IMREAD_GRAYSCALE)
            mk = cv2.resize(mk, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_NEAREST)
            gt_masks[i] = (mk > 0).astype(np.uint8)

    y_flat = gt_masks.reshape(-1)
    p_flat = pred_maps.reshape(-1)
    p_auroc = 100.0 * float(roc_auc_score(y_flat, p_flat))
    p_ap = 100.0 * float(average_precision_score(y_flat, p_flat))

    neg_scores = pred_maps[gt_masks == 0]
    neg_total = float(neg_scores.size)
    cc_regions = []
    for i in range(V):
        if gt_masks[i].sum() == 0:
            continue
        lbl, n_cc = cc_label(gt_masks[i])
        for c in range(1, n_cc + 1):
            cc_regions.append(pred_maps[i][lbl == c])

    q_low = float(np.quantile(neg_scores, 1.0 - min(0.35, fpr_limit + 0.05)))
    q_high = float(pred_maps.max())
    thrs = np.linspace(q_high, q_low, n_steps)
    fprs, pros = [0.0], [0.0]
    neg_sorted = np.sort(neg_scores)
    for thr in thrs:
        fp_cnt = neg_total - float(np.searchsorted(neg_sorted, thr, side="left"))
        fpr = fp_cnt / neg_total
        pro = float(np.mean([float((pts >= thr).mean()) for pts in cc_regions]))
        fprs.append(fpr)
        pros.append(pro)
        if fpr >= fpr_limit:
            break

    fprs = np.array(fprs, dtype=np.float64)
    pros = np.array(pros, dtype=np.float64)
    if fprs[-1] > fpr_limit and len(fprs) >= 2:
        k = np.searchsorted(fprs, fpr_limit)
        if k > 0:
            t_interp = (fpr_limit - fprs[k - 1]) / max(1e-12, fprs[k] - fprs[k - 1])
            p_interp = pros[k - 1] + t_interp * (pros[k] - pros[k - 1])
            fprs = np.append(fprs[:k], fpr_limit)
            pros = np.append(pros[:k], p_interp)
    aupro = 100.0 * float(auc(fprs, pros) / fpr_limit)

    inner = amaps_24[:, 1:-1, 1:-1].reshape(V, -1)
    img_sc = np.sort(inner, axis=1)[:, -3:].mean(axis=1)
    i_roc = 100.0 * float(roc_auc_score(y_img, img_sc))
    i_ap = 100.0 * float(average_precision_score(y_img, img_sc))
    return {
        "image_roc": round(i_roc, 2),
        "image_ap": round(i_ap, 2),
        "pixel_auroc": round(p_auroc, 2),
        "pixel_ap": round(p_ap, 2),
        "pro_30": round(aupro, 2),
        "n_cc_regions": len(cc_regions),
    }

results = {"gpu": torch.cuda.get_device_name(0), "eval_size": EVAL_SIZE, "per_pcb": {}, "macro_mean": {}}
for rad in (0, 1, 2):
    results["per_pcb"][f"r{rad}"] = {}

for p in PCBS:
    tp = time.time()
    f_tr = extract_feats(splits[p]["train"])
    f_te = extract_feats(splits[p]["test_imgs"])
    y_te = np.array(splits[p]["test_y"], dtype=np.int32)
    print(f"\n[{p}] extracted in {time.time()-tp:.1f}s (train={len(f_tr)}, test={len(f_te)})", flush=True)
    for rad in (0, 1, 2):
        am = compute_patchcore_map(f_te, f_tr, rad=rad, topk_nn=3)
        m = compute_pixel_metrics(am, splits[p]["test_masks"], y_te)
        results["per_pcb"][f"r{rad}"][p] = m
        print(f"  {p} r={rad} | I-ROC={m['image_roc']:5.2f}% I-AP={m['image_ap']:5.2f}% | P-AUROC={m['pixel_auroc']:5.2f}% P-AP={m['pixel_ap']:5.2f}% PRO@30={m['pro_30']:5.2f}%", flush=True)
    del f_tr, f_te
    gc.collect()

del dl; torch.cuda.empty_cache()

for rad in (0, 1, 2):
    rk = f"r{rad}"
    agg = {mk: round(float(np.mean([results["per_pcb"][rk][p][mk] for p in PCBS])), 2)
           for mk in ("image_roc", "image_ap", "pixel_auroc", "pixel_ap", "pro_30")}
    results["macro_mean"][rk] = agg
    print(f"\n[MEAN r={rad}] I-ROC={agg['image_roc']}% I-AP={agg['image_ap']}% | P-AUROC={agg['pixel_auroc']}% P-AP={agg['pixel_ap']}% PRO@30={agg['pro_30']}%", flush=True)

results["wall_sec"] = round(time.time() - t0, 1)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"\nDONE Part 12A (A5000) in {results['wall_sec']}s -> {OUT_JSON}", flush=True)
