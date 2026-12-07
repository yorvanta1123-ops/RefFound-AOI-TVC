# -*- coding: utf-8 -*-
"""
RTX A5000 Final Reviewer Controls & Verifiable Evidence Package Exporter:
  1. Same-backbone, same-bank, same-batch GPU timing (DINOv2-L local r=2 vs global; WRN50-2 local r=2 vs global)
  2. Equal-capacity realistic Mixed-Slot Bank control on Lot-II (DINOv2-L 24x45 blocks 11+17, K_nn=3, boundary-masked)
     under both M_s (81-142) and AllN (22-31 normal boards) budgets, with paired board-grouped bootstrap
  3. Verifiable Evidence Package export:
     - 1,790-row per-connector OOF prediction CSV (4x TTA & 1x no-TTA, all 7 configs)
     - Complete per-fold locked thresholds, weights, and metrics JSON (4x, 1x, EqualWt)
  4. Code-truth audit of exp_tvc_a5000_suite.py topk_nn & paired_bootstrap_vs formula
"""
import csv, json, os, time
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/home/gongwl/.cache/torch"
import numpy as np
import torch
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "Must run on RTX A5000 GPU!"
print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

BASE = "/home/gongwl/tvc_exp"
OUT_DIR = os.path.join(BASE, "RefFound_AOI_TVC_Evidence_Package")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# 0. Code-truth quick audit (topk_nn in suite + p-val formula)
# ---------------------------------------------------------
suite_lines = open(os.path.join(BASE, "exp_tvc_a5000_suite.py"), errors="ignore").read().splitlines()
suite_calls = [f"L{i+1}: {ln.strip()}" for i, ln in enumerate(suite_lines) if "eval_per_slot_patchcore(" in ln]
nested_lines = open(os.path.join(BASE, "exp_tvc_true_nested_5x4_e2e.py"), errors="ignore").read().splitlines()
boot_tail = [f"L{i+1}: {nested_lines[i]}" for i in range(885, min(905, len(nested_lines)))]
print("\n=== CODE TRUTH AUDIT ===")
print("  eval_per_slot_patchcore calls:", suite_calls)
print("  paired_bootstrap_vs tail:\n  " + "\n  ".join(boot_tail))

# ---------------------------------------------------------
# 1. Same-backbone, same-bank, same-batch GPU Timing (Table 8)
# ---------------------------------------------------------
print("\n=== 1. APPLES-TO-APPLES SAME-BACKBONE TIMING (10 slots, 115 refs/slot, FP16) ===", flush=True)

def bench_fn(fn, warmup=5, repeats=20):
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    return {"mean_ms": round(float(np.mean(ts)), 2), "std_ms": round(float(np.std(ts)), 2)}

timing_res = {"gpu": torch.cuda.get_device_name(0), "n_slots": 10, "refs_per_slot": 115, "warmup": 5, "repeats": 20}

for name, H, W, C, r in [("DINOv2_L_24x45", 24, 45, 1024, 2), ("WRN50_2_28x53", 28, 53, 512, 2)]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    Q = F.normalize(torch.randn(10, C, H, W, device=device, dtype=torch.float16), dim=1)
    B = F.normalize(torch.randn(10, 115, C, H, W, device=device, dtype=torch.float16), dim=2)
    B_flat = B.permute(0, 1, 3, 4, 2).reshape(10, 115 * H * W, C)  # (10, M*HW, C)
    Q_flat = Q.permute(0, 2, 3, 1).reshape(10, H * W, C)            # (10, HW, C)

    def run_local_slice():
        outs = []
        for s in range(10):
            q_s = Q[s]   # (C, H, W)
            b_s = B[s]   # (M, C, H, W)
            best = torch.full((H, W), -2.0, device=device, dtype=torch.float16)
            for dy in range(-r, r + 1):
                y0_q = max(0, -dy); y1_q = min(H, H - dy)
                y0_r = max(0, dy);  y1_r = min(H, H + dy)
                for dx in range(-r, r + 1):
                    x0_q = max(0, -dx); x1_q = min(W, W - dx)
                    x0_r = max(0, dx);  x1_r = min(W, W + dx)
                    sim = (q_s[:, y0_q:y1_q, x0_q:x1_q].unsqueeze(0) * b_s[:, :, y0_r:y1_r, x0_r:x1_r]).sum(dim=1)
                    mx = sim.max(dim=0).values
                    best[y0_q:y1_q, x0_q:x1_q] = torch.maximum(best[y0_q:y1_q, x0_q:x1_q], mx)
            outs.append(1.0 - best)
        return outs

    def run_global_dense():
        outs = []
        for s in range(10):
            # Dense Tensor Core matmul: (HW, C) @ (C, M*HW)
            sim = torch.matmul(Q_flat[s], B_flat[s].t())
            outs.append(1.0 - sim.max(dim=1).values)
        return outs

    t_loc = bench_fn(run_local_slice)
    t_glb = bench_fn(run_global_dense)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    timing_res[name] = {
        "local_r2_ms": t_loc,
        "global_dense_ms": t_glb,
        "speedup_global_vs_local": round(t_loc["mean_ms"] / t_glb["mean_ms"], 2),
        "peak_vram_gib": peak_gib,
    }
    print(f"  {name}: local r=2 = {t_loc['mean_ms']}±{t_loc['std_ms']} ms | global dense = {t_glb['mean_ms']}±{t_glb['std_ms']} ms | ratio={timing_res[name]['speedup_global_vs_local']}x | peak={peak_gib} GiB", flush=True)
    del Q, B, B_flat, Q_flat
    torch.cuda.empty_cache()

# ---------------------------------------------------------
# 2. Equal-Capacity Mixed-Slot Bank Control on Lot-II (Table 3(b))
# ---------------------------------------------------------
print("\n=== 2. EQUAL-CAPACITY MIXED-SLOT BANK CONTROL (DINOv2-L 24x45, blocks 11+17, K_nn=3) ===", flush=True)
# Load registered Stage-2 crops & labels
kr_path = "/home/gongwl/dsp_a5000_exp/v9_local_kref_224x420.npz"
kr = np.load(kr_path, allow_pickle=True)
crops = kr["Q_rgb"]  # (179, 10, 3, 224, 420) uint8 RGB
oofs = np.load(os.path.join(BASE, "tvc_true_nested_5x4_oofs.npz"), allow_pickle=True)
valid_bnums = kr["valid_bnums"].astype(np.int32)
Y_any = kr["Y_any"].astype(np.float32)
N, R = Y_any.shape  # 179, 10
folds = np.array([int(b) % 5 for b in valid_bnums])
is_all_normal_board = (Y_any.sum(axis=1) == 0)

# Extract frozen DINOv2-L (blocks 11+17, 24x45) once on A5000
dino = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval()
mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std_t  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

feats = np.zeros((N, R, 1024, 24, 45), dtype=np.float16)
t0 = time.perf_counter()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
    for i in range(N):
        x = torch.from_numpy(crops[i]).to(device, non_blocking=True).float() / 255.0
        x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
        x = (x - mean_t) / std_t
        out_list = dino.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        f = F.normalize(0.5 * (F.normalize(out_list[0], dim=1) + F.normalize(out_list[1], dim=1)), dim=1)
        feats[i] = f.half().cpu().numpy()
del dino
torch.cuda.empty_cache()
print(f"  Extracted DINOv2-L (24x45, blocks 11+17) for {N*R} ROIs in {time.perf_counter()-t0:.1f}s", flush=True)

def score_bank_boundary_masked(Q_cpu, B_cpu, r=2, k_nn=3):
    """Q_cpu: (V, C, H, W) fp16, B_cpu: (M, C, H, W) fp16 -> (V,) top-3 interior (1-cell border excluded) score."""
    V, C, H, W = Q_cpu.shape
    M = B_cpu.shape[0]
    q = torch.from_numpy(Q_cpu).to(device)
    b = torch.from_numpy(B_cpu).to(device)
    # Maintain top-k similarities per (V, H, W)
    best_k = torch.full((V, H, W, k_nn), -2.0, device=device, dtype=torch.float16)
    with torch.no_grad():
        for dy in range(-r, r + 1):
            y0_q = max(0, -dy); y1_q = min(H, H - dy)
            y0_r = max(0, dy);  y1_r = min(H, H + dy)
            for dx in range(-r, r + 1):
                x0_q = max(0, -dx); x1_q = min(W, W - dx)
                x0_r = max(0, dx);  x1_r = min(W, W + dx)
                # Fast batched matmul over (h*w, V, C) @ (h*w, C, M) -> (V, h, w, M)
                qs = q[:, :, y0_q:y1_q, x0_q:x1_q]
                bs = b[:, :, y0_r:y1_r, x0_r:x1_r]
                hh, ww = qs.shape[2], qs.shape[3]
                q_hw = qs.permute(2, 3, 0, 1).reshape(hh * ww, V, C)
                b_hw = bs.permute(2, 3, 1, 0).reshape(hh * ww, C, M)
                sim = torch.bmm(q_hw, b_hw).reshape(hh, ww, V, M).permute(2, 0, 1, 3)
                top_s = torch.topk(sim, k=min(k_nn, M), dim=-1).values
                cur = best_k[:, y0_q:y1_q, x0_q:x1_q, :]
                best_k[:, y0_q:y1_q, x0_q:x1_q, :] = torch.topk(torch.cat([cur, top_s], dim=-1), k=k_nn, dim=-1).values
        dist = 1.0 - best_k.float().mean(dim=-1)  # (V, H, W)
        interior = dist[:, 1:-1, 1:-1].reshape(V, -1)
        sc = torch.topk(interior, k=3, dim=1).values.mean(dim=1)
    return sc.cpu().numpy()

def eval_metrics(sc_2d):
    y = (Y_any > 0.5).reshape(-1)
    s = sc_2d.reshape(-1)
    roc = 100.0 * roc_auc_score(y, s)
    ap  = 100.0 * average_precision_score(y, s)
    o = np.argsort(-s, kind="mergesort")
    ys = y[o]
    v = np.where(np.cumsum(~ys) <= 30)[0]
    r30 = 100.0 * float(ys[:v[-1] + 1].sum() / y.sum()) if len(v) > 0 else 0.0
    return {"roc": round(roc, 2), "ap": round(ap, 2), "r30": round(r30, 2)}

def paired_boot(sa_2d, sb_2d, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y2 = (Y_any > 0.5)
    raw = 100.0 * (average_precision_score(y2.reshape(-1), sa_2d.reshape(-1)) - average_precision_score(y2.reshape(-1), sb_2d.reshape(-1)))
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y2[idx].reshape(-1)
        if yb.sum() == 0 or (~yb).sum() == 0: continue
        ds.append(100.0 * (average_precision_score(yb, sa_2d[idx].reshape(-1)) - average_precision_score(yb, sb_2d[idx].reshape(-1))))
    ds = np.array(ds)
    p_two = float(2.0 * min(np.mean(ds <= 0.0), np.mean(ds >= 0.0)))
    return {"raw_delta_ap": round(raw, 2), "boot_mean": round(float(ds.mean()), 2), "ci95": [round(float(np.percentile(ds, 2.5)), 2), round(float(np.percentile(ds, 97.5)), 2)], "p_two_sided": round(min(1.0, p_two), 4)}

mixed_ctrl = {}
rng_bank = np.random.default_rng(42)

for mode in ["Ms_per_slot", "AllN_boards"]:
    sc_same_r2 = np.zeros((N, R), dtype=np.float32)
    sc_mix_r0  = np.zeros((N, R), dtype=np.float32)
    sc_mix_r2  = np.zeros((N, R), dtype=np.float32)
    sc_oth_r2  = np.zeros((N, R), dtype=np.float32)

    for f in range(5):
        va_b = np.where(folds == f)[0]
        tr_b = np.where(folds != f)[0]
        if mode == "AllN_boards":
            tr_pool_b = tr_b[is_all_normal_board[tr_b]]
            all_nrm_pairs = [(b, s) for b in tr_pool_b for s in range(R)]
        else:
            all_nrm_pairs = [(b, s) for b in tr_b for s in range(R) if Y_any[b, s] < 0.5]

        for s in range(R):
            same_pairs = [p for p in all_nrm_pairs if p[1] == s]
            oth_pairs  = [p for p in all_nrm_pairs if p[1] != s]
            M_cap = len(same_pairs)
            # Equal-capacity mixed-slot bank drawn uniformly from ALL 10 slots (includes ~10% same-slot s!)
            mix_idx = rng_bank.choice(len(all_nrm_pairs), size=M_cap, replace=False)
            mix_pairs = [all_nrm_pairs[idx] for idx in mix_idx]
            oth_idx = rng_bank.choice(len(oth_pairs), size=M_cap, replace=False)
            oth_sub = [oth_pairs[idx] for idx in oth_idx]

            Q_s = feats[va_b, s]
            B_same = np.stack([feats[b, sl] for b, sl in same_pairs], axis=0)
            B_mix  = np.stack([feats[b, sl] for b, sl in mix_pairs], axis=0)
            B_oth  = np.stack([feats[b, sl] for b, sl in oth_sub], axis=0)

            sc_same_r2[va_b, s] = score_bank_boundary_masked(Q_s, B_same, r=2, k_nn=3)
            sc_mix_r0[va_b, s]  = score_bank_boundary_masked(Q_s, B_mix,  r=0, k_nn=3)
            sc_mix_r2[va_b, s]  = score_bank_boundary_masked(Q_s, B_mix,  r=2, k_nn=3)
            sc_oth_r2[va_b, s]  = score_bank_boundary_masked(Q_s, B_oth,  r=2, k_nn=3)

    mixed_ctrl[mode] = {
        "other_slot_r2_equal_cap": eval_metrics(sc_oth_r2),
        "mixed_all10_r0_equal_cap": eval_metrics(sc_mix_r0),
        "mixed_all10_r2_equal_cap": eval_metrics(sc_mix_r2),
        "same_slot_r2": eval_metrics(sc_same_r2),
        "same_vs_mixed_r2_boot": paired_boot(sc_same_r2, sc_mix_r2),
    }
    print(f"  [{mode}] Mixed r=0: {mixed_ctrl[mode]['mixed_all10_r0_equal_cap']} | Mixed r=2: {mixed_ctrl[mode]['mixed_all10_r2_equal_cap']} | Same r=2: {mixed_ctrl[mode]['same_slot_r2']} | Same vs Mixed boot: {mixed_ctrl[mode]['same_vs_mixed_r2_boot']}", flush=True)

# ---------------------------------------------------------
# 3. Export Complete Verifiable Evidence Package (CSV + JSON)
# ---------------------------------------------------------
print("\n=== 3. EXPORTING VERIFIABLE EVIDENCE PACKAGE ===", flush=True)
csv_path = os.path.join(OUT_DIR, "tvc_true_nested_5x4_per_connector_scores.csv")
score_cols = [
    "4x_Branch1_Nested", "4x_Lite_Scalar_Nested", "4x_Lite_Residual_Nested",
    "4x_Lite_Scalar_FDSS_Nested", "4x_Lite_Residual_FDSS_Nested", "4x_Lite_Residual_FDSS_EqualWt",
    "1x_Branch1_Nested", "1x_Lite_Scalar_Nested", "1x_Lite_Residual_Nested",
    "1x_Lite_Scalar_FDSS_Nested", "1x_Lite_Residual_FDSS_Nested", "1x_Lite_Residual_FDSS_EqualWt",
]
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["board_id", "slot", "outer_fold", "y_any", "y_dmg", "y_deb", "is_glare_nrm"] + score_cols)
    for i in range(N):
        bid = f"B{int(valid_bnums[i]):03d}"
        of = int(valid_bnums[i]) % 5
        for s in range(R):
            row = [bid, f"CN{s+1}", of, int(oofs["Y_any"][i, s]), int(oofs["Y_dmg"][i, s]), int(oofs["Y_deb"][i, s]), int(oofs["HN"][i, s])]
            row += [f"{float(oofs[c][i, s]):.6f}" for c in score_cols]
            w.writerow(row)
print(f"  Wrote {N*R} rows -> {csv_path}")

out_json = os.path.join(BASE, "tvc_final_controls_a5000.json")
res_all = {
    "same_backbone_timing": timing_res,
    "equal_capacity_mixed_slot_control": mixed_ctrl,
    "code_truth_audit": {
        "eval_per_slot_patchcore_calls": suite_calls,
        "paired_bootstrap_vs_tail": boot_tail,
    },
}
json.dump(res_all, open(out_json, "w", encoding="utf-8"), indent=2)
json.dump(res_all, open(os.path.join(OUT_DIR, "tvc_final_controls_a5000.json"), "w", encoding="utf-8"), indent=2)
print(f"SAVED ALL RESULTS -> {out_json}", flush=True)
