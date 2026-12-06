# -*- coding: utf-8 -*-
"""
Controlled Reviewer Experiments (Part 3 — Addressing PhD Advisor Critique):
  1. Zero-Image Slot-Frequency Prior Baseline (CN1-CN10 historical training-fold defect rate only)
     -> Rules out spatial slot-concentration shortcut (CN2/CN8/CN4).
  2. Single-Backbone Strictly Controlled 3-Factor Mechanism Ablation
     -> Fixes backbone, input resolution, normal bank size M, and board-grouped 5-fold split,
        independently toggling:
          (a) Per-slot normal bank vs Cross-slot normal bank (exact same M normals)
          (b) Local shift tolerance (r=0 vs r=1 on 16x30/14x27; r=0 vs r=1 vs r=2 on 24x45)
          (c) Cosine k-NN (PatchCore) vs Fixed lambda=0.10 Shrunk Mahalanobis vs PatchCore+Mahal
     -> Evaluated on TWO independent frozen backbones:
          - DINOv2-Large-Reg4 (304M): 224x420 (16x30) & 336x630 (24x45)
          - WideResNet50-2 (69M):     224x420 (14x27, layer3)
  3. Strict tie-aware single-threshold evaluation (ties included or excluded together)
     + Board-grouped 5-fold mean/std + 2,000-resample paired board-level Bootstrap 95% CI & p.
"""
import os, time, json, gc
os.environ['HF_HOME'] = r'D:\pcba_b4_inference_20261123\.hf_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TORCH_HOME'] = r'D:\pcba_b4_inference_20261123\.torch_cache'

import numpy as np
import torch
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda', 'Expected CUDA GPU (RTX 2060)'
print(f'=== PART 3 CONTROLLED EXPERIMENTS on {torch.cuda.get_device_name(0)} ===', flush=True)

BASE = r'D:\pcba_b4_inference_20261123'
OUT_DIR = os.path.join(BASE, 'improved_model_v13', 'reviewer_experiments')
os.makedirs(OUT_DIR, exist_ok=True)

kr = np.load(os.path.join(BASE, 'improved_model_v9', 'v9_local_kref_224x420.npz'))
valid_bnums = kr['valid_bnums']          # (179,)
Q_rgb = kr['Q_rgb']                      # (179, 10, 3, 224, 420) uint8
Y_any = kr['Y_any'].astype(np.float32)   # (179, 10)
Y_dmg = kr['Y_dmg'].astype(np.float32)
Y_deb = kr['Y_deb'].astype(np.float32)
N, R = Y_any.shape
folds_np = valid_bnums % 5
Ya_f, Yd_f, Yb_f = Y_any.reshape(-1), Y_dmg.reshape(-1), Y_deb.reshape(-1)
B_flat = np.repeat(valid_bnums, R)
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


# ==============================================================================
# STRICT TIE-AWARE SINGLE-THRESHOLD EVALUATION + PAIRED BOARD BOOTSTRAP
# ==============================================================================
def strict_op_metrics(scores_2d, y_2d, max_fp):
    """Exact tie-aware single-threshold operating point: pred = (score >= thr) with FP <= max_fp."""
    sc = scores_2d.reshape(-1).astype(np.float64)
    yt = (y_2d.reshape(-1) > 0.5)
    n_pos = int(yt.sum())
    uniq = np.unique(sc)[::-1]  # descending candidate thresholds
    best_tp, best_fp, best_thr = 0, 0, float('inf')
    # Vectorized via sorting descending and checking group ends
    order = np.argsort(-sc, kind='mergesort')
    sc_s = sc[order]
    yt_s = yt[order]
    # Group boundaries where value strictly decreases
    change = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cum_tp = np.cumsum(yt_s)[change]
    cum_fp = np.cumsum(~yt_s)[change]
    valid = np.where(cum_fp <= max_fp)[0]
    if len(valid) > 0:
        vi = int(valid[-1])
        best_tp = int(cum_tp[vi])
        best_fp = int(cum_fp[vi])
        best_thr = float(sc_s[change[vi]])
    pred_2d = (scores_2d >= best_thr)
    # Board-level stats (only meaningful for Y_any)
    def_hit = int(((pred_2d & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
    def_any = int((pred_2d[def_brds].sum(axis=1) > 0).sum())
    nrm_al  = int((pred_2d[nrm_brds].sum(axis=1) > 0).sum())
    return {
        'thr': round(best_thr, 6) if np.isfinite(best_thr) else None,
        'tp': best_tp, 'fp': best_fp,
        'recall': round(100.0 * best_tp / max(1, n_pos), 2),
        'def_brd_hit': def_hit, 'def_brd_any': def_any, 'nrm_brd_alarm': nrm_al,
    }


def eval_scores(scores_2d, y_2d=Y_any):
    sc_f = scores_2d.reshape(-1).astype(np.float64)
    y_f = y_2d.reshape(-1).astype(np.float64)
    roc = 100.0 * float(roc_auc_score(y_f, sc_f))
    pr  = 100.0 * float(average_precision_score(y_f, sc_f))
    f_rocs, f_prs = [], []
    for f in range(5):
        m = (B_flat % 5) == f
        f_rocs.append(100.0 * float(roc_auc_score(y_f[m], sc_f[m])))
        f_prs.append(100.0 * float(average_precision_score(y_f[m], sc_f[m])))
    return {
        'roc': round(roc, 2),
        'pr': round(pr, 2),
        'roc_5f_mean': round(float(np.mean(f_rocs)), 2),
        'roc_5f_std': round(float(np.std(f_rocs, ddof=1)), 2),
        'pr_5f_mean': round(float(np.mean(f_prs)), 2),
        'pr_5f_std': round(float(np.std(f_prs, ddof=1)), 2),
        'op_fp10': strict_op_metrics(scores_2d, y_2d, 10),
        'op_fp30': strict_op_metrics(scores_2d, y_2d, 30),
        'op_fp60': strict_op_metrics(scores_2d, y_2d, 60),
    }


def paired_board_bootstrap(sc_a_2d, sc_b_2d, y_2d=Y_any, n_boot=2000, seed=2026):
    """Board-resampled paired Bootstrap for (A - B) on ROC-AUC and PR-AUC."""
    rng = np.random.default_rng(seed)
    d_roc, d_pr = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y_2d[idx].reshape(-1)
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        sa = sc_a_2d[idx].reshape(-1)
        sb = sc_b_2d[idx].reshape(-1)
        d_roc.append(100.0 * (roc_auc_score(yb, sa) - roc_auc_score(yb, sb)))
        d_pr.append(100.0 * (average_precision_score(yb, sa) - average_precision_score(yb, sb)))
    def summ(arr):
        a = np.asarray(arr)
        p_two = float(2.0 * min(np.mean(a <= 0), np.mean(a >= 0)))
        return {
            'delta': round(float(np.mean(a)), 2),
            'ci95': [round(float(np.percentile(a, 2.5)), 2), round(float(np.percentile(a, 97.5)), 2)],
            'p_two': round(min(1.0, p_two), 4),
        }
    return {'roc': summ(d_roc), 'pr': summ(d_pr)}


# ==============================================================================
# EXPERIMENT 1: ZERO-IMAGE SLOT-FREQUENCY PRIOR BASELINE (CN1-CN10 ONLY)
# ==============================================================================
print('\n[Exp 1] Zero-Image Slot-Frequency Prior Baseline (5-Fold Board-Grouped)...', flush=True)
slot_prior = {}
slot_scores = {}
for name, Y_tgt in [('any', Y_any), ('damage', Y_dmg), ('debris', Y_deb)]:
    sc = np.zeros((N, R), dtype=np.float64)
    for f in range(5):
        va = (folds_np == f)
        tr = ~va
        rates = Y_tgt[tr].mean(axis=0)  # (10,)
        sc[va] = rates[None, :]
    slot_scores[name] = sc
    res = eval_scores(sc, Y_tgt)
    slot_prior[name] = res
    print(f"  Slot-Prior [{name:6s}]: ROC={res['roc']:.2f}% ({res['roc_5f_mean']:.2f}±{res['roc_5f_std']:.2f}), "
          f"PR={res['pr']:.2f}% ({res['pr_5f_mean']:.2f}±{res['pr_5f_std']:.2f}), "
          f"R@FP10={res['op_fp10']['recall']:.2f}% ({res['op_fp10']['tp']}), "
          f"R@FP30={res['op_fp30']['recall']:.2f}% ({res['op_fp30']['tp']}), "
          f"R@FP60={res['op_fp60']['recall']:.2f}% ({res['op_fp60']['tp']})", flush=True)


# ==============================================================================
# EXPERIMENT 2: SINGLE-BACKBONE STRICTLY CONTROLLED 3-FACTOR ABLATION
# ==============================================================================
def make_shifts(rad):
    return [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]


def map_top3_score(mp, brd=1):
    """Standard unsupervised spatial aggregation (same as v12_step1): mean of top-3 interior cells."""
    inner = mp[:, :, brd:-brd, brd:-brd] if brd > 0 else mp
    flat = np.sort(inner.reshape(N, R, -1), axis=2)
    return flat[:, :, -3:].mean(axis=2)


@torch.no_grad()
def run_controlled_grid(F_all_cpu, grid_name, radii=(0, 1), lam=0.10, topk_nn=3, brd=1):
    """
    F_all_cpu: (N, R, C, H, W) float16 L2-normalized features on CPU.
    Fixed: backbone, input size, 5-fold board split, normal bank size M per (fold, slot).
    Toggles:
      - cross_slot_r0 / cross_slot_rmax: M normals sampled uniformly from OTHER slots (ri' != ri) in other 4 folds
      - per_slot_r{r}: M normals from SAME slot ri in other 4 folds, shift radius r
      - per_slot_mahal: fixed lambda=0.10 Woodbury Cholesky shrunk Mahalanobis on same-slot M normals
      - per_slot_pc_plus_mahal: strictly train-fold z-standardized equal-weight sum of PatchCore(rmax) + Mahalanobis
    """
    _, _, C, H, W = F_all_cpu.shape
    HW = H * W
    rng = np.random.default_rng(2026)

    def compute_pc(rad, cross_slot=False):
        shifts = make_shifts(rad)
        pc_map = np.zeros((N, R, H, W), dtype=np.float32)
        # Pre-flatten all normal pool for cross-slot lookup if needed
        for ri in range(R):
            f_cn = F.normalize(F_all_cpu[:, ri].to(device).float(), dim=1, eps=1e-5)
            for fold in range(5):
                va_bi = np.where(folds_np == fold)[0]
                tr_same_bi = np.where((folds_np != fold) & (Y_any[:, ri] < 0.5))[0]
                M = len(tr_same_bi)
                V = len(va_bi)
                q_va = f_cn[va_bi]  # (V, C, H, W)
                if not cross_slot:
                    ref_bank = f_cn[tr_same_bi]  # (M, C, H, W)
                else:
                    # Sample EXACTLY M normal connectors from OTHER slots (ri' != ri) in OTHER 4 folds
                    other_pairs = []
                    for rj in range(R):
                        if rj == ri:
                            continue
                        b_ok = np.where((folds_np != fold) & (Y_any[:, rj] < 0.5))[0]
                        for bi in b_ok:
                            other_pairs.append((bi, rj))
                    sel_idx = rng.choice(len(other_pairs), size=M, replace=False)
                    ref_list = [F_all_cpu[other_pairs[k][0], other_pairs[k][1]] for k in sel_idx]
                    ref_bank = F.normalize(torch.stack(ref_list, dim=0).to(device).float(), dim=1, eps=1e-5)

                q_flat_h = q_va.half().permute(2, 3, 0, 1).reshape(HW, V, C)
                best_k = torch.full((HW, V, topk_nn), -2.0, device=device, dtype=torch.float16)
                for dy, dx in shifts:
                    r_sh = torch.roll(ref_bank, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else ref_bank
                    r_flat_h = r_sh.half().permute(2, 3, 1, 0).reshape(HW, C, M)
                    sims = torch.bmm(q_flat_h, r_flat_h)  # (HW, V, M)
                    if dy != 0 or dx != 0:
                        sims_4 = sims.view(H, W, V, M)
                        if dy < 0: sims_4[dy:, :, :, :] = -2.0
                        elif dy > 0: sims_4[:dy, :, :, :] = -2.0
                        if dx < 0: sims_4[:, dx:, :, :] = -2.0
                        elif dx > 0: sims_4[:, :dx, :, :] = -2.0
                    top_s = torch.topk(sims, k=topk_nn, dim=2).values
                    best_k = torch.topk(torch.cat([best_k, top_s], dim=2), k=topk_nn, dim=2).values
                pc_d = (1.0 - best_k.float().mean(dim=2)).clamp(0.0, 2.0).transpose(0, 1).reshape(V, H, W)
                pc_map[va_bi, ri] = pc_d.cpu().numpy()
            del f_cn; torch.cuda.empty_cache()
        return pc_map

    def compute_mahal(cross_slot=False):
        mh_map = np.zeros((N, R, H, W), dtype=np.float32)
        for ri in range(R):
            f_cn = F.normalize(F_all_cpu[:, ri].to(device).float(), dim=1, eps=1e-5)
            for fold in range(5):
                va_bi = np.where(folds_np == fold)[0]
                tr_same_bi = np.where((folds_np != fold) & (Y_any[:, ri] < 0.5))[0]
                M = len(tr_same_bi)
                V = len(va_bi)
                q_va = f_cn[va_bi]
                if not cross_slot:
                    ref_bank = f_cn[tr_same_bi]
                else:
                    other_pairs = []
                    for rj in range(R):
                        if rj == ri: continue
                        for bi in np.where((folds_np != fold) & (Y_any[:, rj] < 0.5))[0]:
                            other_pairs.append((bi, rj))
                    sel_idx = rng.choice(len(other_pairs), size=M, replace=False)
                    ref_bank = F.normalize(torch.stack([F_all_cpu[other_pairs[k][0], other_pairs[k][1]] for k in sel_idx], dim=0).to(device).float(), dim=1, eps=1e-5)

                Xb = ref_bank.permute(2, 3, 0, 1).reshape(HW, M, C)
                Xq = q_va.permute(2, 3, 0, 1).reshape(HW, V, C)
                d_mh = torch.empty((HW, V), device=device, dtype=torch.float32)
                eye_m = torch.eye(M, device=device, dtype=torch.float32).unsqueeze(0)
                reg_diag = (lam * max(1, M - 1)) / (1.0 - lam)
                for s0 in range(0, HW, 200):
                    s1 = min(HW, s0 + 200)
                    B_blk, Q_blk = Xb[s0:s1], Xq[s0:s1]
                    mu = B_blk.mean(dim=1, keepdim=True)
                    Xc, Qc = B_blk - mu, Q_blk - mu
                    A = torch.bmm(Xc, Xc.transpose(1, 2)) + reg_diag * eye_m
                    rhs = torch.bmm(Xc, Qc.transpose(1, 2))
                    L_ch = torch.linalg.cholesky(A)
                    sol = torch.cholesky_solve(rhs, L_ch)
                    d2 = ((Qc * Qc).sum(dim=2) - (rhs * sol).sum(dim=1)) / lam
                    d_mh[s0:s1] = d2.clamp(min=0.0).sqrt()
                mh_map[va_bi, ri] = d_mh.transpose(0, 1).reshape(V, H, W).cpu().numpy()
            del f_cn; torch.cuda.empty_cache()
        return mh_map

    print(f'\n--- Running Controlled 3-Factor Ablation on {grid_name} ({H}x{W}, C={C}) ---', flush=True)
    rmax = max(radii)
    scores = {}
    metrics = {}

    # 1) Cross-slot (disabling per-slot alignment), r=0 and r=rmax
    for r in (0, rmax):
        mp = compute_pc(rad=r, cross_slot=True)
        sc = map_top3_score(mp, brd=brd)
        key = f'cross_slot_r{r}_pc'
        scores[key] = sc
        metrics[key] = eval_scores(sc)
        print(f"  {key:24s} | ROC={metrics[key]['roc']:5.2f}% PR={metrics[key]['pr']:5.2f}% "
              f"R@FP10={metrics[key]['op_fp10']['recall']:5.2f}% R@FP30={metrics[key]['op_fp30']['recall']:5.2f}% "
              f"DefHit={metrics[key]['op_fp30']['def_brd_hit']}/144", flush=True)

    # 2) Per-slot PatchCore across radii
    for r in radii:
        mp = compute_pc(rad=r, cross_slot=False)
        sc = map_top3_score(mp, brd=brd)
        key = f'per_slot_r{r}_pc'
        scores[key] = sc
        metrics[key] = eval_scores(sc)
        print(f"  {key:24s} | ROC={metrics[key]['roc']:5.2f}% PR={metrics[key]['pr']:5.2f}% "
              f"R@FP10={metrics[key]['op_fp10']['recall']:5.2f}% R@FP30={metrics[key]['op_fp30']['recall']:5.2f}% "
              f"DefHit={metrics[key]['op_fp30']['def_brd_hit']}/144", flush=True)

    # 3) Per-slot Fixed lambda=0.10 Shrunk Mahalanobis (and Cross-slot Mahalanobis for completeness)
    mp_mh_cross = compute_mahal(cross_slot=True)
    sc_mh_cross = map_top3_score(mp_mh_cross, brd=brd)
    scores['cross_slot_mahal'] = sc_mh_cross
    metrics['cross_slot_mahal'] = eval_scores(sc_mh_cross)
    print(f"  {'cross_slot_mahal':24s} | ROC={metrics['cross_slot_mahal']['roc']:5.2f}% PR={metrics['cross_slot_mahal']['pr']:5.2f}% "
          f"R@FP10={metrics['cross_slot_mahal']['op_fp10']['recall']:5.2f}% R@FP30={metrics['cross_slot_mahal']['op_fp30']['recall']:5.2f}% "
          f"DefHit={metrics['cross_slot_mahal']['op_fp30']['def_brd_hit']}/144", flush=True)

    mp_mh = compute_mahal(cross_slot=False)
    sc_mh = map_top3_score(mp_mh, brd=brd)
    scores['per_slot_mahal'] = sc_mh
    metrics['per_slot_mahal'] = eval_scores(sc_mh)
    print(f"  {'per_slot_mahal':24s} | ROC={metrics['per_slot_mahal']['roc']:5.2f}% PR={metrics['per_slot_mahal']['pr']:5.2f}% "
          f"R@FP10={metrics['per_slot_mahal']['op_fp10']['recall']:5.2f}% R@FP30={metrics['per_slot_mahal']['op_fp30']['recall']:5.2f}% "
          f"DefHit={metrics['per_slot_mahal']['op_fp30']['def_brd_hit']}/144", flush=True)

    # 4) Unsupervised z-standardized equal sum: PatchCore(rmax) + Fixed 0.10 Shrunk Mahalanobis
    #    Standardize using ONLY training-fold normal mean/std per fold (100% unsupervised, zero label/test leakage!)
    sc_pc = scores[f'per_slot_r{rmax}_pc']
    sc_comb = np.zeros_like(sc_pc)
    for fold in range(5):
        va = (folds_np == fold)
        tr_n = (~va)[:, None] & (Y_any < 0.5)
        mu1, sd1 = sc_pc[tr_n].mean(), sc_pc[tr_n].std() + 1e-6
        mu2, sd2 = sc_mh[tr_n].mean(), sc_mh[tr_n].std() + 1e-6
        sc_comb[va] = 0.5 * (sc_pc[va] - mu1) / sd1 + 0.5 * (sc_mh[va] - mu2) / sd2
    scores[f'per_slot_r{rmax}_pc_plus_mahal'] = sc_comb
    metrics[f'per_slot_r{rmax}_pc_plus_mahal'] = eval_scores(sc_comb)
    k_c = f'per_slot_r{rmax}_pc_plus_mahal'
    print(f"  {k_c:24s} | ROC={metrics[k_c]['roc']:5.2f}% PR={metrics[k_c]['pr']:5.2f}% "
          f"R@FP10={metrics[k_c]['op_fp10']['recall']:5.2f}% R@FP30={metrics[k_c]['op_fp30']['recall']:5.2f}% "
          f"DefHit={metrics[k_c]['op_fp30']['def_brd_hit']}/144", flush=True)

    # Paired board-level Bootstrap tests for each isolated factor!
    boots = {
        'factor1_perslot_vs_crossslot_pc': paired_board_bootstrap(scores[f'per_slot_r{rmax}_pc'], scores[f'cross_slot_r{rmax}_pc']),
        'factor1_perslot_vs_crossslot_mahal': paired_board_bootstrap(scores['per_slot_mahal'], scores['cross_slot_mahal']),
        'factor2_shift_rmax_vs_r0_pc': paired_board_bootstrap(scores[f'per_slot_r{rmax}_pc'], scores['per_slot_r0_pc']),
        'factor3_pc_plus_mahal_vs_pc_only': paired_board_bootstrap(scores[k_c], scores[f'per_slot_r{rmax}_pc']),
        'factor3_mahal_vs_pc_only': paired_board_bootstrap(scores['per_slot_mahal'], scores[f'per_slot_r{rmax}_pc']),
    }
    for bk, bv in boots.items():
        print(f"  BOOT {bk}: dROC={bv['roc']['delta']:+.2f}% {bv['roc']['ci95']} p={bv['roc']['p_two']}, "
              f"dPR={bv['pr']['delta']:+.2f}% {bv['pr']['ci95']} p={bv['pr']['p_two']}", flush=True)
    return metrics, boots, scores


Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)
all_results = {'gpu': torch.cuda.get_device_name(0), 'slot_prior': slot_prior, 'ablation': {}}
oof_save = {'valid_bnums': valid_bnums, 'slot_prior_any': slot_scores['any'],
            'slot_prior_dmg': slot_scores['damage'], 'slot_prior_deb': slot_scores['debris']}

# --- Backbone 1A: DINOv2-Large (304M) Native 224x420 -> 16x30 (Mid blk 11+17 avg, same as v12_step1) ---
print('\n[Exp 2A] Extracting DINOv2-Large-Reg4 (304M) at 224x420 (16x30)...', flush=True)
dl = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(device).half().eval()
DL16 = torch.empty((N * R, 1024, 16, 30), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 12):
        x = ((torch.from_numpy(Q_flat[s:s+12]).to(device).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).half()
        fs = dl.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        dm = 0.5 * (F.normalize(fs[0].float(), dim=1, eps=1e-5) + F.normalize(fs[1].float(), dim=1, eps=1e-5))
        DL16[s:s+12] = F.normalize(dm, dim=1, eps=1e-5).half().cpu()
m_dl16, b_dl16, s_dl16 = run_controlled_grid(DL16.view(N, R, 1024, 16, 30), 'DINOv2-Large_16x30', radii=(0, 1), lam=0.10, topk_nn=3, brd=1)
all_results['ablation']['dinov2l_16x30'] = {'metrics': m_dl16, 'bootstrap': b_dl16}
for k, v in s_dl16.items(): oof_save[f'dl16_{k}'] = v.astype(np.float32)
del DL16; gc.collect()

# --- Backbone 1B: DINOv2-Large (304M) 1.5x 336x630 -> 24x45 (blk 17, same as v13_step1) ---
print('\n[Exp 2B] Extracting DINOv2-Large-Reg4 (304M) at 336x630 (24x45, blk17)...', flush=True)
DL24 = torch.empty((N * R, 1024, 24, 45), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 8):
        x = torch.from_numpy(Q_flat[s:s+8]).to(device).float() / 255.0
        x = F.interpolate(x, size=(336, 630), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).half()
        f17 = dl.forward_intermediates(x, indices=[17], intermediates_only=True)[0]
        DL24[s:s+8] = F.normalize(f17.float(), dim=1, eps=1e-5).half().cpu()
del dl; torch.cuda.empty_cache(); gc.collect()
m_dl24, b_dl24, s_dl24 = run_controlled_grid(DL24.view(N, R, 1024, 24, 45), 'DINOv2-Large_24x45', radii=(0, 1, 2), lam=0.10, topk_nn=3, brd=2)
all_results['ablation']['dinov2l_24x45'] = {'metrics': m_dl24, 'bootstrap': b_dl24}
for k, v in s_dl24.items(): oof_save[f'dl24_{k}'] = v.astype(np.float32)
del DL24; gc.collect()

# --- Backbone 2: WideResNet50-2 (69M) Native 224x420 -> 14x27 (layer3, 1024-dim) ---
print('\n[Exp 2C] Extracting WideResNet50-2 (69M) at 224x420 (14x27, layer3)...', flush=True)
wrn = timm.create_model('wide_resnet50_2', pretrained=True, features_only=True, out_indices=(3,)).to(device).eval()
WR14 = torch.empty((N * R, 1024, 14, 27), dtype=torch.float16, device='cpu')
with torch.no_grad():
    for s in range(0, N * R, 32):
        x = (torch.from_numpy(Q_flat[s:s+32]).to(device).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda', dtype=torch.float16):
            f3 = wrn(x)[0]
        WR14[s:s+32] = F.normalize(f3.float(), dim=1, eps=1e-5).half().cpu()
del wrn; torch.cuda.empty_cache(); gc.collect()
m_wr14, b_wr14, s_wr14 = run_controlled_grid(WR14.view(N, R, 1024, 14, 27), 'WRN50-2_14x27', radii=(0, 1), lam=0.10, topk_nn=3, brd=1)
all_results['ablation']['wrn50_14x27'] = {'metrics': m_wr14, 'bootstrap': b_wr14}
for k, v in s_wr14.items(): oof_save[f'wr14_{k}'] = v.astype(np.float32)
del WR14; gc.collect()

all_results['wall_sec'] = round(time.time() - t0, 1)
out_json = os.path.join(OUT_DIR, 'controlled_mechanism_and_slot_prior.json')
out_npz  = os.path.join(OUT_DIR, 'controlled_mechanism_and_slot_prior_oof.npz')
with open(out_json, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
np.savez_compressed(out_npz, **oof_save)
print(f'\nDONE in {all_results["wall_sec"]}s! Saved:\n  {out_json}\n  {out_npz}', flush=True)
