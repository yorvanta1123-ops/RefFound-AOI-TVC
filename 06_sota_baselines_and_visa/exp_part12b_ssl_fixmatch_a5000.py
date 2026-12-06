# -*- coding: utf-8 -*-
"""
CAEE Part 12B: End-to-End Semi-Supervised FixMatch + EMA Teacher-Student Benchmark on Lot-II (RTX A5000).
Directly converses with Dau et al. (CAEE 2026, Vol. 140, 111493) and Song et al. (CAEE 2024, Vol. 121, 109916).

Protocol (identical board-grouped 5-fold CV split as Table 4, valid_bnums % 5):
  - For each fold and k in {5, 10, 20} (3 deterministic seeds [101, 202, 303]):
    * Labeled set L: all confirmed normal connectors on the k sampled defective boards + all defect-free
      training boards, PLUS all confirmed defective connectors on those k defective boards.
    * Unlabeled pool U: all connectors from the remaining (~95-110) training boards (mixed normal +
      defective, labels completely hidden during training!).
  - Evaluates two end-to-end deep architectures (Residual-SE ConvNet, ~1.8M params):
    (1) Single-Image Input (Q_rgb): Supervised-Only(k) vs. SSL-FixMatch+EMA(k + U, tau=0.85)
    (2) Reference-Diff Input ([Q, R_m, Delta+, Delta-]): Supervised-Only(k) vs. SSL-FixMatch+EMA(k + U, tau=0.85)
  - Logs exact out-of-fold ROC-AUC, PR-AUC, R@FP10/30/60, Board@FP30, AND pseudo-label positive precision
    & hard-glare normal contamination rate on the unlabeled pool U.
"""
import os, json, time, copy, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda"
gpu_name = torch.cuda.get_device_name(0)
print(f"=== CAEE PART 12B: SEMI-SUPERVISED FIXMATCH+EMA ON LOT-II ({gpu_name}) ===", flush=True)

DATA_NPZ = os.path.expanduser("~/caee_exp/lot2_compact.npz")
OUT_JSON = os.path.expanduser("~/caee_exp/caee_part12b_ssl_fixmatch_a5000.json")

d = np.load(DATA_NPZ)
valid_bnums = d["valid_bnums"]
Q_rgb = d["Q_rgb"]                # (179, 10, 3, 224, 420) uint8
M_stat = d["M_static_rgb"]        # (10, 3, 224, 420) uint8
Y_any = d["Y_any"].astype(np.float32)
HARD_NEG = d["HARD_NEG"].astype(np.float32)

N, R = Y_any.shape
folds_np = valid_bnums % 5
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

# Precompute downsampled 112x210 tensors on GPU RAM (fast, crisp for 4-15px flaws, fits in <1.5 GB of 24 GB A5000!)
# Keep native aspect ratio 1:1.875 at 128x240 so 4px flaws remain >2px and batch training runs in seconds!
H_T, W_T = 128, 240
print(f"Preloading tensors at {H_T}x{W_T} onto {gpu_name} ...", flush=True)
Q_all = torch.from_numpy(Q_rgb.reshape(N * R, 3, 224, 420)).float() / 255.0
Q_all = F.interpolate(Q_all, size=(H_T, W_T), mode="bilinear", align_corners=False)

M_all = torch.from_numpy(M_stat).float() / 255.0
M_all = F.interpolate(M_all, size=(H_T, W_T), mode="bilinear", align_corners=False)  # (10, 3, H, W)
M_rep = M_all.unsqueeze(0).expand(N, -1, -1, -1, -1).reshape(N * R, 3, H_T, W_T)

# Exposure-normalized 12-ch optical diff input: [Q_cal, R_m, max(Q_cal-R_m,0), max(R_m-Q_cal,0)]
q_mean = Q_all.mean(dim=(1, 2, 3), keepdim=True).clamp(min=0.05)
m_mean = M_rep.mean(dim=(1, 2, 3), keepdim=True).clamp(min=0.05)
gain = (m_mean / q_mean).clamp(0.65, 1.55)
Q_cal = (Q_all * gain).clamp(0.0, 1.0)
dp = (Q_cal - M_rep).clamp(min=0.0)
dn = (M_rep - Q_cal).clamp(min=0.0)

X_single_gpu = Q_all.to(device)                                  # (1790, 3, 128, 240)
X_diff_gpu   = torch.cat([Q_cal, M_rep, dp, dn], dim=1).to(device)  # (1790, 12, 128, 240)
Y_flat_np    = Y_any.reshape(-1)
HN_flat_np   = HARD_NEG.reshape(-1)
Y_flat_gpu   = torch.from_numpy(Y_flat_np).to(device)
del Q_all, M_all, M_rep, Q_cal, dp, dn
torch.cuda.empty_cache()

def strict_eval(scores_2d):
    sc = scores_2d.reshape(-1).astype(np.float64)
    yt = (Y_any.reshape(-1) > 0.5)
    roc = 100.0 * float(roc_auc_score(yt, sc))
    pr  = 100.0 * float(average_precision_score(yt, sc))
    order = np.argsort(-sc, kind="mergesort")
    sc_s, yt_s = sc[order], yt[order]
    change = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    cum_tp = np.cumsum(yt_s)[change]
    cum_fp = np.cumsum(~yt_s)[change]
    n_pos = int(yt.sum())
    def op(max_fp):
        v = np.where(cum_fp <= max_fp)[0]
        if not len(v): return 0.0, 0, 0
        vi = int(v[-1])
        thr = float(sc_s[change[vi]])
        pred = scores_2d >= thr
        dh = int(((pred & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        na = int((pred[nrm_brds].sum(axis=1) > 0).sum())
        return round(100.0 * int(cum_tp[vi]) / n_pos, 2), dh, na
    r10, _, _ = op(10)
    r30, dh30, na30 = op(30)
    r60, _, _ = op(60)
    return {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "r10": r10, "r30": r30, "r60": r60,
        "def_hit30": dh30, "def_hit30_pct": round(100.0 * dh30 / len(def_brds), 2),
        "nrm_fa30": na30,
        "glare_fp50": int((scores_2d.reshape(-1)[HN_flat_np > 0.5] >= 0.50).sum()),
    }

class ResSEBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(c_out)
        self.se    = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(c_out, max(8, c_out // 4), 1), nn.SiLU(True),
            nn.Conv2d(max(8, c_out // 4), c_out, 1), nn.Sigmoid()
        )
        self.short = nn.Identity() if (stride == 1 and c_in == c_out) else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out)
        )
    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        h = h * self.se(h)
        return F.silu(h + self.short(x), inplace=True)

class DefectNet(nn.Module):
    """Compact high-res Residual-SE network with max+avg spatial pooling tailored for tiny 4-15px flaws."""
    def __init__(self, in_ch):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(True),
        )
        self.s1 = nn.Sequential(ResSEBlock(32, 64, stride=2), ResSEBlock(64, 64))
        self.s2 = nn.Sequential(ResSEBlock(64, 128, stride=2), ResSEBlock(128, 128))
        self.s3 = nn.Sequential(ResSEBlock(128, 192, stride=2), ResSEBlock(192, 192))
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(192 * 2, 1))
    def forward(self, x):
        h = self.s3(self.s2(self.s1(self.stem(x))))
        # Max + Avg pooling preserves tiny localized defect activations
        feat = torch.cat([h.amax(dim=(2, 3)), h.mean(dim=(2, 3))], dim=1)
        return self.head(feat).squeeze(1)

def weak_aug(x):
    if random.random() < 0.5: x = torch.flip(x, dims=[3])
    if random.random() < 0.5: x = torch.flip(x, dims=[2])
    return x

def strong_aug(x):
    x = weak_aug(x)
    # Illumination / contrast jitter + small random cutout
    scale = torch.empty((x.size(0), 1, 1, 1), device=x.device).uniform_(0.80, 1.20)
    noise = torch.randn_like(x) * 0.03
    x = (x * scale + noise).clamp(0.0, 1.0)
    # Random rectangular cutout (simulating occlusion/strong perturbation)
    B, C, H, W = x.shape
    ch, cw = H // 6, W // 6
    y0 = random.randint(0, H - ch)
    x0 = random.randint(0, W - cw)
    x = x.clone()
    x[:, :, y0:y0+ch, x0:x0+cw] = 0.0
    return x

def split_fold_boards(fold, k, seed):
    tr_b = np.where(folds_np != fold)[0]
    tr_nrm_b = tr_b[Y_any[tr_b].sum(axis=1) == 0]
    tr_def_b = tr_b[Y_any[tr_b].sum(axis=1) > 0]
    rng = np.random.default_rng(seed * 100 + fold)
    sel_def_b = np.sort(rng.choice(tr_def_b, size=k, replace=False))
    sel_set = set(int(b) for b in sel_def_b)
    # Labeled boards = all defect-free training boards + k sampled defective boards
    # Unlabeled boards = remaining (len(tr_def_b) - k) training boards (contain BOTH normal and defective slots!)
    unlab_b = np.array([b for b in tr_def_b if int(b) not in sel_set], dtype=np.int64)
    lab_b = np.concatenate([tr_nrm_b, sel_def_b])
    lab_idx = np.concatenate([np.arange(b * R, (b + 1) * R) for b in lab_b])
    unlab_idx = np.concatenate([np.arange(b * R, (b + 1) * R) for b in unlab_b])
    va_b = np.where(folds_np == fold)[0]
    va_idx = np.concatenate([np.arange(b * R, (b + 1) * R) for b in va_b])
    return lab_idx, unlab_idx, va_idx

def train_one_fold(X_gpu, lab_idx, unlab_idx, va_idx, use_ssl=False, tau=0.85, epochs=18, warmup=6, seed=101):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    in_ch = X_gpu.shape[1]
    model = DefectNet(in_ch).to(device)
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters(): p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    y_lab = Y_flat_np[lab_idx]
    pos_idx = lab_idx[y_lab > 0.5]
    neg_idx = lab_idx[y_lab < 0.5]
    pos_w = torch.tensor([min(8.0, max(1.5, len(neg_idx) / max(1, len(pos_idx))))], device=device)

    pl_pos_total = 0; pl_pos_tp = 0; pl_glare_fp = 0; pl_glare_total = 0
    unlab_hn_mask = (HN_flat_np[unlab_idx] > 0.5)

    scaler = torch.amp.GradScaler("cuda")
    bs_lab = 48
    bs_u = 64

    for ep in range(epochs):
        model.train()
        # Balanced sampling of labeled pool (at least ~33% positive slots per batch so tiny k converges cleanly)
        n_steps = max(8, len(lab_idx) // bs_lab)
        for _ in range(n_steps):
            n_pos_b = min(len(pos_idx), bs_lab // 3)
            n_neg_b = bs_lab - n_pos_b
            b_idx = np.concatenate([
                np.random.choice(pos_idx, size=n_pos_b, replace=True),
                np.random.choice(neg_idx, size=n_neg_b, replace=True),
            ])
            xb = weak_aug(X_gpu[b_idx])
            yb = Y_flat_gpu[b_idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits_l = model(xb)
                loss_sup = F.binary_cross_entropy_with_logits(logits_l, yb, pos_weight=pos_w)
                loss = loss_sup

                if use_ssl and ep >= warmup:
                    u_sub = np.random.choice(unlab_idx, size=min(bs_u, len(unlab_idx)), replace=False)
                    xu_w = weak_aug(X_gpu[u_sub])
                    xu_s = strong_aug(X_gpu[u_sub])
                    with torch.no_grad():
                        p_t = torch.sigmoid(teacher(xu_w))
                    mask_pos = p_t >= tau
                    mask_neg = p_t <= (1.0 - tau)
                    mask = mask_pos | mask_neg
                    if mask.any():
                        y_pl = (p_t >= 0.5).float()
                        logits_u = model(xu_s[mask])
                        loss_u = F.binary_cross_entropy_with_logits(logits_u, y_pl[mask])
                        loss = loss_sup + 0.5 * loss_u

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            # EMA teacher update
            with torch.no_grad():
                alpha = 0.96 if ep < warmup else 0.99
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.data.mul_(alpha).add_(ps.data, alpha=1.0 - alpha)
                for bt, bs_buf in zip(teacher.buffers(), model.buffers()):
                    bt.data.copy_(bs_buf.data)
        sched.step()

    # Final pseudo-label audit on the entire unlabeled pool U (diagnostic for paper!)
    if use_ssl:
        teacher.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            p_u_all = []
            for s in range(0, len(unlab_idx), 128):
                p_u_all.append(torch.sigmoid(teacher(X_gpu[unlab_idx[s:s+128]])).float().cpu().numpy())
            p_u = np.concatenate(p_u_all)
        pred_pos_u = p_u >= tau
        y_u_true = (Y_flat_np[unlab_idx] > 0.5)
        pl_pos_total = int(pred_pos_u.sum())
        pl_pos_tp = int((pred_pos_u & y_u_true).sum())
        pl_glare_total = int(unlab_hn_mask.sum())
        pl_glare_fp = int((pred_pos_u & unlab_hn_mask).sum())

    # Evaluate on held-out fold with 4x flip TTA
    eval_m = teacher if use_ssl else model
    eval_m.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        xv = X_gpu[va_idx]
        p0 = torch.sigmoid(eval_m(xv))
        p1 = torch.sigmoid(eval_m(torch.flip(xv, [3])))
        p2 = torch.sigmoid(eval_m(torch.flip(xv, [2])))
        p3 = torch.sigmoid(eval_m(torch.flip(xv, [2, 3])))
        pv = (0.25 * (p0 + p1 + p2 + p3)).float().cpu().numpy()

    diag = {
        "pl_pos_total": pl_pos_total,
        "pl_pos_tp": pl_pos_tp,
        "pl_pos_fp": pl_pos_total - pl_pos_tp,
        "pl_glare_fp": pl_glare_fp,
        "pl_glare_total": pl_glare_total,
    }
    return pv, diag

K_LIST = [5, 10, 20]
SEEDS = [101, 202, 303]

configs = [
    ("SingleImg_SupOnly", X_single_gpu, False),
    ("SingleImg_FixMatch_EMA", X_single_gpu, True),
    ("OptDiff_SupOnly", X_diff_gpu, False),
    ("OptDiff_FixMatch_EMA", X_diff_gpu, True),
]

all_res = {"gpu": gpu_name, "tau": 0.85, "k_list": K_LIST, "seeds": SEEDS, "tracks": {}}

for cname, X_g, use_ssl in configs:
    print(f"\n--- {cname} (in_ch={X_g.shape[1]}, ssl={use_ssl}) ---", flush=True)
    all_res["tracks"][cname] = {}
    for k in K_LIST:
        seed_metrics = []
        pl_tot_sum = 0; pl_tp_sum = 0; pl_gl_fp = 0; pl_gl_tot = 0
        for sd in SEEDS:
            oof = np.zeros(N * R, dtype=np.float32)
            for fold in range(5):
                lab_i, unlab_i, va_i = split_fold_boards(fold, k, sd)
                pv, diag = train_one_fold(X_g, lab_i, unlab_i, va_i, use_ssl=use_ssl, tau=0.85,
                                          epochs=20, warmup=6, seed=sd * 10 + fold)
                oof[va_i] = pv
                pl_tot_sum += diag["pl_pos_total"]
                pl_tp_sum += diag["pl_pos_tp"]
                pl_gl_fp += diag["pl_glare_fp"]
                pl_gl_tot += diag["pl_glare_total"]
            seed_metrics.append(strict_eval(oof.reshape(N, R)))
        agg = {}
        for mk in ("roc", "pr", "r10", "r30", "r60", "def_hit30_pct", "nrm_fa30", "glare_fp50"):
            vals = [m[mk] for m in seed_metrics]
            agg[mk + "_mean"] = round(float(np.mean(vals)), 2)
            agg[mk + "_std"]  = round(float(np.std(vals, ddof=1)), 2)
        if use_ssl:
            agg["pl_pos_precision_pct"] = round(100.0 * pl_tp_sum / max(1, pl_tot_sum), 2)
            agg["pl_pos_fpr_contamination_pct"] = round(100.0 * (pl_tot_sum - pl_tp_sum) / max(1, pl_tot_sum), 2)
            agg["pl_pos_count_per_seed_avg"] = round(pl_tot_sum / len(SEEDS), 1)
            agg["pl_glare_fp_rate_pct"] = round(100.0 * pl_gl_fp / max(1, pl_gl_tot), 2)
        agg["per_seed"] = seed_metrics
        all_res["tracks"][cname][str(k)] = agg
        extra = ""
        if use_ssl:
            extra = f" | PL-Prec={agg['pl_pos_precision_pct']:5.1f}% (FP-contam={agg['pl_pos_fpr_contamination_pct']:4.1f}%, Glare-PL={agg['pl_glare_fp_rate_pct']:4.1f}%)"
        print(f"  k={k:2d} | ROC={agg['roc_mean']:5.2f}±{agg['roc_std']:4.2f}% | PR={agg['pr_mean']:5.2f}±{agg['pr_std']:4.2f}% | "
              f"R@FP30={agg['r30_mean']:5.2f}±{agg['r30_std']:4.2f}% | Brd={agg['def_hit30_pct_mean']:5.1f}%{extra}", flush=True)

all_res["wall_sec"] = round(time.time() - t0, 1)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(all_res, f, indent=2)
print(f"\nDONE Part 12B in {all_res['wall_sec']}s -> {OUT_JSON}", flush=True)
