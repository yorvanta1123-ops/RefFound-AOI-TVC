# -*- coding: utf-8 -*-
"""
Few-Shot Residual-Head Adaptation (k = 0, 5, 10, 20 Target Defects) on Public VisA pcb1-pcb4
=============================================================================================
Zero-leakage evaluation of adapting ONLY the lightweight DINOv2-L residual verifier
(ResHead_DINOv2L, 1.23M trainable params; ZERO CNN retraining, ZERO backbone fine-tuning)
from proprietary factory Lot-II weights to unseen public VisA PCB layouts using k = 5, 10, 20
labeled target defects (5 random seeds per layout).

Strict zero-leakage protocol per target layout T in {pcb1, pcb2, pcb3, pcb4}:
  - Normal partition (seed=42, identical to Table 8):
      * anchor (1 normal): Stage-1 geometric reference ONLY (excluded everywhere)
      * ref_nrm (400 normals): builds normal bank + leave-one-out normal training residuals
      * cal_nrm (200 normals): strictly unseen out-of-bank normals for 1%/2% FPR threshold locking
      * test_nrm (~403 normals): strictly held-out test normals
  - Anomaly partition (repeated across 5 random seeds: 42, 43, 44, 45, 46):
      * support_pool (20 anomalies): nested subsets k=5 subset k=10 subset k=20 used for adaptation
      * test_anom (80 anomalies): strictly held-out evaluation anomalies (identical across k=0,5,10,20,Full)

Compares on identical held-out (test_nrm + 80 test_anom):
  1. k=0: Unlabeled DINOv2-L (target bank)
  2. k=0: Zero-Shot Factory Lot-II ResHead_DINOv2L (5-fold ensemble)
  3. k=5, 10, 20: Scratch ResHead_DINOv2L (random init, trained on ref_nrm LOO + k target defects)
  4. k=5, 10, 20: Lot-II Warm-Start ResHead_DINOv2L (initialized from 5 Lot-II outer-fold ResHeads,
                  fine-tuned on ref_nrm LOO + k target defects, 5-fold ensemble)
  5. Full: In-Domain Lite-Residual (Regime C ceiling on exact same held-out test set)
"""
import os, sys, gc, json, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import roc_auc_score, average_precision_score

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = "/home/gongwl/dsp_a5000_exp/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/home/gongwl/.cache/torch"
os.environ["VISA_DIR"] = "/home/gongwl/caee_exp/VisA_pcb"
os.environ["VISA_E2E_OUT"] = "/home/gongwl/tvc_exp/visa_v2_exp"

sys.path.insert(0, "/home/gongwl/tvc_exp/visa_v2_exp")

import exp_visa_pcb_e2e_supervised as base
import exp_visa_cross_layout_transfer as xfer
import exp_unified_cross_transfer_a5000 as uni

LOT2_WT_DIR = "/home/gongwl/tvc_exp/zero_leak_5x4_outer_weights"
OUT_JSON = "/home/gongwl/tvc_exp/visa_v2_exp/visa_fewshot_reshead_adaptation_a5000.json"
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
SEEDS = [42, 43, 44, 45, 46]
K_LIST = [5, 10, 20]
device = base.device


@torch.no_grad()
def compute_residuals_chunked_with_loo(feats_4d, ref_nrm, eval_lists, r=2, chunk_v=48):
    """Chunked boundary-masked r=2 residuals (<1.2 GiB VRAM), supporting leave-one-out for 'ref_loo'."""
    _, C, H, W = feats_4d.shape
    HW = H * W
    M = len(ref_nrm)
    b2m = {int(b): mi for mi, b in enumerate(ref_nrm)}
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W
    r_hwmc = feats_4d[ref_nrm].permute(2, 3, 0, 1).reshape(HW, M, C).contiguous().to(device)

    def pool_self_chunk(q_vchw, ref_vchw, dist_vhw):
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
        k1 = max(1, int(round(0.01 * inner.shape[1])))
        sc_t1 = s_sorted[:, -k1:].mean(dim=1).cpu().numpy()
        sc_t3 = s_sorted[:, -3:].mean(dim=1).cpu().numpy()
        return q_self.cpu().numpy(), d_self.cpu().numpy(), stats.cpu().numpy(), sc_t1, sc_t3

    eval_out = {}
    for ef, (eb_list, exclude_self) in eval_lists.items():
        ne = len(eb_list)
        qs_all = np.zeros((ne, C), dtype=np.float16)
        ds_all = np.zeros((ne, C), dtype=np.float16)
        st_all = np.zeros((ne, 8), dtype=np.float32)
        t1_all = np.zeros(ne, dtype=np.float64)
        t3_all = np.zeros(ne, dtype=np.float64)

        for b0 in range(0, ne, chunk_v):
            b1 = min(ne, b0 + chunk_v)
            sub = eb_list[b0:b1]
            V = len(sub)
            q_gpu = feats_4d[sub].to(device)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            self_mask = None
            if exclude_self:
                sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                for vi, b in enumerate(sub):
                    if int(b) in b2m:
                        sm[vi, b2m[int(b)]] = True
                if sm.any():
                    self_mask = sm.unsqueeze(0)
            best_sim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            best_top3 = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            best_m = torch.zeros((HW, V), device=device, dtype=torch.long)
            best_sh = torch.zeros((HW, V), device=device, dtype=torch.long)
            for si, (dy, dx) in enumerate(shifts):
                if dy == 0 and dx == 0:
                    rf = r_hwmc
                    bad_hw = None
                else:
                    sy_i = (yy_all - dy).clamp(0, H - 1)
                    sx_i = (xx_all - dx).clamp(0, W - 1)
                    rf = r_hwmc[sy_i * W + sx_i]
                    bad_hw = ((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)
                sims = torch.bmm(qf, rf.transpose(1, 2))
                if bad_hw is not None and bad_hw.any():
                    sims[bad_hw] = -2.0
                if self_mask is not None:
                    sims.masked_fill_(self_mask, -2.0)
                ms, am = sims.max(dim=2)
                better = ms > best_sim
                best_sim = torch.where(better, ms, best_sim)
                best_m = torch.where(better, am, best_m)
                best_sh = torch.where(better, torch.full_like(am, si), best_sh)
                ts3 = torch.topk(sims, k=3, dim=2).values
                best_top3 = torch.topk(torch.cat([best_top3, ts3], dim=2), k=3, dim=2).values

            sh_dy = torch.tensor([s[0] for s in shifts], device=device)[best_sh]
            sh_dx = torch.tensor([s[1] for s in shifts], device=device)[best_sh]
            ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1)
            rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
            hw_idx = (ry * W + rx).reshape(-1)
            m_idx = best_m.reshape(-1)
            best_ref = r_hwmc[hw_idx, m_idx].reshape(H, W, V, C).permute(2, 3, 0, 1)
            dist_top3 = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
            qs, ds, st, t1, t3 = pool_self_chunk(q_gpu, best_ref, dist_top3)
            qs_all[b0:b1] = qs; ds_all[b0:b1] = ds; st_all[b0:b1] = st
            t1_all[b0:b1] = t1; t3_all[b0:b1] = t3
            del q_gpu, qf, best_sim, best_top3, best_m, best_sh, best_ref, dist_top3
        eval_out[ef] = {"qs": qs_all, "ds": ds_all, "st": st_all, "t1": t1_all, "t3": t3_all}
    del r_hwmc
    torch.cuda.empty_cache()
    return eval_out


def pack_xy(pack):
    Xe = np.hstack([normalize(pack["qs"].astype(np.float32), axis=1), normalize(pack["ds"].astype(np.float32), axis=1)])
    Xt = pack["st"].astype(np.float32)
    return Xe, Xt


def fit_scratch_reshead(Xe_tr, Xt_tr_raw, y_tr, Xe_cal, Xt_cal_raw, Xe_tst, Xt_tst_raw, seed=42):
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xt_tr_raw), -5.0, 5.0).astype(np.float32)
    Xt_cal = np.clip(sc.transform(Xt_cal_raw), -5.0, 5.0).astype(np.float32)
    Xt_tst = np.clip(sc.transform(Xt_tst_raw), -5.0, 5.0).astype(np.float32)

    pos_ratio = float((y_tr < 0.5).sum() / max((y_tr > 0.5).sum(), 1))
    sw = np.where(y_tr > 0.5, min(pos_ratio, 20.0), 1.0).astype(np.float32)
    lr = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe_tr, Xt_tr * 0.18]), y_tr, sample_weight=sw)
    p_lr_cal = lr.predict_proba(np.hstack([Xe_cal, Xt_cal * 0.18]))[:, 1]
    p_lr_tst = lr.predict_proba(np.hstack([Xe_tst, Xt_tst * 0.18]))[:, 1]

    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device); sw_t = torch.from_numpy(sw).to(device)
    xe_c = torch.from_numpy(Xe_cal).to(device); xt_c = torch.from_numpy(Xt_cal).to(device)
    xe_v = torch.from_numpy(Xe_tst).to(device); xt_v = torch.from_numpy(Xt_tst).to(device)

    p_mlp_cal = np.zeros(len(Xe_cal), dtype=np.float64)
    p_mlp_tst = np.zeros(len(Xe_tst), dtype=np.float64)
    for sd_off in (101, 202, 303):
        base.set_seed(seed * 10 + sd_off)
        m = base.ResHeadMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.0e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=2e-5)
        for _ in range(28):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), 64):
                idx = perm[s:s + 64]
                opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            p_mlp_cal += torch.sigmoid(m(xe_c, xt_c)).cpu().numpy() / 3.0
            p_mlp_tst += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / 3.0
        del m
    return 0.45 * p_lr_cal + 0.55 * p_mlp_cal, 0.45 * p_lr_tst + 0.55 * p_mlp_tst


def finetune_lot2_reshead(lot2_ckpts, Xe_tr, Xt_tr_raw, y_tr, Xe_cal, Xt_cal_raw, Xe_tst, Xt_tst_raw, seed=42):
    """Initialize from all 5 frozen Lot-II ResHead_DINOv2L checkpoints and fine-tune ONLY the head (5-fold ensemble)."""
    # Refit target-normal-calibrated StandardScaler (keeping target statistics clean) + LR + warm-started MLPs
    sc = StandardScaler()
    Xt_tr_s = np.clip(sc.fit_transform(Xt_tr_raw), -5.0, 5.0).astype(np.float32)
    Xt_cal_s = np.clip(sc.transform(Xt_cal_raw), -5.0, 5.0).astype(np.float32)
    Xt_tst_s = np.clip(sc.transform(Xt_tst_raw), -5.0, 5.0).astype(np.float32)

    pos_ratio = float((y_tr < 0.5).sum() / max((y_tr > 0.5).sum(), 1))
    sw = np.where(y_tr > 0.5, min(pos_ratio, 20.0), 1.0).astype(np.float32)

    # Target-adapted LR blended with Lot-II zero-shot prior
    lr_tgt = LogisticRegression(C=0.6, max_iter=1000).fit(np.hstack([Xe_tr, Xt_tr_s * 0.18]), y_tr, sample_weight=sw)
    p_lr_tgt_cal = lr_tgt.predict_proba(np.hstack([Xe_cal, Xt_cal_s * 0.18]))[:, 1]
    p_lr_tgt_tst = lr_tgt.predict_proba(np.hstack([Xe_tst, Xt_tst_s * 0.18]))[:, 1]

    xe_t = torch.from_numpy(Xe_tr).to(device); y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw).to(device)
    xe_c = torch.from_numpy(Xe_cal).to(device); xe_v = torch.from_numpy(Xe_tst).to(device)

    ens_cal = np.zeros(len(Xe_cal), dtype=np.float64)
    ens_tst = np.zeros(len(Xe_tst), dtype=np.float64)

    for f_i, ck in enumerate(lot2_ckpts):
        # Keep Lot-II scaler for warm-started MLP compatibility!
        Xt_tr_l2 = np.clip((Xt_tr_raw - ck["scaler_mean"]) / ck["scaler_scale"], -5.0, 5.0).astype(np.float32)
        Xt_cal_l2 = np.clip((Xt_cal_raw - ck["scaler_mean"]) / ck["scaler_scale"], -5.0, 5.0).astype(np.float32)
        Xt_tst_l2 = np.clip((Xt_tst_raw - ck["scaler_mean"]) / ck["scaler_scale"], -5.0, 5.0).astype(np.float32)

        xt_t = torch.from_numpy(Xt_tr_l2).to(device)
        xt_c = torch.from_numpy(Xt_cal_l2).to(device)
        xt_v = torch.from_numpy(Xt_tst_l2).to(device)

        # Warm-start each of the 3 MLP seeds from Lot-II weights with gentle LR (3e-4, 18 epochs)
        p_mlp_c = np.zeros(len(Xe_cal), dtype=np.float64)
        p_mlp_v = np.zeros(len(Xe_tst), dtype=np.float64)
        for m_i, sd_m in enumerate(ck["mlp_state_dicts"]):
            base.set_seed(seed * 100 + f_i * 10 + m_i)
            m = base.ResHeadMLP(ck["d_e"], ck["d_t"]).to(device)
            m.load_state_dict(sd_m, strict=True)
            opt = torch.optim.AdamW(m.parameters(), lr=3.5e-4, weight_decay=5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=2e-5)
            for _ in range(18):
                m.train()
                perm = torch.randperm(len(Xe_tr), device=device)
                for s in range(0, len(Xe_tr), 64):
                    idx = perm[s:s + 64]
                    opt.zero_grad(set_to_none=True)
                    loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                    loss.backward(); opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                p_mlp_c += torch.sigmoid(m(xe_c, xt_c)).cpu().numpy() / len(ck["mlp_state_dicts"])
                p_mlp_v += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(ck["mlp_state_dicts"])
            del m

        # Combine Lot-II LR prior (0.15) + target LR (0.30) + warm-started fine-tuned MLPs (0.55)
        p_lr_l2_c = base.sig((np.hstack([Xe_cal, Xt_cal_l2 * 0.18]) @ ck["lr_coef"].T + ck["lr_intercept"]).reshape(-1))
        p_lr_l2_v = base.sig((np.hstack([Xe_tst, Xt_tst_l2 * 0.18]) @ ck["lr_coef"].T + ck["lr_intercept"]).reshape(-1))
        ens_cal += (0.15 * p_lr_l2_c + 0.30 * p_lr_tgt_cal + 0.55 * p_mlp_c) / len(lot2_ckpts)
        ens_tst += (0.15 * p_lr_l2_v + 0.30 * p_lr_tgt_tst + 0.55 * p_mlp_v) / len(lot2_ckpts)

    return ens_cal, ens_tst


def eval_pair(y_true, sc_cal, sc_test):
    ap = round(100.0 * float(average_precision_score(y_true, sc_test)), 2)
    roc = round(100.0 * float(roc_auc_score(y_true, sc_test)), 2)
    thr1 = float(np.quantile(sc_cal, 0.99))
    thr2 = float(np.quantile(sc_cal, 0.98))
    yb = y_true > 0.5
    r1 = round(100.0 * float(((sc_test >= thr1) & yb).sum()) / int(yb.sum()), 2)
    f1 = round(100.0 * float(((sc_test >= thr1) & (~yb)).sum()) / int((~yb).sum()), 2)
    r2 = round(100.0 * float(((sc_test >= thr2) & yb).sum()) / int(yb.sum()), 2)
    f2 = round(100.0 * float(((sc_test >= thr2) & (~yb)).sum()) / int((~yb).sum()), 2)
    return {"ap": ap, "roc": roc, "rec1": r1, "fpr1": f1, "rec2": r2, "fpr2": f2}


def main():
    t0_all = time.time()
    print("=== FEW-SHOT RESIDUAL-HEAD ADAPTATION (k=0, 5, 10, 20; 5 SEEDS) ON RTX A5000 ===", flush=True)
    lot2_ckpts = [
        torch.load(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), map_location="cpu", weights_only=False)
        for f in range(5)
    ]

    per_pcb = {}
    for pcb in PCBS:
        t0 = time.time()
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(pcb)
        N = len(labels)
        nrm_all = np.where(labels < 0.5)[0]
        anom_all = np.where(labels > 0.5)[0]
        anchor_idx = int(nrm_all[0])

        rem_nrm = nrm_all[1:].copy()
        rng = np.random.default_rng(42)
        rng.shuffle(rem_nrm)
        ref_nrm = np.sort(rem_nrm[:400])
        cal_nrm = np.sort(rem_nrm[400:600])
        test_nrm = np.sort(rem_nrm[600:])

        tr_mask = np.zeros(N, dtype=bool)
        tr_mask[ref_nrm] = True
        active_idx = sorted(list(set(ref_nrm.tolist()) | set(cal_nrm.tolist()) | set(test_nrm.tolist()) | set(anom_all.tolist())))

        Q_norm, Q_336, _, _, _ = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_idx)
        # Only need DINOv2-L features!
        feats_d = torch.zeros((N, 1024, 24, 24), dtype=torch.float16)
        base.DINO_MODEL.to(device)
        Q_act_d = Q_336[active_idx]
        out_d = []
        with torch.no_grad():
            for i in range(0, len(Q_act_d), 12):
                x = (torch.from_numpy(Q_act_d[i:i + 12]).to(device) - base.IM_MEAN) / base.IM_STD
                with torch.amp.autocast("cuda"):
                    outs = base.DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
                fc = F.normalize(0.5 * (F.normalize(outs[0].float(), dim=1) + F.normalize(outs[1].float(), dim=1)), dim=1).half().cpu()
                out_d.append(fc)
        base.DINO_MODEL.cpu()
        cat_d = torch.cat(out_d, dim=0)
        for k_i, bi in enumerate(active_idx):
            feats_d[bi] = cat_d[k_i]
        del s1_336, Q_336, Q_norm, Q_act_d, out_d, cat_d
        torch.cuda.empty_cache()

        ev = compute_residuals_chunked_with_loo(
            feats_d, ref_nrm,
            {
                "ref_loo": (ref_nrm.tolist(), True),
                "cal": (cal_nrm.tolist(), False),
                "test_nrm": (test_nrm.tolist(), False),
                "anom": (anom_all.tolist(), False),
            },
            r=2, chunk_v=48,
        )
        del feats_d
        torch.cuda.empty_cache(); gc.collect()

        Xe_ref, Xt_ref = pack_xy(ev["ref_loo"])
        Xe_cal, Xt_cal = pack_xy(ev["cal"])
        Xe_tn, Xt_tn = pack_xy(ev["test_nrm"])
        Xe_an, Xt_an = pack_xy(ev["anom"])

        # Precompute k=0 zero-shot Lot-II ResHead_DINOv2L (5-fold ensemble) on cal, test_nrm, anom
        l2_cal = np.mean([xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), ev["cal"]) for f in range(5)], axis=0)
        l2_tn  = np.mean([xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), ev["test_nrm"]) for f in range(5)], axis=0)
        l2_an  = np.mean([xfer.predict_reshead_from_ckpt(os.path.join(LOT2_WT_DIR, f"outer_fold{f}_reshead_dinov2l.pt"), ev["anom"]) for f in range(5)], axis=0)

        # In-domain Regime C OOFs for exact same test_nrm + 80 held-out anom
        oofs_t = np.load(os.path.join(base.OUT_DIR, f"visa_e2e_{pcb}_oofs.npz"))
        rc_cal = oofs_t["4x_Lite_Residual_Nested"][cal_nrm]
        rc_tn  = oofs_t["4x_Lite_Residual_Nested"][test_nrm]
        rc_an  = oofs_t["4x_Lite_Residual_Nested"][anom_all]

        seed_rows = {k: [] for k in ["k0_dino", "k0_lot2_resd", "full_regimeC"] + [f"k{k}_scratch" for k in K_LIST] + [f"k{k}_lot2_ft" for k in K_LIST]}

        for sd in SEEDS:
            rng_s = np.random.default_rng(sd)
            perm_a = rng_s.permutation(len(anom_all))
            sup_pool = perm_a[:20]
            tst_a_i = perm_a[20:]  # strictly held-out 80 anomalies!
            y_tst = np.concatenate([np.zeros(len(test_nrm), dtype=np.float32), np.ones(len(tst_a_i), dtype=np.float32)])

            Xe_tst = np.vstack([Xe_tn, Xe_an[tst_a_i]])
            Xt_tst = np.vstack([Xt_tn, Xt_an[tst_a_i]])

            seed_rows["k0_dino"].append(eval_pair(y_tst, ev["cal"]["t1"], np.concatenate([ev["test_nrm"]["t1"], ev["anom"]["t1"][tst_a_i]])))
            seed_rows["k0_lot2_resd"].append(eval_pair(y_tst, l2_cal, np.concatenate([l2_tn, l2_an[tst_a_i]])))
            seed_rows["full_regimeC"].append(eval_pair(y_tst, rc_cal, np.concatenate([rc_tn, rc_an[tst_a_i]])))

            for k in K_LIST:
                sup_k = sup_pool[:k]
                Xe_tr = np.vstack([Xe_ref, Xe_an[sup_k]])
                Xt_tr = np.vstack([Xt_ref, Xt_an[sup_k]])
                y_tr = np.concatenate([np.zeros(len(ref_nrm), dtype=np.float32), np.ones(k, dtype=np.float32)])

                sc_c, sc_t = fit_scratch_reshead(Xe_tr, Xt_tr, y_tr, Xe_cal, Xt_cal, Xe_tst, Xt_tst, seed=sd)
                seed_rows[f"k{k}_scratch"].append(eval_pair(y_tst, sc_c, sc_t))

                ft_c, ft_t = finetune_lot2_reshead(lot2_ckpts, Xe_tr, Xt_tr, y_tr, Xe_cal, Xt_cal, Xe_tst, Xt_tst, seed=sd)
                seed_rows[f"k{k}_lot2_ft"].append(eval_pair(y_tst, ft_c, ft_t))

        pcb_sum = {}
        for key, rows in seed_rows.items():
            pcb_sum[key] = {
                "ap_mean": round(float(np.mean([r["ap"] for r in rows])), 2),
                "ap_std": round(float(np.std([r["ap"] for r in rows])), 2),
                "roc_mean": round(float(np.mean([r["roc"] for r in rows])), 2),
                "rec1_mean": round(float(np.mean([r["rec1"] for r in rows])), 2),
                "rec1_std": round(float(np.std([r["rec1"] for r in rows])), 2),
                "fpr1_mean": round(float(np.mean([r["fpr1"] for r in rows])), 2),
                "rec2_mean": round(float(np.mean([r["rec2"] for r in rows])), 2),
                "fpr2_mean": round(float(np.mean([r["fpr2"] for r in rows])), 2),
            }
        per_pcb[pcb] = pcb_sum
        print(
            f"  [{pcb} in {time.time()-t0:.1f}s] AP: k0_DINO={pcb_sum['k0_dino']['ap_mean']:5.2f} | "
            f"k0_L2={pcb_sum['k0_lot2_resd']['ap_mean']:5.2f} (R1={pcb_sum['k0_lot2_resd']['rec1_mean']:4.1f}%) | "
            f"k5_FT={pcb_sum['k5_lot2_ft']['ap_mean']:5.2f} (R1={pcb_sum['k5_lot2_ft']['rec1_mean']:4.1f}%) [Scr {pcb_sum['k5_scratch']['ap_mean']:5.2f}] | "
            f"k10_FT={pcb_sum['k10_lot2_ft']['ap_mean']:5.2f} (R1={pcb_sum['k10_lot2_ft']['rec1_mean']:4.1f}%) [Scr {pcb_sum['k10_scratch']['ap_mean']:5.2f}] | "
            f"k20_FT={pcb_sum['k20_lot2_ft']['ap_mean']:5.2f} (R1={pcb_sum['k20_lot2_ft']['rec1_mean']:4.1f}%) [Scr {pcb_sum['k20_scratch']['ap_mean']:5.2f}] | "
            f"Full={pcb_sum['full_regimeC']['ap_mean']:5.2f}",
            flush=True,
        )

    macro = {}
    for key in per_pcb["pcb1"].keys():
        macro[key] = {
            "ap_mean": round(float(np.mean([per_pcb[p][key]["ap_mean"] for p in PCBS])), 2),
            "ap_std_avg": round(float(np.mean([per_pcb[p][key]["ap_std"] for p in PCBS])), 2),
            "roc_mean": round(float(np.mean([per_pcb[p][key]["roc_mean"] for p in PCBS])), 2),
            "rec1_mean": round(float(np.mean([per_pcb[p][key]["rec1_mean"] for p in PCBS])), 2),
            "rec1_std_avg": round(float(np.mean([per_pcb[p][key]["rec1_std"] for p in PCBS])), 2),
            "fpr1_mean": round(float(np.mean([per_pcb[p][key]["fpr1_mean"] for p in PCBS])), 2),
            "rec2_mean": round(float(np.mean([per_pcb[p][key]["rec2_mean"] for p in PCBS])), 2),
            "fpr2_mean": round(float(np.mean([per_pcb[p][key]["fpr2_mean"] for p in PCBS])), 2),
        }

    out = {
        "experiment": "Few-Shot Residual-Head Adaptation (k=0, 5, 10, 20; 5 Seeds) from Factory Lot-II Weights onto Public VisA pcb1-pcb4",
        "trainable_params_adapted": "1.23M (ResHead_DINOv2L only; 0 CNN retraining, 0 backbone fine-tuning)",
        "seeds": SEEDS,
        "k_list": K_LIST,
        "heldout_test_per_pcb": "~403 disjoint normals + 80 disjoint anomalies (identical across all k)",
        "elapsed_sec": round(time.time() - t0_all, 1),
        "macro_4pcb": macro,
        "per_pcb": per_pcb,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    print("\n" + "=" * 92, flush=True)
    print(f"=== FEW-SHOT RESHEAD ADAPTATION DONE in {out['elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
    print("=" * 92, flush=True)
    for key, m in macro.items():
        print(f"  {key:16s}: AP={m['ap_mean']:5.2f} +/- {m['ap_std_avg']:4.2f}% (ROC {m['roc_mean']:5.2f}%) | B1% Rec={m['rec1_mean']:5.2f} +/- {m['rec1_std_avg']:4.2f}% (FPR {m['fpr1_mean']:4.2f}%) | B2% Rec={m['rec2_mean']:5.2f}% (FPR {m['fpr2_mean']:4.2f}%)")


if __name__ == "__main__":
    main()
