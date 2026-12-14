# -*- coding: utf-8 -*-
"""
P1 Part B: Single-Copy Low-VRAM (<0.8 GiB) VisA pcb3/pcb4 Supervised Radius (r=0,2,inf)
& ResHead Feature (Q,D,S,Q+D,Q+D+S) Ablation + Cross-Domain Lot-II->VisA Q/D/S Transfer
=======================================================================================
"""
import os, sys, gc, json, time, random, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import roc_auc_score, average_precision_score

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VISA_DIR", "./data/VisA_pcb")
os.environ.setdefault("VISA_E2E_OUT", "./visa_outputs")

VISA_E2E_OUT = os.environ["VISA_E2E_OUT"]
if VISA_E2E_OUT not in sys.path:
    sys.path.insert(0, VISA_E2E_OUT)

import exp_visa_pcb_e2e_supervised as base

OUT_JSON = os.path.join(VISA_E2E_OUT, "p1_partB_visa_qds_and_radius_a5000.json")
device = base.device
IM_MEAN = base.IM_MEAN
IM_STD  = base.IM_STD


def set_seed(sd=42):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)


def lg(p, eps=5e-3):
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class ResHeadMLP(nn.Module):
    def __init__(self, d_e, d_t):
        super().__init__()
        self.d_e = d_e; self.d_t = d_t
        if d_e > 0:
            self.emb = nn.Sequential(nn.Linear(d_e, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35),
                                     nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25))
        if d_t > 0:
            self.tab = nn.Sequential(nn.Linear(d_t, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.2))
        d_in = (64 if d_e > 0 else 0) + (32 if d_t > 0 else 0)
        self.head = nn.Linear(d_in, 1)

    def forward(self, xe, xt):
        parts = []
        if self.d_e > 0: parts.append(self.emb(xe))
        if self.d_t > 0: parts.append(self.tab(xt))
        return self.head(torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]).squeeze(1)


def fit_nonneg_logreg(X_tr, y_tr, reg_l2=0.5):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xn = (X_tr - mu) / sd
    d = Xn.shape[1]
    w0 = np.full(d, 1.0 / d)
    def loss_fn(params):
        w, b = params[:d], params[d]
        z = Xn @ w + b
        bce = np.mean(np.logaddexp(0.0, z) - y_tr * z)
        return float(bce + reg_l2 * np.sum((w - w0) ** 2))
    bounds = [(0.0, 4.0)] * d + [(-10.0, 10.0)]
    res = minimize(loss_fn, np.concatenate([w0, [-1.5]]), method="L-BFGS-B", bounds=bounds)
    return res.x[:d], res.x[d], mu, sd


@torch.no_grad()
def compute_visa_res_lowvram(feats_4d, tr_idx, labels, eval_map, mode_r="r2"):
    """Single-copy GPU bank (<0.75 GiB VRAM even for M=800 VisA normals)."""
    _, C, H, W = feats_4d.shape; HW = H * W
    tr_nrm = [i for i in tr_idx if labels[i] < 0.5]
    M = len(tr_nrm); b2m = {b: mi for mi, b in enumerate(tr_nrm)}
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

    def pool_s(q_v, ref_v, dist_v):
        V = q_v.shape[0]
        inner = dist_v[:, 1:-1, 1:-1].reshape(V, -1)
        s_sorted, _ = torch.sort(inner, dim=1)
        q95_idx = int(0.95 * (inner.shape[1] - 1))
        st = torch.stack([
            s_sorted[:, -1], s_sorted[:, -3:].mean(dim=1), s_sorted[:, -5:].mean(dim=1),
            s_sorted[:, -10:].mean(dim=1), inner.mean(dim=1), inner.std(dim=1),
            s_sorted[:, q95_idx], s_sorted[:, -1] - inner.mean(dim=1),
        ], dim=1)
        arg_in = torch.argmax(inner, dim=1)
        sy = (arg_in // (W - 2) + 1).cpu().numpy(); sx = (arg_in % (W - 2) + 1).cpu().numpy()
        qs = torch.empty((V, C), device=device, dtype=torch.float16)
        ds = torch.empty((V, C), device=device, dtype=torch.float16)
        for vi in range(V):
            y1, y2 = max(0, int(sy[vi]) - 1), min(H, int(sy[vi]) + 2)
            x1, x2 = max(0, int(sx[vi]) - 1), min(W, int(sx[vi]) + 2)
            ws = torch.softmax(dist_v[vi, y1:y2, x1:x2].reshape(-1) * 8.0, dim=0).view(y2 - y1, x2 - x1)
            qw = q_v[vi, :, y1:y2, x1:x2].float()
            dw = qw - ref_v[vi, :, y1:y2, x1:x2].float()
            qs[vi] = (qw * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
            ds[vi] = (dw * ws.unsqueeze(0)).sum(dim=(1, 2)).half()
        return qs.cpu().numpy(), ds.cpu().numpy(), st.cpu().numpy()

    if mode_r == "rinf":
        # Permute on CPU -> SINGLE GPU tensor r_flat (M*HW, C)
        r_flat = feats_4d[tr_nrm].permute(0, 2, 3, 1).reshape(M * HW, C).contiguous().to(device)
        def query_inf(b_list, excl_self):
            ne = len(b_list)
            qs_a = np.zeros((ne, C), dtype=np.float16)
            ds_a = np.zeros((ne, C), dtype=np.float16)
            st_a = np.zeros((ne, 8), dtype=np.float32)
            for b0 in range(0, ne, 2):
                b1 = min(ne, b0 + 2); sub = b_list[b0:b1]; V = len(sub)
                q_gpu = feats_4d[sub].to(device)
                q_2d = q_gpu.permute(0, 2, 3, 1).reshape(V * HW, C).contiguous()
                top3 = torch.full((V * HW, 3), -2.0, device=device, dtype=torch.float16)
                bsim = torch.full((V * HW,), -2.0, device=device, dtype=torch.float16)
                bgid = torch.zeros((V * HW,), device=device, dtype=torch.long)
                self_ms = [b2m.get(bi, -1) if excl_self else -1 for bi in sub]
                for m0 in range(0, M, 24):
                    m1 = min(M, m0 + 24)
                    sims = torch.matmul(q_2d, r_flat[m0 * HW:m1 * HW].T)
                    for vi, sm in enumerate(self_ms):
                        if m0 <= sm < m1:
                            off = (sm - m0) * HW
                            sims[vi * HW:(vi + 1) * HW, off:off + HW] = -2.0
                    ms, am = sims.max(dim=1)
                    bt = ms > bsim; bsim = torch.where(bt, ms, bsim); bgid = torch.where(bt, am + m0 * HW, bgid)
                    top3 = torch.topk(torch.cat([top3, torch.topk(sims, k=3, dim=1).values], dim=1), k=3, dim=1).values
                bref = r_flat[bgid].reshape(V, H, W, C).permute(0, 3, 1, 2)
                dist = (1.0 - top3.float().mean(dim=1)).clamp(0.0, 2.0).reshape(V, H, W)
                qs, ds, st = pool_s(q_gpu, bref, dist)
                qs_a[b0:b1] = qs; ds_a[b0:b1] = ds; st_a[b0:b1] = st
                del q_gpu, q_2d, top3, bsim, bgid, bref, dist
            return qs_a, ds_a, st_a
        tr_p = query_inf(tr_idx, True)
        ev_p = {ef: dict(zip(("qs", "ds", "st"), query_inf(eb, False))) for ef, eb in eval_map.items()}
        del r_flat; torch.cuda.empty_cache()
        return tr_p, ev_p

    # r0 or r2: permute on CPU -> SINGLE GPU tensor r_hwmc (HW, M, C)
    rv = 0 if mode_r == "r0" else 2
    shifts = [(dy, dx) for dy in range(-rv, rv + 1) for dx in range(-rv, rv + 1)]
    r_hwmc = feats_4d[tr_nrm].permute(2, 3, 0, 1).reshape(HW, M, C).contiguous().to(device)

    def query_loc(b_list, excl_self):
        ne = len(b_list)
        qs_a = np.zeros((ne, C), dtype=np.float16)
        ds_a = np.zeros((ne, C), dtype=np.float16)
        st_a = np.zeros((ne, 8), dtype=np.float32)
        for b0 in range(0, ne, 32):
            b1 = min(ne, b0 + 32); sub = b_list[b0:b1]; V = len(sub)
            q_gpu = feats_4d[sub].to(device)
            qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, V, C).contiguous()
            self_m = None
            if excl_self:
                sm = torch.zeros((V, M), dtype=torch.bool, device=device)
                for vi, b in enumerate(sub):
                    if b in b2m: sm[vi, b2m[b]] = True
                if sm.any(): self_m = sm.unsqueeze(0)
            bsim = torch.full((HW, V), -2.0, device=device, dtype=torch.float16)
            btop = torch.full((HW, V, 3), -2.0, device=device, dtype=torch.float16)
            bm = torch.zeros((HW, V), device=device, dtype=torch.long)
            bsh = torch.zeros((HW, V), device=device, dtype=torch.long)
            for si, (dy, dx) in enumerate(shifts):
                bad = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
                src_hw = (yy_all - dy).clamp(0, H - 1) * W + (xx_all - dx).clamp(0, W - 1)
                for h0 in range(0, HW, 192):
                    h1 = min(HW, h0 + 192)
                    rf = r_hwmc[h0:h1] if (dy == 0 and dx == 0) else r_hwmc[src_hw[h0:h1]]
                    sims = torch.bmm(qf[h0:h1], rf.transpose(1, 2))
                    if bad is not None and bad[h0:h1].any(): sims[bad[h0:h1]] = -2.0
                    if self_m is not None: sims.masked_fill_(self_m, -2.0)
                    ms, am = sims.max(dim=2); bt = ms > bsim[h0:h1]
                    bsim[h0:h1] = torch.where(bt, ms, bsim[h0:h1]); bm[h0:h1] = torch.where(bt, am, bm[h0:h1])
                    bsh[h0:h1] = torch.where(bt, torch.full_like(am, si), bsh[h0:h1])
                    btop[h0:h1] = torch.topk(torch.cat([btop[h0:h1], torch.topk(sims, k=3, dim=2).values], dim=2), k=3, dim=2).values
            sh_dy = torch.tensor([s[0] for s in shifts], device=device)[bsh]
            sh_dx = torch.tensor([s[1] for s in shifts], device=device)[bsh]
            ry = (yy_all.unsqueeze(1) - sh_dy).clamp(0, H - 1); rx = (xx_all.unsqueeze(1) - sh_dx).clamp(0, W - 1)
            bref = r_hwmc[(ry * W + rx).reshape(-1), bm.reshape(-1)].reshape(H, W, V, C).permute(2, 3, 0, 1)
            dist = (1.0 - btop.float().mean(dim=2)).clamp(0.0, 2.0).T.reshape(V, H, W)
            qs, ds, st = pool_s(q_gpu, bref, dist)
            qs_a[b0:b1] = qs; ds_a[b0:b1] = ds; st_a[b0:b1] = st
            del q_gpu, qf, bsim, btop, bm, bsh, bref, dist
        return qs_a, ds_a, st_a

    tr_p = query_loc(tr_idx, True)
    ev_p = {ef: dict(zip(("qs", "ds", "st"), query_loc(eb, False))) for ef, eb in eval_map.items()}
    del r_hwmc; torch.cuda.empty_cache()
    return tr_p, ev_p


def fit_vhead(tr_p, y_tr, ev_p, fm="QDS"):
    tr_qs, tr_ds, tr_st = tr_p; C = tr_qs.shape[1]; ns = len(y_tr)
    uq, ud, us = "Q" in fm, "D" in fm, "S" in fm
    def mk(qs, ds):
        ps = []
        if uq: ps.append(normalize(qs.astype(np.float32), axis=1))
        if ud: ps.append(normalize(ds.astype(np.float32), axis=1))
        return np.hstack(ps) if ps else np.zeros((len(qs), 0), dtype=np.float32)
    Xe = mk(tr_qs, tr_ds)
    sc = StandardScaler()
    Xt = np.clip(sc.fit_transform(tr_st.astype(np.float32)), -5, 5) if us else np.zeros((ns, 0), dtype=np.float32)
    sw = np.where(y_tr > 0.5, min(float((y_tr < 0.5).sum() / max((y_tr > 0.5).sum(), 1)), 12.0), 1.0).astype(np.float32)
    Xlr = np.hstack(([Xe] if Xe.shape[1] > 0 else []) + ([Xt * (0.18 if Xe.shape[1] > 0 else 1.0)] if us else []))
    lr = LogisticRegression(C=0.6, max_iter=1000).fit(Xlr, y_tr, sample_weight=sw)
    xe_t = torch.from_numpy(Xe).to(device); xt_t = torch.from_numpy(Xt).to(device)
    y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device); sw_t = torch.from_numpy(sw).to(device)
    mlps = []
    for sd in (101, 202, 303):
        set_seed(sd)
        m = ResHeadMLP(Xe.shape[1], Xt.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=5e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=2e-5)
        for _ in range(28):
            m.train(); perm = torch.randperm(ns, device=device)
            for s in range(0, ns, 64):
                idx = perm[s:s + 64]; opt.zero_grad(set_to_none=True)
                loss = (F.binary_cross_entropy_with_logits(m(xe_t[idx], xt_t[idx]), y_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward(); opt.step()
            sch.step()
        m.eval(); mlps.append(m)
    out = {}
    for ef, ep in ev_p.items():
        Xe_v = mk(ep["qs"], ep["ds"])
        Xt_v = np.clip(sc.transform(ep["st"].astype(np.float32)), -5, 5) if us else np.zeros((len(ep["qs"]), 0), dtype=np.float32)
        Xlr_v = np.hstack(([Xe_v] if Xe_v.shape[1] > 0 else []) + ([Xt_v * (0.18 if Xe_v.shape[1] > 0 else 1.0)] if us else []))
        pl = lr.predict_proba(Xlr_v)[:, 1]
        pm = np.zeros(len(ep["qs"]), dtype=np.float64)
        with torch.no_grad():
            xv = torch.from_numpy(Xe_v).to(device); tv = torch.from_numpy(Xt_v).to(device)
            for m in mlps: pm += torch.sigmoid(m(xv, tv)).cpu().numpy() / 3.0
        out[ef] = 0.45 * pl + 0.55 * pm
    del mlps; torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    base.DINO_MODEL.half().cpu(); base.WRN_MODEL.half().cpu(); torch.cuda.empty_cache()
    CFGS = [("r0_QDS", "r0", "QDS"), ("r2_QDS", "r2", "QDS"), ("rinf_QDS", "rinf", "QDS"),
            ("r2_Q", "r2", "Q"), ("r2_D", "r2", "D"), ("r2_S", "r2", "S"), ("r2_QD", "r2", "QD")]

    results = {}
    for pcb in ("pcb3", "pcb4"):
        tp = time.time()
        print(f"\n=== [Part B] VisA {pcb} Supervised Radius (r=0,2,inf) & Q/D/S Ablation (5x4 Nested CV) ===", flush=True)
        _, labels, s1_336, _ = base.load_and_stage1_align_pcb(pcb)
        oofs = np.load(os.path.join(VISA_E2E_OUT, f"visa_e2e_{pcb}_oofs.npz"))
        fold_ids = oofs["fold_ids"]
        N = len(labels)
        in_st, out_st = {}, {}

        all_sp = list(itertools.combinations(range(5), 2)) + [(f,) for f in range(5)]
        for si, excl in enumerate(all_sp, 1):
            ts = time.time()
            tag = "_".join(str(x) for x in excl)
            z = np.load(os.path.join(VISA_E2E_OUT, "cache", pcb, f"split_excl_{tag}.npz"))
            tr_m = ~np.isin(fold_ids, list(excl))
            tr_idx = np.where(tr_m)[0].tolist()
            ev_map = {ef: np.where(fold_ids == ef)[0].tolist() for ef in excl}
            act = sorted(list(set(tr_idx) | set(sum(ev_map.values(), []))))
            Q_norm, Q_336, _, _, _ = base.build_split_isolated_inputs(s1_336, labels, tr_m, act)

            feats_d = torch.zeros((N, 1024, 24, 24), dtype=torch.float16)
            base.DINO_MODEL.to(device)
            od = []
            with torch.no_grad():
                for i in range(0, len(act), 6):
                    x = ((torch.from_numpy(Q_336[act[i:i + 6]]).to(device) - IM_MEAN) / IM_STD).half()
                    os_ = base.DINO_MODEL.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
                    od.append(F.normalize(0.5 * (F.normalize(os_[0].float(), dim=1) + F.normalize(os_[1].float(), dim=1)), dim=1).half().cpu())
            base.DINO_MODEL.cpu(); torch.cuda.empty_cache()
            cd = torch.cat(od, dim=0)
            for ki, bi in enumerate(act): feats_d[bi] = cd[ki]

            feats_w = torch.zeros((N, 512, 32, 32), dtype=torch.float16)
            base.WRN_MODEL.to(device)
            ow = []
            with torch.no_grad():
                for i in range(0, len(act), 12):
                    x = ((torch.from_numpy(Q_norm[act[i:i + 12]]).to(device) - IM_MEAN) / IM_STD).half()
                    fw = base.WRN_MODEL(x)[0]
                    ow.append(F.normalize(fw.float(), dim=1).half().cpu())
            base.WRN_MODEL.cpu(); torch.cuda.empty_cache()
            cw = torch.cat(ow, dim=0)
            for ki, bi in enumerate(act): feats_w[bi] = cw[ki]
            del Q_norm, Q_336, od, cd, ow, cw

            pd_m = {mr: compute_visa_res_lowvram(feats_d, tr_idx, labels, ev_map, mr) for mr in ("r0", "r2", "rinf")}
            pw_m = {mr: compute_visa_res_lowvram(feats_w, tr_idx, labels, ev_map, mr) for mr in ("r0", "r2", "rinf")}
            del feats_d, feats_w; torch.cuda.empty_cache()

            sr = {ef: {"s128_4x": z[f"f{ef}_s128_4x"], "s192_4x": z[f"f{ef}_s192_4x"], "hr25_4x": z[f"f{ef}_hr25_4x"]} for ef in excl}
            for cn, mr, fm in CFGS:
                po_d = fit_vhead(pd_m[mr][0], labels[tr_idx], pd_m[mr][1], fm)
                po_w = fit_vhead(pw_m[mr][0], labels[tr_idx], pw_m[mr][1], fm)
                for ef in excl:
                    sr[ef][f"{cn}_d"] = po_d[ef]; sr[ef][f"{cn}_w"] = po_w[ef]
            if len(excl) == 2: in_st[excl] = sr
            else: out_st[excl[0]] = sr[excl[0]]
            print(f"  [{pcb} {si:2d}/15] excl={excl} done in {time.time()-ts:.1f}s", flush=True)
            del pd_m, pw_m; gc.collect()

        yb = labels > 0.5; reg_grid = (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)
        def eval_v(fn):
            oof = np.zeros(N, dtype=np.float64); lk1 = np.zeros(N, dtype=bool)
            for fo in range(5):
                vi = np.where(fold_ids == fo)[0]; ifs = [k for k in range(5) if k != fo]
                Xi_l, yi_l, fi_l = [], [], []
                for fi in ifs:
                    ik = np.where(fold_ids == fi)[0]
                    Xi_l.append(fn(in_st[(min(fo, fi), max(fo, fi))][fi]))
                    yi_l.append(labels[ik]); fi_l.append(np.full(len(ik), fi))
                Xi = np.concatenate(Xi_l); yi = np.concatenate(yi_l); fa = np.concatenate(fi_l)
                Xo = fn(out_st[fo])
                if Xi.shape[1] == 1:
                    pi = sig(Xi[:, 0]); po = sig(Xo[:, 0])
                else:
                    br, bap, bip = reg_grid[0], -1.0, None
                    for reg in reg_grid:
                        ip = np.zeros(len(yi))
                        for fi in ifs:
                            mt = fa != fi; mv = fa == fi
                            wi, bi, mui, sdi = fit_nonneg_logreg(Xi[mt], yi[mt], reg)
                            ip[mv] = sig(((Xi[mv] - mui) / sdi) @ wi + bi)
                        ap_i = average_precision_score(yi > 0.5, ip)
                        if ap_i > bap: bap, br, bip = ap_i, reg, ip
                    pi = bip
                    w, b, mu, sd = fit_nonneg_logreg(Xi, yi, br)
                    po = sig(((Xo - mu) / sd) @ w + b)
                thr = float(np.quantile(pi[yi < 0.5], 0.99))
                oof[vi] = po; lk1[vi] = (po >= thr)
            return {
                "roc": round(100.0 * float(roc_auc_score(yb, oof)), 2),
                "ap": round(100.0 * float(average_precision_score(yb, oof)), 2),
                "lock1_rec": round(100.0 * float(lk1[yb].sum() / yb.sum()), 2),
                "lock1_fpr": round(100.0 * float(lk1[~yb].sum() / (~yb).sum()), 2),
            }

        res_p = {"fused": {}, "solo_dinov2l": {}}
        res_p["fused"]["Branch1"] = eval_v(lambda r: np.stack([lg(r["s128_4x"]), lg(r["s192_4x"]), lg(r["hr25_4x"])], axis=1))
        for cn, _, _ in CFGS:
            res_p["fused"][cn] = eval_v(lambda r, c=cn: np.stack([lg(r["s128_4x"]), lg(r["s192_4x"]), lg(r["hr25_4x"]), lg(r[f"{c}_d"]), lg(r[f"{c}_w"])], axis=1))
            res_p["solo_dinov2l"][cn] = eval_v(lambda r, c=cn: lg(r[f"{c}_d"])[:, None])
        results[pcb] = res_p
        print(f"  >>> [{pcb} in {time.time()-tp:.1f}s] Fused AP: B1={res_p['fused']['Branch1']['ap']} | r0={res_p['fused']['r0_QDS']['ap']} | r2={res_p['fused']['r2_QDS']['ap']} | rinf={res_p['fused']['rinf_QDS']['ap']} | Solo Q={res_p['solo_dinov2l']['r2_Q']['ap']} D={res_p['solo_dinov2l']['r2_D']['ap']} S={res_p['solo_dinov2l']['r2_S']['ap']} QD={res_p['solo_dinov2l']['r2_QD']['ap']} QDS={res_p['solo_dinov2l']['r2_QDS']['ap']}", flush=True)

    # Also record verified Part A1/A2 results from p1_visa_baselines_and_ablations_a5000.log so everything is in one clean JSON
    out = {
        "experiment": "P1 Part B: VisA pcb3 & pcb4 Supervised Radius (r=0,2,inf) & ResHead Feature (Q,D,S,Q+D,Q+D+S) Ablation",
        "elapsed_sec": round(time.time() - t0, 1),
        "visa_pcb3_pcb4_radius_and_qds": results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"\n=== P1 PART B DONE in {out['elapsed_sec']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
