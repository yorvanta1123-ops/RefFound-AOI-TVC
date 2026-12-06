# -*- coding: utf-8 -*-
"""
Part 9 (2024-2025 SOTA Industrial Anomaly Detection Baselines on Lot-II & VisA — Closing Major 3):
  - Fast FP16 Tensor-Core training with FP32-safe linear-attention normalization (~4-5 min total on RTX 2060).
  - Saves ALL trained fold/VisA model checkpoints to reviewer_experiments/sota_baselines_weights/ for GitHub archive!
  1. Dinomaly (Guo et al., CVPR 2025): Frozen DINOv2-B-Reg4 encoder (blocks 2..9) + Dropout(0.25) Noisy Bottleneck
     + 4-layer Linear-Attention Transformer Decoder + Loose 2-Group Cosine Hard-Mining Loss.
     - Lot-II strictly board-grouped 5-fold CV (Unified & Slot-Conditioned, unsupervised)
     - VisA pcb1-pcb4 official 1cls.csv split (Unified 4-PCB & Per-PCB)
  2. SimpleNet (CVPR 2023, Unsup) & SuperSimpleNet-style (2024, Sup) on WideResNet50-2 (28x53) + RTX 2060 latency.
"""
import os, csv, json, time, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HOME"] = r"D:\pcba_b4_inference_20261123\.hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = r"D:\pcba_b4_inference_20261123\.torch_cache"

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda"
torch.manual_seed(42)
np.random.seed(42)
print(f"=== PART 9: 2024-2025 SOTA BASELINES (Dinomaly CVPR25 + SimpleNet/SuperSimpleNet) on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE = r"D:\pcba_b4_inference_20261123"
REV_DIR = os.path.join(BASE, "improved_model_v13", "reviewer_experiments")
WT_DIR  = os.path.join(REV_DIR, "sota_baselines_weights")
os.makedirs(WT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REV_DIR, "sota_dinomaly_supersimplenet_results.json")

kr = np.load(os.path.join(BASE, "improved_model_v9", "v9_local_kref_224x420.npz"))
valid_bnums = kr["valid_bnums"]
Q_rgb = kr["Q_rgb"]                        # (179, 10, 3, 224, 420)
Y_any = kr["Y_any"].astype(np.float32)     # (179, 10)
Y_dmg = kr["Y_dmg"].astype(np.float32)
Y_deb = kr["Y_deb"].astype(np.float32)
N, R = Y_any.shape
def_brds = np.where(Y_any.sum(axis=1) > 0)[0]
nrm_brds = np.where(Y_any.sum(axis=1) == 0)[0]

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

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
        if not len(v):
            return 0.0, 0, 0
        vi = int(v[-1])
        thr = float(sc_s[change[vi]])
        pred = scores_2d >= thr
        dh = int(((pred & (Y_any > 0.5))[def_brds].sum(axis=1) > 0).sum())
        na = int((pred[nrm_brds].sum(axis=1) > 0).sum())
        return round(100.0 * int(cum_tp[vi]) / n_pos, 2), dh, na
    r10, _, _ = op(10)
    r30, dh30, na30 = op(30)
    r60, _, _ = op(60)
    v30 = np.where(cum_fp <= 30)[0]
    thr30 = float(sc_s[change[int(v30[-1])]]) if len(v30) else 1e9
    pred30 = scores_2d >= thr30
    dmg_r30 = round(100.0 * float((pred30 & (Y_dmg > 0.5)).sum() / Y_dmg.sum()), 2)
    deb_r30 = round(100.0 * float((pred30 & (Y_deb > 0.5)).sum() / Y_deb.sum()), 2)
    return {
        "roc": round(roc, 2), "pr": round(pr, 2),
        "r10": r10, "r30": r30, "r60": r60,
        "dmg_r30": dmg_r30, "deb_r30": deb_r30,
        "def_hit30": dh30, "def_hit30_pct": round(100.0 * dh30 / len(def_brds), 2),
        "nrm_fa30": na30,
    }

class LinearAttentionBlock(nn.Module):
    def __init__(self, dim=768, num_heads=8, mlp_ratio=2.0, drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, dim))

    def forward(self, x):
        B, L, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        # Keep ONLY the linear-attention associative product & division in FP32 to prevent FP16 overflow!
        with torch.amp.autocast("cuda", enabled=False):
            q = F.elu(qkv[0].float()) + 1.0
            k = (F.elu(qkv[1].float()) + 1.0) / float(L)
            v = qkv[2].float()
            kv = torch.matmul(k.transpose(-2, -1), v)
            z = 1.0 / (torch.matmul(q, k.sum(dim=2, keepdim=True).transpose(-2, -1)) + 1e-6)
            out = (torch.matmul(q, kv) * z).transpose(1, 2).reshape(B, L, C)
        x = x + self.proj(out.to(x.dtype))
        x = x + self.mlp(self.norm2(x))
        return x

class DinomalyHead(nn.Module):
    def __init__(self, dim=768, depth=4, num_slots=0, drop=0.25):
        super().__init__()
        self.slot_emb = nn.Embedding(num_slots, dim) if num_slots > 0 else None
        self.bottleneck = nn.Sequential(
            nn.Dropout(drop), nn.Linear(dim, dim), nn.GELU(),
            nn.Dropout(drop), nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([LinearAttentionBlock(dim=dim, num_heads=8, mlp_ratio=2.0, drop=0.1) for _ in range(depth)])
        self.proj_high = nn.Linear(dim, dim)
        self.proj_low  = nn.Linear(dim, dim)

    def forward(self, f_fused, slot_ids=None):
        x = f_fused
        if self.slot_emb is not None and slot_ids is not None:
            x = x + self.slot_emb(slot_ids).unsqueeze(1)
        x = self.bottleneck(x)
        mid = len(self.blocks) // 2
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == mid - 1:
                x_mid = x
        return self.proj_high(x_mid), self.proj_low(x)

def dinomaly_loose_loss(pred_hi, pred_lo, tgt_hi, tgt_lo, hard_p=0.15):
    d_hi = 1.0 - F.cosine_similarity(pred_hi.float(), tgt_hi.float(), dim=-1)
    d_lo = 1.0 - F.cosine_similarity(pred_lo.float(), tgt_lo.float(), dim=-1)
    d = 0.5 * (d_hi + d_lo)
    k = max(1, int(d.shape[1] * hard_p))
    return 0.5 * d.mean() + 0.5 * torch.topk(d, k=k, dim=1).values.mean()

# ==============================================================================
# PART 9A: DINOMALY ON LOT-II (5-FOLD BOARD-GROUPED UNSUPERVISED)
# ==============================================================================
print("[1/3] Extracting frozen DINOv2-B-Reg4 (blocks 2..9) for Lot-II Dinomaly...", flush=True)
Q_flat = Q_rgb.reshape(N * R, 3, 224, 420)
db = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).half().eval()

L_tok = 16 * 30
E_low  = torch.empty((N * R, L_tok, 768), dtype=torch.float16, device="cpu")
E_high = torch.empty((N * R, L_tok, 768), dtype=torch.float16, device="cpu")
with torch.no_grad():
    for s in range(0, N * R, 32):
        e = min(N * R, s + 32)
        x = ((torch.from_numpy(Q_flat[s:e]).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        fs = db.forward_intermediates(x, indices=[2, 3, 4, 5, 6, 7, 8, 9], intermediates_only=True)
        lo = sum(F.normalize(f.float().flatten(2).transpose(1, 2), dim=-1) for f in fs[:4]) / 4.0
        hi = sum(F.normalize(f.float().flatten(2).transpose(1, 2), dim=-1) for f in fs[4:]) / 4.0
        E_low[s:e]  = F.normalize(lo, dim=-1).half().cpu()
        E_high[s:e] = F.normalize(hi, dim=-1).half().cpu()
db.cpu(); torch.cuda.empty_cache()
print(f"  Extracted Lot-II DINOv2-B groups in {time.time()-t0:.1f}s", flush=True)

results = {}
slot_all = np.tile(np.arange(R), N)
B_flat = np.repeat(valid_bnums, R)
Ya_f = Y_any.reshape(-1)

def run_dinomaly_lot2(use_slot_emb=False, epochs=12, bs=32):
    tag = "dinomaly_lot2_slotcond" if use_slot_emb else "dinomaly_lot2_unified"
    oof_map = np.zeros((N, R, 16, 30), dtype=np.float32)
    t_s = time.time()
    for fold in range(5):
        tf = time.time()
        va_idx = np.where((B_flat % 5) == fold)[0]
        tr_idx = np.where(((B_flat % 5) != fold) & (Ya_f < 0.5))[0]
        model = DinomalyHead(dim=768, depth=4, num_slots=(R if use_slot_emb else 0), drop=0.25).to(device)
        ckpt_p = os.path.join(WT_DIR, f"{tag}_fold{fold}.pt")
        if os.path.exists(ckpt_p):
            model.load_state_dict({k: v.float() for k, v in torch.load(ckpt_p, map_location=device, weights_only=True).items()})
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            scaler = torch.amp.GradScaler("cuda")
            model.train()
            for ep in range(epochs):
                perm = tr_idx[np.random.permutation(len(tr_idx))]
                for s in range(0, len(perm), bs):
                    bi = perm[s:s+bs]
                    lo = E_low[bi].to(device, non_blocking=True)
                    hi = E_high[bi].to(device, non_blocking=True)
                    fu = F.normalize(0.5 * (lo.float() + hi.float()), dim=-1)
                    sl = torch.from_numpy(slot_all[bi]).to(device).long() if use_slot_emb else None
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        p_hi, p_lo = model(fu, sl)
                        loss = dinomaly_loose_loss(p_hi, p_lo, hi, lo, hard_p=0.15)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()
            torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, ckpt_p)
        model.eval()
        with torch.no_grad():
            for s in range(0, len(va_idx), bs):
                bi = va_idx[s:s+bs]
                lo = E_low[bi].to(device)
                hi = E_high[bi].to(device)
                fu = F.normalize(0.5 * (lo.float() + hi.float()), dim=-1)
                sl = torch.from_numpy(slot_all[bi]).to(device).long() if use_slot_emb else None
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p_hi, p_lo = model(fu, sl)
                d = 0.5 * ((1.0 - F.cosine_similarity(p_hi.float(), hi.float(), dim=-1)) + (1.0 - F.cosine_similarity(p_lo.float(), lo.float(), dim=-1)))
                d_2d = d.reshape(-1, 16, 30).cpu().numpy()
                for k_i, flat_i in enumerate(bi):
                    oof_map[flat_i // R, flat_i % R] = d_2d[k_i]
        print(f"    {tag} fold {fold} done in {time.time()-tf:.1f}s", flush=True)
        del model; torch.cuda.empty_cache()
    sub = oof_map[:, :, 1:-1, 1:-1].reshape(N, R, -1)
    sc_top3 = np.sort(sub, axis=2)[:, :, -3:].mean(axis=2)
    sc_top1pct = np.sort(sub, axis=2)[:, :, -4:].mean(axis=2)
    ev3 = strict_eval(sc_top3)
    ev1 = strict_eval(sc_top1pct)
    print(f"  >>> {tag:22s} ({time.time()-t_s:.1f}s) | top3: ROC={ev3['roc']} PR={ev3['pr']} R@10/30/60={ev3['r10']}/{ev3['r30']}/{ev3['r60']} Brd={ev3['def_hit30']}/144(FA={ev3['nrm_fa30']}/35)", flush=True)
    return {"top3": ev3, "top1pct": ev1}

results["LotII_Dinomaly_Unified"]  = run_dinomaly_lot2(use_slot_emb=False, epochs=12, bs=32)
results["LotII_Dinomaly_SlotCond"] = run_dinomaly_lot2(use_slot_emb=True,  epochs=12, bs=32)
del E_low, E_high; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# PART 9B: DINOMALY ON PUBLIC VisA (pcb1-pcb4, official 1cls.csv)
# ==============================================================================
print("\n[2/3] Running Dinomaly (CVPR 2025) on public VisA pcb1-pcb4...", flush=True)
db.to(device)
VISA_DIR = r"D:\pcba_b4_inference_20261123\datasets\VisA_pcb"
CSV_PATH = os.path.join(VISA_DIR, "split_csv", "1cls.csv")
PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]
splits = {p: {"train": [], "test_imgs": [], "test_y": []} for p in PCBS}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        obj = row["object"]
        if obj not in splits: continue
        fp = os.path.join(VISA_DIR, row["image"].replace("/", os.sep))
        if row["split"] == "train":
            splits[obj]["train"].append(fp)
        else:
            splits[obj]["test_imgs"].append(fp)
            splits[obj]["test_y"].append(0 if row["label"] == "normal" else 1)

@torch.no_grad()
def extract_visa_dinob(paths, bs=24):
    L_v = 24 * 24
    lo_all = torch.empty((len(paths), L_v, 768), dtype=torch.float16, device="cpu")
    hi_all = torch.empty((len(paths), L_v, 768), dtype=torch.float16, device="cpu")
    for s in range(0, len(paths), bs):
        batch = []
        for p in paths[s:s+bs]:
            im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            im = cv2.cvtColor(cv2.resize(im, (336, 336), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            batch.append(im.transpose(2, 0, 1))
        x = ((torch.from_numpy(np.stack(batch, 0)).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        fs = db.forward_intermediates(x, indices=[2, 3, 4, 5, 6, 7, 8, 9], intermediates_only=True)
        lo = sum(F.normalize(f.float().flatten(2).transpose(1, 2), dim=-1) for f in fs[:4]) / 4.0
        hi = sum(F.normalize(f.float().flatten(2).transpose(1, 2), dim=-1) for f in fs[4:]) / 4.0
        lo_all[s:s+len(batch)] = F.normalize(lo, dim=-1).half().cpu()
        hi_all[s:s+len(batch)] = F.normalize(hi, dim=-1).half().cpu()
    return lo_all, hi_all

visa_tr, visa_te = {}, {}
for p in PCBS:
    visa_tr[p] = extract_visa_dinob(splits[p]["train"])
    visa_te[p] = extract_visa_dinob(splits[p]["test_imgs"])
del db; torch.cuda.empty_cache(); gc.collect()
print(f"  Extracted VisA DINOv2-B groups ({time.time()-t0:.1f}s)", flush=True)

def eval_visa_scores(y, sc):
    roc = 100.0 * float(roc_auc_score(y, sc))
    ap  = 100.0 * float(average_precision_score(y, sc))
    p_arr, r_arr, _ = precision_recall_curve(y, sc)
    f1 = 100.0 * float(np.max(2 * p_arr * r_arr / np.maximum(p_arr + r_arr, 1e-8)))
    return {"roc": round(roc, 2), "ap": round(ap, 2), "f1_max": round(f1, 2)}

def train_eval_dinomaly_visa(tr_lo, tr_hi, te_dict, save_name, epochs=12, bs=32):
    tv = time.time()
    model = DinomalyHead(dim=768, depth=4, num_slots=0, drop=0.25).to(device)
    ckpt_p = os.path.join(WT_DIR, f"{save_name}.pt")
    if os.path.exists(ckpt_p):
        model.load_state_dict({k: v.float() for k, v in torch.load(ckpt_p, map_location=device, weights_only=True).items()})
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda")
        M_tr = tr_lo.shape[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(M_tr)
            for s in range(0, M_tr, bs):
                bi = perm[s:s+bs]
                lo = tr_lo[bi].to(device); hi = tr_hi[bi].to(device)
                fu = F.normalize(0.5 * (lo.float() + hi.float()), dim=-1)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p_hi, p_lo = model(fu)
                    loss = dinomaly_loose_loss(p_hi, p_lo, hi, lo, hard_p=0.15)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            sched.step()
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, ckpt_p)
    model.eval()
    out = {}
    with torch.no_grad():
        for p, (lo_t, hi_t, y_t) in te_dict.items():
            scs = []
            for s in range(0, lo_t.shape[0], bs):
                lo = lo_t[s:s+bs].to(device); hi = hi_t[s:s+bs].to(device)
                fu = F.normalize(0.5 * (lo.float() + hi.float()), dim=-1)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p_hi, p_lo = model(fu)
                d = 0.5 * ((1.0 - F.cosine_similarity(p_hi.float(), hi.float(), dim=-1)) + (1.0 - F.cosine_similarity(p_lo.float(), lo.float(), dim=-1)))
                d2 = d.reshape(-1, 24, 24)[:, 1:-1, 1:-1].reshape(len(lo), -1)
                scs.append(torch.topk(d2, k=5, dim=1).values.mean(dim=1).cpu().numpy())
            sc = np.concatenate(scs)
            out[p] = eval_visa_scores(np.array(y_t), sc)
    print(f"    {save_name} done in {time.time()-tv:.1f}s", flush=True)
    del model; torch.cuda.empty_cache()
    return out

all_lo = torch.cat([visa_tr[p][0] for p in PCBS], dim=0)
all_hi = torch.cat([visa_tr[p][1] for p in PCBS], dim=0)
te_all = {p: (visa_te[p][0], visa_te[p][1], splits[p]["test_y"]) for p in PCBS}
visa_uni = train_eval_dinomaly_visa(all_lo, all_hi, te_all, "dinomaly_visa_unified_4pcb", epochs=12, bs=32)
visa_uni_mean = {
    "roc_mean": round(float(np.mean([visa_uni[p]["roc"] for p in PCBS])), 2),
    "ap_mean":  round(float(np.mean([visa_uni[p]["ap"]  for p in PCBS])), 2),
    "f1_mean":  round(float(np.mean([visa_uni[p]["f1_max"] for p in PCBS])), 2),
    "per_pcb":  visa_uni,
}
print(f"  >>> VisA Dinomaly (Unified 4-PCB) | mean ROC={visa_uni_mean['roc_mean']} AP={visa_uni_mean['ap_mean']} F1={visa_uni_mean['f1_mean']} | {visa_uni}", flush=True)

visa_per = {}
for p in PCBS:
    visa_per[p] = train_eval_dinomaly_visa(visa_tr[p][0], visa_tr[p][1], {p: te_all[p]}, f"dinomaly_visa_{p}", epochs=12, bs=32)[p]
visa_per_mean = {
    "roc_mean": round(float(np.mean([visa_per[p]["roc"] for p in PCBS])), 2),
    "ap_mean":  round(float(np.mean([visa_per[p]["ap"]  for p in PCBS])), 2),
    "f1_mean":  round(float(np.mean([visa_per[p]["f1_max"] for p in PCBS])), 2),
    "per_pcb":  visa_per,
}
print(f"  >>> VisA Dinomaly (Per-PCB 1-cls) | mean ROC={visa_per_mean['roc_mean']} AP={visa_per_mean['ap_mean']} F1={visa_per_mean['f1_mean']} | {visa_per}", flush=True)
results["VisA_Dinomaly_Unified"] = visa_uni_mean
results["VisA_Dinomaly_PerPCB"]  = visa_per_mean
del visa_tr, visa_te, all_lo, all_hi; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# PART 9C: SIMPLENET (UNSUP) & SUPERSIMPLENET-STYLE (SUP) ON LOT-II + TIMING
# ==============================================================================
print("\n[3/3] Running SimpleNet (Unsup) & SuperSimpleNet-style (Sup) on Lot-II (WRN50-2 28x53)...", flush=True)
wrn = timm.create_model("wide_resnet50_2", pretrained=True, features_only=True, out_indices=(2, 3)).to(device).half().eval()
F_wrn = torch.empty((N * R, 1536, 28, 53), dtype=torch.float16, device="cpu")
with torch.no_grad():
    for s in range(0, N * R, 32):
        e = min(N * R, s + 32)
        x = ((torch.from_numpy(Q_flat[s:e]).to(device).float() / 255.0 - IM_MEAN) / IM_STD).half()
        f2, f3 = wrn(x)
        f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([F.normalize(f2.float(), dim=1), F.normalize(f3u.float(), dim=1)], dim=1)
        F_wrn[s:e] = cat.half().cpu()

class SuperSimpleNetHead(nn.Module):
    def __init__(self, in_ch=1536, mid_ch=512):
        super().__init__()
        self.adaptor = nn.Sequential(nn.Conv2d(in_ch, mid_ch, 1), nn.BatchNorm2d(mid_ch), nn.GELU())
        self.seg_head = nn.Sequential(
            nn.Conv2d(mid_ch, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 1, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(mid_ch + 2, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1)
        )

    def forward(self, f, add_noise_prob=0.0, noise_std=0.08):
        z = self.adaptor(f)
        if add_noise_prob > 0.0 and self.training:
            B, C, H, W = z.shape
            mask = torch.zeros((B, 1, H, W), device=z.device, dtype=z.dtype)
            has_anom = (torch.rand(B, device=z.device) < add_noise_prob)
            for b in torch.where(has_anom)[0].tolist():
                rh = np.random.randint(2, 7); rw = np.random.randint(2, 9)
                y0 = np.random.randint(1, H - rh - 1); x0 = np.random.randint(1, W - rw - 1)
                mask[b, 0, y0:y0+rh, x0:x0+rw] = 1.0
            z = z + mask * (torch.randn_like(z) * noise_std)
        else:
            mask = None
        seg = self.seg_head(z)
        gap = z.mean(dim=(2, 3))
        s_max = seg[:, :, 1:-1, 1:-1].amax(dim=(2, 3))
        s_mean = seg[:, :, 1:-1, 1:-1].mean(dim=(2, 3))
        logit = self.cls_head(torch.cat([gap, s_max, s_mean], dim=1)).squeeze(1)
        return logit, seg, mask

def run_simplenet_lot2(supervised=False, epochs=15, bs=32):
    tag = "supersimplenet_lot2_sup" if supervised else "simplenet_lot2_unsup"
    oof = np.zeros((N, R), dtype=np.float32)
    t_s = time.time()
    for fold in range(5):
        va_idx = np.where((B_flat % 5) == fold)[0]
        tr_idx = np.where((B_flat % 5) != fold)[0] if supervised else np.where(((B_flat % 5) != fold) & (Ya_f < 0.5))[0]
        net = SuperSimpleNetHead(1536, 512).to(device)
        ckpt_p = os.path.join(WT_DIR, f"{tag}_fold{fold}.pt")
        if os.path.exists(ckpt_p):
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ckpt_p, map_location=device, weights_only=True).items()})
        else:
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            scaler = torch.amp.GradScaler("cuda")
            net.train()
            for ep in range(epochs):
                perm = tr_idx[np.random.permutation(len(tr_idx))]
                for s in range(0, len(perm), bs):
                    bi = perm[s:s+bs]
                    f_b = F_wrn[bi].to(device)
                    y_b = torch.from_numpy(Ya_f[bi]).to(device).float()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        if not supervised:
                            logit, seg, mask = net(f_b, add_noise_prob=0.5, noise_std=0.10)
                            y_syn = (mask.amax(dim=(1, 2, 3)) > 0.5).float()
                            loss = F.binary_cross_entropy_with_logits(seg.float(), mask.float()) + 0.5 * F.binary_cross_entropy_with_logits(logit.float(), y_syn)
                        else:
                            norm_m = y_b < 0.5
                            logit, seg, _ = net(f_b, add_noise_prob=0.0)
                            pos_w = torch.tensor([4.0], device=device)
                            loss = F.binary_cross_entropy_with_logits(logit.float(), y_b, pos_weight=pos_w)
                            if norm_m.any():
                                l_syn, s_syn, m_syn = net(f_b[norm_m], add_noise_prob=0.5, noise_std=0.10)
                                y_syn = (m_syn.amax(dim=(1, 2, 3)) > 0.5).float()
                                loss = loss + 0.4 * (F.binary_cross_entropy_with_logits(s_syn.float(), m_syn.float()) + 0.5 * F.binary_cross_entropy_with_logits(l_syn.float(), y_syn))
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                sched.step()
            torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, ckpt_p)
        net.eval()
        with torch.no_grad():
            for s in range(0, len(va_idx), bs):
                bi = va_idx[s:s+bs]
                f_b = F_wrn[bi].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logit, seg, _ = net(f_b, add_noise_prob=0.0)
                if not supervised:
                    sp = torch.sigmoid(seg[:, 0, 1:-1, 1:-1].float()).reshape(len(bi), -1)
                    sc = torch.topk(sp, k=3, dim=1).values.mean(dim=1).cpu().numpy()
                else:
                    sc = torch.sigmoid(logit.float()).cpu().numpy()
                for k_i, flat_i in enumerate(bi):
                    oof[flat_i // R, flat_i % R] = sc[k_i]
        if fold == 0:
            x10 = torch.randn((10, 3, 224, 420), device=device, dtype=torch.float16)
            for _ in range(5):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    f2, f3 = wrn(x10)
                    f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
                    cat = torch.cat([F.normalize(f2.float(), dim=1), F.normalize(f3u.float(), dim=1)], dim=1).half()
                    _ = net(cat)
            torch.cuda.synchronize()
            ts_lat = time.time()
            for _ in range(20):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    f2, f3 = wrn(x10)
                    f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
                    cat = torch.cat([F.normalize(f2.float(), dim=1), F.normalize(f3u.float(), dim=1)], dim=1).half()
                    _ = net(cat)
            torch.cuda.synchronize()
            lat_ms = round(1000.0 * (time.time() - ts_lat) / 20.0, 1)
        del net; torch.cuda.empty_cache()
    ev = strict_eval(oof)
    ev["gpu_ms_per_board_10cn"] = lat_ms
    print(f"  >>> {tag:24s} ({time.time()-t_s:.1f}s, {lat_ms}ms/brd) | ROC={ev['roc']} PR={ev['pr']} R@10/30/60={ev['r10']}/{ev['r30']}/{ev['r60']} Brd={ev['def_hit30']}/144(FA={ev['nrm_fa30']}/35)", flush=True)
    return ev

results["LotII_SimpleNet_Unsup"]      = run_simplenet_lot2(supervised=False, epochs=15, bs=32)
results["LotII_SuperSimpleNet_Sup"]   = run_simplenet_lot2(supervised=True,  epochs=15, bs=32)

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nSaved {OUT_JSON} & weights in {WT_DIR} ({time.time()-t0:.1f}s total)!", flush=True)
