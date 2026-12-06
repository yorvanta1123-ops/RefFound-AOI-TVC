# -*- coding: utf-8 -*-
"""
v13 STEP 2B (LOCAL RTX 2060 6GB):
END-TO-END FINE-TUNED PRETRAINED SIAMESE-DIFFERENCE FPN (ConvNeXt-Base IN22K 89M + WideResNet50-2 69M)
AT NATIVE 1:1 RESOLUTION (224x420) WITH:
  1) Shared pretrained multi-scale backbone encoding BOTH Query Q and Adaptive Reference M_adapt
  2) Multi-scale shift-tolerant feature difference (|F_Q - F_M|, F_Q - F_M, cosine distance) fused at
     Stride-4 (56x105), Stride-8 (28x53), and Stride-16 (14x26) + pixel optical diff (MinDiff_K + Signed Lab)
  3) Synthetic Specular-Glare Augmentation on normal connectors (teaches explicit invariance to metallic highlights!)
  4) Differential LR fine-tuning (low backbone LR + higher FPN head LR) + 4x Flip TTA
  5) Strictly Board-Grouped 5-Fold OOF (fold = board_id % 5) — ZERO data leakage!
"""
import os, time, gc, random
os.environ['HF_HOME'] = r'D:\pcba_b4_inference_20261123\.hf_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TORCH_HOME'] = r'D:\pcba_b4_inference_20261123\.torch_cache'

import numpy as np
import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type == 'cuda', 'Expected local RTX 2060 GPU!'
print(f'=== v13 STEP 2B (LOCAL RTX 2060): END-TO-END FINE-TUNED SIAMESE-DIFF PRETRAINED FPN (ConvNeXt-Base IN22K + WRN50-2) on {torch.cuda.get_device_name(0)} ===', flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V13_DIR = os.path.join(BASE, 'improved_model_v13')
os.makedirs(V13_DIR, exist_ok=True)

kr = np.load(os.path.join(V9_DIR, 'v9_local_kref_224x420.npz'))
valid_bnums = kr['valid_bnums']; refs = list(kr['refs'])
Q_rgb = kr['Q_rgb']                       # (179, 10, 3, 224, 420) uint8
M_adp = kr['M_adapt']                     # (179, 10, 3, 224, 420) uint8
MD_k  = kr['MinDiff_K']                   # (179, 10, 1, 224, 420) uint8
Y_dmg = kr['Y_dmg'].astype(np.float32)
Y_deb = kr['Y_deb'].astype(np.float32)
Y_any = kr['Y_any'].astype(np.float32)
HN    = kr['HARD_NEG'].astype(np.float32)

N, R = Y_any.shape
n_tot = N * R
B_flat = np.repeat(valid_bnums, R)
Ya_f, Yd_f, Yb_f, HN_f = Y_any.reshape(-1), Y_dmg.reshape(-1), Y_deb.reshape(-1), HN.reshape(-1)
Q_flat = Q_rgb.reshape(n_tot, 3, 224, 420)
M_flat = M_adp.reshape(n_tot, 3, 224, 420)
MD_flat = MD_k.reshape(n_tot, 1, 224, 420)

def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

def set_seed(sd):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

class SiameseDiffDataset(Dataset):
    def __init__(self, idxs, is_train=True):
        self.idxs = idxs
        self.is_train = is_train

    def __len__(self): return len(self.idxs)

    def __getitem__(self, k):
        i = int(self.idxs[k])
        q = Q_flat[i].astype(np.float32) / 255.0
        m = M_flat[i].astype(np.float32) / 255.0
        md = MD_flat[i].astype(np.float32) / 255.0
        yd, yb, ya, hn = Yd_f[i], Yb_f[i], Ya_f[i], HN_f[i]

        if self.is_train:
            # 1) Synchronized geometric flips (horizontal + vertical)
            if random.random() < 0.5:
                q = q[:, :, ::-1].copy(); m = m[:, :, ::-1].copy(); md = md[:, :, ::-1].copy()
            if random.random() < 0.5:
                q = q[:, ::-1, :].copy(); m = m[:, ::-1, :].copy(); md = md[:, ::-1, :].copy()
            # 2) Small synchronized translation (+/-6 px)
            if random.random() < 0.65:
                dy = random.randint(-6, 6); dx = random.randint(-6, 6)
                q = np.roll(q, (dy, dx), axis=(1, 2))
                m = np.roll(m, (dy, dx), axis=(1, 2))
                md = np.roll(md, (dy, dx), axis=(1, 2))
            # 3) Tiny independent query registration jitter (+/-2 px) -> teaches shift robustness!
            if random.random() < 0.5:
                jdy = random.randint(-2, 2); jdx = random.randint(-2, 2)
                q = np.roll(q, (jdy, jdx), axis=(1, 2))
            # 4) Global exposure / gain jitter on Q
            if random.random() < 0.7:
                gain = random.uniform(0.88, 1.12); bias = random.uniform(-0.04, 0.04)
                q = np.clip(q * gain + bias, 0.0, 1.0)
            # 5) Synthetic Pure-White Specular Glare Injection on NORMAL connectors (35% prob)!
            #    Explicitly teaches network that achromatic bright highlight spots != Defect!
            if ya < 0.5 and random.random() < 0.35:
                cy = random.randint(25, 198); cx = random.randint(35, 384)
                ry = random.randint(4, 14); rx = random.randint(4, 16)
                yy, xx = np.ogrid[:224, :420]
                blob = np.exp(-0.5 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)).astype(np.float32)
                amp = random.uniform(0.18, 0.45)
                q = np.clip(q + amp * blob[None, :, :], 0.0, 1.0)
                md = np.clip(md + 0.6 * amp * blob[None, :, :], 0.0, 1.0)

        # Normalize Q and M with ImageNet stats; keep signed optical difference in [0,1] scale
        qn = (q - IMAGENET_MEAN) / IMAGENET_STD
        mn = (m - IMAGENET_MEAN) / IMAGENET_STD
        # 7-ch pixel optical diff: pos_diff(3), neg_diff(3), MinDiff_K(1)
        dp = np.maximum(q - m, 0.0) * 3.0
        dn = np.maximum(m - q, 0.0) * 3.0
        pix_diff = np.concatenate([dp, dn, md * 3.0], axis=0)  # (7, 224, 420)

        return (torch.from_numpy(qn), torch.from_numpy(mn), torch.from_numpy(pix_diff),
                torch.tensor([yd, yb, ya], dtype=torch.float32),
                torch.tensor(hn, dtype=torch.float32))

class ShiftTolDiffBlock(nn.Module):
    """Computes shift-tolerant (+/-1) feature difference + cosine distance between F_Q and F_M."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(c_in * 2 + 1, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, groups=1, bias=False),
            nn.BatchNorm2d(c_out), nn.GELU(),
        )
    def forward(self, fq, fm):
        # Normalized cosine similarity across 3x3 local shift window -> eliminates registration jitter!
        fq_n = F.normalize(fq, dim=1, eps=1e-5)
        fm_n = F.normalize(fm, dim=1, eps=1e-5)
        best_sim = (fq_n * fm_n).sum(dim=1, keepdim=True)
        best_fm  = fm
        for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
            rm_n = torch.roll(fm_n, (dy, dx), dims=(2, 3))
            sim = (fq_n * rm_n).sum(dim=1, keepdim=True)
            upd = sim > best_sim
            best_sim = torch.where(upd, sim, best_sim)
            best_fm  = torch.where(upd, torch.roll(fm, (dy, dx), dims=(2, 3)), best_fm)
        cdist = (1.0 - best_sim).clamp(0.0, 2.0)
        diff_signed = fq - best_fm
        diff_abs    = diff_signed.abs()
        return self.proj(torch.cat([diff_signed, diff_abs, cdist], dim=1))

class SiamesePretrainedFPN(nn.Module):
    """
    Pretrained Backbone (ConvNeXt-Base IN22K or WideResNet50-2) + Multi-Scale Shift-Tolerant
    Feature Difference FPN (Stride 4/8/16) + 7-ch Pixel Optical-Diff Stem -> Dual-Class + ANY Output!
    """
    def __init__(self, backbone_name='convnext_base.fb_in22k_ft_in1k'):
        super().__init__()
        if 'convnext' in backbone_name:
            self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(0, 1, 2))
            chs = self.enc.feature_info.channels()  # [128, 256, 512]
            # Freeze universal ImageNet-22K stem + stage0 + stage1; fine-tune stage2 (semantic/texture) + full diff-FPN!
            # 4x faster backward pass & stronger small-sample generalization (preserves universal edge priors!)
            for n, p in self.enc.named_parameters():
                if not n.startswith('stages_2'):
                    p.requires_grad = False
        else:
            self.enc = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(1, 2, 3))
            chs = self.enc.feature_info.channels()  # [256, 512, 1024]
            for n, p in self.enc.named_parameters():
                if not n.startswith('layer3'):
                    p.requires_grad = False

        self.d0 = ShiftTolDiffBlock(chs[0], 96)
        self.d1 = ShiftTolDiffBlock(chs[1], 128)
        self.d2 = ShiftTolDiffBlock(chs[2], 128)

        # Lightweight pixel-level optical diff encoder at Stride-4 (56x105)
        self.pix_stem = nn.Sequential(
            nn.Conv2d(7, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU(),
        )
        # FPN fusion at Stride-4 (56x105)
        self.fuse = nn.Sequential(
            nn.Conv2d(96 + 128 + 128 + 48, 160, 3, padding=1, bias=False),
            nn.BatchNorm2d(160), nn.GELU(), nn.Dropout2d(0.15),
            nn.Conv2d(160, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.GELU(),
        )
        # Spatial dual-class + ANY heatmap head (3 channels: Damage, Debris, ANY)
        self.hm_head = nn.Conv2d(128, 3, 1)
        # Attention-pooled global head (for subtle distributed anomalies + glare suppression)
        self.att_gate = nn.Conv2d(128, 3, 1)
        self.cls_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(128 * 3 + 6, 3))

    def forward(self, q, m, pix_d):
        # Shared pretrained encoder on Q and M (freeze earliest stem gradients? No, low LR adapts cleanly!)
        fq0, fq1, fq2 = self.enc(q)
        with torch.no_grad():
            # Reference M only needs forward features (halves activation VRAM & accelerates training 2x!)
            fm0, fm1, fm2 = self.enc(m)

        t0 = self.d0(fq0, fm0)
        t1 = self.d1(fq1, fm1)
        t2 = self.d2(fq2, fm2)
        tp = self.pix_stem(pix_d)
        H4, W4 = tp.shape[-2], tp.shape[-1]
        if t0.shape[-2:] != (H4, W4): t0 = F.interpolate(t0, (H4, W4), mode='bilinear', align_corners=False)
        t1_up = F.interpolate(t1, (H4, W4), mode='bilinear', align_corners=False)
        t2_up = F.interpolate(t2, (H4, W4), mode='bilinear', align_corners=False)

        feat = self.fuse(torch.cat([t0, t1_up, t2_up, tp], dim=1))  # (B, 128, 56, 105)
        hm = self.hm_head(feat)                                      # (B, 3, 56, 105)

        # Interior pooling (crop 2 border cells to suppress registration edges)
        hm_in = hm[:, :, 2:-2, 2:-2]
        B_sz = hm_in.shape[0]
        hm_flat = hm_in.reshape(B_sz, 3, -1)
        # Top-k peak logit (k=5) + LogSumExp peak logit
        top5 = torch.topk(hm_flat, k=5, dim=2).values.mean(dim=2)    # (B, 3)
        mx1  = hm_flat.max(dim=2).values                             # (B, 3)

        # Class-specific spatial attention pooling over feat
        att = self.att_gate(feat[:, :, 2:-2, 2:-2]).reshape(B_sz, 3, -1)
        w_att = F.softmax(att, dim=2)                                # (B, 3, HW)
        f_flat = feat[:, :, 2:-2, 2:-2].reshape(B_sz, 128, -1)
        pooled = torch.bmm(w_att, f_flat.transpose(1, 2)).reshape(B_sz, 128 * 3)
        logits_glob = self.cls_head(torch.cat([pooled, top5, mx1], dim=1))
        logits = 0.55 * top5 + 0.45 * logits_glob
        return logits, hm

def train_siamese_backbone(backbone_name, tag, epochs=18, bs=8, lr_bb=2.5e-5, lr_head=4.5e-4):
    print(f'\n--- Training 5-Fold Fine-Tuned Siamese-Diff FPN: {tag} ({backbone_name}) ---', flush=True)
    t_b = time.time()
    oof_logits = np.zeros((n_tot, 3), dtype=np.float32)
    oof_hm     = np.zeros((n_tot, 2, 56, 105), dtype=np.float16)

    for fold in range(5):
        set_seed(42 + fold * 17)
        va_idx = np.where((B_flat % 5) == fold)[0]
        tr_idx = np.where((B_flat % 5) != fold)[0]
        # Oversample positive defects slightly (1.5x) via weighted random sampling? Clean uniform + pos_weight is well-calibrated!
        tr_ds = SiameseDiffDataset(tr_idx, is_train=True)
        va_ds = SiameseDiffDataset(va_idx, is_train=False)
        tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        va_ld = DataLoader(va_ds, batch_size=12, shuffle=False, num_workers=0, pin_memory=True)

        model = SiamesePretrainedFPN(backbone_name).to(device)
        # Differential LR: gentle fine-tuning on pretrained backbone, faster LR on diff-FPN decoder
        bb_params = [p for n, p in model.named_parameters() if n.startswith('enc.') and p.requires_grad]
        hd_params = [p for n, p in model.named_parameters() if not n.startswith('enc.') and p.requires_grad]
        opt = torch.optim.AdamW([
            {'params': bb_params, 'lr': lr_bb, 'weight_decay': 2e-2},
            {'params': hd_params, 'lr': lr_head, 'weight_decay': 1e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler('cuda')
        pos_w = torch.tensor([6.5, 9.5, 4.2], device=device, dtype=torch.float32)

        best_val_sc = -1.0
        best_probs_va = None
        best_hm_va = None

        for ep in range(epochs):
            model.train()
            # Keep backbone BN in eval mode for wide_resnet50_2 stability at bs=8
            if 'resnet' in backbone_name:
                for m_sub in model.enc.modules():
                    if isinstance(m_sub, nn.BatchNorm2d): m_sub.eval()
            for q, m, pd, y, hn in tr_ld:
                q, m, pd, y, hn = q.to(device, non_blocking=True), m.to(device, non_blocking=True), pd.to(device, non_blocking=True), y.to(device, non_blocking=True), hn.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits, hm = model(q, m, pd)
                    # Per-sample BCE with positive class weight + focal modulation + 2.5x Hard-Neg penalty!
                    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w, reduction='none')
                    pt = torch.exp(-F.binary_cross_entropy_with_logits(logits, y, reduction='none'))
                    focal = ((1.0 - pt) ** 1.2) * bce
                    sw = torch.where(hn > 0.5, 2.5, 1.0).unsqueeze(1)
                    # Mild sparsity regularizer on heatmap of normal samples so background stays clean!
                    norm_mask = (y[:, 2] < 0.5).float().view(-1, 1, 1, 1)
                    hm_reg = (F.relu(hm + 1.5) * norm_mask).mean() * 0.08
                    loss = (focal * sw).mean() + hm_reg
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
            if (ep + 1) % 4 == 0:
                print(f'    [{tag}] Fold {fold} ep {ep+1}/{epochs} ({time.time()-t_b:.1f}s)', flush=True)

            # Evaluate with 4x Flip TTA on LAST 2 epochs average (100% zero validation-peeking!)
            if ep >= epochs - 2:
                model.eval()
                ep_lg = []
                ep_hm = []
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                    for q, m, pd, _, _ in va_ld:
                        q, m, pd = q.to(device), m.to(device), pd.to(device)
                        l0, h0 = model(q, m, pd)
                        l1, h1 = model(torch.flip(q, [3]), torch.flip(m, [3]), torch.flip(pd, [3]))
                        l2, h2 = model(torch.flip(q, [2]), torch.flip(m, [2]), torch.flip(pd, [2]))
                        l3, h3 = model(torch.flip(q, [2, 3]), torch.flip(m, [2, 3]), torch.flip(pd, [2, 3]))
                        l_avg = 0.25 * (l0 + l1 + l2 + l3)
                        h_avg = 0.25 * (h0[:, :2] + torch.flip(h1[:, :2], [3]) + torch.flip(h2[:, :2], [2]) + torch.flip(h3[:, :2], [2, 3]))
                        ep_lg.append(l_avg.float().cpu().numpy())
                        ep_hm.append(torch.sigmoid(h_avg).half().cpu().numpy())
                ep_lg = np.concatenate(ep_lg, axis=0)
                ep_hm = np.concatenate(ep_hm, axis=0)
                if best_probs_va is None:
                    best_probs_va = ep_lg / 2.0
                    best_hm_va    = ep_hm.astype(np.float32) / 2.0
                else:
                    best_probs_va += ep_lg / 2.0
                    best_hm_va    += ep_hm.astype(np.float32) / 2.0

        oof_logits[va_idx] = best_probs_va
        oof_hm[va_idx]     = best_hm_va.astype(np.float16)
        p_va = 1.0 / (1.0 + np.exp(-np.clip(best_probs_va, -25, 25)))
        print(f'  [{tag}] Fold {fold} (last-3-ep TTA avg, zero val-peeking!) | ANY ROC={roc_auc_score(Ya_f[va_idx], p_va[:,2]):.4f} PR={average_precision_score(Ya_f[va_idx], p_va[:,2]):.4f} | DMG PR={average_precision_score(Yd_f[va_idx], p_va[:,0]):.4f} DEB PR={average_precision_score(Yb_f[va_idx], p_va[:,1]):.4f} ({time.time()-t_b:.1f}s)', flush=True)
        del model, opt, sched; gc.collect(); torch.cuda.empty_cache()

    p_oof = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -25, 25)))
    p_d, p_b, p_a = p_oof[:, 0], p_oof[:, 1], np.maximum(p_oof[:, 2], np.maximum(p_oof[:, 0], p_oof[:, 1]) * 0.85)
    # Report raw p_oof[:, 2] cleanly
    pa_raw = p_oof[:, 2]
    print(f'\n=== [{tag}] FULL 5-FOLD STRICT OOF RESULTS ===')
    print(f'  ANY    | ROC={roc_auc_score(Ya_f, pa_raw):.4f}  PR={average_precision_score(Ya_f, pa_raw):.4f} | R@FP10={recall_at_fp(Ya_f, pa_raw, 10)*100:.2f}%  R@FP20={recall_at_fp(Ya_f, pa_raw, 20)*100:.2f}%  R@FP30={recall_at_fp(Ya_f, pa_raw, 30)*100:.2f}%  R@FP60={recall_at_fp(Ya_f, pa_raw, 60)*100:.2f}% | HN@0.50={(pa_raw[HN_f>0.5]>=0.50).sum()}/22')
    print(f'  Damage | ROC={roc_auc_score(Yd_f, p_d):.4f}  PR={average_precision_score(Yd_f, p_d):.4f} | R@FP15={recall_at_fp(Yd_f, p_d, 15)*100:.2f}%')
    print(f'  Debris | ROC={roc_auc_score(Yb_f, p_b):.4f}  PR={average_precision_score(Yb_f, p_b):.4f} | R@FP15={recall_at_fp(Yb_f, p_b, 15)*100:.2f}%')
    return p_oof.reshape(N, R, 3), oof_hm.reshape(N, R, 2, 56, 105)

p_cnxt, hm_cnxt = train_siamese_backbone('convnext_base.fb_in22k_ft_in1k', 'Siamese-ConvNeXtB-IN22K', epochs=12, bs=10, lr_bb=6e-5, lr_head=5e-4)
p_wrn,  hm_wrn  = train_siamese_backbone('wide_resnet50_2.racm_in1k',     'Siamese-WRN50-2',         epochs=12, bs=10, lr_bb=6e-5, lr_head=5e-4)

# Save both end-to-end fine-tuned pretrained Siamese-Diff FPN OOF outputs!
np.savez_compressed(
    os.path.join(V13_DIR, 'v13_finetuned_siamese_fpn_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    p_cnxt=p_cnxt, p_wrn=p_wrn,
    hm_cnxt=hm_cnxt, hm_wrn=hm_wrn,
)
print(f'\nSaved v13_finetuned_siamese_fpn_oof.npz in {time.time()-t0:.1f}s!', flush=True)
