import os, sys, json, math, time, random, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=== v6 STEP 3: 3 ORTHOGONAL DUAL-CLASS [Damage, Debris] SOTA FAMILIES (WideResNet50-2 PRNet + Dinomaly-ViT-B/14-Reg4 + RefFree-INP-CenterNet) on {torch.cuda.get_device_name(0)} ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V6_DIR = os.path.join(BASE, 'improved_model_v6')
CKPT_DIR = '/home/gongwl/.cache/torch/hub/checkpoints'

gd = np.load(os.path.join(V6_DIR, 'v6_gold_dataset.npz'))
valid_bnums = gd['valid_bnums']
refs = list(gd['refs'])
Y_dmg = gd['Y_dmg'].astype(np.float32)
Y_deb = gd['Y_deb'].astype(np.float32)
Y_any = gd['Y_any'].astype(np.float32)
HARD_NEG = gd['HARD_NEG'].astype(np.float32)
Q192 = gd['Q192']      # (1790, 3, 192, 384) uint8 RGB
M192 = gd['M192']
PR4  = gd['PRIOR4']    # (1790, 4, 24, 48)
POS_192 = gd['POS_192']

N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_flat = Y_dmg.reshape(-1)
Yb_flat = Y_deb.reshape(-1)
Ya_flat = Y_any.reshape(-1)
HN_flat = HARD_NEG.reshape(-1)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def roc_auc_np(y_true, y_score):
    order = np.argsort(-y_score); yt = y_true[order]
    return float(np.trapezoid(np.cumsum(yt)/max(1.0,yt.sum()), np.cumsum(1.0-yt)/max(1.0,(1-yt).sum())))
def pr_auc_np(y_true, y_score):
    order = np.argsort(-y_score); yt = y_true[order]
    tps = np.cumsum(yt); prec = tps / np.arange(1, len(yt)+1); rec = tps / max(1.0, yt.sum())
    return float(np.sum(prec * np.diff(np.concatenate([[0.0], rec]))))
def recall_at_fp(y_true, y_score, max_fp):
    order = np.argsort(-y_score); yt = y_true[order]
    fps = np.cumsum(1.0 - yt); tps = np.cumsum(yt)
    valid = np.where(fps <= max_fp)[0]
    return float(tps[valid[-1]] / max(1.0, yt.sum())) if len(valid) else 0.0

def dual_loss(logits2, smap2, y2, hn):
    yt = y2 * 0.94 + 0.02
    bce2 = F.binary_cross_entropy_with_logits(logits2, yt, reduction='none')
    w = torch.ones_like(bce2)
    w[hn > 0.5, :] = 2.2
    w[(y2[:, 1] > 0.5) & (y2[:, 0] < 0.5), 0] = 1.6  # Stop calling Debris -> Damage!
    w[(y2[:, 0] > 0.5) & (y2[:, 1] < 0.5), 1] = 1.4
    loss_cls = (bce2 * w).mean()
    clean_m = (y2[:, 0] < 0.5) & (y2[:, 1] < 0.5)
    loss_hnm = torch.tensor(0.0, device=logits2.device)
    if clean_m.any():
        top6 = smap2[clean_m].flatten(2).topk(6, dim=2).values
        loss_hnm = F.binary_cross_entropy_with_logits(top6, torch.zeros_like(top6))
    return loss_cls + 0.12 * loss_hnm

Yd_gpu = torch.from_numpy(Yd_flat).to(device)
Yb_gpu = torch.from_numpy(Yb_flat).to(device)
HN_gpu = torch.from_numpy(HN_flat).to(device)

# ==============================================================================
# PART A: WideResNet50-2 PRNet-v6-DualClass (69M Pretrained CVPR 2023 PRNet)
# ==============================================================================
print("\n--- PART A: WideResNet50-2 PRNet-v6-DualClass (69M) ---")
ta = time.time()

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None, width_per_group=128):
        super().__init__()
        width = int(planes * (width_per_group / 64.0))
        self.conv1 = nn.Conv2d(inplanes, width, 1, bias=False); self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride=stride, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, planes * 4, 1, bias=False); self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True); self.downsample = downsample
    def forward(self, x):
        ident = x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn3(self.conv3(self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))))) + ident)

class WideResNet50_2(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make(64, 3, 1); self.layer2 = self._make(128, 4, 2)
        self.layer3 = self._make(256, 6, 2); self.layer4 = self._make(512, 3, 2)
        self.fc = nn.Linear(2048, 1000)
    def _make(self, planes, blocks, stride):
        ds = nn.Sequential(nn.Conv2d(self.inplanes, planes*4, 1, stride=stride, bias=False), nn.BatchNorm2d(planes*4))
        layers = [Bottleneck(self.inplanes, planes, stride, ds)]
        self.inplanes = planes * 4
        for _ in range(1, blocks): layers.append(Bottleneck(self.inplanes, planes, 1, None))
        return nn.Sequential(*layers)
    def forward_pyr(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f1 = self.layer1(x); f2 = self.layer2(f1); f3 = self.layer3(f2)
        return f1, f2, f3

wrn = WideResNet50_2().to(device).eval()
wrn.load_state_dict(torch.load(os.path.join(CKPT_DIR, 'wide_resnet50_2-9ba9bcbe.pth'), map_location='cpu', weights_only=True), strict=True)

# Include explicit RGB Positive/Negative luminance cues downsampled to 24x48 alongside WRN50 PRNet features!
@torch.no_grad()
def extract_wrn_v6_view(flip_h=False, flip_v=False):
    # (1790, 775 + 6, 24, 48) fp16: adds [pos_ex_rgb(3), neg_def_rgb(3)] for Damage vs Debris optical separation!
    out = torch.empty((N * R, 781, 24, 48), dtype=torch.float16)
    for s in range(0, N * R, 64):
        e = min(N * R, s + 64)
        qb = torch.from_numpy(Q192[s:e]).to(device).float() / 255.0
        mb = torch.from_numpy(M192[s:e]).to(device).float() / 255.0
        pr = torch.from_numpy(PR4[s:e]).to(device)
        if flip_h: qb = torch.flip(qb, [3]); mb = torch.flip(mb, [3]); pr = torch.flip(pr, [3])
        if flip_v: qb = torch.flip(qb, [2]); mb = torch.flip(mb, [2]); pr = torch.flip(pr, [2])
        # Optical positive/negative brightness excess pooled to 24x48
        diff_pix = (qb - mb) * (255.0 / 42.0)
        pos_ex  = F.max_pool2d(torch.clamp(F.relu(diff_pix), 0, 4), 8)
        neg_def = F.max_pool2d(torch.clamp(F.relu(-diff_pix), 0, 4), 8)
        qn = (qb - IMAGENET_MEAN) / IMAGENET_STD; mn = (mb - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda'):
            f1q, f2q, f3q = wrn.forward_pyr(qn); f1r, f2r, f3r = wrn.forward_pyr(mn)
            f1qn, f1rn = F.normalize(f1q.float(), dim=1), F.normalize(f1r.float(), dim=1)
            f2qn, f2rn = F.normalize(f2q.float(), dim=1), F.normalize(f2r.float(), dim=1)
            f3qn, f3rn = F.normalize(f3q.float(), dim=1), F.normalize(f3r.float(), dim=1)
            d1 = F.max_pool2d(torch.abs(f1qn - f1rn), 2)
            c1 = F.max_pool2d(1.0 - (f1qn * f1rn).sum(1, keepdim=True), 2) * 4.0
            d2 = torch.abs(f2qn - f2rn).view(e-s, 256, 2, 24, 48).amax(2)
            c2 = (1.0 - (f2qn * f2rn).sum(1, keepdim=True)) * 4.0
            d3 = F.interpolate(torch.abs(f3qn - f3rn).view(e-s, 256, 4, 12, 24).amax(2), size=(24, 48), mode='bilinear', align_corners=False)
            c3 = F.interpolate((1.0 - (f3qn * f3rn).sum(1, keepdim=True)) * 4.0, size=(24, 48), mode='bilinear', align_corners=False)
            feat = torch.cat([d1, d2, d3, c1, c2, c3, pr, pos_ex, neg_def], dim=1)
        out[s:e] = feat.half().cpu()
    return out

V_WRN = [extract_wrn_v6_view(fh, fv).to(device) for fh, fv in [(False,False),(True,False),(False,True),(True,True)]]
del wrn; torch.cuda.empty_cache()

class CBAM(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Conv2d(ch, max(16, ch//r), 1), nn.SiLU(inplace=True), nn.Conv2d(max(16, ch//r), ch, 1))
        self.sp = nn.Conv2d(2, 1, 7, padding=3, bias=False)
    def forward(self, x):
        x = x * torch.sigmoid(self.fc(F.adaptive_avg_pool2d(x, 1) + F.adaptive_max_pool2d(x, 1)))
        return x * torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))

class PRNetV6DualDecoder(nn.Module):
    def __init__(self, in_ch=781, hid=160):
        super().__init__()
        self.drop_in = nn.Dropout2d(0.30)
        self.proj = nn.Sequential(nn.Conv2d(in_ch, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.SiLU(inplace=True))
        m = hid // 4
        self.b1 = nn.Sequential(nn.Conv2d(hid, m, 1, bias=False), nn.BatchNorm2d(m), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(hid, m, 3, padding=1, bias=False), nn.BatchNorm2d(m), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(hid, m, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(m), nn.SiLU(inplace=True))
        self.b4 = nn.Sequential(nn.Conv2d(hid, m, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(m), nn.SiLU(inplace=True))
        self.shared = nn.Sequential(nn.Conv2d(hid, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.SiLU(inplace=True), CBAM(hid))
        self.head_dmg = nn.Sequential(nn.Conv2d(hid, 80, 3, padding=1, bias=False), nn.BatchNorm2d(80), nn.SiLU(inplace=True), nn.Dropout2d(0.25), nn.Conv2d(80, 1, 1))
        self.head_deb = nn.Sequential(nn.Conv2d(hid, 80, 3, padding=1, bias=False), nn.BatchNorm2d(80), nn.SiLU(inplace=True), nn.Dropout2d(0.25), nn.Conv2d(80, 1, 1))
    def forward(self, x):
        h = self.proj(self.drop_in(x))
        h = self.shared(torch.cat([self.b1(h), self.b2(h), self.b3(h), self.b4(h)], dim=1) + h)
        sd = self.head_dmg(h).squeeze(1); sb = self.head_deb(h).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld = 0.55 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.10 * fd.topk(8, 1).values.mean(1)
        lb = 0.65 * fb.max(1).values + 0.35 * fb.topk(3, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

oof_wrn_p = np.zeros((N * R, 2), dtype=np.float32)
oof_wrn_m = np.zeros((N * R, 2, 24, 48), dtype=np.float32)
for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    tr_dmg = [int(i) for i in tr_idx if Yd_flat[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_flat[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_flat[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_flat[i] < 0.5]
    tr_t = torch.from_numpy(np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 3, dtype=np.int64)).to(device)
    va_t = torch.from_numpy(va_idx).long().to(device)

    random.seed(305 + fold); np.random.seed(305 + fold); torch.manual_seed(305 + fold)
    model = PRNetV6DualDecoder(in_ch=781, hid=160).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=2.5e-3)
    EPOCHS = 36; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda')

    for ep in range(EPOCHS):
        model.train()
        perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
        for s in range(0, perm.numel() - 64 + 1, 64):
            ids = perm[s:s+64]
            xb = V_WRN[random.randint(0, 3)][ids].float()
            xb = xb + torch.randn_like(xb) * 0.02
            if random.random() < 0.25: xb[:, -10:-6] = 0.0
            y2 = torch.stack([Yd_gpu[ids], Yb_gpu[ids]], dim=1)
            hn = HN_gpu[ids]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                l2, sm2 = model(xb)
                loss = dual_loss(l2, sm2, y2, hn)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0); scaler.step(opt); scaler.update()
        sched.step()
        d_ema = 0.85 if ep >= 8 else 0.5
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.data.mul_(d_ema).add_(pm.data, alpha=1.0 - d_ema)
            for be, bm in zip(ema.buffers(), model.buffers()): be.data.copy_(bm.data)

    ema.eval(); vp_l, vm_l = [], []
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for s in range(0, va_t.numel(), 64):
            ids = va_t[s:s+64]
            l0, m0 = ema(V_WRN[0][ids].float()); l1, m1 = ema(V_WRN[1][ids].float())
            l2, m2 = ema(V_WRN[2][ids].float()); l3, m3 = ema(V_WRN[3][ids].float())
            p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
            m = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
            vp_l.append(p.float().cpu().numpy()); vm_l.append(m.float().cpu().numpy())
    oof_wrn_p[va_idx] = np.concatenate(vp_l, 0); oof_wrn_m[va_idx] = np.concatenate(vm_l, 0)
    torch.save({'fold': fold, 'state_dict': ema.state_dict(), 'arch': 'PRNetV6DualDecoder'}, os.path.join(V6_DIR, f'wrn50_prnet_v6dual_fold{fold}.pt'))
    print(f"  [WRN50-v6] Fold {fold} ({time.time()-tf:.1f}s) | DMG ROC={roc_auc_np(Yd_flat[va_idx], oof_wrn_p[va_idx,0]):.4f} | DEB ROC={roc_auc_np(Yb_flat[va_idx], oof_wrn_p[va_idx,1]):.4f}")

p_wrn_any = 1.0 - (1.0 - oof_wrn_p[:,0]) * (1.0 - oof_wrn_p[:,1])
print(f"==> [WRN50-PRNet-v6] 5-FOLD OOF ({time.time()-ta:.1f}s): ANY ROC={roc_auc_np(Ya_flat, p_wrn_any):.4f} PR={pr_auc_np(Ya_flat, p_wrn_any):.4f} R@15={recall_at_fp(Ya_flat, p_wrn_any, 15):.3f} | DMG ROC={roc_auc_np(Yd_flat, oof_wrn_p[:,0]):.4f} PR={pr_auc_np(Yd_flat, oof_wrn_p[:,0]):.4f} | DEB ROC={roc_auc_np(Yb_flat, oof_wrn_p[:,1]):.4f} PR={pr_auc_np(Yb_flat, oof_wrn_p[:,1]):.4f}")
del V_WRN; torch.cuda.empty_cache()

# ==============================================================================
# PART B: Dinomaly-ViT-B/14-Reg4-v6-DualClass (86M CVPR 2025 Vision Transformer)
# ==============================================================================
print("\n--- PART B: Dinomaly-ViT-B/14-Reg4-v6-DualClass (86M) ---")
tb = time.time()
dino_repo = '/home/gongwl/.cache/torch/hub/facebookresearch_dinov2_main'
if dino_repo not in sys.path: sys.path.insert(0, dino_repo)
from dinov2.models.vision_transformer import vit_base
dinov2_b = vit_base(patch_size=14, img_size=518, init_values=1.0, block_chunks=0, num_register_tokens=4)
dinov2_b.load_state_dict(torch.load(os.path.join(CKPT_DIR, 'dinov2_vitb14_reg4_pretrain.pth'), map_location='cpu', weights_only=True), strict=True)
dinov2_b = dinov2_b.to(device).eval()

PR16 = F.interpolate(torch.from_numpy(PR4), size=(16, 30), mode='bilinear', align_corners=False).numpy()

@torch.no_grad()
def extract_dino_v6_view(flip_h=False, flip_v=False):
    out = torch.empty((N * R, 1548, 16, 30), dtype=torch.float16)  # 1542 + 6 optical pos/neg
    for s in range(0, N * R, 64):
        e = min(N * R, s + 64)
        qb = torch.from_numpy(Q192[s:e]).to(device).float() / 255.0
        mb = torch.from_numpy(M192[s:e]).to(device).float() / 255.0
        pr = torch.from_numpy(PR16[s:e]).to(device)
        if flip_h: qb = torch.flip(qb, [3]); mb = torch.flip(mb, [3]); pr = torch.flip(pr, [3])
        if flip_v: qb = torch.flip(qb, [2]); mb = torch.flip(mb, [2]); pr = torch.flip(pr, [2])
        qb2 = F.interpolate(qb, size=(224, 420), mode='bilinear', align_corners=False)
        mb2 = F.interpolate(mb, size=(224, 420), mode='bilinear', align_corners=False)
        diff_p = (qb2 - mb2) * (255.0 / 42.0)
        pos_ex  = F.max_pool2d(torch.clamp(F.relu(diff_p), 0, 4), 14)   # exact 16x30!
        neg_def = F.max_pool2d(torch.clamp(F.relu(-diff_p), 0, 4), 14)  # exact 16x30!
        qn = (qb2 - IMAGENET_MEAN) / IMAGENET_STD; mn = (mb2 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast('cuda'):
            oq = dinov2_b.get_intermediate_layers(qn, n=[3, 6, 9, 11], reshape=True)
            om = dinov2_b.get_intermediate_layers(mn, n=[3, 6, 9, 11], reshape=True)
            fqm = F.normalize(0.5*(F.normalize(oq[0],dim=1)+F.normalize(oq[1],dim=1)), dim=1)
            fmm = F.normalize(0.5*(F.normalize(om[0],dim=1)+F.normalize(om[1],dim=1)), dim=1)
            fqh = F.normalize(0.5*(F.normalize(oq[2],dim=1)+F.normalize(oq[3],dim=1)), dim=1)
            fmh = F.normalize(0.5*(F.normalize(om[2],dim=1)+F.normalize(om[3],dim=1)), dim=1)
            feat = torch.cat([torch.abs(fqm-fmm), torch.abs(fqh-fmh), (1-(fqm*fmm).sum(1,keepdim=True))*4, (1-(fqh*fmh).sum(1,keepdim=True))*4, pr, pos_ex, neg_def], dim=1)
        out[s:e] = feat.half().cpu()
    return out

V_DINO = [extract_dino_v6_view(fh, fv).to(device) for fh, fv in [(False,False),(True,False),(False,True),(True,True)]]
del dinov2_b; torch.cuda.empty_cache()

class DinomalyV6Dual(nn.Module):
    def __init__(self, in_ch=1548, d_model=192, nhead=6):
        super().__init__()
        self.bottleneck = nn.Sequential(nn.Dropout2d(0.35), nn.Conv2d(in_ch, d_model, 1, bias=False), nn.BatchNorm2d(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, 16 * 30, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*3, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, num_layers=2)
        self.head_dmg = nn.Sequential(nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model, bias=False), nn.BatchNorm2d(d_model), nn.GELU(), nn.Conv2d(d_model, 80, 1, bias=False), nn.BatchNorm2d(80), nn.GELU(), nn.Dropout2d(0.25), nn.Conv2d(80, 1, 1))
        self.head_deb = nn.Sequential(nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model, bias=False), nn.BatchNorm2d(d_model), nn.GELU(), nn.Conv2d(d_model, 80, 1, bias=False), nn.BatchNorm2d(80), nn.GELU(), nn.Dropout2d(0.25), nn.Conv2d(80, 1, 1))
    def forward(self, x):
        h = self.bottleneck(x); B, D, H, W = h.shape
        tok = self.tr(h.flatten(2).transpose(1, 2) + self.pos_emb)
        h2 = tok.transpose(1, 2).view(B, D, H, W) + h
        sd = self.head_dmg(h2).squeeze(1); sb = self.head_deb(h2).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld = 0.55 * fd.max(1).values + 0.35 * fd.topk(3, 1).values.mean(1) + 0.10 * fd.topk(8, 1).values.mean(1)
        lb = 0.65 * fb.max(1).values + 0.35 * fb.topk(3, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

oof_dino_p = np.zeros((N * R, 2), dtype=np.float32)
oof_dino_m = np.zeros((N * R, 2, 16, 30), dtype=np.float32)
for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    tr_dmg = [int(i) for i in tr_idx if Yd_flat[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_flat[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_flat[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_flat[i] < 0.5]
    tr_t = torch.from_numpy(np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 3, dtype=np.int64)).to(device)
    va_t = torch.from_numpy(va_idx).long().to(device)

    random.seed(204 + fold); np.random.seed(204 + fold); torch.manual_seed(204 + fold)
    model = DinomalyV6Dual(in_ch=1548, d_model=192, nhead=6).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2.5e-3)
    EPOCHS = 36; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda')

    for ep in range(EPOCHS):
        model.train()
        perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
        for s in range(0, perm.numel() - 64 + 1, 64):
            ids = perm[s:s+64]
            xb = V_DINO[random.randint(0, 3)][ids].float() + torch.randn((64, 1548, 16, 30), device=device) * 0.025
            if random.random() < 0.25: xb[:, -10:-6] = 0.0
            y2 = torch.stack([Yd_gpu[ids], Yb_gpu[ids]], dim=1); hn = HN_gpu[ids]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                l2, sm2 = model(xb); loss = dual_loss(l2, sm2, y2, hn)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0); scaler.step(opt); scaler.update()
        sched.step()
        d_ema = 0.85 if ep >= 8 else 0.5
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.data.mul_(d_ema).add_(pm.data, alpha=1.0 - d_ema)
            for be, bm in zip(ema.buffers(), model.buffers()): be.data.copy_(bm.data)

    ema.eval(); vp_l, vm_l = [], []
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for s in range(0, va_t.numel(), 64):
            ids = va_t[s:s+64]
            l0, m0 = ema(V_DINO[0][ids].float()); l1, m1 = ema(V_DINO[1][ids].float())
            l2, m2 = ema(V_DINO[2][ids].float()); l3, m3 = ema(V_DINO[3][ids].float())
            p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
            m = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
            vp_l.append(p.float().cpu().numpy()); vm_l.append(m.float().cpu().numpy())
    oof_dino_p[va_idx] = np.concatenate(vp_l, 0); oof_dino_m[va_idx] = np.concatenate(vm_l, 0)
    torch.save({'fold': fold, 'state_dict': ema.state_dict(), 'arch': 'DinomalyV6Dual'}, os.path.join(V6_DIR, f'dinomaly_vitb_v6dual_fold{fold}.pt'))
    print(f"  [Dinomaly-ViTB-v6] Fold {fold} ({time.time()-tf:.1f}s) | DMG ROC={roc_auc_np(Yd_flat[va_idx], oof_dino_p[va_idx,0]):.4f} | DEB ROC={roc_auc_np(Yb_flat[va_idx], oof_dino_p[va_idx,1]):.4f}")

p_dino_any = 1.0 - (1.0 - oof_dino_p[:,0]) * (1.0 - oof_dino_p[:,1])
print(f"==> [Dinomaly-ViTB-v6] 5-FOLD OOF ({time.time()-tb:.1f}s): ANY ROC={roc_auc_np(Ya_flat, p_dino_any):.4f} PR={pr_auc_np(Ya_flat, p_dino_any):.4f} R@15={recall_at_fp(Ya_flat, p_dino_any, 15):.3f} | DMG ROC={roc_auc_np(Yd_flat, oof_dino_p[:,0]):.4f} PR={pr_auc_np(Yd_flat, oof_dino_p[:,0]):.4f} | DEB ROC={roc_auc_np(Yb_flat, oof_dino_p[:,1]):.4f} PR={pr_auc_np(Yb_flat, oof_dino_p[:,1]):.4f}")
del V_DINO; torch.cuda.empty_cache()

# ==============================================================================
# PART C: RefFree-INP-CenterNet-v6-DualClass (ZERO External Reference Template!)
# ==============================================================================
print("\n--- PART C: RefFree-INP-CenterNet-v6-DualClass (ZERO Reference!) ---")
tc = time.time()
Q_gpu = torch.from_numpy(Q192).to(device)
yy_m, xx_m = torch.meshgrid(torch.arange(24, device=device), torch.arange(48, device=device), indexing='ij')
coords_m = torch.stack([yy_m.reshape(-1), xx_m.reshape(-1)], dim=-1)
SELF_MASK = ((coords_m[:, None, :] - coords_m[None, :, :]).abs().max(dim=-1).values <= 2)
yy_f, xx_f = torch.meshgrid(torch.arange(192, device=device, dtype=torch.float32), torch.arange(384, device=device, dtype=torch.float32), indexing='ij')

class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(planes); self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(planes); self.downsample = downsample
    def forward(self, x):
        ident = x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + ident)

class ResNet34Trunk(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False); self.bn1 = nn.BatchNorm2d(64); self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make(64, 3, 1); self.layer2 = self._make(128, 4, 2); self.layer3 = self._make(256, 6, 2); self.layer4 = self._make(512, 3, 2); self.fc = nn.Linear(512, 1000)
        self.load_state_dict(sd, strict=True)
    def _make(self, planes, blocks, stride):
        ds = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride=stride, bias=False), nn.BatchNorm2d(planes)) if (stride!=1 or self.inplanes!=planes) else None
        layers = [BasicBlock(self.inplanes, planes, stride, ds)]; self.inplanes = planes
        for _ in range(1, blocks): layers.append(BasicBlock(self.inplanes, planes, 1, None))
        return nn.Sequential(*layers)
    def forward_pyr(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f1 = self.layer1(x); f2 = self.layer2(f1); f3 = self.layer3(f2)
        return f1, f2, f3

class RefFreeINPV6Dual(nn.Module):
    def __init__(self, r34_sd):
        super().__init__()
        self.r34 = ResNet34Trunk(r34_sd)
        for p in list(self.r34.conv1.parameters()) + list(self.r34.bn1.parameters()): p.requires_grad = False
        self.self_branch = nn.Sequential(
            nn.Conv2d(9, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
        )
        self.proj3 = nn.Sequential(nn.Conv2d(256, 128, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True))
        self.shared = nn.Sequential(nn.Conv2d(128+128+1+128+64, 160, 1, bias=False), nn.BatchNorm2d(160), nn.SiLU(inplace=True),
                                    nn.Conv2d(160, 160, 3, padding=1, bias=False), nn.BatchNorm2d(160), nn.SiLU(inplace=True))
        self.head_dmg = nn.Sequential(nn.Conv2d(160, 80, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(80), nn.SiLU(inplace=True), nn.Dropout2d(0.25), nn.Conv2d(80, 1, 1))
        self.head_deb = nn.Sequential(nn.Conv2d(160, 80, 3, padding=1, bias=False), nn.BatchNorm2d(80), nn.SiLU(inplace=True), nn.Dropout2d(0.25), nn.Conv2d(80, 1, 1))
    def forward(self, qn, xs):
        _, f2, f3 = self.r34.forward_pyr(qn); B, C, H, W = f2.shape
        f2n = F.normalize(f2, dim=1); fhw = f2n.flatten(2).transpose(1, 2)
        sim = torch.bmm(fhw, fhw.transpose(1, 2)).masked_fill(SELF_MASK.unsqueeze(0), -1e4)
        w_att = torch.softmax(sim * 12.0, dim=-1)
        f_proto = torch.bmm(w_att, f2.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, C, H, W)
        f_inp = torch.abs(f2 - f_proto)
        inp_d = (1.0 - sim.topk(8, dim=-1).values.mean(dim=-1)).view(B, 1, H, W) * 4.0
        f3u = F.interpolate(self.proj3(f3), size=(H, W), mode='bilinear', align_corners=False)
        h = self.shared(torch.cat([f2, f_inp, inp_d, f3u, self.self_branch(xs)], dim=1))
        sd = self.head_dmg(h).squeeze(1); sb = self.head_deb(h).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld = 0.55 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.10 * fd.topk(8, 1).values.mean(1)
        lb = 0.65 * fb.max(1).values + 0.35 * fb.topk(3, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)

r34_sd = torch.load(os.path.join(CKPT_DIR, 'resnet34-b627a593.pth'), map_location='cpu', weights_only=True)
oof_rf_p = np.zeros((N * R, 2), dtype=np.float32)
oof_rf_m = np.zeros((N * R, 2, 24, 48), dtype=np.float32)

def prep_rf_batch(ids, is_train):
    q = Q_gpu[ids].float() / 255.0
    yd = Yd_gpu[ids].clone(); yb = Yb_gpu[ids].clone(); hn = HN_gpu[ids].clone()
    B = q.shape[0]
    if is_train:
        q = torch.clamp(q * torch.empty(B,1,1,1,device=device).uniform_(0.86,1.14) + torch.empty(B,1,1,1,device=device).uniform_(-0.04,0.04), 0.0, 1.0)
        gl_ids = torch.where((yd < 0.5) & (yb < 0.5) & (torch.rand(B, device=device) < 0.25))[0]
        for j in gl_ids.tolist():
            gy, gx = random.uniform(0, 191), random.uniform(0, 383)
            sy, sx = random.uniform(38, 90), random.uniform(70, 180)
            gl = torch.exp(-(((yy_f - gy)/sy)**2 + ((xx_f - gx)/sx)**2)) * random.uniform(0.15, 0.50)
            q[j] = torch.clamp(q[j] + gl[None], 0.0, 1.0)
        hf = torch.rand(B, device=device) < 0.5
        if hf.any(): q[hf] = torch.flip(q[hf], [3])
        vf = torch.rand(B, device=device) < 0.5
        if vf.any(): q[vf] = torch.flip(q[vf], [2])
        dx, dy = random.randint(-5, 5), random.randint(-4, 4)
        if dx != 0 or dy != 0: q = torch.roll(q, shifts=(dy, dx), dims=(2, 3))
    qn = (q - IMAGENET_MEAN) / IMAGENET_STD
    q_sym = torch.abs(q - torch.flip(q, [3])) * 3.0
    q_loc = (q - F.avg_pool2d(q, 15, stride=1, padding=7)) * 4.0
    return qn, torch.cat([q, q_sym, q_loc], dim=1), torch.stack([yd, yb], dim=1), hn

for fold in range(5):
    tf = time.time()
    va_m = (B_flat % 5) == fold
    tr_idx = np.where(~va_m)[0]; va_idx = np.where(va_m)[0]
    tr_dmg = [int(i) for i in tr_idx if Yd_flat[i] > 0.5]
    tr_deb = [int(i) for i in tr_idx if Yb_flat[i] > 0.5]
    tr_hn  = [int(i) for i in tr_idx if HN_flat[i] > 0.5]
    tr_neg = [int(i) for i in tr_idx if Ya_flat[i] < 0.5]
    tr_t = torch.from_numpy(np.array(tr_neg + tr_dmg * 4 + tr_deb * 5 + tr_hn * 3, dtype=np.int64)).to(device)
    va_t = torch.from_numpy(va_idx).long().to(device)

    random.seed(507 + fold); np.random.seed(507 + fold); torch.manual_seed(507 + fold)
    model = RefFreeINPV6Dual(r34_sd).to(device); ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if n.startswith('r34.') and p.requires_grad], 'lr': 2e-4, 'weight_decay': 4e-4},
        {'params': [p for n, p in model.named_parameters() if not n.startswith('r34.') and p.requires_grad], 'lr': 1.2e-3, 'weight_decay': 3e-4},
    ])
    EPOCHS = 24; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda')

    for ep in range(EPOCHS):
        model.train()
        perm = tr_t[torch.randperm(tr_t.numel(), device=device)]
        for s in range(0, perm.numel() - 48 + 1, 48):
            qn, xs, y2, hn = prep_rf_batch(perm[s:s+48], True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                l2, sm2 = model(qn, xs); loss = dual_loss(l2, sm2, y2, hn)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0); scaler.step(opt); scaler.update()
        sched.step()
        d_ema = 0.85 if ep >= 6 else 0.5
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.data.mul_(d_ema).add_(pm.data, alpha=1.0 - d_ema)
            for be, bm in zip(ema.buffers(), model.buffers()): be.data.copy_(bm.data)

    ema.eval(); vp_l, vm_l = [], []
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for s in range(0, va_t.numel(), 48):
            qn, xs, _, _ = prep_rf_batch(va_t[s:s+48], False)
            l0, m0 = ema(qn, xs)
            l1, m1 = ema(torch.flip(qn,[3]), torch.flip(xs,[3]))
            l2, m2 = ema(torch.flip(qn,[2]), torch.flip(xs,[2]))
            l3, m3 = ema(torch.flip(qn,[2,3]), torch.flip(xs,[2,3]))
            p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
            m = 0.25 * (torch.sigmoid(m0) + torch.flip(torch.sigmoid(m1),[3]) + torch.flip(torch.sigmoid(m2),[2]) + torch.flip(torch.sigmoid(m3),[2,3]))
            vp_l.append(p.float().cpu().numpy()); vm_l.append(m.float().cpu().numpy())
    oof_rf_p[va_idx] = np.concatenate(vp_l, 0); oof_rf_m[va_idx] = np.concatenate(vm_l, 0)
    torch.save({'fold': fold, 'state_dict': ema.state_dict(), 'arch': 'RefFreeINPV6Dual'}, os.path.join(V6_DIR, f'reffree_inp_v6dual_fold{fold}.pt'))
    print(f"  [RefFree-INP-v6] Fold {fold} ({time.time()-tf:.1f}s) | DMG ROC={roc_auc_np(Yd_flat[va_idx], oof_rf_p[va_idx,0]):.4f} | DEB ROC={roc_auc_np(Yb_flat[va_idx], oof_rf_p[va_idx,1]):.4f}")

p_rf_any = 1.0 - (1.0 - oof_rf_p[:,0]) * (1.0 - oof_rf_p[:,1])
print(f"==> [RefFree-INP-v6] 5-FOLD OOF ({time.time()-tc:.1f}s): ANY ROC={roc_auc_np(Ya_flat, p_rf_any):.4f} PR={pr_auc_np(Ya_flat, p_rf_any):.4f} R@15={recall_at_fp(Ya_flat, p_rf_any, 15):.3f} | DMG ROC={roc_auc_np(Yd_flat, oof_rf_p[:,0]):.4f} PR={pr_auc_np(Yd_flat, oof_rf_p[:,0]):.4f} | DEB ROC={roc_auc_np(Yb_flat, oof_rf_p[:,1]):.4f} PR={pr_auc_np(Yb_flat, oof_rf_p[:,1]):.4f}")

np.savez_compressed(
    os.path.join(V6_DIR, 'v6_step3_three_families_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    wrn_p=oof_wrn_p.reshape(N, R, 2), wrn_m=oof_wrn_m.reshape(N, R, 2, 24, 48),
    dino_p=oof_dino_p.reshape(N, R, 2), dino_m=oof_dino_m.reshape(N, R, 2, 16, 30),
    rf_p=oof_rf_p.reshape(N, R, 2), rf_m=oof_rf_m.reshape(N, R, 2, 24, 48),
)
print(f"\nALL 3 ORTHOGONAL DUAL-CLASS FAMILIES FINISHED IN {time.time()-t0:.1f}s!")
