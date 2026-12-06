import os, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=== v11 STEP 2 (LOCAL RTX 2060): Foundation-Token (2x DINOv2-Reg4 + WRN50) Bayesian Dmg-vs-Deb Specialist & Hard-Negative Veto on {torch.cuda.get_device_name(0)} ===", flush=True)

BASE    = r'D:\pcba_b4_inference_20261123'
V9_DIR  = os.path.join(BASE, 'improved_model_v9')
V10_DIR = os.path.join(BASE, 'improved_model_v10')
V11_DIR = os.path.join(BASE, 'improved_model_v11')

kr   = np.load(os.path.join(V9_DIR,  'v9_local_kref_224x420.npz'))
v10b = np.load(os.path.join(V10_DIR, 'v10_bayesian_dmg_vs_deb_oof.npz'))
tok  = np.load(os.path.join(V11_DIR, 'v11_2x_foundation_hotspot_tokens.npz'))

valid_bnums = kr['valid_bnums']; refs = list(kr['refs'])
Y_dmg = kr['Y_dmg'].astype(np.float32); Y_deb = kr['Y_deb'].astype(np.float32)
Y_any = kr['Y_any'].astype(np.float32); HN    = kr['HARD_NEG'].astype(np.float32)
N, R = Y_any.shape
B_flat = np.repeat(valid_bnums, R)
Yd_f, Yb_f, Ya_f, HN_f = Y_dmg.reshape(-1), Y_deb.reshape(-1), Y_any.reshape(-1), HN.reshape(-1)
PURE_MASK = ((Yd_f > 0.5) & (Yb_f < 0.5)) | ((Yb_f > 0.5) & (Yd_f < 0.5))
Y_IS_DEB  = (Yb_f > 0.5).astype(np.float32)

# Assemble L2-normalized multi-foundation hotspot embeddings (1790, D)
def l2n(arr):
    x = arr.reshape(N * R, -1).astype(np.float32)
    return normalize(x, norm='l2', axis=1)

F_dm_q   = l2n(tok['HOT_DM_Q'])    # 768
F_dm_d   = l2n(tok['HOT_DM_D'])    # 768
F_dh_q   = l2n(tok['HOT_DH_Q'])    # 768
F_dh_d   = l2n(tok['HOT_DH_D'])    # 768
F_dm24_d = l2n(tok['HOT_DM24_D'])  # 768 (2x Super-Res +/-2 shift-tolerant micro-defect token!)
F_w2_d   = l2n(tok['HOT_W2_D'])    # 512 (28x53 HR WRN50-L2 +/-2 shift-tolerant token!)
F_w3_d   = l2n(tok['HOT_W3_D'])    # 1024
F_stat   = tok['HOT_STATS'].reshape(N * R, -1).astype(np.float32)  # 14
F_phys   = v10b['p_phys'].reshape(N * R, -1).astype(np.float32)    # 16

X_emb = np.concatenate([F_dm_q, F_dm_d, F_dh_q, F_dh_d, F_dm24_d, F_w2_d, F_w3_d], axis=1)  # (1790, 5376)
X_tab = np.concatenate([F_stat, F_phys], axis=1)                                             # (1790, 30)

class GatedFoundationMLP(nn.Module):
    def __init__(self, d_emb, d_tab):
        super().__init__()
        self.e_proj = nn.Sequential(nn.Dropout(0.45), nn.Linear(d_emb, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35))
        self.t_proj = nn.Sequential(nn.Linear(d_tab, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.20))
        self.head   = nn.Sequential(nn.Linear(256, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.30), nn.Linear(96, 1))
    def forward(self, xe, xt):
        return self.head(torch.cat([self.e_proj(xe), self.t_proj(xt)], dim=1)).squeeze(1)

def train_mlp_probe(Xe_tr, Xt_tr, y_tr, sw_tr, Xe_va, Xt_va, seeds=(42, 2026, 777), epochs=45):
    xe_t = torch.from_numpy(Xe_tr).to(device); xt_t = torch.from_numpy(Xt_tr).to(device)
    y_t  = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sw_tr.astype(np.float32)).to(device)
    xe_v = torch.from_numpy(Xe_va).to(device); xt_v = torch.from_numpy(Xt_va).to(device)
    preds = np.zeros(len(Xe_va), dtype=np.float64)
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        m = GatedFoundationMLP(Xe_tr.shape[1], Xt_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=4e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        B = min(64, max(16, len(Xe_tr) // 4))
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(len(Xe_tr), device=device)
            for s in range(0, len(Xe_tr), B):
                idx = perm[s:s+B]
                xe_b, xt_b, y_b, sw_b = xe_t[idx], xt_t[idx], y_t[idx], sw_t[idx]
                # Feature-space Mixup (prevents small-sample overfitting!)
                if random.random() < 0.5 and len(idx) >= 4:
                    lam = float(np.random.beta(0.4, 0.4))
                    rp = torch.randperm(len(idx), device=device)
                    xe_b = lam * xe_b + (1 - lam) * xe_b[rp]
                    xt_b = lam * xt_b + (1 - lam) * xt_b[rp]
                    y_b  = lam * y_b  + (1 - lam) * y_b[rp]
                    sw_b = lam * sw_b + (1 - lam) * sw_b[rp]
                opt.zero_grad(set_to_none=True)
                lg = m(xe_b, xt_b)
                loss = (F.binary_cross_entropy_with_logits(lg, y_b, reduction='none') * sw_b).mean()
                loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            preds += torch.sigmoid(m(xe_v, xt_v)).cpu().numpy() / len(seeds)
    return preds.astype(np.float32)

# ==============================================================================
# TASK A: Foundation Bayesian P(Debris | Defect) on 257 Pure Defects (5-Fold OOF)
#         Ensemble of: (1) L2 Cosine Logistic Probe, (2) RBF-SVM on PCA+Phys, (3) Mixup Gated MLP
# ==============================================================================
oof_fnd_deb_cond = np.zeros(N * R, dtype=np.float32)
# TASK B: Foundation Hard-Negative Veto P(Any Defect) on ALL 1,790 CNs (5-Fold OOF)
oof_fnd_any_veto = np.zeros(N * R, dtype=np.float32)
oof_fnd_dmg_dir  = np.zeros(N * R, dtype=np.float32)
oof_fnd_deb_dir  = np.zeros(N * R, dtype=np.float32)

for fold in range(5):
    va_m = (B_flat % 5) == fold
    tr_all = np.where(~va_m)[0]; va_all = np.where(va_m)[0]
    tr_pure = np.where((~va_m) & PURE_MASK)[0]
    va_pure = np.where(va_m & PURE_MASK)[0]

    # --- TASK A: Pure Damage vs Pure Debris ---
    sc_t = StandardScaler()
    Xt_tr_p = np.clip(sc_t.fit_transform(X_tab[tr_pure]), -5, 5)
    Xt_va_a = np.clip(sc_t.transform(X_tab[va_all]), -5, 5)

    # Combine weighted normalized embeddings + scaled tabular physics
    X_comb_tr = np.hstack([X_emb[tr_pure], Xt_tr_p * 0.15])
    X_comb_va = np.hstack([X_emb[va_all],  Xt_va_a * 0.15])

    # 1) Regularized Logistic Probe (L2)
    lr_clf = LogisticRegression(C=1.5, class_weight='balanced', max_iter=1000)
    lr_clf.fit(X_comb_tr, Y_IS_DEB[tr_pure])
    p_lr = lr_clf.predict_proba(X_comb_va)[:, 1]

    # 2) PCA-64 + RBF-SVM (Platt calibrated)
    pca = PCA(n_components=min(64, len(tr_pure) - 2), random_state=42)
    Z_tr = np.hstack([pca.fit_transform(X_emb[tr_pure]), Xt_tr_p * 0.25])
    Z_va = np.hstack([pca.transform(X_emb[va_all]),      Xt_va_a * 0.25])
    svm_clf = SVC(C=2.0, kernel='rbf', probability=True, class_weight='balanced', random_state=42)
    svm_clf.fit(Z_tr, Y_IS_DEB[tr_pure])
    p_svm = svm_clf.predict_proba(Z_va)[:, 1]

    # 3) 3-Seed Mixup Gated Foundation MLP
    sw_p = np.where(Y_IS_DEB[tr_pure] > 0.5, 1.5, 1.0)
    p_mlp = train_mlp_probe(X_emb[tr_pure], Xt_tr_p, Y_IS_DEB[tr_pure], sw_p, X_emb[va_all], Xt_va_a, seeds=(42, 2026, 777), epochs=48)

    oof_fnd_deb_cond[va_all] = 0.35 * p_lr + 0.30 * p_svm + 0.35 * p_mlp

    # --- TASK B: Foundation Hard-Negative Veto (ALL 1,790 CNs with 3.5x HN weight!) ---
    sc_all = StandardScaler()
    Xt_tr_all = np.clip(sc_all.fit_transform(X_tab[tr_all]), -5, 5)
    Xt_va_all = np.clip(sc_all.transform(X_tab[va_all]), -5, 5)
    Xc_tr_all = np.hstack([X_emb[tr_all], Xt_tr_all * 0.20])
    Xc_va_all = np.hstack([X_emb[va_all], Xt_va_all * 0.20])

    for target_name, y_vec, out_arr, pos_w in [
        ('ANY', Ya_f, oof_fnd_any_veto, 2.5),
        ('DMG', Yd_f, oof_fnd_dmg_dir,  3.0),
        ('DEB', Yb_f, oof_fnd_deb_dir,  4.0),
    ]:
        sw_a = np.where(y_vec[tr_all] > 0.5, pos_w, 1.0 + 3.0 * HN_f[tr_all])
        lr_a = LogisticRegression(C=0.8, max_iter=1000)
        lr_a.fit(Xc_tr_all, y_vec[tr_all], sample_weight=sw_a)
        p_lr_a = lr_a.predict_proba(Xc_va_all)[:, 1]

        p_mlp_a = train_mlp_probe(X_emb[tr_all], Xt_tr_all, y_vec[tr_all], sw_a, X_emb[va_all], Xt_va_all, seeds=(101, 202), epochs=32)
        out_arr[va_all] = 0.45 * p_lr_a + 0.55 * p_mlp_a

    vp_p = oof_fnd_deb_cond[va_pure]
    acc_p = ((vp_p >= 0.5) == (Y_IS_DEB[va_pure] > 0.5)).mean()
    print(f"  Fold {fold} | Foundation Dmg-vs-Deb AUC={roc_auc_score(Y_IS_DEB[va_pure], vp_p):.4f} Acc={acc_p*100:.1f}% | Veto ANY PR={average_precision_score(Ya_f[va_all], oof_fnd_any_veto[va_all]):.4f}", flush=True)

# Full OOF Summary
p_p = oof_fnd_deb_cond[PURE_MASK]; y_p = Y_IS_DEB[PURE_MASK]
print("\n=== v11 MODEL 2 (RTX 2060): FOUNDATION (2x DINOv2 + WRN50) BAYESIAN SPECIALIST & VETO STRICT 5-FOLD OOF ===")
print(f"  Bayesian P(Deb|Def) | ROC-AUC={roc_auc_score(y_p, p_p):.4f} | Overall Acc={((p_p>=0.5)==(y_p>0.5)).mean()*100:.1f}% (PureDmg={(p_p[y_p<0.5]<0.5).mean()*100:.1f}%, PureDeb={(p_p[y_p>0.5]>=0.5).mean()*100:.1f}%)")
print(f"  Foundation Veto ANY | ROC={roc_auc_score(Ya_f, oof_fnd_any_veto):.4f} PR={average_precision_score(Ya_f, oof_fnd_any_veto):.4f} | Hard-Neg(>=0.50)={(oof_fnd_any_veto[HN_f>0.5]>=0.50).sum()}/22")
print(f"  Foundation Veto DMG | ROC={roc_auc_score(Yd_f, oof_fnd_dmg_dir):.4f} PR={average_precision_score(Yd_f, oof_fnd_dmg_dir):.4f}")
print(f"  Foundation Veto DEB | ROC={roc_auc_score(Yb_f, oof_fnd_deb_dir):.4f} PR={average_precision_score(Yb_f, oof_fnd_deb_dir):.4f}")

np.savez(
    os.path.join(V11_DIR, 'v11_foundation_bayesian_and_veto_oof.npz'),
    valid_bnums=valid_bnums, refs=np.array(refs),
    p_deb_given_def_v11=oof_fnd_deb_cond.reshape(N, R),
    p_any_veto_v11=oof_fnd_any_veto.reshape(N, R),
    p_dmg_veto_v11=oof_fnd_dmg_dir.reshape(N, R),
    p_deb_veto_v11=oof_fnd_deb_dir.reshape(N, R),
)
print(f"Saved v11_foundation_bayesian_and_veto_oof.npz in {time.time()-t0:.1f}s!")
