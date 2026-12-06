# -*- coding: utf-8 -*-
"""
Part 1 (CPU, ~5s):
  - Exact 5-fold mean +- std for EVERY row of Table 3 and Table 4 (from cached OOF .npz files)
  - 2,000-resample Board-Grouped Paired Bootstrap tests (p-values & 95% CIs) for:
      * RefFound-AOI vs HR-CenterFPN (ROC-AUC, PR-AUC, R@FP10, R@FP30, Dmg PR, Deb PR)
      * Table 4 stepwise transitions (Row 3 -> Row 4, Row 4 -> Row 6, Row 1 -> Row 6)
"""
import os, json
import numpy as np

BASE = r'D:\pcba_b4_inference_20261123'
OUT_DIR = os.path.join(BASE, 'improved_model_v13', 'reviewer_experiments')
os.makedirs(OUT_DIR, exist_ok=True)

v2r  = np.load(os.path.join(BASE, r'improved_model_v2\refdiffnet_v2_oof.npz'))
v2y  = np.load(os.path.join(BASE, r'improved_model_v2\yolo4_aligned_1790.npz'))
v3f  = np.load(os.path.join(BASE, r'improved_model_v3\v3_features_patchcore_ssim.npz'))
v3s  = np.load(os.path.join(BASE, r'improved_model_v3\siamfpn_cbam_v3_oof.npz'))
v4g  = np.load(os.path.join(BASE, r'improved_model_v4\v4_glass_resnet34_oof.npz'))
v6   = np.load(os.path.join(BASE, r'improved_model_v6\v6_final_dualclass_oof.npz'))
v7   = np.load(os.path.join(BASE, r'improved_model_v7\v7_grand_dualclass_oof.npz'))
v10g = np.load(os.path.join(BASE, r'improved_model_v10\v10_grand_dualclass_oof.npz'))
v11g = np.load(os.path.join(BASE, r'improved_model_v11\v11_grand_dualclass_oof.npz'))
v12p = np.load(os.path.join(BASE, r'improved_model_v12\v12_patchcore_mahalanobis_oof.npz'))
v12g = np.load(os.path.join(BASE, r'improved_model_v12\v12_grand_dualclass_oof.npz'))
v13g = np.load(os.path.join(BASE, r'improved_model_v13\v13_grand_dualclass_oof.npz'))

valid_bnums = v6['valid_bnums']
folds = valid_bnums % 5
N, R = v6['Y_any'].shape
F_flat = np.repeat(folds, R)
Ya = v6['Y_any'].reshape(-1).astype(np.float32)
Yd = v6['Y_dmg'].reshape(-1).astype(np.float32)
Yb = v6['Y_deb'].reshape(-1).astype(np.float32)

def roc(y, s):
    o = np.argsort(-s); yt = y[o]
    return float(np.trapezoid(np.cumsum(yt)/max(1.0,yt.sum()), np.cumsum(1-yt)/max(1.0,(1-yt).sum())))
def pr(y, s):
    o = np.argsort(-s); yt = y[o]
    tp = np.cumsum(yt)
    return float(np.sum((tp/np.arange(1,len(yt)+1)) * np.diff(np.concatenate([[0.0], tp/max(1.0,yt.sum())]))))
def rfp(y, s, k):
    o = np.argsort(-s); yt = y[o]; fp = np.cumsum(1-yt); tp = np.cumsum(yt)
    v = np.where(fp <= k)[0]
    return float(tp[v[-1]]/max(1.0,yt.sum())) if len(v) else 0.0

# Verify exact unsupervised foundation arrays
M = v12p['M_pc_28x53'].astype(np.float32)[:, :, 2:-2, 2:-2]
sc_allnorm_unsup = np.sort(M.reshape(N*R, -1), axis=1)[:, -4:].mean(axis=1)
sc_dinov2l_unsup = v12p['X_pc_feat'].reshape(N*R, 59)[:, 7 + 1]  # pc_dlm top4
yolo_4ens = 0.25 * (v2y['y218_body'] + v2y['y219_body'] + v2y['y220_body'] + v2y['y222_body'])

models = [
    ('SSIM',                           v3f['ssim_scores']),
    ('PatchCore (ResNet34)',           v3f['patchcore_zscores']),
    ('PatchCore (DINOv2-L, 0-lbl)',    sc_dinov2l_unsup),
    ('AllNorm PC+Mahal (0-lbl)',       sc_allnorm_unsup),
    ('YOLO11n-ScaleAug',               v2y['y222_body']),
    ('YOLO11n-4Ens',                   yolo_4ens),
    ('GLASS-SiamResNet34',             v4g['oof_probs_v4']),
    ('RefDiffNet',                     v2r['oof_probs']),
    ('SiamFPN-CBAM',                   v3s['oof_probs_v3']),
    ('SOD-Net (T4-1)',                 v6['p_any_v6']),
    ('HR-CenterFPN (T4-2)',            v7['p_any_v7']),
    ('+LocalMorph (T4-3)',             v10g['p_any_v10']),
    ('+Branch3 Found (T4-4)',          v11g['p_any_v11']),
    ('+Branch4+Zoom (T4-5)',           v12g['p_any_v12']),
    ('FineTuned SiamFPN (Br2)',        v13g['p_any_siam_v13']),
    ('SuperFound (Br3+4)',             v13g['p_any_superfound_v13']),
    ('RefFound-AOI (T4-6)',            v13g['p_any_v13']),
]

fold_stats = {}
print('=== 5-FOLD MEAN ± STD (ALL TABLE 3 & TABLE 4 MODELS) ===')
for name, arr in models:
    s = arr.reshape(-1).astype(np.float64)
    rocs = [roc(Ya[F_flat==f], s[F_flat==f])*100 for f in range(5)]
    prs  = [pr(Ya[F_flat==f], s[F_flat==f])*100 for f in range(5)]
    r30s = [rfp(Ya[F_flat==f], s[F_flat==f], 6)*100 for f in range(5)]  # 30/5 = 6 FP per fold (~2% FPR)
    fold_stats[name] = {
        'oof_roc': round(roc(Ya, s)*100, 2),
        'oof_pr': round(pr(Ya, s)*100, 2),
        'oof_rfp10': round(rfp(Ya, s, 10)*100, 2),
        'oof_rfp30': round(rfp(Ya, s, 30)*100, 2),
        'fold_roc_mean': round(float(np.mean(rocs)), 2),
        'fold_roc_std': round(float(np.std(rocs)), 2),
        'fold_pr_mean': round(float(np.mean(prs)), 2),
        'fold_pr_std': round(float(np.std(prs)), 2),
        'fold_r_fpr2_mean': round(float(np.mean(r30s)), 2),
        'fold_r_fpr2_std': round(float(np.std(r30s)), 2),
    }
    st = fold_stats[name]
    print(f'  {name:28s} | OOF ROC/PR={st["oof_roc"]:5.1f}/{st["oof_pr"]:5.1f} | 5-fold ROC={st["fold_roc_mean"]:5.1f}±{st["fold_roc_std"]:3.1f}  PR={st["fold_pr_mean"]:5.1f}±{st["fold_pr_std"]:3.1f} | R@FP10/30={st["oof_rfp10"]:4.1f}/{st["oof_rfp30"]:4.1f}')

# ==============================================================================
# BOARD-GROUPED PAIRED BOOTSTRAP SIGNIFICANCE TESTS (B = 2,000 resamples of 179 boards!)
# ==============================================================================
rng = np.random.default_rng(2026)
B_BOOT = 2000
boot_idx = rng.integers(0, N, size=(B_BOOT, N))  # resample whole boards (179)

def paired_boot(y_2d, s_new_2d, s_old_2d, metric_fn, label):
    diffs = np.empty(B_BOOT, dtype=np.float64)
    for b in range(B_BOOT):
        bi = boot_idx[b]
        yb = y_2d[bi].reshape(-1)
        sn = s_new_2d[bi].reshape(-1)
        so = s_old_2d[bi].reshape(-1)
        diffs[b] = (metric_fn(yb, sn) - metric_fn(yb, so)) * 100.0
    obs = (metric_fn(y_2d.reshape(-1), s_new_2d.reshape(-1)) - metric_fn(y_2d.reshape(-1), s_old_2d.reshape(-1))) * 100.0
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # One-sided p-value: P(diff <= 0)
    p_one = float((diffs <= 0.0).mean())
    p_two = float(min(1.0, 2.0 * min((diffs <= 0.0).mean(), (diffs >= 0.0).mean())))
    print(f'  {label:46s} | delta={obs:+5.2f}% | 95%CI=[{ci_lo:+5.2f}%, {ci_hi:+5.2f}%] | p(one)={p_one:.4f} p(two)={p_two:.4f}')
    return {'delta': round(obs, 2), 'ci95': [round(ci_lo, 2), round(ci_hi, 2)], 'p_one': round(p_one, 4), 'p_two': round(p_two, 4)}

print('\n=== BOARD-GROUPED PAIRED BOOTSTRAP TESTS (B=2000 boards) ===')
Ya2, Yd2, Yb2 = v6['Y_any'].astype(np.float32), v6['Y_dmg'].astype(np.float32), v6['Y_deb'].astype(np.float32)
boot_res = {}
boot_res['v13_vs_v7_roc']    = paired_boot(Ya2, v13g['p_any_v13'], v7['p_any_v7'], roc, 'RefFound-AOI vs HR-CenterFPN (Any ROC-AUC)')
boot_res['v13_vs_v7_pr']     = paired_boot(Ya2, v13g['p_any_v13'], v7['p_any_v7'], pr,  'RefFound-AOI vs HR-CenterFPN (Any PR-AUC)')
boot_res['v13_vs_v7_rfp10']  = paired_boot(Ya2, v13g['p_any_v13'], v7['p_any_v7'], lambda y,s: rfp(y,s,10), 'RefFound-AOI vs HR-CenterFPN (R@FP10)')
boot_res['v13_vs_v7_rfp30']  = paired_boot(Ya2, v13g['p_any_v13'], v7['p_any_v7'], lambda y,s: rfp(y,s,30), 'RefFound-AOI vs HR-CenterFPN (R@FP30)')
boot_res['v13_vs_v7_dmg_pr'] = paired_boot(Yd2, v13g['p_dmg_v13'], v7['p_dmg_v7'], pr,  'RefFound-AOI vs HR-CenterFPN (Dmg PR-AUC)')
boot_res['v13_vs_v7_deb_pr'] = paired_boot(Yb2, v13g['p_deb_v13'], v7['p_deb_v7'], pr,  'RefFound-AOI vs HR-CenterFPN (Deb PR-AUC)')
boot_res['T4_4_vs_3_rfp30']  = paired_boot(Ya2, v11g['p_any_v11'], v10g['p_any_v10'], lambda y,s: rfp(y,s,30), 'Table 4 Row4(+Br3) vs Row3 (R@FP30)')
boot_res['T4_6_vs_4_rfp10']  = paired_boot(Ya2, v13g['p_any_v13'], v11g['p_any_v11'], lambda y,s: rfp(y,s,10), 'Table 4 Row6(Full) vs Row4 (R@FP10)')
boot_res['T4_6_vs_4_dmg_pr'] = paired_boot(Yd2, v13g['p_dmg_v13'], v11g['p_dmg_v11'], pr, 'Table 4 Row6(Full) vs Row4 (Dmg PR-AUC)')
boot_res['v13_vs_v6_rfp10']  = paired_boot(Ya2, v13g['p_any_v13'], v6['p_any_v6'], lambda y,s: rfp(y,s,10), 'RefFound-AOI vs SOD-Net (R@FP10)')
boot_res['v13_vs_v6_rfp30']  = paired_boot(Ya2, v13g['p_any_v13'], v6['p_any_v6'], lambda y,s: rfp(y,s,30), 'RefFound-AOI vs SOD-Net (R@FP30)')

out_path = os.path.join(OUT_DIR, 'reviewer_part1_stats.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump({'fold_stats': fold_stats, 'paired_bootstrap': boot_res}, f, indent=2, ensure_ascii=False)
print('SAVED:', out_path)
