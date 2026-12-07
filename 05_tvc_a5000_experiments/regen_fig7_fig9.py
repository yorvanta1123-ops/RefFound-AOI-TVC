# -*- coding: utf-8 -*-
"""
Regenerate Fig7.png (+ vector Fig7.eps) and Fig9.png on gongwl server:
- Fig7: replace 'Zero-Leak 5x4' with 'Outer-Iso. 5x4', distinct line styles + markers, export PNG (600 DPI) + vector EPS
- Fig9: column titles show ground truth ONLY (no model outcome in titles); each model row shows its own [TP]/[TN]/[FP]/[FN]
  (N5x4 evaluated against its actual per-fold locked upper-1.65% threshold so B048-CN2 is genuinely TN at Fold 3 thr=0.403,
   and B102-CN2 shows B1 [TP], L+F [FN], N5x4 [FN] honestly).
"""
import os, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

OUT_DIR = "/home/gongwl/tvc_exp/figs_v4"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE   = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN  = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_TEAL   = "#005A7A"
C_GRAY   = "#555555"

def save_rgb_png(fig, path, dpi=600):
    tmp = path + ".tmp.png"
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    im.save(path, format="PNG", dpi=(dpi, dpi))
    os.remove(tmp)
    print(f"  Saved {path}: {im.size[0]}x{im.size[1]} RGB @ {dpi} DPI", flush=True)

def add_scale_bar(ax, img_w, img_h, bar_px, label, color="white"):
    margin_x = max(8, int(img_w * 0.04))
    margin_y = max(8, int(img_h * 0.08))
    x0 = img_w - margin_x - bar_px
    x1 = img_w - margin_x
    y0 = img_h - margin_y
    ax.plot([x0, x1], [y0, y0], color="black", lw=3.6, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x1], [y0, y0], color=color, lw=2.0, solid_capstyle="butt", zorder=11)
    ax.text((x0 + x1) / 2, y0 - max(5, int(img_h * 0.03)), label,
            color=color, fontsize=6.2, fontweight="bold", ha="center", va="bottom",
            bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=0.8), zorder=12)

kr  = np.load("/home/gongwl/dsp_a5000_exp/v9_local_kref_224x420.npz")
v7  = np.load("/home/gongwl/dsp_a5000_exp/oof_npz/v7_grand_dualclass_oof.npz")
v11 = np.load("/home/gongwl/dsp_a5000_exp/oof_npz/v11_grand_dualclass_oof.npz")
fd  = np.load("/home/gongwl/dsp_a5000_exp/results/dsp_part11_fdss_oof.npz")
zl  = np.load("/home/gongwl/tvc_exp/tvc_zero_leak_5x4_oofs.npz")
zl_json = json.load(open("/home/gongwl/tvc_exp/tvc_zero_leak_5x4_e2e.json"))

Yd, Yb, Ya = kr["Y_dmg"], kr["Y_deb"], kr["Y_any"]
yt = (Ya.reshape(-1) > 0.5).astype(int)

# --- FIG 7 (PNG 600 DPI + VECTOR EPS) ---
curves = [
    ("Lite + FDSS (Legacy 5-fold)",       fd["oa_lite_p"].reshape(-1),                     C_ORANGE, "-",  1.9, "o"),
    ("Lite (Legacy 5-fold)",              v11["p_any_v11"].reshape(-1),                    C_BLUE,   "--", 1.6, "s"),
    ("Full + FDSS (Legacy 5-fold)",       fd["oa_full_p"].reshape(-1),                     C_PURPLE, "-.", 1.4, "^"),
    ("Branch 1: SOD+HR (Legacy 5-fold)",  v7["p_any_v7"].reshape(-1),                      C_YELLOW, ":",  1.7, "D"),
    ("Outer-Iso. 5x4 Lite-Residual",      zl["4x_Lite_Residual_Nested"].reshape(-1),       C_TEAL,   "-",  1.9, "P"),
    ("Outer-Iso. 5x4 Lite-Res+FDSS",      zl["4x_Lite_Residual_FDSS_Nested"].reshape(-1),  C_GREEN,  "-.", 1.6, "v"),
    ("Outer-Iso. 5x4 Branch 1",           zl["4x_Branch1_Nested"].reshape(-1),             C_GRAY,   "--", 1.5, "x"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5), dpi=150)
ax_in = ax2.inset_axes([0.08, 0.08, 0.50, 0.45])
for name, sc, col, ls, lw, mk in curves:
    roc = 100.0 * roc_auc_score(yt, sc)
    ap  = 100.0 * average_precision_score(yt, sc)
    fpr, tpr, _ = roc_curve(yt, sc)
    prec, rec, _ = precision_recall_curve(yt, sc)
    lbl = f"{name} ({roc:.2f} / {ap:.2f})"
    ax1.plot(fpr, tpr, color=col, linestyle=ls, lw=lw, marker=mk, ms=3.8, markevery=0.12, label=lbl)
    ax2.plot(rec, prec, color=col, linestyle=ls, lw=lw, marker=mk, ms=3.8, markevery=0.12, label=lbl)
    ax_in.plot(rec, prec, color=col, linestyle=ls, lw=lw, marker=mk, ms=3.1, markevery=0.16)

fpr_30 = 30.0 / float((yt == 0).sum())
ax1.axvline(fpr_30, color="#444444", linestyle=":", lw=1.0)
ax1.text(fpr_30 + 0.005, 0.12, "Retro. pooled\nFP=30 (1.97%)", fontsize=6.6, color="#333333")
ax1.set_xlim(0.0, 0.35); ax1.set_ylim(0.0, 1.02)
ax1.set_xlabel("False Positive Rate (zoomed to 0–0.35)")
ax1.set_ylabel("True Positive Rate (Connector Recall)")
ax1.set_title("(a) Connector-Level ROC Curves", fontweight="bold", loc="left")
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.2)

ax2.set_xlim(0.0, 1.02); ax2.set_ylim(0.0, 1.02)
ax2.set_xlabel("Connector Recall"); ax2.set_ylabel("Precision")
ax2.set_title("(b) Precision–Recall Curves (High-Recall Inset)", fontweight="bold", loc="left")
ax2.grid(True, linestyle="--", alpha=0.35)
ax_in.set_xlim(0.68, 0.90); ax_in.set_ylim(0.65, 0.98)
ax_in.grid(True, linestyle="--", alpha=0.35); ax_in.tick_params(labelsize=6.5)
for sp in ax_in.spines.values():
    sp.set_visible(True); sp.set_linewidth(0.7); sp.set_color("#444444")
ax2.indicate_inset_zoom(ax_in, edgecolor="#666666", lw=0.8)
plt.tight_layout()
# Save vector EPS first, then PNG!
fig.savefig(os.path.join(OUT_DIR, "Fig7.eps"), format="eps", bbox_inches="tight", pad_inches=0.05)
print("  Saved Fig7.eps (vector)", flush=True)
save_rgb_png(fig, os.path.join(OUT_DIR, "Fig7.png"), dpi=600)

# --- FIG 9 (TRUTH-ONLY HEADERS, PER-MODEL OUTCOMES, ACTUAL FOLD-LOCKED THRESHOLD FOR N5x4) ---
M_v7 = v7["M_v7_56x105"]
p_b1 = v7["p_any_v7"]
p_lf = fd["oa_lite_p"]
p_n5 = zl["4x_Lite_Residual_FDSS_Nested"]
bnums = kr["valid_bnums"]

# Extract exact outer-fold locked upper-1.65% thresholds for 4x Lite-Residual+FDSS
fold_thr_n5 = {int(f["outer_fold"]): float(f["locked_thr_165"]) for f in zl_json["tta_4x"]["Lite_Residual_FDSS_Nested"]["per_fold"]}
print("  Outer-fold locked thresholds (N5x4 4x Lite-Res+FDSS):", fold_thr_n5, flush=True)

def thr_at_fp30(sc_2d):
    sc = sc_2d.reshape(-1)
    y  = (Ya.reshape(-1) > 0.5)
    o = np.argsort(-sc, kind="mergesort")
    sc_s, y_s = sc[o], y[o]
    ch = np.r_[np.where(sc_s[:-1] != sc_s[1:])[0], len(sc_s) - 1]
    vi = int(np.where(np.cumsum(~y_s)[ch] <= 30)[0][-1])
    return float(sc_s[ch[vi]])

thr_b1 = thr_at_fp30(p_b1)
thr_lf = thr_at_fp30(p_lf)

def idx_of(bn): return int(np.where(bnums == bn)[0][0])

dmg_tp_candidates = sorted([(p_lf[b, s], b, s) for b in range(179) for s in range(10)
                            if Yd[b, s] > 0.5 and Yb[b, s] < 0.5 and bnums[b] not in (38, 164)], reverse=True)
_, b_dmg_tp, s_dmg_tp = dmg_tp_candidates[2]
deb_fn_candidates = sorted([(p_lf[b, s], b, s) for b in range(179) for s in range(10)
                            if Yb[b, s] > 0.5 and Yd[b, s] < 0.5 and p_lf[b, s] < thr_lf and p_lf[b, s] > 0.08], reverse=True)
_, b_deb_fn, s_deb_fn = deb_fn_candidates[0]
nrm_fp_candidates = sorted([(p_lf[b, s], b, s) for b in range(179) for s in range(10)
                            if Ya[b, s] < 0.5 and p_lf[b, s] >= thr_lf], reverse=True)
_, b_nrm_fp, s_nrm_fp = nrm_fp_candidates[0]

# Ground-truth-only column titles (NO model outcomes in column headers!)
fig9_cols = [
    (idx_of(164), 1, "B164-CN2\nDual Defect (GT+)"),
    (idx_of(87),  5, "B087-CN6\nSolder Ball (GT+)"),
    (b_dmg_tp, s_dmg_tp, f"B{bnums[b_dmg_tp]:03d}-CN{s_dmg_tp+1}\nHousing Damage (GT+)"),
    (idx_of(38),  7, "B038-CN8\nMicro-Crack (GT+)"),
    (b_deb_fn, s_deb_fn, f"B{bnums[b_deb_fn]:03d}-CN{s_deb_fn+1}\nFaint Debris (GT+)"),
    (idx_of(48),  1, "B048-CN2\nGlare Normal (GT-)"),
    (b_nrm_fp, s_nrm_fp, f"B{bnums[b_nrm_fp]:03d}-CN{s_nrm_fp+1}\nNormal Pin (GT-)"),
]

fig, axes = plt.subplots(4, 7, figsize=(13.6, 5.25), dpi=150)
plt.subplots_adjust(left=0.085, right=0.945, top=0.90, bottom=0.04, wspace=0.05, hspace=0.14)
row_names = [
    "Query RGB\n(224x420)",
    "Ref. Median\n& |Q - R|",
    f"Branch 1 Map\n(thr={thr_b1:.3f})",
    f"L+F ({thr_lf:.3f})\nN5x4 (fold-lock)",
]

fig9_meta = {"thr_b1": round(thr_b1, 3), "thr_lf": round(thr_lf, 3), "fold_thr_n5": {str(k): round(v, 4) for k, v in fold_thr_n5.items()}, "cols": []}

for ci, (bi, sl, clbl) in enumerate(fig9_cols):
    bnum = int(bnums[bi]); fold_b = bnum % 5
    tr_nrm = np.where(((bnums % 5) != fold_b) & (Ya[:, sl] < 0.5))[0]
    q_u8 = kr["Q_rgb"][bi, sl].transpose(1, 2, 0)
    r_u8 = np.median(kr["Q_rgb"][tr_nrm, sl], axis=0).astype(np.uint8).transpose(1, 2, 0)
    diff_m = np.abs(q_u8.astype(np.float32) - r_u8.astype(np.float32)).mean(axis=2) / 255.0
    m_raw = M_v7[bi, sl]
    m_b1 = 1.0 / (1.0 + np.exp(-np.clip(np.maximum(m_raw[0], m_raw[1]), -8, 8)))
    m_b1_up = cv2.resize(m_b1.astype(np.float32), (420, 224), interpolation=cv2.INTER_LINEAR)
    qf = q_u8.astype(np.float32) / 255.0; rf = r_u8.astype(np.float32) / 255.0
    sf_res = np.abs((qf - qf.min(axis=2, keepdims=True)) - (rf - rf.min(axis=2, keepdims=True))).mean(axis=2)
    is_pos = Ya[bi, sl] > 0.5
    thr_n5_f = fold_thr_n5[fold_b]

    def status_tag(score, thr):
        pred = score >= thr
        if is_pos and pred:      return "TP", "#00FF66"
        if is_pos and not pred:  return "FN", "#FF5555"
        if not is_pos and pred:  return "FP", "#FF9922"
        return "TN", "#56B4E9"

    ax0 = axes[0, ci]; ax0.imshow(q_u8); ax0.set_title(clbl, fontsize=7.4, fontweight="bold", pad=4)
    if ci == 0: add_scale_bar(ax0, 420, 224, bar_px=60, label="60 px")
    ax1 = axes[1, ci]; im1 = ax1.imshow(diff_m, cmap="inferno", vmin=0.0, vmax=0.22)
    ax2 = axes[2, ci]; im2 = ax2.imshow(m_b1_up, cmap="magma", vmin=0.0, vmax=1.0)
    st_b1, col_b1 = status_tag(p_b1[bi, sl], thr_b1)
    ax2.text(8, 210, f"B1={p_b1[bi, sl]:.3f} [{st_b1}]", color=col_b1, fontsize=6.3, fontweight="bold",
             bbox=dict(facecolor="black", alpha=0.74, edgecolor="none", pad=1.0))
    ax3 = axes[3, ci]; im3 = ax3.imshow(sf_res, cmap="viridis", vmin=0.0, vmax=0.16)
    st_lf, col_lf = status_tag(p_lf[bi, sl], thr_lf)
    st_n5, col_n5 = status_tag(p_n5[bi, sl], thr_n5_f)
    ax3.text(8, 26, f"L+F={p_lf[bi, sl]:.3f} [{st_lf}]", color=col_lf, fontsize=6.1, fontweight="bold",
             bbox=dict(facecolor="black", alpha=0.75, edgecolor="none", pad=1.0))
    ax3.text(8, 210, f"N5x4={p_n5[bi, sl]:.3f} [{st_n5}]", color=col_n5, fontsize=6.1, fontweight="bold",
             bbox=dict(facecolor="black", alpha=0.75, edgecolor="none", pad=1.0))
    fig9_meta["cols"].append({
        "col": ci + 1, "id": f"B{bnum:03d}-CN{sl+1}", "fold": fold_b, "gt": "pos" if is_pos else "neg",
        "b1": round(float(p_b1[bi, sl]), 3), "b1_tag": st_b1,
        "lf": round(float(p_lf[bi, sl]), 3), "lf_tag": st_lf,
        "n5": round(float(p_n5[bi, sl]), 3), "n5_fold_thr": round(thr_n5_f, 4), "n5_tag": st_n5,
    })
    for ri in range(4):
        ax = axes[ri, ci]; ax.set_xticks([]); ax.set_yticks([])
        if ci == 0: ax.set_ylabel(row_names[ri], fontsize=7.1, fontweight="bold", labelpad=5)

for ri, im_h, clb in [(1, im1, "|Q-R|"), (2, im2, "B1 prob"), (3, im3, "Spec-free")]:
    pos = axes[ri, 6].get_position()
    cax = fig.add_axes([pos.x1 + 0.008, pos.y0, 0.011, pos.height])
    cb = fig.colorbar(im_h, cax=cax); cb.ax.tick_params(labelsize=6.3); cb.set_label(clb, fontsize=6.6)
save_rgb_png(fig, os.path.join(OUT_DIR, "Fig9.png"), dpi=600)
json.dump(fig9_meta, open(os.path.join(OUT_DIR, "fig9_meta_v4.json"), "w"), indent=2)
print("FIG 9 META:", json.dumps(fig9_meta, indent=2), flush=True)
