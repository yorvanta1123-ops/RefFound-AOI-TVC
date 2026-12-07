# -*- coding: utf-8 -*-
"""
Regenerate publication-grade TVC figures (Fig1, Fig4, Fig6, Fig7, Fig8, Fig9)
directly from verified RTX A5000 server outputs.
Standards:
  - Springer TVC guidelines: no duplicate in-figure main titles, colorblind-safe
    Okabe-Ito palette, distinct linestyles/markers/hatches, pixel scale bars on
    micrographs, 750 DPI RGB for Fig1 and 600 DPI RGB for Figs 4,6,7,8,9.
  - Zero cherry-picking: Fig1 uses exact same image/shift/mask; Fig7 includes
    Lite+FDSS and True-Nested 5x4 curves with 2-decimal AP; Fig8 separates
    Lot-II (a-c) from VisA (d) with Pixel-AP + Best/Median/Worst VisA samples;
    Fig9 explicitly labels TP/TN/FN(Missed)/FP and uses unified colorbars.
"""
import os, json
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

OUT_DIR = "/home/gongwl/tvc_exp/figures_v2"
os.makedirs(OUT_DIR, exist_ok=True)

def save_rgb_png(fig, path, dpi=600):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    im = Image.open(path)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        if im.mode == "RGBA":
            bg.paste(im, mask=im.split()[3])
        else:
            bg.paste(im)
        im = bg
    im.save(path, format="PNG", dpi=(dpi, dpi))

# House publication typography & clean spines
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

# Okabe-Ito colorblind-safe palette
C_BLUE   = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN  = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY    = "#56B4E9"
C_YELLOW = "#E69F00"
C_BLACK  = "#222222"
C_GRAY   = "#777777"

def add_scale_bar(ax, img_w, img_h, bar_px=50, label="50 px", loc="br", color="white"):
    pad_x = max(8, int(0.04 * img_w))
    pad_y = max(8, int(0.06 * img_h))
    x0 = img_w - pad_x - bar_px if "r" in loc else pad_x
    y0 = img_h - pad_y
    ax.plot([x0, x0 + bar_px], [y0, y0], color="black", lw=3.2, solid_capstyle="butt")
    ax.plot([x0, x0 + bar_px], [y0, y0], color=color, lw=1.8, solid_capstyle="butt")
    ax.text(x0 + bar_px / 2.0, y0 - max(5, int(0.03 * img_h)), label,
            color=color, fontsize=6.5, fontweight="bold", ha="center", va="bottom",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=0.8))

# ==============================================================================
# FIG 1: SAME-IMAGE, SAME-SHIFT (+4, +4 px), SAME-MASK MECHANISM (750 DPI)
# ==============================================================================
print("Generating Fig1.png (750 DPI)...", flush=True)
f1_npz = np.load("/home/gongwl/tvc_exp/tvc_fig1_same_shift_audit.npz")
f1_json = json.load(open("/home/gongwl/tvc_exp/tvc_visa_timing_fig1_audit.json"))["fig1_same_shift_audit"]

fig, axes = plt.subplots(2, 6, figsize=(13.2, 4.15), dpi=150)
plt.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.06, wspace=0.07, hspace=0.22)

col_titles = [
    "(a) Slot Reference $R_m$",
    "(b) Shifted Query $Q_{\\Delta}$\n($\\Delta_x=+4,\\Delta_y=+4$ px)",
    "(c) $|Q_{\\Delta}-R_m|$ Before\nStage-2 (same mask)",
    "(d) $|\\hat{Q}-R_m|$ After\nStage-2 phaseCorr",
    "(e) DINOv2-L ($r=0$)\non same $Q_{\\Delta}$",
    "(f) DINOv2-L ($r=2$)\non same $Q_{\\Delta}$",
]
rows = [
    ("B048_CN2_normal_glare", "Normal Glare\nB048-CN2"),
    ("B087_CN6_solder_ball",  "4-6 px Solder Ball\nB087-CN6"),
]

for ri, (tag, rlabel) in enumerate(rows):
    meta = f1_json[tag]
    ref   = f1_npz[f"{tag}_ref"]
    qsh   = f1_npz[f"{tag}_q_shifted"]
    d_bef = f1_npz[f"{tag}_diff_shifted"]
    d_aft = f1_npz[f"{tag}_diff_recovered"]
    m_r0  = f1_npz[f"{tag}_dino_r0"]
    m_r2  = f1_npz[f"{tag}_dino_r2"]

    panels = [
        (ref,   None,      None, None),
        (qsh,   None,      None, None),
        (d_bef, "inferno", 0.0,  0.22),
        (d_aft, "inferno", 0.0,  0.22),
        (m_r0,  "magma",   0.05, 0.72),
        (m_r2,  "magma",   0.05, 0.72),
    ]
    for ci, (arr, cmap, vmin, vmax) in enumerate(panels):
        ax = axes[ri, ci]
        if cmap is None:
            ax.imshow(arr)
        else:
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#444444")
        if ri == 0:
            ax.set_title(col_titles[ci], fontsize=8.0, fontweight="bold", pad=4)
        if ci == 0:
            ax.set_ylabel(rlabel, fontsize=8.0, fontweight="bold", labelpad=5)
            add_scale_bar(ax, arr.shape[1], arr.shape[0], bar_px=60, label="60 px")
        if ci == 1:
            # Mark peak difference region on B087-CN6 (solder ball) with clear arrow/box
            if ri == 1:
                inner_d = d_aft.copy()
                inner_d[:12, :] = 0; inner_d[-12:, :] = 0; inner_d[:, :12] = 0; inner_d[:, -12:] = 0
                py, px = np.unravel_index(np.argmax(inner_d), inner_d.shape)
                rect = patches.Rectangle((px - 18, py - 18), 36, 36, lw=1.3, edgecolor="#00FF66", facecolor="none")
                ax.add_patch(rect)
                ax.annotate("Defect", xy=(px, py - 19), xytext=(max(35, px - 55), max(22, py - 58)),
                            color="#00FF66", fontsize=6.8, fontweight="bold",
                            arrowprops=dict(arrowstyle="->", color="#00FF66", lw=1.2),
                            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.0))
            else:
                ax.text(8, 22, "Metallic glare", color="#56B4E9", fontsize=6.6, fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.0))
        if ci == 2:
            ax.text(8, 208, f"Int. mean = {meta['interior_mean_diff_shifted']:.4f}",
                    color="white", fontsize=6.6, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.85, edgecolor="none", pad=1.4))
        if ci == 3:
            sx, sy = meta["phaseCorrelate_recovered_xy_px"]
            ax.text(8, 208, f"Int. mean = {meta['interior_mean_diff_after_stage2']:.4f}",
                    color="#7CFC00", fontsize=6.6, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.2))
            ax.text(8, 22, f"Est: ({sx:.2f}, {sy:.2f}) px", color="white", fontsize=6.2,
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.0))
        if ci == 4:
            ax.text(1.5, 22.2, f"Peak = {meta['dino_r0_interior_max']:.3f}",
                    color="white", fontsize=6.6, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.2))
        if ci == 5:
            col_t = "#7CFC00" if ri == 0 else "#FFD700"
            ax.text(1.5, 22.2, f"Peak = {meta['dino_r2_interior_max']:.3f}",
                    color=col_t, fontsize=6.6, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.2))

save_rgb_png(fig, os.path.join(OUT_DIR, "Fig1.png"), dpi=750)

# ==============================================================================
# FIG 4: LOT-II SLOT DISTRIBUTION WITH EXPLICIT CO-OCCURRENCE NOTE (600 DPI)
# ==============================================================================
print("Generating Fig4.png (600 DPI)...", flush=True)
kr = np.load("/home/gongwl/dsp_a5000_exp/v9_local_kref_224x420.npz")
Yd, Yb, Ya, HN = kr["Y_dmg"], kr["Y_deb"], kr["Y_any"], kr["HARD_NEG"]
dmg_only = ((Yd > 0.5) & (Yb < 0.5)).sum(axis=0)
deb_only = ((Yb > 0.5) & (Yd < 0.5)).sum(axis=0)
both_cnt = ((Yd > 0.5) & (Yb > 0.5)).sum(axis=0)
dmg_tot  = (Yd > 0.5).sum(axis=0)
deb_tot  = (Yb > 0.5).sum(axis=0)
glr_tot  = (HN > 0.5).sum(axis=0)

x = np.arange(10)
w = 0.27
fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
b1 = ax.bar(x - w, dmg_tot, w, color=C_ORANGE, edgecolor="black", lw=0.6, hatch="///", label=f"Structural damage (n={int(dmg_tot.sum())}; incl. {int(both_cnt.sum())} dual-label)")
b2 = ax.bar(x,     deb_tot, w, color=C_BLUE,   edgecolor="black", lw=0.6, hatch="...", label=f"Surface debris (n={int(deb_tot.sum())}; incl. {int(both_cnt.sum())} dual-label)")
b3 = ax.bar(x + w, glr_tot, w, color=C_YELLOW, edgecolor="black", lw=0.6, hatch="xxx", label=f"Strong-glare normal (n={int(glr_tot.sum())}; 18/22 on CN2/CN4)")

# Mark dual-label subset counts right above bars where > 0
for i in range(10):
    if dmg_tot[i] > 0:
        ax.text(x[i] - w, dmg_tot[i] + 0.8, str(int(dmg_tot[i])), ha="center", va="bottom", fontsize=6.8, color="#333333")
    if deb_tot[i] > 0:
        ax.text(x[i], deb_tot[i] + 0.8, str(int(deb_tot[i])), ha="center", va="bottom", fontsize=6.8, color="#333333")
    if glr_tot[i] > 0:
        ax.text(x[i] + w, glr_tot[i] + 0.8, str(int(glr_tot[i])), ha="center", va="bottom", fontsize=6.8, color="#333333", fontweight="bold")
    if both_cnt[i] > 0:
        ax.text(x[i] - w/2, max(dmg_tot[i], deb_tot[i]) + 4.2, f"dual:{int(both_cnt[i])}", ha="center", va="bottom", fontsize=6.2, color=C_PURPLE, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([f"CN{i+1}" for i in range(10)], fontweight="bold")
ax.set_ylabel("Number of connectors (count)")
ax.set_xlabel("Connector slot index across 179 registered Lot-II boards (1,790 connectors)")
ax.set_ylim(0, max(dmg_tot.max(), deb_tot.max()) + 16)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
          loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=7.2)
ax.text(0.015, 0.96, "Total: 271 defective = 163 damage-only + 94 debris-only + 14 dual-label\n(dual-label slots are counted in both damage and debris bars)",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.7,
        bbox=dict(facecolor="#F8F9FA", edgecolor="#CCCCCC", boxstyle="round,pad=0.3"))
plt.tight_layout()
save_rgb_png(fig, os.path.join(OUT_DIR, "Fig4.png"), dpi=600)

# ==============================================================================
# FIG 6: REGISTRATION ABLATION + PERTURBATION STRESS TESTS (600 DPI)
# ==============================================================================
print("Generating Fig6.png (600 DPI)...", flush=True)
p10b = json.load(open("/home/gongwl/dsp_a5000_exp/results/dsp_part10b_strict_perfold_a5000.json"))
ra = p10b["registration_ablation"]
st = p10b["signal_stress_test"]

fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), dpi=150)

# (a) Coarse vs Fine registration bar chart
ax = axes[0, 0]
labels_a = ["Branch 1\n(1x TTA)", "Branch 1\n(4x TTA)", "DINOv2-L\n(r=0)", "DINOv2-L\n(r=1)", "Opt+DINO\nProxy"]
coarse_v = [ra["CoarseOnly_Branch1_SOD_HR"]["r30"], ra["CoarseOnly_Branch1_4Flip"]["r30"],
            ra["CoarseOnly_DINOv2L_r0"]["r30"], ra["CoarseOnly_DINOv2L_r1"]["r30"], ra["CoarseOnly_LiteProxy_Fuse"]["r30"]]
fine_v   = [ra["TwoStage_Branch1_SOD_HR"]["r30"], ra["TwoStage_Branch1_4Flip"]["r30"],
            ra["TwoStage_DINOv2L_r0"]["r30"], ra["TwoStage_DINOv2L_r1"]["r30"], ra["TwoStage_LiteProxy_Fuse"]["r30"]]
xa = np.arange(len(labels_a))
ax.bar(xa - 0.19, coarse_v, 0.36, color=C_SKY,  edgecolor="black", lw=0.6, hatch="///", label="Stage-1 Coarse Only")
ax.bar(xa + 0.19, fine_v,   0.36, color=C_BLUE, edgecolor="black", lw=0.6, label="Two-Stage Fine")
for i in range(len(labels_a)):
    ax.text(xa[i] - 0.19, coarse_v[i] + 1.0, f"{coarse_v[i]:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax.text(xa[i] + 0.19, fine_v[i] + 1.0,   f"{fine_v[i]:.1f}",   ha="center", va="bottom", fontsize=6.7, fontweight="bold")
ax.set_xticks(xa); ax.set_xticklabels(labels_a, fontsize=7.5)
ax.set_ylabel("Pooled R@FP30 (%)")
ax.set_ylim(0, 86)
ax.set_title("(a) Stage-1 Coarse vs. Two-Stage Fine Registration", fontweight="bold", loc="left")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(frameon=True, facecolor="white", loc="upper left", fontsize=7.2)

series_cfg = [
    ("LiteProxy_Fuse", "Opt+DINO Proxy (not Lite+FDSS)", C_BLUE,   "-",  "o"),
    ("Branch1_SOD_HR", "Branch 1 (SOD+HR)",              C_ORANGE, "--", "s"),
    ("DINOv2L_r1",     "DINOv2-L Local (r=1)",           C_GREEN,  "-.", "^"),
    ("DINOv2L_r0",     "DINOv2-L Rigid (r=0)",           C_PURPLE, ":",  "D"),
]

# (b) Illumination gain drift (discrete gains tested)
ax = axes[0, 1]
alphas = ["0.65", "0.80", "1.00", "1.25", "1.50"]
x_al = [float(a) for a in alphas]
for k, name, col, ls, mk in series_cfg:
    ys = [st["gain"][a][k]["r30"] for a in alphas]
    ax.plot(x_al, ys, color=col, linestyle=ls, marker=mk, ms=5.0, lw=1.7, label=name)
ax.set_xlabel("Discrete illumination gain $\\alpha \\in \\{0.65, 0.80, 1.00, 1.25, 1.50\\}$")
ax.set_ylabel("Pooled R@FP30 (%)")
ax.set_ylim(0, 86); ax.set_xticks(x_al)
ax.set_title("(b) Illumination Gain Drift (5 Discrete Gains)", fontweight="bold", loc="left")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=6.6)

# (c) AWGN noise
ax = axes[1, 0]
sigmas = ["0", "5", "10", "20"]
x_sg = np.arange(len(sigmas))
for k, name, col, ls, mk in series_cfg:
    ys = [st["awgn"][s][k]["r30"] for s in sigmas]
    ax.plot(x_sg, ys, color=col, linestyle=ls, marker=mk, ms=5.0, lw=1.7, label=name)
ax.set_xticks(x_sg)
ax.set_xticklabels(["0\n(Clean)", "5\n(34 dB)", "10\n(28 dB)", "20\n(22 dB)"])
ax.set_xlabel("8-bit AWGN standard deviation $\\sigma$ (PSNR)")
ax.set_ylabel("Pooled R@FP30 (%)")
ax.set_ylim(0, 86)
ax.set_title("(c) Additive White Gaussian Noise", fontweight="bold", loc="left")
ax.grid(True, linestyle="--", alpha=0.35)

# (d) Per-axis diagonal shift (Delta, Delta)
ax = axes[1, 1]
deltas = ["0", "2", "4", "6"]
x_dl = [0, 2, 4, 6]
for k, name, col, ls, mk in series_cfg:
    ys = [st["shift"][d][k]["r30"] for d in deltas]
    ax.plot(x_dl, ys, color=col, linestyle=ls, marker=mk, ms=5.0, lw=1.7, label=name)
ax.annotate("DINOv2-L (r=1): 31.4%", xy=(6, 31.37), xytext=(3.1, 44.0),
            fontsize=7.0, fontweight="bold", color=C_GREEN,
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1))
ax.annotate("Proxy Fuse drops to 7.0%\n(Branch 1: 1.5%)", xy=(6, 7.01), xytext=(0.25, 4.0),
            fontsize=6.8, fontweight="bold", color=C_ORANGE,
            arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1, connectionstyle="arc3,rad=0.12"),
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="#CCCCCC", pad=1.5))
ax.set_xticks(x_dl)
ax.set_xticklabels(["0\n(0.0 px)", "2\n(2.8 px)", "4\n(5.7 px)", "6\n(8.5 px)"])
ax.set_xlabel("Per-axis diagonal shift $(\\Delta, \\Delta)$ px (Euclidean norm)")
ax.set_ylabel("Pooled R@FP30 (%)")
ax.set_ylim(0, 86)
ax.set_title("(d) Synthetic Per-Axis Shift Stress Test", fontweight="bold", loc="left")
ax.grid(True, linestyle="--", alpha=0.35)

plt.tight_layout()
save_rgb_png(fig, os.path.join(OUT_DIR, "Fig6.png"), dpi=600)

# ==============================================================================
# FIG 7: ROC & PR CURVES INCLUDING LITE+FDSS & TRUE-NESTED 5x4 (600 DPI)
# ==============================================================================
print("Generating Fig7.png (600 DPI)...", flush=True)
v7  = np.load("/home/gongwl/dsp_a5000_exp/oof_npz/v7_grand_dualclass_oof.npz")
v11 = np.load("/home/gongwl/dsp_a5000_exp/oof_npz/v11_grand_dualclass_oof.npz")
v13 = np.load("/home/gongwl/dsp_a5000_exp/oof_npz/v13_grand_dualclass_oof.npz")
fd  = np.load("/home/gongwl/dsp_a5000_exp/results/dsp_part11_fdss_oof.npz")
tn  = np.load("/home/gongwl/tvc_exp/tvc_true_nested_5x4_oofs.npz")

yt = (kr["Y_any"].reshape(-1) > 0.5).astype(int)
curves = [
    ("Lite + FDSS (Primary, Orig.)",      fd["oa_lite_p"].reshape(-1),                     C_ORANGE, "-",  2.0, "o"),
    ("Lite (Branch 1 + Shift, Orig.)",    v11["p_any_v11"].reshape(-1),                    C_BLUE,   "--", 1.7, "s"),
    ("Full + FDSS (Orig.)",               fd["oa_full_p"].reshape(-1),                     C_PURPLE, "-.", 1.5, "^"),
    ("Branch 1: SOD+HR (Orig.)",          v7["p_any_v7"].reshape(-1),                      C_YELLOW, ":",  1.8, "D"),
    ("True-Nested 5x4 Lite-Res+FDSS",     tn["4x_Lite_Residual_FDSS_Nested"].reshape(-1),  C_GREEN,  "-",  1.8, "v"),
    ("True-Nested 5x4 Branch 1",          tn["4x_Branch1_Nested"].reshape(-1),             C_GRAY,   "--", 1.5, "x"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)

# High-recall inset on PR axis
ax_in = ax2.inset_axes([0.08, 0.08, 0.50, 0.45])

for name, sc, col, ls, lw, mk in curves:
    roc = 100.0 * roc_auc_score(yt, sc)
    ap  = 100.0 * average_precision_score(yt, sc)
    fpr, tpr, _ = roc_curve(yt, sc)
    prec, rec, _ = precision_recall_curve(yt, sc)
    lbl = f"{name} ({roc:.2f} / {ap:.2f})"
    ax1.plot(fpr, tpr, color=col, linestyle=ls, lw=lw, marker=mk, ms=3.5, markevery=0.14, label=lbl)
    ax2.plot(rec, prec, color=col, linestyle=ls, lw=lw, marker=mk, ms=3.5, markevery=0.14, label=lbl)
    ax_in.plot(rec, prec, color=col, linestyle=ls, lw=lw, marker=mk, ms=3.0, markevery=0.18)

# Mark retrospective pooled FP=30 line on ROC (FPR = 30/1519 = 1.97%)
fpr_30 = 30.0 / float((yt == 0).sum())
ax1.axvline(fpr_30, color="#444444", linestyle=":", lw=1.0)
ax1.text(fpr_30 + 0.005, 0.12, "Retro. pooled\nFP=30 (1.97%)", fontsize=6.6, color="#333333")
ax1.set_xlim(0.0, 0.35); ax1.set_ylim(0.0, 1.02)
ax1.set_xlabel("False Positive Rate (zoomed to 0–0.35)")
ax1.set_ylabel("True Positive Rate (Connector Recall)")
ax1.set_title("(a) Connector-Level ROC Curves", fontweight="bold", loc="left")
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)

ax2.set_xlim(0.0, 1.02); ax2.set_ylim(0.0, 1.02)
ax2.set_xlabel("Connector Recall")
ax2.set_ylabel("Precision")
ax2.set_title("(b) Precision–Recall Curves (High-Recall Inset)", fontweight="bold", loc="left")
ax2.grid(True, linestyle="--", alpha=0.35)

ax_in.set_xlim(0.68, 0.90); ax_in.set_ylim(0.65, 0.98)
ax_in.grid(True, linestyle="--", alpha=0.35)
ax_in.tick_params(labelsize=6.5)
for sp in ax_in.spines.values():
    sp.set_visible(True); sp.set_linewidth(0.7); sp.set_color("#444444")
ax2.indicate_inset_zoom(ax_in, edgecolor="#666666", lw=0.8)

plt.tight_layout()
save_rgb_png(fig, os.path.join(OUT_DIR, "Fig7.png"), dpi=600)

# ==============================================================================
# FIG 8: LOT-II MECHANISM (a-c) SEPARATED FROM VisA EXTERNAL VERIFICATION (d)
# ==============================================================================
print("Generating Fig8.png (600 DPI)...", flush=True)
tvc_res = json.load(open("/home/gongwl/tvc_exp/tvc_a5000_results.json"))
vis_s   = np.load("/home/gongwl/tvc_exp/tvc_visual_samples.npz")
va_json = json.load(open("/home/gongwl/tvc_exp/tvc_visa_timing_fig1_audit.json"))["visa_unified_audit"]
va_npz  = np.load("/home/gongwl/tvc_exp/tvc_visa_audit_vis.npz")

fig = plt.figure(figsize=(11.6, 9.2), dpi=150)
outer_gs = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.04], hspace=0.36, left=0.055, right=0.985, top=0.915, bottom=0.055)

# Top half: Lot-II (a, b, c)
top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer_gs[0], width_ratios=[1.05, 1.05, 1.25], wspace=0.26)

# (a) Backbone layer depth on Lot-II
ax_a = fig.add_subplot(top_gs[0, 0])
e1 = tvc_res["tvc_exp1_layer_depth_geometry"]
x_pos = [0, 1, 2, 3]
dl_pr = [e1["DINOv2-L_24x45_blk5_r2"]["pr"], e1["DINOv2-L_24x45_blk11_r2"]["pr"], e1["DINOv2-L_24x45_blk17_r2"]["pr"], e1["DINOv2-L_24x45_blk23_r2"]["pr"]]
db_pr = [e1["DINOv2-B_16x30_blk2_r1"]["pr"], e1["DINOv2-B_16x30_blk5_r1"]["pr"], e1["DINOv2-B_16x30_blk8_r1"]["pr"], e1["DINOv2-B_16x30_blk11_r1"]["pr"]]
ax_a.plot(x_pos, dl_pr, color=C_BLUE,   marker="o", lw=1.8, label="DINOv2-L (24x45, r=2)")
ax_a.plot(x_pos, db_pr, color=C_ORANGE, marker="s", linestyle="--", lw=1.7, label="DINOv2-B (16x30, r=1)")
ax_a.scatter([1.5, 2.5], [e1["WRN50-2_28x53_L2_r2"]["pr"], e1["WRN50-2_14x27_L3_r1"]["pr"]], color=C_GREEN, marker="^", s=46, zorder=5, label="WRN50-2 (Stg 2/3)")
ax_a.scatter([1.5, 2.5], [e1["ConvNeXt-B_28x52_s2_r2"]["pr"], e1["ConvNeXt-B_14x26_s3_r1"]["pr"]], color=C_PURPLE, marker="D", s=42, zorder=5, label="ConvNeXt-B (Stg 2/3)")
ax_a.set_xticks(x_pos); ax_a.set_xticklabels(["Early\n(b2/5)", "Mid-1\n(b5/11)", "Mid-2\n(b8/17)", "Final\n(b11/23)"], fontsize=7.3)
ax_a.set_ylabel("Connector AP (%) on Lot-II")
ax_a.set_ylim(25, 68)
ax_a.set_title("(a) Lot-II: Frozen Backbone Depth", fontweight="bold", loc="left")
ax_a.grid(True, linestyle="--", alpha=0.35)
ax_a.legend(loc="lower left", frameon=True, facecolor="white", fontsize=6.4)

# (b) FDSS physical cue ablation
ax_b = fig.add_subplot(top_gs[0, 1])
e2 = tvc_res["tvc_exp2_fdss_physical_ablation"]
v_keys = ["A_Spatial_LumDiff_Only", "B_Plus_Dichromatic_Diffuse", "C_Plus_HaarDWT_FFT_Only", "D_Dichromatic_Plus_HaarDWT_FFT", "E_Full_FDSS_Plus_GlareMining"]
v_lbls = ["A\nLum", "B\n+Dichr", "C\n+Wave/FFT", "D\nFull Cue", "E\n+3.5x/OHEM"]
xb = np.arange(5)
pr_v  = [e2[k]["pr"] for k in v_keys]
r30_v = [e2[k]["r30"] for k in v_keys]
ax_b.bar(xb - 0.19, pr_v,  0.36, color=C_BLUE,   edgecolor="black", lw=0.6, label="AP (%)")
ax_b.bar(xb + 0.19, r30_v, 0.36, color=C_ORANGE, edgecolor="black", lw=0.6, hatch="///", label="R@FP30 (%)")
for i in range(5):
    ax_b.text(xb[i] - 0.19, pr_v[i] + 1.2,  f"{pr_v[i]:.1f}",  ha="center", va="bottom", fontsize=6.4)
    ax_b.text(xb[i] + 0.19, r30_v[i] + 1.2, f"{r30_v[i]:.1f}", ha="center", va="bottom", fontsize=6.4)
ax_b.set_xticks(xb); ax_b.set_xticklabels(v_lbls, fontsize=7.0)
ax_b.set_ylabel("Metric (%) on Lot-II (4x TTA)")
ax_b.set_ylim(0, 102)
ax_b.set_title("(b) Lot-II: FDSS Cue Ablation", fontweight="bold", loc="left")
ax_b.grid(axis="y", linestyle="--", alpha=0.35)
ax_b.legend(loc="upper left", frameon=True, facecolor="white", fontsize=6.8)

# (c) FDSS visual decomposition (2 real connectors x 3 maps)
c_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=top_gs[0, 2], wspace=0.06, hspace=0.14)
c_samples = [("B048_CN2_HardGlare", "Glare\nB048-CN2"), ("B087_CN6_SolderBall", "Debris\nB087-CN6")]
c_cols = ["Query", "Spec. Gate", "DWT+SF"]
for ri, (sk, slbl) in enumerate(c_samples):
    q_im = vis_s[f"{sk}_q"]
    sp_m = vis_s[f"{sk}_spec"]
    dw_m = vis_s[f"{sk}_dwt_sf"]
    for ci, (arr, cm) in enumerate([(q_im, None), (sp_m, "magma"), (dw_m, "inferno")]):
        ax_c = fig.add_subplot(c_gs[ri, ci])
        if cm is None:
            ax_c.imshow(arr)
            if ri == 0:
                add_scale_bar(ax_c, arr.shape[1], arr.shape[0], bar_px=80, label="80 px")
        else:
            ax_c.imshow(arr, cmap=cm, aspect="auto")
        ax_c.set_xticks([]); ax_c.set_yticks([])
        if ri == 0:
            ax_c.set_title(c_cols[ci], fontsize=7.6, fontweight="bold", pad=3)
        if ci == 0:
            ax_c.set_ylabel(slbl, fontsize=7.0, fontweight="bold", labelpad=3)
fig.text(0.81, 0.928, "(c) Lot-II: FDSS Visual Decomposition", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

# Bottom half: Public VisA PCB External Verification (d) — Curves + Best/Median/Worst samples
bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer_gs[1], width_ratios=[1.05, 1.95], wspace=0.18)

ax_d1 = fig.add_subplot(bot_gs[0, 0])
rs = [0, 1, 2, 3]
fk3 = va_json["full_bank_k3"]
iap_b2 = [fk3[f"r{r}"]["macro_avg_4pcb"]["img_top3_border2"]["ap"] for r in rs]
iap_t6 = [fk3[f"r{r}"]["macro_avg_4pcb"]["img_top6_full"]["ap"] for r in rs]
pauroc = [fk3[f"r{r}"]["macro_avg_4pcb"]["pixel_auroc"] for r in rs]
aupro  = [fk3[f"r{r}"]["macro_avg_4pcb"]["normalized_aupro_030"] for r in rs]
pap    = [fk3[f"r{r}"]["macro_avg_4pcb"]["pixel_ap"] for r in rs]

ax_d1.plot(rs, iap_b2, color=C_BLUE,   marker="o", lw=1.9, label="Image-AP (top-3, b=2)")
ax_d1.plot(rs, iap_t6, color=C_SKY,    marker="s", linestyle="--", lw=1.4, label="Image-AP (top-6, full)")
ax_d1.plot(rs, pauroc, color=C_GREEN,  marker="^", linestyle="-.", lw=1.5, label="Pixel-AUROC")
ax_d1.plot(rs, aupro,  color=C_PURPLE, marker="D", linestyle=":",  lw=1.7, label="norm. AUPRO@0.30")
ax_d1.set_xticks(rs); ax_d1.set_xticklabels(["r=0\n(0 px)", "r=1\n(±14 px)", "r=2\n(±28 px)", "r=3\n(±42 px)"])
ax_d1.set_ylabel("Image-AP / P-AUROC / norm. AUPRO@0.30 (%)")
ax_d1.set_ylim(82, 101)
ax_d1.set_xlabel("VisA local shift search radius ($K_{\\mathrm{nn}}=3$, 4-PCB macro-avg)")
ax_d1.set_title("(d1) Public VisA: Radius Sweep (incl. Pixel-AP)", fontweight="bold", loc="left")
ax_d1.grid(True, linestyle="--", alpha=0.35)

# Secondary y-axis for Pixel-AP so its peak at r=2 (40.70%) vs r=3 (40.20%) is unmistakably visible!
ax_d1r = ax_d1.twinx()
ax_d1r.spines["right"].set_visible(True)
ax_d1r.plot(rs, pap, color=C_ORANGE, marker="*", ms=7.5, lw=2.0, label="Pixel-AP (right axis)")
for r_i, val in zip(rs, pap):
    dy_lbl = -1.65 if r_i == 2 else 0.70
    va_lbl = "top" if r_i == 2 else "bottom"
    ax_d1r.text(r_i, val + dy_lbl, f"{val:.2f}%", ha="center", va=va_lbl, fontsize=6.7, color=C_ORANGE, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.80, edgecolor="none", pad=0.5))
ax_d1r.set_ylabel("Pixel-AP (%)", color=C_ORANGE)
ax_d1r.tick_params(axis="y", labelcolor=C_ORANGE)
ax_d1r.set_ylim(28, 45)
h1, l1 = ax_d1.get_legend_handles_labels()
h2, l2 = ax_d1r.get_legend_handles_labels()
ax_d1.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.3)

# (d2) Transparent Best / Median / Low-Gain VisA Visual Examples (3 rows x 3 cols: RGB+GT, r=0, r=2)
d2_gs = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=bot_gs[0, 1], wspace=0.05, hspace=0.14)
# Pick 3 distinct PCBs across Best, Median, and Worst/Failure contrast gain
vis_triplets = [
    ("pcb4", "best",   "High gain\n(VisA pcb4)"),
    ("pcb1", "median", "Median gain\n(VisA pcb1)"),
    ("pcb3", "worst",  "Low/fail gain\n(VisA pcb3)"),
]
sel_log = va_json["sample_selection_log"]
for ri, (pcb, tier, rlbl) in enumerate(vis_triplets):
    rgb = va_npz[f"visa_{pcb}_{tier}_rgb"]
    gt  = va_npz[f"visa_{pcb}_{tier}_gt"]
    r0m = va_npz[f"visa_{pcb}_{tier}_r0"]
    r2m = va_npz[f"visa_{pcb}_{tier}_r2"]
    vmax_v = max(float(np.percentile(r0m, 99.5)), float(np.percentile(r2m, 99.5)), 0.1)
    # Draw GT contour on RGB
    rgb_gt = rgb.copy()
    cnts, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb_gt, cnts, -1, (0, 255, 80), 2)
    info = sel_log[pcb][tier]

    for ci, (arr, cm) in enumerate([(rgb_gt, None), (r0m, "magma"), (r2m, "magma")]):
        ax_v = fig.add_subplot(d2_gs[ri, ci])
        if cm is None:
            ax_v.imshow(arr)
            if ri == 0:
                add_scale_bar(ax_v, arr.shape[1], arr.shape[0], bar_px=40, label="40 px")
        else:
            ax_v.imshow(arr, cmap=cm, vmin=0.0, vmax=vmax_v)
        ax_v.set_xticks([]); ax_v.set_yticks([])
        if ri == 0:
            col_h = ["(d2) VisA RGB + GT", "Rigid (r=0)", "Local Shift (r=2)"][ci]
            ax_v.set_title(col_h, fontsize=7.8, fontweight="bold", pad=3)
        if ci == 0:
            ax_v.set_ylabel(rlbl, fontsize=7.0, fontweight="bold", labelpad=3)
        if ci == 1:
            ax_v.text(5, 246, f"ratio={info['s0']:.2f}", color="white", fontsize=6.4,
                      bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=0.8))
        if ci == 2:
            ax_v.text(5, 246, f"ratio={info['s2']:.2f} ({info['gain']:+.2f})", color="#FFD700", fontsize=6.4,
                      bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=0.8))

# Section divider banners positioned cleanly in open vertical margins
fig.text(0.51, 0.982, "Lot-II Self-Collected PCBA Analysis (Panels a–c)", ha="center", va="top", fontsize=9.4, fontweight="bold", color="#111111")
fig.text(0.51, 0.482, "Public VisA PCB External Mechanism Verification (Panel d; VisA images/masks CC BY 4.0, author-generated overlays)", ha="center", va="top", fontsize=9.1, fontweight="bold", color="#111111")
save_rgb_png(fig, os.path.join(OUT_DIR, "Fig8.png"), dpi=600)

# ==============================================================================
# FIG 9: QUALITATIVE HEATMAPS WITH LITE+FDSS, EXPLICIT TP/TN/FN/FP & UNIFIED SCALES
# ==============================================================================
print("Generating Fig9.png (600 DPI)...", flush=True)
M_v7  = v7["M_v7_56x105"]           # (179, 10, 2, 56, 105)
p_b1  = v7["p_any_v7"]              # (179, 10)
p_lf  = fd["oa_lite_p"]             # (179, 10) Lite+FDSS primary
p_tn  = tn["4x_Lite_Residual_FDSS_Nested"]  # (179, 10) True-Nested 5x4
p_full= v13["p_any_v13"]            # (179, 10) Full (no FDSS)
bnums = kr["valid_bnums"]

# Compute pooled FP<=30 threshold for Lite+FDSS and Branch 1
def thr_at_fp30(sc_2d):
    sc = sc_2d.reshape(-1)
    y  = (kr["Y_any"].reshape(-1) > 0.5)
    o = np.argsort(-sc, kind="mergesort")
    v = np.where(np.cumsum(~y[o]) <= 30)[0][-1]
    return float(sc[o[v]])

thr_b1   = thr_at_fp30(p_b1)
thr_lf   = thr_at_fp30(p_lf)
thr_full = thr_at_fp30(p_full)
thr_tn   = thr_at_fp30(p_tn)
print(f"  Fig9 FP<=30 thresholds: B1={thr_b1:.3f}, Lite+FDSS={thr_lf:.3f}, Full={thr_full:.3f}, TrueNested={thr_tn:.3f}", flush=True)

# Pick 7 transparent, diagnostic Lot-II connectors covering:
# 1. Damage TP (B164-CN2 dual)
# 2. Debris TP (B087-CN6 solder ball)
# 3. Damage TP (high score)
# 4. Missed FN (B038-CN8 explicitly labeled FN!)
# 5. Another Missed FN (ultra-faint debris)
# 6. Normal Strong-Glare TN (B048-CN2 suppressed by FDSS!)
# 7. Normal False Positive FP (B055-CN4 glare FA)
def idx_of(bn):
    return int(np.where(bnums == bn)[0][0])

# Find a clear high-score damage TP and an ultra-faint debris FN (below thr_lf)
dmg_tp_candidates = [(p_lf[b, s], b, s) for b in range(179) for s in range(10)
                     if Yd[b, s] > 0.5 and Yb[b, s] < 0.5 and bnums[b] not in (38, 164)]
dmg_tp_candidates.sort(reverse=True)
_, b_dmg_tp, s_dmg_tp = dmg_tp_candidates[2]

deb_fn_candidates = [(p_lf[b, s], b, s) for b in range(179) for s in range(10)
                     if Yb[b, s] > 0.5 and Yd[b, s] < 0.5 and p_lf[b, s] < thr_lf and p_lf[b, s] > 0.08]
deb_fn_candidates.sort(reverse=True)
_, b_deb_fn, s_deb_fn = deb_fn_candidates[0]

# Find a normal false positive at FP<=30 for Lite+FDSS
nrm_fp_candidates = [(p_lf[b, s], b, s) for b in range(179) for s in range(10)
                     if Ya[b, s] < 0.5 and p_lf[b, s] >= thr_lf]
nrm_fp_candidates.sort(reverse=True)
_, b_nrm_fp, s_nrm_fp = nrm_fp_candidates[0]

fig9_cols = [
    (idx_of(164), 1, "B164-CN2\nDual Defect"),
    (idx_of(87),  5, "B087-CN6\nSolder Ball (TN5x4 TP)"),
    (b_dmg_tp, s_dmg_tp, f"B{bnums[b_dmg_tp]:03d}-CN{s_dmg_tp+1}\nHousing Damage"),
    (idx_of(38),  7, "B038-CN8\nMicro-Crack (FN)"),
    (b_deb_fn, s_deb_fn, f"B{bnums[b_deb_fn]:03d}-CN{s_deb_fn+1}\nFaint Debris (FN)"),
    (idx_of(48),  1, "B048-CN2\nGlare Normal (TN)"),
    (b_nrm_fp, s_nrm_fp, f"B{bnums[b_nrm_fp]:03d}-CN{s_nrm_fp+1}\nNormal FA (FP)"),
]

fig, axes = plt.subplots(4, 7, figsize=(13.6, 5.2), dpi=150)
plt.subplots_adjust(left=0.075, right=0.945, top=0.90, bottom=0.04, wspace=0.05, hspace=0.14)

row_names = [
    "Query RGB\n(224x420)",
    "Ref. Median\n& |Q - R|",
    "Branch 1 Map\n(SOD+HR)",
    "Lite + FDSS\n(Primary & TN5x4)",
]

# Precompute per-fold training median for each selected slot (zero leakage)
for ci, (bi, sl, clbl) in enumerate(fig9_cols):
    bnum = int(bnums[bi])
    fold_b = bnum % 5
    tr_nrm = np.where(((bnums % 5) != fold_b) & (Ya[:, sl] < 0.5))[0]
    q_u8 = kr["Q_rgb"][bi, sl].transpose(1, 2, 0)
    r_u8 = np.median(kr["Q_rgb"][tr_nrm, sl], axis=0).astype(np.uint8).transpose(1, 2, 0)
    diff_m = np.abs(q_u8.astype(np.float32) - r_u8.astype(np.float32)).mean(axis=2) / 255.0

    # Branch 1 heatmap normalized to fixed shared [0, 1] via sigmoid
    m_raw = M_v7[bi, sl]
    m_b1 = 1.0 / (1.0 + np.exp(-np.clip(np.maximum(m_raw[0], m_raw[1]), -8, 8)))
    m_b1_up = cv2.resize(m_b1.astype(np.float32), (420, 224), interpolation=cv2.INTER_LINEAR)

    # Specular-attenuated difference map (same fixed [0, 0.25] shared scale across all columns!)
    qf = q_u8.astype(np.float32) / 255.0
    rf = r_u8.astype(np.float32) / 255.0
    q_sf = qf - qf.min(axis=2, keepdims=True)
    r_sf = rf - rf.min(axis=2, keepdims=True)
    sf_res = np.abs(q_sf - r_sf).mean(axis=2)

    is_pos = Ya[bi, sl] > 0.5
    def status_tag(score, thr):
        pred = score >= thr
        if is_pos and pred:      return "TP", "#00FF66"
        if is_pos and not pred:  return "FN (Miss)", "#FF4444"
        if not is_pos and pred:  return "FP (FA)", "#FF8800"
        return "TN", "#56B4E9"

    # Row 0: Query RGB
    ax0 = axes[0, ci]
    ax0.imshow(q_u8)
    ax0.set_title(clbl, fontsize=7.6, fontweight="bold", pad=4)
    if ci == 0:
        add_scale_bar(ax0, 420, 224, bar_px=60, label="60 px")

    # Row 1: Pixel difference on shared [0, 0.22]
    ax1 = axes[1, ci]
    im1 = ax1.imshow(diff_m, cmap="inferno", vmin=0.0, vmax=0.22)

    # Row 2: Branch 1 spatial probability map on shared [0, 1]
    ax2 = axes[2, ci]
    im2 = ax2.imshow(m_b1_up, cmap="magma", vmin=0.0, vmax=1.0)
    st_b1, col_b1 = status_tag(p_b1[bi, sl], thr_b1)
    ax2.text(8, 210, f"B1={p_b1[bi, sl]:.3f} [{st_b1}]", color=col_b1, fontsize=6.4, fontweight="bold",
             bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=1.0))

    # Row 3: Specular-attenuated map on shared [0, 0.16] + Lite+FDSS & True-Nested 5x4 scores
    ax3 = axes[3, ci]
    im3 = ax3.imshow(sf_res, cmap="viridis", vmin=0.0, vmax=0.16)
    st_lf, col_lf = status_tag(p_lf[bi, sl], thr_lf)
    st_tn, _      = status_tag(p_tn[bi, sl], thr_tn)
    ax3.text(8, 26, f"L+F={p_lf[bi, sl]:.3f} [{st_lf}]", color=col_lf, fontsize=6.3, fontweight="bold",
             bbox=dict(facecolor="black", alpha=0.72, edgecolor="none", pad=1.0))
    ax3.text(8, 210, f"TN5x4={p_tn[bi, sl]:.3f} [{st_tn}]", color="white", fontsize=6.1,
             bbox=dict(facecolor="black", alpha=0.68, edgecolor="none", pad=1.0))

    for ri in range(4):
        ax = axes[ri, ci]
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(row_names[ri], fontsize=7.4, fontweight="bold", labelpad=5)

# Shared colorbars on right margin for rows 1, 2, 3
for ri, im_h, clb in [(1, im1, "|Q-R|"), (2, im2, "B1 prob"), (3, im3, "Spec-free")]:
    pos = axes[ri, 6].get_position()
    cax = fig.add_axes([pos.x1 + 0.008, pos.y0, 0.011, pos.height])
    cb = fig.colorbar(im_h, cax=cax)
    cb.ax.tick_params(labelsize=6.3)
    cb.set_label(clb, fontsize=6.6)

save_rgb_png(fig, os.path.join(OUT_DIR, "Fig9.png"), dpi=600)

print("ALL 5 REGENERATED FIGURES SAVED TO", OUT_DIR, flush=True)
for fn in sorted(os.listdir(OUT_DIR)):
    fp = os.path.join(OUT_DIR, fn)
    im_c = cv2.imread(fp)
    print(f"  {fn}: shape={im_c.shape}, size={os.path.getsize(fp)/1024:.0f} KB", flush=True)
