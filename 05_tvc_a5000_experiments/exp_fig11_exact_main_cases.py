# -*- coding: utf-8 -*-
"""Extract outer-fold isolated 5x4 nested CV (4x TTA) qualitative diagnostic maps
for the seven Lot-II connectors shown in Fig. 11 under exact per-fold locked 1.65% thresholds.

Environment variables (portable paths):
  DSP_BASE     : base directory containing v9_local_kref_224x420.npz and v7_tool/ (default: ./lot2_data)
  V7_TOOL_DIR  : directory containing infer_ro_back_v7.py and weights/ (default: $DSP_BASE/v7_tool)
  LOT2_RAW_DIR : directory containing raw 20 MP Lot-II PNGs (default: ./lot2_raw_pngs)
  LOT2_OUT_DIR : directory containing CSV/outputs (default: ./lot2_outputs)
  LOT2_WT_DIR  : directory containing extracted outer-fold weights from Release v1.0-tvc-submission
"""
import os, sys, re, glob, json, csv, time
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
import timm

BASE    = os.environ.get("DSP_BASE", "./lot2_data")
V7_TOOL = os.environ.get("V7_TOOL_DIR", os.path.join(BASE, "v7_tool"))
RAW_DIR = os.environ.get("LOT2_RAW_DIR", "./lot2_raw_pngs")
OUT_DIR = os.environ.get("LOT2_OUT_DIR", "./lot2_outputs")
WT_DIR  = os.environ.get("LOT2_WT_DIR", os.path.join(OUT_DIR, "zero_leak_5x4_outer_weights"))
sys.path.insert(0, V7_TOOL)
from infer_ro_back_v7 import imread_unicode, grad_mag_f32, BoardAligner, FullResCenterNetFPNV7

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t0 = time.time()

# Seven connectors audited directly from 08_results_json/tvc_zero_leak_5x4_per_connector_scores.csv
CASES = [
    ("B164", "CN2",  "Joint TP (Dmg+Deb)"),
    ("B021", "CN6",  "Opt-FN Recovered (Deb)"),
    ("B154", "CN2",  "Opt-FN Recovered (Dmg)"),
    ("B068", "CN2",  "Glare Opt-FP Eliminated"),
    ("B118", "CN10", "Glare Opt-FP Eliminated"),
    ("B127", "CN4",  "Newly Missed (TP->FN)"),
    ("B038", "CN8",  "Shared Hard FN (4-6px)"),
]

csv_path = os.environ.get("LOT2_SCORE_CSV", os.path.join(OUT_DIR, "tvc_zero_leak_5x4_per_connector_scores.csv"))
csv_rows = {}
with open(csv_path, encoding="utf-8") as fp:
    for r in csv.DictReader(fp):
        csv_rows[(r["board_id"], r["slot_name"])] = r

kr_meta = np.load(os.path.join(BASE, "v9_local_kref_224x420.npz"))
valid_bnums = kr_meta["valid_bnums"].astype(np.int32)
Y_any = kr_meta["Y_any"].astype(np.float32)
del kr_meta
N, R = Y_any.shape
bnum_to_idx = {int(b): i for i, b in enumerate(valid_bnums)}

png_map = {}
for p in sorted(glob.glob(os.path.join(RAW_DIR, "*26B4*BACK*.png"))):
    m = re.search(r"-(\d+)-BACK", os.path.basename(p))
    if m:
        png_map[int(m.group(1))] = p

weights_dir = os.path.join(V7_TOOL, "weights")
ref_npz = np.load(os.path.join(weights_dir, "v7_reference_pack.npz"), allow_pickle=True)
sites = {s["refdes"]: s for s in json.loads(str(ref_npz["sites_json"]))}
refs = list(ref_npz["refs"])
ref_to_s = {r: i for i, r in enumerate(refs)}
anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
ref_pack_dummy = {k: ref_npz[k] for k in ref_npz.files}
del ref_npz

PAD180 = 28; H_C, W_C = 230, 430
al = BoardAligner(anchor_path, ref_pack_dummy)


def stage1_board_slots(bnum, slot_list):
    im = imread_unicode(png_map[bnum])
    M, is_rot, _ = al.register_board(im)
    out = {}
    for s in slot_list:
        sb = sites[refs[s]]["box"]
        M_p = M.copy(); M_p[0, 2] -= (sb[0] - PAD180); M_p[1, 2] -= (sb[1] - PAD180)
        pp = cv2.warpAffine(im, M_p, (W_C + 2 * PAD180, H_C + 2 * PAD180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[s] = (pp, is_rot)
    return out


def stage2_align_slot(padded_ri, is_rot, tpl_grad, rot_gray):
    if not is_rot:
        center = padded_ri[PAD180:PAD180 + H_C, PAD180:PAD180 + W_C]
        g_cur = grad_mag_f32(center) * hann
        (dx, dy), _ = cv2.phaseCorrelate(tpl_grad, g_cur)
        sx, sy = float(np.clip(-dx, -10.0, 10.0)), float(np.clip(-dy, -10.0, 10.0))
        M_sub = np.array([[1.0, 0.0, -PAD180 + sx], [0.0, 1.0, -PAD180 + sy]], dtype=np.float64)
    else:
        pg = cv2.cvtColor(padded_ri, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(pg, rot_gray, cv2.TM_CCOEFF_NORMED)
        _, _, _, (mx, my) = cv2.minMaxLoc(res)
        M_sub = np.array([[1.0, 0.0, -float(mx)], [0.0, 1.0, -float(my)]], dtype=np.float64)
    fine_230 = cv2.warpAffine(padded_ri, M_sub, (W_C, H_C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return fine_230[3:227, 5:425, ::-1].copy().transpose(2, 0, 1).astype(np.float32) / 255.0


def phot_norm(q, M_phot_s):
    ml = M_phot_s.mean(axis=0); mv = (ml > 0.031) & (ml < 0.667)
    ql = q.mean(axis=0); vm = mv & (ql > 0.031) & (ql < 0.667)
    g = float(np.clip(float((ml * vm).sum()) / max(float((ql * vm).sum()), 1e-3), 0.65, 1.55)) if int(vm.sum()) > 200 else 1.0
    return np.clip(q * g, 0.0, 1.0)


sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0
sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 4.0


def build_17ch_gpu(q, m, mad):
    ql = q.mean(dim=1, keepdim=True); ml = m.mean(dim=1, keepdim=True)
    vm = ((ql > 0.031) & (ql < 0.667) & (ml > 0.031) & (ml < 0.667)).float()
    gain = ((ml * vm).sum(dim=(2, 3), keepdim=True) / (ql * vm).sum(dim=(2, 3), keepdim=True).clamp_min(1e-3)).clamp(0.65, 1.55)
    qn = (q * gain).clamp(0.0, 1.0)
    diff = (qn - m) * (255.0 / 42.0)
    q_hp = qn - F.avg_pool2d(F.avg_pool2d(qn, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    m_hp = m - F.avg_pool2d(F.avg_pool2d(m, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
    hp_diff = ((q_hp - m_hp) * 6.0).clamp(-3.5, 3.5)
    qg = qn.mean(dim=1, keepdim=True); mg = m.mean(dim=1, keepdim=True)
    q_ed = torch.sqrt(F.conv2d(qg, sobel_x, padding=1) ** 2 + F.conv2d(qg, sobel_y, padding=1) ** 2 + 1e-6)
    m_ed = torch.sqrt(F.conv2d(mg, sobel_x, padding=1) ** 2 + F.conv2d(mg, sobel_y, padding=1) ** 2 + 1e-6)
    ed_diff = ((q_ed - m_ed).abs() * 5.0).clamp(0.0, 4.0)
    zdiff = ((qn - m).abs().mean(dim=1, keepdim=True) / mad / 3.0).clamp(0.0, 4.0)
    return qn, torch.cat([qn, m, F.relu(diff).clamp(0.0, 4.0), F.relu(-diff).clamp(0.0, 4.0), hp_diff, ed_diff, zdiff], dim=1)


IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IM_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
DINO = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=(336, 630)).half().eval()


@torch.no_grad()
def dino_feats(imgs_nchw):
    DINO.to(device)
    outs_all = []
    for i in range(0, len(imgs_nchw), 4):
        x = torch.from_numpy(imgs_nchw[i:i + 4]).to(device)
        x = F.interpolate(x, size=(336, 630), mode="bilinear", align_corners=False)
        x = ((x - IM_MEAN) / IM_STD).half()
        o = DINO.forward_intermediates(x, indices=[11, 17], intermediates_only=True)
        fc = F.normalize(0.5 * (F.normalize(o[0].float(), dim=1) + F.normalize(o[1].float(), dim=1)), dim=1).half().cpu()
        outs_all.append(fc)
    DINO.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(outs_all, dim=0).to(device)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    needed_slots = sorted(set(ref_to_s[sn] for _, sn, _ in CASES))
    padded_sub = {s: np.zeros((N, H_C + 2 * PAD180, W_C + 2 * PAD180, 3), dtype=np.uint8) for s in needed_slots}
    rot_all = np.zeros(N, dtype=bool)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, res in ex.map(lambda idx: (idx, stage1_board_slots(int(valid_bnums[idx]), needed_slots)), range(N)):
            for s in needed_slots:
                padded_sub[s][i] = res[s][0]
                rot_all[i] = res[s][1]

    bundle = {}
    shifts = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
    H, W = 24, 45; HW = H * W
    idx_all = torch.arange(HW, device=device)
    yy_all, xx_all = idx_all // W, idx_all % W

    for bid, sname, role in CASES:
        r = csv_rows[(bid, sname)]
        f = int(r["outer_fold"])
        bi = bnum_to_idx[int(bid[1:])]
        s = ref_to_s[sname]

        tp = np.load(os.path.join(WT_DIR, f"outer_fold{f}_preproc_templates.npz"))
        tpl_grad, rot_gray, M_phot_s, med_s, mad_s = tp["tpl_grad_0"][s], tp["rot_gray_180"][s], tp["M_phot"][s], tp["med_t"][s], tp["mad_t"][s]

        q_raw = stage2_align_slot(padded_sub[s][bi], bool(rot_all[bi]), tpl_grad, rot_gray)
        q_nrm = phot_norm(q_raw, M_phot_s)

        hr = FullResCenterNetFPNV7().to(device).eval()
        sd = torch.load(os.path.join(WT_DIR, f"outer_fold{f}_hr224.pt"), map_location=device, weights_only=False)
        hr.load_state_dict(sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd, strict=True)
        with torch.no_grad():
            qn_t, x17 = build_17ch_gpu(torch.from_numpy(q_nrm[None]).to(device), torch.from_numpy(med_s[None]).to(device), torch.from_numpy(mad_s[None]).to(device))
            _, hmap_t = hr(x17)
            hmap = torch.sigmoid(hmap_t[0, 2]).cpu().numpy() if hmap_t.shape[1] >= 3 else torch.sigmoid(hmap_t[0, 0]).cpu().numpy()
            qn_vis = qn_t[0].cpu().numpy().transpose(1, 2, 0)
            med_vis = med_s.transpose(1, 2, 0)
        del hr

        tr_nrm_idx = [i for i in range(N) if (int(valid_bnums[i]) % 5 != f) and (Y_any[i, s] < 0.5)]
        bank_imgs = np.stack([phot_norm(stage2_align_slot(padded_sub[s][i], bool(rot_all[i]), tpl_grad, rot_gray), M_phot_s) for i in tr_nrm_idx], axis=0)
        r_gpu, q_gpu = dino_feats(bank_imgs), dino_feats(q_nrm[None])
        M_cnt = r_gpu.shape[0]
        qf = q_gpu.permute(2, 3, 0, 1).reshape(HW, 1, 1024).contiguous()
        best_top3 = torch.full((HW, 1, 3), -2.0, device=device, dtype=torch.float16)
        for dy, dx in shifts:
            rs = torch.roll(r_gpu, shifts=(dy, dx), dims=(2, 3)) if (dy or dx) else r_gpu
            rf = rs.permute(2, 3, 1, 0).reshape(HW, 1024, M_cnt).contiguous()
            bad_hw = (((yy_all - dy) < 0) | ((yy_all - dy) >= H) | ((xx_all - dx) < 0) | ((xx_all - dx) >= W)) if (dy or dx) else None
            sims = torch.bmm(qf, rf)
            if bad_hw is not None and bad_hw.any():
                sims[bad_hw] = -2.0
            ts3 = torch.topk(sims, k=3, dim=2).values
            best_top3 = torch.topk(torch.cat([best_top3, ts3], dim=2), k=3, dim=2).values
        dmap = (1.0 - best_top3.float().mean(dim=2)).clamp(0.0, 2.0).reshape(H, W).cpu().numpy()
        del r_gpu, q_gpu, bank_imgs, qf, best_top3

        key = f"{bid}_{sname}"
        bundle[f"{key}__rgb"]  = qn_vis.astype(np.float32)
        bundle[f"{key}__ref"]  = med_vis.astype(np.float32)
        bundle[f"{key}__hmap"] = hmap.astype(np.float32)
        bundle[f"{key}__dmap"] = dmap.astype(np.float32)
        bundle[f"{key}__meta"] = np.array([json.dumps({
            "cid": f"{bid}-{sname}", "fold": f, "role": role,
            "y_any": int(r["y_any"]), "b1": float(r["4x_Branch1_Nested"]), "lr": float(r["4x_Lite_Residual_Nested"]),
        })])

    out_npz = os.path.join(OUT_DIR, "fig11_exact_main_cases.npz")
    np.savez_compressed(out_npz, **bundle)
    print(f"Saved {out_npz} in {time.time() - t0:.1f}s")
