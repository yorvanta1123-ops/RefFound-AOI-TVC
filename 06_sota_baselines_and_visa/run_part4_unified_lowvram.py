import os, sys, gc, csv, json, time
import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "0")
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import exp_p2_full_fusion_qs_unified_a5000 as mod

base = mod.base
p2c = mod.p2c
l2mod = mod.l2mod
p01 = mod.p01
device = mod.device

OUT_JSON = mod.OUT_JSON
OLD_JSON = os.path.join(mod.VISA_E2E_OUT, "p2_full_fusion_qs_and_multianchor_a5000.json")
CKPT_PATH = os.path.join(mod.VISA_E2E_OUT, "cache", "lot2_qs_unified_outer_heads_and_pkgs.pt")

out = json.load(open(OUT_JSON))
old = json.load(open(OLD_JSON))
ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
lot2_qs_heads, lot2_qs_pkgs = ck["heads"], ck["pkgs"]

p4 = json.loads(json.dumps(old["part4_multianchor_full_fusion"]))
anchor_pos_list = [0, 100, 250]
t0 = time.time()

print("=== PART 4 (LOW-VRAM): Multi-Anchor Stage-1 Sensitivity for UNIFIED Q+S Full Fusion ===", flush=True)
for tgt in mod.PCBS:
    csv_path = os.path.join(mod.VISA_DIR, "split_csv", "1cls.csv")
    img_paths, labels = [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["object"] != tgt:
                continue
            img_paths.append(os.path.join(mod.VISA_DIR, row["image"].replace("/", os.sep)))
            labels.append(0 if row["label"] == "normal" else 1)
    labels = np.array(labels, dtype=np.float32)
    nrm_all = np.where(labels < 0.5)[0]; anom_all = np.where(labels > 0.5)[0]
    cand_anchors = [int(nrm_all[p]) for p in anchor_pos_list]
    cand_set = set(cand_anchors)
    rem_nrm = np.array([idx for idx in nrm_all if idx not in cand_set], dtype=np.int64)
    rng = np.random.default_rng(42); rng.shuffle(rem_nrm)
    ref_nrm = np.sort(rem_nrm[:400]); cal_nrm = np.sort(rem_nrm[400:600]); test_nrm = np.sort(rem_nrm[600:])
    test_idx = np.sort(np.concatenate([test_nrm, anom_all]))
    active_all = np.sort(np.concatenate([ref_nrm, cal_nrm, test_idx]))
    tr_mask = np.zeros(len(labels), dtype=bool); tr_mask[ref_nrm] = True
    y_test = labels[test_idx]

    qs_aps, qs_recs = [], []
    for run_i, (pos_i, anc_idx) in enumerate(zip(anchor_pos_list, cand_anchors)):
        ta = time.time()
        s1_336, acc_pct, n180 = p2c.stage1_align_with_custom_anchor(img_paths, labels, anc_idx)
        Q_norm, Q_336, med_np, mad_np, s2_diag = base.build_split_isolated_inputs(s1_336, labels, tr_mask, active_all)
        del s1_336; gc.collect()

        feats_d = p2c.extract_visa_dino_lowvram(Q_336, active_all)
        del Q_336; gc.collect()
        _, d_ev = mod.compute_visa_qs_lowvram(feats_d, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2)
        del feats_d; torch.cuda.empty_cache(); gc.collect()

        feats_w = p2c.extract_wrn_only(Q_norm, active_all)
        _, w_ev = mod.compute_visa_qs_lowvram(feats_w, labels, tr_mask, {"cal": cal_nrm.tolist(), "test": test_idx.tolist()}, r=2)
        del feats_w; torch.cuda.empty_cache(); gc.collect()

        med_t = torch.from_numpy(med_np[None]).to(device); mad_t = torch.from_numpy(mad_np[None]).to(device)
        sc_c, sc_t = [], []
        for f in range(5):
            rc, rt = {}, {}
            for nm, H, W, is17, key in [("sod128", 128, 256, False, "s128_4x"), ("sod192", 192, 384, False, "s192_4x"), ("hr224", 224, 420, True, "hr22_4x")]:
                ck_c = torch.load(os.path.join(mod.LOT2_WT_DIR, f"outer_fold{f}_{nm}.pt"), map_location="cpu", weights_only=False)
                sd = ck_c["state_dict"] if isinstance(ck_c, dict) and "state_dict" in ck_c else ck_c
                m_cnn = (l2mod.FullResCenterNetFPNV7() if is17 else l2mod.RefDiffNetV6DualClass(width=1.25)).to(device)
                m_cnn.load_state_dict(sd, strict=True)
                rc[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, cal_nrm, med_t, mad_t, H, W, is17)
                rt[key] = l2mod.eval_lot2_dual_cnn(m_cnn, Q_norm, test_idx, med_t, mad_t, H, W, is17)
                del m_cnn
            rd_qs_c = mod.predict_qs_reshead(lot2_qs_heads[f]["dino"], d_ev["cal"]["qs"], d_ev["cal"]["st"])
            rd_qs_t = mod.predict_qs_reshead(lot2_qs_heads[f]["dino"], d_ev["test"]["qs"], d_ev["test"]["st"])
            rw_qs_c = mod.predict_qs_reshead(lot2_qs_heads[f]["wrn"],  w_ev["cal"]["qs"], w_ev["cal"]["st"])
            rw_qs_t = mod.predict_qs_reshead(lot2_qs_heads[f]["wrn"],  w_ev["test"]["qs"], w_ev["test"]["st"])
            pf = lot2_qs_pkgs[f]["Lite_Residual_QS"]
            Xc_qs = (np.stack([base.lg(rc["s128_4x"]), base.lg(rc["s192_4x"]), base.lg(rc["hr22_4x"]), base.lg(rd_qs_c), base.lg(rw_qs_c)], axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
            Xt_qs = (np.stack([base.lg(rt["s128_4x"]), base.lg(rt["s192_4x"]), base.lg(rt["hr22_4x"]), base.lg(rd_qs_t), base.lg(rw_qs_t)], axis=1) - np.array(pf["mu"])) / np.array(pf["sd"])
            sc_c.append(base.sig(Xc_qs @ np.array(pf["w"]) + float(pf["b"])))
            sc_t.append(base.sig(Xt_qs @ np.array(pf["w"]) + float(pf["b"])))

        del Q_norm, d_ev, w_ev, med_t, mad_t; torch.cuda.empty_cache(); gc.collect()
        ev_qs = p01.eval_scores_full(y_test, np.mean(sc_c, axis=0), np.mean(sc_t, axis=0))
        p4["per_pcb"][tgt]["runs"][run_i]["eval"]["Lite_Residual_QS"] = ev_qs
        qs_aps.append(ev_qs["ap"]); qs_recs.append(ev_qs["B1_rec"])
        print(f"  [P2-2 UNIFIED {tgt} anc#{pos_i:3d}] L-Res(QS)={ev_qs['ap']:.2f} (B1={ev_qs['B1_rec']:.1f}, FPR={ev_qs['B1_fpr']:.2f}) in {time.time()-ta:.1f}s", flush=True)

    p4["per_pcb"][tgt]["summary"]["Lite_Residual_QS"] = {
        "aps": qs_aps, "mean_ap": round(float(np.mean(qs_aps)), 2),
        "sd_ap": round(float(np.std(qs_aps)), 2),
        "ap_range": round(float(max(qs_aps) - min(qs_aps)), 2),
        "b1_rec_range": [round(float(min(qs_recs)), 1), round(float(max(qs_recs)), 1)],
    }

by_anc = {str(p): round(float(np.mean([p4["per_pcb"][t]["runs"][i]["eval"]["Lite_Residual_QS"]["ap"] for t in mod.PCBS])), 2)
          for i, p in enumerate(anchor_pos_list)}
vals = list(by_anc.values())
p4["macro"]["Lite_Residual_QS"] = {
    "macro_ap_by_anchor": by_anc,
    "macro_ap_range": round(float(max(vals) - min(vals)), 2),
    "max_per_pcb_ap_range": round(float(max(p4["per_pcb"][t]["summary"]["Lite_Residual_QS"]["ap_range"] for t in mod.PCBS)), 2),
}
p4["elapsed_sec_qs_unified"] = round(time.time() - t0, 1)
out["part4_multianchor_full_fusion"] = p4
with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\n[UNIFIED PART 4 DONE in {p4['elapsed_sec_qs_unified']}s] MACRO L-Res(QS) = {p4['macro']['Lite_Residual_QS']}", flush=True)

