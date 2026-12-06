import os, json, time
import numpy as np
import cv2
cv2.setNumThreads(0)

t0 = time.time()
print("=== v6 STEP 1: BUILD EXPERT-CORRECTED DUAL-CLASS [Damage, Debris] GOLD DATASET & CLEAN CN MEDIANS ===")

BASE   = '/home/gongwl/pcba_runs/ro_resume223/b4_upgrade_20261124'
V2_DIR = os.path.join(BASE, 'improved_model_v2')
V4_DIR = os.path.join(BASE, 'improved_model_v4')
V5_DIR = os.path.join(BASE, 'improved_model_v5')
V6_DIR = os.path.join(BASE, 'improved_model_v6')
os.makedirs(V6_DIR, exist_ok=True)

al = np.load(os.path.join(V2_DIR, 'cn_crops_aligned_1790.npz'))
f4 = np.load(os.path.join(V4_DIR, 'v4_foundation_fullres.npz'))
m5 = np.load(os.path.join(V5_DIR, 'v5_step1_musc_priors.npz'))
with open(os.path.join(BASE, '26B4_缺陷板详细结果_v4.json'), 'r', encoding='utf-8') as f:
    v4_json = json.load(f)

valid_bnums = al['valid_bnums']       # (179,)
refs = list(al['refs'])               # ['CN1'..'CN10']
crops = al['crops']                   # (179, 10, 230, 430, 3) uint8 BGR
rot_indices = list(int(i) for i in al['rot_indices'])
rot_set = set(rot_indices)
N, R = len(valid_bnums), len(refs)
b2i = {int(b): i for i, b in enumerate(valid_bnums)}
r2i = {r: i for i, r in enumerate(refs)}

# 1) Initialize Dual-Class Gold Labels from v4 JSON (strictly separating Damage vs Debris!)
Y_dmg = np.zeros((N, R), dtype=np.float32)
Y_deb = np.zeros((N, R), dtype=np.float32)
HARD_NEG = np.zeros((N, R), dtype=np.float32)  # User-confirmed normal connectors that were previously false-flagged!

for d in v4_json['defects']:
    if d['side'] != 'BACK':
        continue
    loc = d['location'].replace('周边', '')
    if loc not in r2i or d['board_num'] not in b2i:
        continue
    bi, ri = b2i[d['board_num']], r2i[loc]
    cat = d.get('defect_category', '')
    tier = d.get('severity_tier', '')
    # Classify existing v4 labels into Damage vs Debris
    is_debris_cat = any(k in cat for k in ['异物', '锡珠', '锡渣', '白渍', '纤维', '白屑', '白点']) and not any(k in cat for k in ['熔融', '破损', '烧蚀', '歪针', '缺角', '开裂', '压伤', '鼓包', '起泡', '凹坑', '凹痕'])
    if tier.startswith('Tier2') or is_debris_cat:
        Y_deb[bi, ri] = 1.0
    else:
        Y_dmg[bi, ri] = 1.0
        if '异物' in cat or '锡' in cat:
            Y_deb[bi, ri] = 1.0

# 2) Apply ALL User Expert Audit Corrections (from user text + 15 annotated screenshots!)

# 2A) User-confirmed NORMAL / OK connectors (previously false-flagged!)
USER_OK_LIST = [
    (9, 'CN2'), (10, 'CN2'), (21, 'CN1'), (25, 'CN2'), (35, 'CN2'),
    (48, 'CN2'), (48, 'CN4'), (48, 'CN7'),
    (55, 'CN4'), (68, 'CN2'), (99, 'CN2'), (109, 'CN4'), (112, 'CN2'),
    (118, 'CN10'), (119, 'CN2'), (123, 'CN2'), (123, 'CN4'),
    (127, 'CN6'), (131, 'CN2'), (147, 'CN2'), (151, 'CN4'), (173, 'CN2'),
]
for bn, rf in USER_OK_LIST:
    bi, ri = b2i[bn], r2i[rf]
    Y_dmg[bi, ri] = 0.0
    Y_deb[bi, ri] = 0.0
    HARD_NEG[bi, ri] = 1.0

# 2B) User-confirmed DEBRIS-ONLY connectors (previously misclassified as melting/damage or missed!)
USER_DEBRIS_ONLY = [
    (11, 'CN6'),
    (18, 'CN4'), (18, 'CN6'), (18, 'CN8'),
    (19, 'CN2'),
    (21, 'CN2'), (21, 'CN4'), (21, 'CN6'),
    (31, 'CN4'),
    (58, 'CN6'),
    (61, 'CN7'),
    (76, 'CN5'),
    (93, 'CN2'),
    (102, 'CN7'),
    (106, 'CN4'),
    (111, 'CN1'),
    (115, 'CN2'),
    (123, 'CN8'),
    (127, 'CN4'),
    (138, 'CN2'), (138, 'CN3'),
    (145, 'CN2'), (145, 'CN9'),
    (147, 'CN1'),
    (156, 'CN7'),
    (159, 'CN6'),
    (160, 'CN6'),
    (163, 'CN4'),
    (174, 'CN1'),
    (178, 'CN6'),
]
for bn, rf in USER_DEBRIS_ONLY:
    bi, ri = b2i[bn], r2i[rf]
    Y_dmg[bi, ri] = 0.0
    Y_deb[bi, ri] = 1.0

# 2C) User-confirmed DAMAGE connectors (including ALL newly caught CN8 / CN1 / CN2 / CN6 misses!)
USER_DAMAGE = [
    (6, 'CN2'), (6, 'CN4'), (6, 'CN8'),
    (9, 'CN4'), (9, 'CN8'),
    (11, 'CN8'),
    (12, 'CN2'), (12, 'CN8'),
    (20, 'CN4'), (20, 'CN8'),
    (25, 'CN4'),
    (30, 'CN8'),
    (31, 'CN2'), (31, 'CN8'),
    (32, 'CN2'), (32, 'CN8'),
    (34, 'CN2'), (34, 'CN4'), (34, 'CN8'),
    (38, 'CN2'), (38, 'CN4'), (38, 'CN8'),
    (42, 'CN2'), (42, 'CN4'), (42, 'CN8'),
    (47, 'CN8'),
    (48, 'CN8'), (48, 'CN9'),
    (49, 'CN2'), (49, 'CN4'),
    (56, 'CN2'), (56, 'CN8'),
    (80, 'CN10'),
    (83, 'CN1'), (83, 'CN2'), (83, 'CN4'),
    (100, 'CN2'), (100, 'CN4'), (100, 'CN8'),
    (111, 'CN2'), (111, 'CN4'), (111, 'CN8'),
    (127, 'CN8'),
    (147, 'CN8'),
    (160, 'CN2'), (160, 'CN8'),
    (165, 'CN2'), (165, 'CN4'), (165, 'CN8'),
    (171, 'CN2'), (171, 'CN4'), (171, 'CN6'), (171, 'CN8'),
]
for bn, rf in USER_DAMAGE:
    bi, ri = b2i[bn], r2i[rf]
    Y_dmg[bi, ri] = 1.0

# 2D) User-confirmed BOTH Damage + Debris on the SAME connector
USER_BOTH = [(56, 'CN8'), (127, 'CN8'), (6, 'CN2')]
for bn, rf in USER_BOTH:
    bi, ri = b2i[bn], r2i[rf]
    Y_dmg[bi, ri] = 1.0
    Y_deb[bi, ri] = 1.0

# Also add the verified v5 newly caught debris/damage not contradicted by user:
# (#030 CN10 solder ball, #149 CN4 white corner debris, #131 CN10 melt, #177 CN4 melt)
for bn, rf, is_d, is_b in [(30, 'CN10', 0, 1), (149, 'CN4', 0, 1), (131, 'CN10', 1, 0), (177, 'CN4', 1, 0)]:
    bi, ri = b2i[bn], r2i[rf]
    if HARD_NEG[bi, ri] == 0:
        if is_d: Y_dmg[bi, ri] = 1.0
        if is_b: Y_deb[bi, ri] = 1.0

Y_any = np.maximum(Y_dmg, Y_deb)
print(f"v6 Gold Dataset Summary (1,790 CN sites):")
print(f"  Total Defective CNs (Y_any=1):   {int(Y_any.sum())}")
print(f"    - Damage (Y_dmg=1):            {int(Y_dmg.sum())}")
print(f"    - Debris (Y_deb=1):            {int(Y_deb.sum())}")
print(f"    - Both Damage+Debris:          {int(((Y_dmg>0.5)&(Y_deb>0.5)).sum())}")
print(f"  Clean CNs (Y_any=0):             {int((Y_any==0).sum())}")
print(f"    - User-Corrected HARD_NEG:     {int(HARD_NEG.sum())}")
print("  Per-CN positive counts (Damage / Debris):")
for ri, rf in enumerate(refs):
    print(f"    {rf:4s}: dmg={int(Y_dmg[:,ri].sum()):3d} | deb={int(Y_deb[:,ri].sum()):3d} | any={int(Y_any[:,ri].sum()):3d}")

# 3) REBUILD ULTRA-CLEAN CN MEDIANS & MADS using ONLY verified clean connectors per CN!
clean_meds_v6 = np.zeros((R, 230, 430, 3), dtype=np.uint8)
clean_mads_v6 = np.zeros((R, 230, 430), dtype=np.float32)
rot_meds_v6   = al['rot_meds'].copy()

for ri in range(R):
    clean_bis = [bi for bi in range(N) if (bi not in rot_set) and (Y_any[bi, ri] < 0.5)]
    stack = crops[clean_bis, ri]  # (K_clean, 230, 430, 3) uint8 BGR
    med = np.median(stack, axis=0).astype(np.uint8)
    mad = np.median(np.abs(stack.astype(np.float32) - med.astype(np.float32)), axis=0).mean(axis=2)
    clean_meds_v6[ri] = med
    clean_mads_v6[ri] = mad
    # Also rebuild rot_meds_v6 from clean rotated boards when >=2 clean rotated boards exist
    clean_rot = [bi for bi in rot_indices if Y_any[bi, ri] < 0.5]
    if len(clean_rot) >= 2:
        rot_meds_v6[ri] = np.median(crops[clean_rot, ri], axis=0).astype(np.uint8)
print(f"Rebuilt ultra-clean v6 CN medians & MADs in {time.time()-t0:.1f}s")

# 4) Build gain-matched clean RGB pairs at BOTH 128x256 and 192x384 (saved uint8 compactly!)
def build_scale_pairs(H_IN, W_IN):
    Q_u8 = np.zeros((N * R, 3, H_IN, W_IN), dtype=np.uint8)
    M_u8 = np.zeros((N * R, 3, H_IN, W_IN), dtype=np.uint8)
    MAD_f32 = np.zeros((R, 1, H_IN, W_IN), dtype=np.float32)
    for ri in range(R):
        mr = cv2.resize(clean_mads_v6[ri, 16:214, 15:415].astype(np.float32), (W_IN, H_IN), interpolation=cv2.INTER_AREA)
        MAD_f32[ri, 0] = np.clip(mr * 1.4826, 7.0, 40.0)
    idx = 0
    for bi in range(N):
        for ri in range(R):
            q = crops[bi, ri, 16:214, 15:415].astype(np.float32)
            m = (rot_meds_v6[ri] if bi in rot_set else clean_meds_v6[ri])[16:214, 15:415].astype(np.float32)
            qg, mg = q.mean(axis=2), m.mean(axis=2)
            vm = (qg > 8) & (qg < 170) & (mg > 8) & (mg < 170)
            gain = float(np.clip(np.median(mg[vm] / np.maximum(qg[vm], 1.0)), 0.65, 1.55)) if vm.sum() > 200 else 1.0
            qn = np.clip(q * gain, 0, 255)
            Q_u8[idx] = cv2.resize(qn[:, :, ::-1], (W_IN, H_IN), interpolation=cv2.INTER_AREA).astype(np.uint8).transpose(2, 0, 1)
            M_u8[idx] = cv2.resize(m[:, :, ::-1],  (W_IN, H_IN), interpolation=cv2.INTER_AREA).astype(np.uint8).transpose(2, 0, 1)
            idx += 1
    return Q_u8, M_u8, MAD_f32

Q128, M128, MAD128 = build_scale_pairs(128, 256)
Q192, M192, MAD192 = build_scale_pairs(192, 384)

# Keep POS_192 coordinates for known sites (for same-fold CutPaste patch extraction!)
pos_xy_map = m5['pos_xy_map']  # (179, 10, 2)
POS_192 = np.full((N * R, 2), -1.0, dtype=np.float32)
for bi in range(N):
    for ri in range(R):
        px, py = pos_xy_map[bi, ri]
        if px >= 0 and Y_any[bi, ri] > 0.5:
            rx = (px - 10.0) * (384.0 / 400.0)
            ry = (py - 13.0) * (192.0 / 198.0)
            if 4 <= rx <= 379 and 4 <= ry <= 187:
                POS_192[bi * R + ri] = [rx, ry]
        elif Y_any[bi, ri] > 0.5:
            # For newly user-added sites without old anchor_xy, auto-find peak |Q - M|/MAD inside housing ROI!
            fi = bi * R + ri
            diff_m = np.abs(Q192[fi].astype(np.float32) - M192[fi].astype(np.float32)).mean(axis=0) / MAD192[ri, 0]
            diff_m = cv2.GaussianBlur(diff_m, (9, 9), 2.5)
            # Restrict to inner valid region [16..176, 20..364]
            sub = diff_m[16:176, 20:364]
            py_a, px_a = np.unravel_index(np.argmax(sub), sub.shape)
            POS_192[fi] = [float(px_a + 20), float(py_a + 16)]

# Also store PRIOR4 from v5 step1 MuSc at 24x48
PRIOR4 = np.zeros((N * R, 4, 24, 48), dtype=np.float32)
wm_z, wi_z = m5['wrn_musc_z'], m5['wrn_inp_z']
dm_z, di_z = m5['dinob_musc_z'], m5['dinob_inp_z']
idx = 0
for bi in range(N):
    for ri in range(R):
        PRIOR4[idx, 0] = np.clip(cv2.resize(wm_z[bi, ri], (48, 24), interpolation=cv2.INTER_CUBIC) / 4.0, -0.5, 4.0)
        PRIOR4[idx, 1] = np.clip(cv2.resize(wi_z[bi, ri], (48, 24), interpolation=cv2.INTER_CUBIC) / 4.0, -0.5, 4.0)
        PRIOR4[idx, 2] = np.clip(cv2.resize(dm_z[bi, ri], (48, 24), interpolation=cv2.INTER_CUBIC) / 4.0, -0.5, 4.0)
        PRIOR4[idx, 3] = np.clip(cv2.resize(di_z[bi, ri], (48, 24), interpolation=cv2.INTER_CUBIC) / 4.0, -0.5, 4.0)
        idx += 1

out_npz = os.path.join(V6_DIR, 'v6_gold_dataset.npz')
np.savez(
    out_npz,
    valid_bnums=valid_bnums, refs=np.array(refs),
    Y_dmg=Y_dmg, Y_deb=Y_deb, Y_any=Y_any, HARD_NEG=HARD_NEG,
    Q128=Q128, M128=M128, MAD128=MAD128,
    Q192=Q192, M192=M192, MAD192=MAD192,
    POS_192=POS_192, PRIOR4=PRIOR4,
    clean_meds_v6=clean_meds_v6, rot_meds_v6=rot_meds_v6,
)
with open(os.path.join(V6_DIR, 'v6_gold_summary.json'), 'w', encoding='utf-8') as f:
    json.dump({
        'total_sites': int(N * R),
        'total_any': int(Y_any.sum()),
        'total_damage': int(Y_dmg.sum()),
        'total_debris': int(Y_deb.sum()),
        'both_dmg_deb': int(((Y_dmg > 0.5) & (Y_deb > 0.5)).sum()),
        'hard_neg_count': int(HARD_NEG.sum()),
        'user_ok_list': USER_OK_LIST,
        'user_debris_only': USER_DEBRIS_ONLY,
        'user_damage': USER_DAMAGE,
    }, f, indent=2)
print(f"Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.1f} MB) in {time.time()-t0:.1f}s!")
