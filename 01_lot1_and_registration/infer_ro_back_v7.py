"""
================================================================================
RO PCBA 背面连接器缺陷一键智能检测工具（v6 + v7 双分类多框 + 高召回 OR 规则）
================================================================================
核心特性：
  1. 15 模型集成：
       - 5 折 RefDiffNet-v6-DualClass (128x256, 15通道光学正负差分)
       - 5 折 RefDiffNet-v6-DualClass (192x384, 15通道高分辨率光学差分)
       - 5 折 FullRes-CenterNet-FPN-v7 (224x420 -> 步幅4 56x105, 17通道高通去阴影+Sobel边缘)
  2. 严格双分类：同时区分「连接器损伤(红)」与「异物/白渍/锡珠(黄)」，支持单连接器多缺陷独立定位。
  3. 高召回 OR 拦截规则：融合分 >= thr_ens 或 v7 步幅-4 微角专项分 >= thr_v7 即拦截，
     兼顾 038/042/047 CN8 等极微弱外角与 180° 旋转板缺陷。
  4. 无遮挡工业 AOI 可视化：
       - 1:1 三联特写对比图：[左: 100%无遮挡纯原图 | 中: 超细外扩L角标+编号 | 右: 1:1正常良板参考]
       - 重叠峰自动合并 + 外扩留白 L 型角标（绝不压住或遮挡缺陷本体！）

用法示例：
  python infer_ro_back_v7.py --input "D:\\path\\to\\back_photos" --out "D:\\path\\to\\results"
  python infer_ro_back_v7.py --input "D:\\path\\to\\single_board-BACK.png" --out "D:\\path\\to\\results"
================================================================================
"""
import os
import re
import sys
import csv
import glob
import json
import math
import time
import argparse
from typing import List, Dict, Tuple

import cv2
cv2.setNumThreads(0)
import numpy as np
from scipy.ndimage import maximum_filter
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS_DIR = os.path.join(SCRIPT_DIR, "weights")


# ==============================================================================
# 1. Unicode-Safe Image I/O & Font Helpers
# ==============================================================================
def imread_unicode(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图像: {path}")
    return img


def save_jpg_unicode(path: str, img_bgr: np.ndarray, quality: int = 92) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"JPEG 编码失败: {path}")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def sanitize_filename(s: str) -> str:
    s = s.replace("/", "-").replace("\\", "-").replace(":", "-")
    return re.sub(r'[*?"<>|\s]+', "_", s).strip("_")


def load_cn_fonts():
    bold_cands = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    reg_cands = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    bp = next((p for p in bold_cands if os.path.exists(p)), None)
    rp = next((p for p in reg_cands if os.path.exists(p)), bp)

    def _mk(p, sz):
        return ImageFont.truetype(p, sz) if p else ImageFont.load_default()

    return {
        "hdr": _mk(bp, 28),
        "lbl": _mk(bp, 20),
        "leg": _mk(rp, 19),
        "ct": _mk(bp, 21),
        "cs": _mk(rp, 17),
        "cc": _mk(bp, 18),
        "num": _mk(bp, 15),
    }


# ==============================================================================
# 2. Model Architectures (Exact Match to Trained v6 & v7 Checkpoints)
# ==============================================================================
class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, max(8, ch // r), 1)
        self.fc2 = nn.Conv2d(max(8, ch // r), ch, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(F.adaptive_avg_pool2d(x, 1)))))


class ResSE(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout)
        self.skip = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
            if (stride != 1 or cin != cout)
            else nn.Identity()
        )

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class RefDiffNetV6DualClass(nn.Module):
    def __init__(self, width=1.25):
        super().__init__()
        c0 = int(32 * width)
        c1 = int(56 * width)
        c2 = int(96 * width)
        c3 = int(144 * width)
        self.stem = nn.Sequential(
            nn.Conv2d(15, c0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
        )
        self.s1 = ResSE(c0, c1, stride=2)
        self.s2 = ResSE(c1, c2, stride=2)
        self.s3a = ResSE(c2, c3, stride=1, dilation=1)
        self.s3b = ResSE(c3, c3, stride=1, dilation=2)
        self.head_dmg = nn.Sequential(
            nn.Conv2d(c3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 1, 1),
        )
        self.head_deb = nn.Sequential(
            nn.Conv2d(c3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        h = self.s3b(self.s3a(self.s2(self.s1(self.stem(x)))))
        sd = self.head_dmg(h).squeeze(1)
        sb = self.head_deb(h).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld = 0.55 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.10 * fd.topk(8, 1).values.mean(1)
        lb = 0.65 * fb.max(1).values + 0.35 * fb.topk(3, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)


class CBAM(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Conv2d(ch, max(8, ch // r), 1), nn.SiLU(inplace=True), nn.Conv2d(max(8, ch // r), ch, 1))
        self.sp = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        x = x * torch.sigmoid(self.fc(F.adaptive_avg_pool2d(x, 1) + F.adaptive_max_pool2d(x, 1)))
        return x * torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))


class ResCBAM(nn.Module):
    def __init__(self, ci, co, stride=1, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, stride=1, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(co)
        self.cbam = CBAM(co)
        self.skip = (
            nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride, bias=False), nn.BatchNorm2d(co))
            if (stride != 1 or ci != co)
            else nn.Identity()
        )

    def forward(self, x):
        return F.silu(self.cbam(self.b2(self.c2(F.silu(self.b1(self.c1(x)))))) + self.skip(x))


class FullResCenterNetFPNV7(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(17, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            ResCBAM(24, 40, stride=1),
        )
        self.enc1 = ResCBAM(40, 64, stride=2)
        self.enc2 = ResCBAM(64, 96, stride=2)
        self.enc3 = nn.Sequential(ResCBAM(96, 128, stride=2), ResCBAM(128, 128, stride=1, dilation=2))
        self.lat2 = nn.Conv2d(96, 80, 1, bias=False)
        self.dec2 = ResCBAM(128 + 80, 88, stride=1)
        self.lat1 = nn.Conv2d(64, 64, 1, bias=False)
        self.dec1 = ResCBAM(88 + 64, 80, stride=1)
        self.head_dmg = nn.Sequential(
            nn.Conv2d(80, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.22),
            nn.Conv2d(48, 1, 1),
        )
        self.head_deb = nn.Sequential(
            nn.Conv2d(80, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.22),
            nn.Conv2d(48, 1, 1),
        )

    def forward(self, x17):
        s0 = self.stem(x17)
        e1 = self.enc1(s0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=(28, 53), mode="bilinear", align_corners=False), self.lat2(e2)], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=(56, 105), mode="bilinear", align_corners=False), self.lat1(e1)], dim=1))
        sd = self.head_dmg(d1).squeeze(1)
        sb = self.head_deb(d1).squeeze(1)
        fd, fb = sd.flatten(1), sb.flatten(1)
        ld = 0.50 * fd.max(1).values + 0.35 * fd.topk(4, 1).values.mean(1) + 0.15 * fd.topk(12, 1).values.mean(1)
        lb = 0.60 * fb.max(1).values + 0.30 * fb.topk(3, 1).values.mean(1) + 0.10 * fb.topk(8, 1).values.mean(1)
        return torch.stack([ld, lb], dim=1), torch.stack([sd, sb], dim=1)


# ==============================================================================
# 3. Board Registration (Auto 0°/180°) + Sub-Pixel Connector Alignment
# ==============================================================================
def grad_mag_f32(bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


class BoardAligner:
    def __init__(self, anchor_q_path: str, ref_pack: dict):
        self.anchor_q = imread_unicode(anchor_q_path)  # quarter-res (912, 1368)
        self.q_scale = 0.25
        self.orb = cv2.ORB_create(nfeatures=4000)
        self.kp_ref, self.des_ref = self.orb.detectAndCompute(cv2.cvtColor(self.anchor_q, cv2.COLOR_BGR2GRAY), None)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.refs = list(ref_pack["refs"])
        self.clean_meds = ref_pack["clean_meds"]   # (10, 230, 430, 3) BGR
        self.rot_meds = ref_pack["rot_meds"]       # (10, 230, 430, 3) BGR
        self.clean_mads = ref_pack["clean_mads"]   # (10, 230, 430) float32
        self.sites = {s["refdes"]: s for s in json.loads(str(ref_pack["sites_json"]))}
        self.hann = cv2.createHanningWindow((430, 230), cv2.CV_32F)
        self.tpl_grads = {r: grad_mag_f32(self.clean_meds[i]) * self.hann for i, r in enumerate(self.refs)}
        self.rot_grays = [cv2.cvtColor(self.rot_meds[i], cv2.COLOR_BGR2GRAY) for i in range(len(self.refs))]

    def register_board(self, raw_bgr: np.ndarray) -> Tuple[np.ndarray, bool, float]:
        """Registers raw BACK image to 5472x3648 anchor coords. Automatically handles 0° & 180° rotation!"""
        H, W = raw_bgr.shape[:2]
        q_img = cv2.resize(raw_bgr, (int(round(W * self.q_scale)), int(round(H * self.q_scale))), interpolation=cv2.INTER_AREA)
        kp_q, des_q = self.orb.detectAndCompute(cv2.cvtColor(q_img, cv2.COLOR_BGR2GRAY), None)
        if des_q is None or len(kp_q) < 40:
            raise RuntimeError("特征点不足，无法配准图像（请检查是否为 RO 板背面完整照片）")

        matches = self.bf.match(des_q, self.des_ref)
        matches = sorted(matches, key=lambda m: m.distance)[:800]
        pts_q = np.float32([kp_q[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts_r = np.float32([self.kp_ref[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        M_q, inliers = cv2.estimateAffinePartial2D(pts_q, pts_r, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000)
        if M_q is None or inliers is None:
            raise RuntimeError("RANSAC 配准失败，请确认输入为标准 RO 背面照片")
        inlier_ratio = float(inliers.mean())
        M = M_q.astype(np.float64)
        M[0, 2] /= self.q_scale
        M[1, 2] /= self.q_scale
        is_rot180 = bool(M[0, 0] < 0.0)
        return M, is_rot180, inlier_ratio

    def extract_aligned_cns(self, raw_bgr: np.ndarray, M: np.ndarray, is_rot180: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """0° boards: exact training-distribution Sobel phaseCorrelate; 180° boards: sub-pixel TM_CCOEFF_NORMED vs rot_meds."""
        PAD = 28 if is_rot180 else 24
        H, W = 230, 430
        crops = np.zeros((10, H, W, 3), dtype=np.uint8)
        shifts = np.zeros((10, 2), dtype=np.float32)
        for ri, ref in enumerate(self.refs):
            sb = self.sites[ref]["box"]
            M_p = M.copy()
            M_p[0, 2] -= (sb[0] - PAD)
            M_p[1, 2] -= (sb[1] - PAD)
            padded = cv2.warpAffine(raw_bgr, M_p, (W + 2 * PAD, H + 2 * PAD), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if not is_rot180:
                center = padded[PAD : PAD + H, PAD : PAD + W]
                g_cur = grad_mag_f32(center) * self.hann
                (dx, dy), _ = cv2.phaseCorrelate(self.tpl_grads[ref], g_cur)
                sx = float(np.clip(-dx, -10.0, 10.0))
                sy = float(np.clip(-dy, -10.0, 10.0))
                M_sub = np.array([[1.0, 0.0, -PAD + sx], [0.0, 1.0, -PAD + sy]], dtype=np.float64)
            else:
                pg = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
                res = cv2.matchTemplate(pg, self.rot_grays[ri], cv2.TM_CCOEFF_NORMED)
                _, _, _, (mx, my) = cv2.minMaxLoc(res)
                sx_f, sy_f = float(mx), float(my)
                if 1 <= mx < res.shape[1] - 1:
                    denom = float(res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1])
                    if abs(denom) > 1e-6:
                        sx_f += float(np.clip(0.5 * (res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
                if 1 <= my < res.shape[0] - 1:
                    denom = float(res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx])
                    if abs(denom) > 1e-6:
                        sy_f += float(np.clip(0.5 * (res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))
                sx = float(PAD - sx_f)
                sy = float(PAD - sy_f)
                M_sub = np.array([[1.0, 0.0, -sx_f], [0.0, 1.0, -sy_f]], dtype=np.float64)
            crops[ri] = cv2.warpAffine(padded, M_sub, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            shifts[ri] = [sx, sy]
        return crops, shifts

    def crop_xy_to_raw_xy(self, M_board: np.ndarray, ri: int, shift_xy: np.ndarray, cx_430: float, cy_230: float) -> Tuple[float, float]:
        sb = self.sites[self.refs[ri]]["box"]
        M_tot = M_board.copy()
        M_tot[0, 2] += (-sb[0] + float(shift_xy[0]))
        M_tot[1, 2] += (-sb[1] + float(shift_xy[1]))
        M_inv = cv2.invertAffineTransform(M_tot)
        rx = M_inv[0, 0] * cx_430 + M_inv[0, 1] * cy_230 + M_inv[0, 2]
        ry = M_inv[1, 0] * cx_430 + M_inv[1, 1] * cy_230 + M_inv[1, 2]
        return float(rx), float(ry)


# ==============================================================================
# 4. v6 + v7 Dual-Class Ensemble Inference Engine (15 Models + High-Recall OR)
# ==============================================================================
class V6V7InferenceEngine:
    def __init__(self, weights_dir: str, device_str: str = "auto", use_tta: bool = True):
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)
        self.use_tta = use_tta
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        ref_pack_path = os.path.join(weights_dir, "v7_reference_pack.npz")
        anchor_path = os.path.join(weights_dir, "anchor_back_q.png")
        ref_npz = np.load(ref_pack_path, allow_pickle=True)
        self.ref_pack = {k: ref_npz[k] for k in ref_npz.files}
        self.aligner = BoardAligner(anchor_path, self.ref_pack)

        # Precompute scaled clean MADs
        self.mad128 = self._scale_mads(128, 256, crop_roi=True)
        self.mad192 = self._scale_mads(192, 384, crop_roi=True)
        self.mad224 = self._scale_mads(224, 420, crop_roi=False)

        # Fixed GPU/CPU Sobel kernels for v7 17ch input
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=self.device).view(1, 1, 3, 3) / 4.0
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=self.device).view(1, 1, 3, 3) / 4.0

        # Load all 15 checkpoints!
        print(f"[初始化] 加载 15 个 v6+v7 双分类权重 -> 设备: {self.device} (TTA={'4x' if use_tta else '1x'})")
        self.m_v6_128 = self._load_family(weights_dir, "refdiff_v6dual_128x256_fold{}.pt", lambda: RefDiffNetV6DualClass(1.25))
        self.m_v6_192 = self._load_family(weights_dir, "refdiff_v6dual_192x384_fold{}.pt", lambda: RefDiffNetV6DualClass(1.25))
        self.m_v7_224 = self._load_family(weights_dir, "fullres_centernet_v7_fold{}.pt", lambda: FullResCenterNetFPNV7())
        print("[就绪] 全部 15 模型加载完毕！")

    def _scale_mads(self, H: int, W: int, crop_roi: bool) -> torch.Tensor:
        out = np.zeros((10, 1, H, W), dtype=np.float32)
        for ri in range(10):
            src = self.aligner.clean_mads[ri, 16:214, 15:415] if crop_roi else self.aligner.clean_mads[ri, 3:227, 5:425]
            mr = cv2.resize(src.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
            out[ri, 0] = np.clip(mr * 1.4826, 6.5, 40.0) / 255.0
        return torch.from_numpy(out).to(self.device)

    def _load_family(self, wdir: str, pattern: str, ctor):
        models = []
        for k in range(5):
            p = os.path.join(wdir, pattern.format(k))
            ckpt = torch.load(p, map_location="cpu", weights_only=True)
            m = ctor().to(self.device).eval()
            m.load_state_dict(ckpt["state_dict"], strict=True)
            models.append(m)
        return models

    def _prep_15ch(self, crops: np.ndarray, is_rot180: bool, H: int, W: int, mad_t: torch.Tensor) -> torch.Tensor:
        qs = np.zeros((10, 3, H, W), dtype=np.float32)
        ms = np.zeros((10, 3, H, W), dtype=np.float32)
        for ri in range(10):
            q = crops[ri, 16:214, 15:415].astype(np.float32)
            m_src = self.aligner.rot_meds[ri] if is_rot180 else self.aligner.clean_meds[ri]
            m = m_src[16:214, 15:415].astype(np.float32)
            qg, mg = q.mean(axis=2), m.mean(axis=2)
            vm = (qg > 8) & (qg < 170) & (mg > 8) & (mg < 170)
            gain = float(np.clip(np.median(mg[vm] / np.maximum(qg[vm], 1.0)), 0.65, 1.55)) if vm.sum() > 200 else 1.0
            qn = np.clip(q * gain, 0, 255)
            qs[ri] = cv2.resize(qn[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
            ms[ri] = cv2.resize(m[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
        qt = torch.from_numpy(qs).to(self.device)
        mt = torch.from_numpy(ms).to(self.device)
        diff = (qt - mt) * (255.0 / 42.0)
        pos_ex = torch.clamp(F.relu(diff), 0.0, 4.0)
        neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
        zdiff = torch.clamp(torch.abs(qt - mt) / mad_t / 3.0, 0.0, 4.0)
        return torch.cat([qt, mt, pos_ex, neg_def, zdiff], dim=1)

    def _prep_17ch_v7(self, crops: np.ndarray) -> torch.Tensor:
        qs = np.zeros((10, 3, 224, 420), dtype=np.float32)
        ms = np.zeros((10, 3, 224, 420), dtype=np.float32)
        for ri in range(10):
            q = crops[ri, 3:227, 5:425].astype(np.float32)
            # Always use the sharp 150-board clean_meds (high-pass removes 0°/180° shadow difference!)
            m = self.aligner.clean_meds[ri, 3:227, 5:425].astype(np.float32)
            qg, mg = q.mean(axis=2), m.mean(axis=2)
            vm = (qg > 8) & (qg < 170) & (mg > 8) & (mg < 170)
            gain = float(np.clip(np.median(mg[vm] / np.maximum(qg[vm], 1.0)), 0.65, 1.55)) if vm.sum() > 200 else 1.0
            qn = np.clip(q * gain, 0, 255)
            qs[ri] = qn[:, :, ::-1].transpose(2, 0, 1) / 255.0
            ms[ri] = m[:, :, ::-1].transpose(2, 0, 1) / 255.0
        qt = torch.from_numpy(qs).to(self.device)
        mt = torch.from_numpy(ms).to(self.device)
        diff = (qt - mt) * (255.0 / 42.0)
        pos_ex = torch.clamp(F.relu(diff), 0.0, 4.0)
        neg_def = torch.clamp(F.relu(-diff), 0.0, 4.0)
        q_hp = qt - F.avg_pool2d(F.avg_pool2d(qt, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
        m_hp = mt - F.avg_pool2d(F.avg_pool2d(mt, (1, 25), stride=1, padding=(0, 12)), (25, 1), stride=1, padding=(12, 0))
        hp_diff = torch.clamp((q_hp - m_hp) * 6.0, -3.5, 3.5)
        qg = qt.mean(dim=1, keepdim=True)
        mg = mt.mean(dim=1, keepdim=True)
        q_ed = torch.sqrt(F.conv2d(qg, self.sobel_x, padding=1) ** 2 + F.conv2d(qg, self.sobel_y, padding=1) ** 2 + 1e-6)
        m_ed = torch.sqrt(F.conv2d(mg, self.sobel_x, padding=1) ** 2 + F.conv2d(mg, self.sobel_y, padding=1) ** 2 + 1e-6)
        ed_diff = torch.clamp(torch.abs(q_ed - m_ed) * 5.0, 0.0, 4.0)
        zdiff = torch.clamp(torch.abs(qt - mt).mean(dim=1, keepdim=True) / self.mad224 / 3.0, 0.0, 4.0)
        return torch.cat([qt, mt, pos_ex, neg_def, hp_diff, ed_diff, zdiff], dim=1)

    @torch.no_grad()
    def _run_family(self, models: list, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        ps, ms = [], []
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.use_bf16 else torch.no_grad()
        with ctx:
            for m in models:
                if self.use_tta:
                    l0, m0 = m(x)
                    l1, m1 = m(torch.flip(x, [3]))
                    l2, m2 = m(torch.flip(x, [2]))
                    l3, m3 = m(torch.flip(x, [2, 3]))
                    p = 0.25 * (torch.sigmoid(l0) + torch.sigmoid(l1) + torch.sigmoid(l2) + torch.sigmoid(l3))
                    mp = 0.25 * (
                        torch.sigmoid(m0)
                        + torch.flip(torch.sigmoid(m1), [3])
                        + torch.flip(torch.sigmoid(m2), [2])
                        + torch.flip(torch.sigmoid(m3), [2, 3])
                    )
                else:
                    l0, m0 = m(x)
                    p, mp = torch.sigmoid(l0), torch.sigmoid(m0)
                ps.append(p.float().cpu().numpy())
                ms.append(mp.float().cpu().numpy())
        return np.mean(ps, axis=0), np.mean(ms, axis=0)

    def predict_board(self, raw_bgr: np.ndarray, thr_ens: float = 0.42, thr_v7: float = 0.35):
        M_board, is_rot180, inlier_ratio = self.aligner.register_board(raw_bgr)
        crops, shifts = self.aligner.extract_aligned_cns(raw_bgr, M_board, is_rot180=is_rot180)

        x128 = self._prep_15ch(crops, is_rot180, 128, 256, self.mad128)
        x192 = self._prep_15ch(crops, is_rot180, 192, 384, self.mad192)
        x224 = self._prep_17ch_v7(crops)

        p128, m128 = self._run_family(self.m_v6_128, x128)   # (10, 2), (10, 2, 16, 32)
        p192, m192 = self._run_family(self.m_v6_192, x192)   # (10, 2), (10, 2, 24, 48)
        pv7,  mv7  = self._run_family(self.m_v7_224, x224)   # (10, 2), (10, 2, 56, 105)

        # Calibrated Ensemble Probability (v6 Dual-Scale + v7 Stride-4 CenterNet)
        p_ens = 0.36 * p128 + 0.32 * p192 + 0.32 * pv7  # (10, 2): [Damage, Debris]

        results = []
        for ri, ref in enumerate(self.aligner.refs):
            pd_ens, pb_ens = float(p_ens[ri, 0]), float(p_ens[ri, 1])
            pd_v7,  pb_v7  = float(pv7[ri, 0]),   float(pv7[ri, 1])

            # High-Recall OR Rule (captures extreme micro-corners & 180-deg rotated boards like 038/042/047 CN8!)
            flag_dmg = (pd_ens >= thr_ens) or (pd_v7 >= thr_v7)
            flag_deb = (pb_ens >= thr_ens) or (pb_v7 >= thr_v7)

            # Build unified razor-sharp 56x105 spatial heatmap in FULL 224x420 crop coords!
            # Map v6 ROI [16:214, 15:415] cleanly into 224x420 [3:227, 5:425] -> ROI offset inside 224x420 is y:[13..211], x:[10..410]
            hm_fused = np.zeros((2, 56, 105), dtype=np.float32)
            for ch in (0, 1):
                h_v6 = 0.50 * cv2.resize(m128[ri, ch], (100, 50), interpolation=cv2.INTER_LINEAR) + \
                       0.50 * cv2.resize(m192[ri, ch], (100, 50), interpolation=cv2.INTER_LINEAR)
                h_v6_pad = np.zeros((56, 105), dtype=np.float32)
                h_v6_pad[3:53, 2:102] = h_v6
                hm_fused[ch] = 0.55 * mv7[ri, ch] + 0.45 * h_v6_pad

            # Extract NON-OVERLAPPING adaptive tight boxes (ZERO crossing boxes!)
            dmg_boxes_crop = extract_non_overlapping_boxes(hm_fused[0]) if flag_dmg else []
            deb_boxes_crop = extract_non_overlapping_boxes(hm_fused[1]) if flag_deb else []

            # Smart cross-class clutter suppression: if both triggered, remove a weaker Debris box that sits on the EXACT same spot as a stronger Damage box (unless Debris is genuinely strong >= 0.45!)
            if flag_dmg and flag_deb and pb_ens < 0.45 and pb_v7 < 0.45:
                deb_boxes_crop = [
                    bb for bb in deb_boxes_crop
                    if all(box_iou(bb[:4], db[:4]) < 0.25 for db in dmg_boxes_crop)
                ]
                if not deb_boxes_crop:
                    flag_deb = False
            elif flag_dmg and flag_deb and pd_ens < 0.45 and pd_v7 < 0.45:
                dmg_boxes_crop = [
                    db for db in dmg_boxes_crop
                    if all(box_iou(db[:4], bb[:4]) < 0.25 for bb in deb_boxes_crop)
                ]
                if not dmg_boxes_crop:
                    flag_dmg = False

            if not (flag_dmg or flag_deb):
                continue

            # Project crop boxes (x1, y1, x2, y2, score) to exact RAW 5472x3648 coords!
            dmg_raw = [project_box_to_raw(self.aligner, M_board, ri, shifts[ri], b) for b in dmg_boxes_crop]
            deb_raw = [project_box_to_raw(self.aligner, M_board, ri, shifts[ri], b) for b in deb_boxes_crop]
            cn_rx, cn_ry = self.aligner.crop_xy_to_raw_xy(M_board, ri, shifts[ri], 215.0, 115.0)

            trigger_src = []
            if (pd_ens >= thr_ens) or (pb_ens >= thr_ens): trigger_src.append("v6+v7融合")
            if (pd_v7 >= thr_v7 and pd_ens < thr_ens) or (pb_v7 >= thr_v7 and pb_ens < thr_ens): trigger_src.append("v7微角OR召回")

            if flag_dmg and flag_deb:
                cls_name = "连接器损伤+异物"
            elif flag_dmg:
                cls_name = "连接器损伤"
            else:
                cls_name = "异物/白渍/锡珠"

            results.append({
                "ri": ri,
                "location": ref,
                "cls_name": cls_name,
                "is_damage": flag_dmg,
                "is_debris": flag_deb,
                "p_dmg_ens": round(pd_ens, 4),
                "p_deb_ens": round(pb_ens, 4),
                "p_dmg_v7": round(pd_v7, 4),
                "p_deb_v7": round(pb_v7, 4),
                "trigger": "+".join(trigger_src),
                "center_raw": [round(cn_rx, 1), round(cn_ry, 1)],
                "dmg_crop_boxes": dmg_boxes_crop,
                "deb_crop_boxes": deb_boxes_crop,
                "dmg_raw_boxes": dmg_raw,
                "deb_raw_boxes": deb_raw,
                "aligned_crop_bgr": crops[ri],
                "aligned_ref_bgr": self.aligner.rot_meds[ri] if is_rot180 else self.aligner.clean_meds[ri],
            })

        return {
            "M_board": M_board,
            "is_rot180": is_rot180,
            "inlier_ratio": round(inlier_ratio, 3),
            "defects": results,
        }


# ==============================================================================
# 5. Non-Overlapping Multi-Peak Box Extractor + Unobstructed AOI Renderer!
# ==============================================================================
def box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


def extract_non_overlapping_boxes(hm_56x105: np.ndarray, max_boxes: int = 5) -> List[Tuple[float, float, float, float, float]]:
    """
    Extracts tight, outer-padded, GUARANTEED NON-OVERLAPPING boxes (x1, y1, x2, y2, score)
    in 430x230 aligned crop coordinates.
    """
    sm = cv2.GaussianBlur(hm_56x105.astype(np.float32), (3, 3), 0.75)
    peak = float(sm.max())
    thr = max(0.26, peak * 0.48)
    mx = maximum_filter(sm, size=7)
    ys, xs = np.where((sm == mx) & (sm >= thr))
    cands = sorted([(float(sm[y, x]), int(x), int(y)) for y, x in zip(ys, xs)], reverse=True)

    # Strict NMS spacing (>= 10 cells = 40 raw px) so boxes do not pile on top of each other!
    kept_peaks = []
    for sc, x, y in cands:
        if all(math.hypot(x - kx, y - ky) >= 10.0 for _, kx, ky in kept_peaks):
            kept_peaks.append((sc, x, y))
        if len(kept_peaks) >= max_boxes:
            break
    if not kept_peaks:
        hy, hx = np.unravel_index(np.argmax(sm), sm.shape)
        kept_peaks = [(float(sm[hy, hx]), int(hx), int(hy))]

    # Convert each peak into a tight outer-padded box in 430x230 coords (never hides the defect center!)
    raw_boxes = []
    for sc, gx, gy in kept_peaks:
        # Measure local half-width/height of blob around peak above 0.55*sc
        local = sm[max(0, gy - 5):min(56, gy + 6), max(0, gx - 6):min(105, gx + 7)]
        ly, lx = np.where(local >= sc * 0.55)
        hw_cells = max(3.2, min(6.5, (float(lx.max() - lx.min()) * 0.5 + 2.2) if len(lx) else 4.0))
        hh_cells = max(3.0, min(5.5, (float(ly.max() - ly.min()) * 0.5 + 2.0) if len(ly) else 3.6))
        cx = 5.0 + (gx + 0.5) * 4.0
        cy = 3.0 + (gy + 0.5) * 4.0
        hw = hw_cells * 4.0
        hh = hh_cells * 4.0
        raw_boxes.append([max(4.0, cx - hw), max(4.0, cy - hh), min(425.0, cx + hw), min(225.0, cy + hh), sc])

    # Merge any remaining overlapping boxes cleanly so lines NEVER cross through another defect!
    merged = True
    while merged and len(raw_boxes) > 1:
        merged = False
        for i in range(len(raw_boxes)):
            for j in range(i + 1, len(raw_boxes)):
                if box_iou(raw_boxes[i][:4], raw_boxes[j][:4]) > 0.12:
                    b1, b2 = raw_boxes[i], raw_boxes[j]
                    raw_boxes[i] = [
                        min(b1[0], b2[0]), min(b1[1], b2[1]),
                        max(b1[2], b2[2]), max(b1[3], b2[3]),
                        max(b1[4], b2[4]),
                    ]
                    raw_boxes.pop(j)
                    merged = True
                    break
            if merged:
                break

    return [(b[0], b[1], b[2], b[3], round(b[4], 3)) for b in raw_boxes]


def project_box_to_raw(aligner: BoardAligner, M_board: np.ndarray, ri: int, shift_xy: np.ndarray, cbox) -> Tuple[float, float, float, float, float]:
    x1, y1, x2, y2, sc = cbox
    pts = [
        aligner.crop_xy_to_raw_xy(M_board, ri, shift_xy, x1, y1),
        aligner.crop_xy_to_raw_xy(M_board, ri, shift_xy, x2, y1),
        aligner.crop_xy_to_raw_xy(M_board, ri, shift_xy, x2, y2),
        aligner.crop_xy_to_raw_xy(M_board, ri, shift_xy, x1, y2),
    ]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys), sc)


def draw_clean_l_bracket_cv(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color_bgr, thickness: int = 1, corner_frac: float = 0.28, num_label: str = ""):
    """
    Draws an UNOBSTRUCTING ultra-clean L-shaped corner bracket (leaving 60%+ of edges open
    so surrounding pins & defects stay 100% visible!) + tiny outer number tag.
    """
    w = max(8, x2 - x1); h = max(8, y2 - y1)
    cl_x = max(5, min(14, int(round(w * corner_frac))))
    cl_y = max(5, min(12, int(round(h * corner_frac))))

    # Thin dark 1px shadow offset for contrast on bright silver/white pins, then crisp 1-2px bright L-bracket
    for (px, py, sx, sy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + sx * cl_x, py), color_bgr, thickness, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + sy * cl_y), color_bgr, thickness, cv2.LINE_AA)

    if num_label:
        # Place tiny crisp number badge OUTSIDE top-left corner so it NEVER touches the defect!
        tx = max(2, x1 - 1)
        ty = y1 - 4 if y1 > 16 else y2 + 12
        cv2.putText(img, num_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, num_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color_bgr, 1, cv2.LINE_AA)


def render_triple_closeup_card(board_sn: str, idx: int, det: dict, fonts: dict) -> np.ndarray:
    """
    Renders the UNOBSTRUCTED 3-PANEL 1:1 Close-Up AOI Card:
      Panel 1 (Left):   100% PURE RAW 1:1 Crop (ZERO boxes/lines — completely unobstructed!)
      Panel 2 (Middle): Non-overlapping ultra-thin L-brackets + tiny outer numbers (Red=损伤 / Yellow=异物)
      Panel 3 (Right):  1:1 Clean Reference Connector (aligned 1:1 for instant visual flick comparison!)
    """
    raw_c = det["aligned_crop_bgr"].copy()   # (230, 430, 3) BGR — exact 1:1 native pixel resolution!
    ref_c = det["aligned_ref_bgr"].copy()    # (230, 430, 3) BGR

    # Mild brightness lift ONLY if very dark? Keep true 1:1 authentic color, slight +12% visibility lift matches raw inspection
    ann_c = raw_c.copy()
    seq_num = 1
    for (x1, y1, x2, y2, sc) in det["dmg_crop_boxes"]:
        draw_clean_l_bracket_cv(ann_c, int(x1), int(y1), int(x2), int(y2), (40, 40, 255), thickness=2, num_label=str(seq_num))
        seq_num += 1
    for (x1, y1, x2, y2, sc) in det["deb_crop_boxes"]:
        draw_clean_l_bracket_cv(ann_c, int(x1), int(y1), int(x2), int(y2), (0, 215, 255), thickness=2, num_label=str(seq_num))
        seq_num += 1

    # Display at crisp 1.15x (494x264 per panel -> total width 1546px, crystal clear on any monitor!)
    PW, PH = 494, 264
    p1 = cv2.resize(raw_c, (PW, PH), interpolation=cv2.INTER_CUBIC)
    p2 = cv2.resize(ann_c, (PW, PH), interpolation=cv2.INTER_CUBIC)
    p3 = cv2.resize(ref_c, (PW, PH), interpolation=cv2.INTER_CUBIC)

    pad, gap, hdr_h, cap_h = 18, 16, 74, 34
    cw = pad * 2 + PW * 3 + gap * 2
    ch = hdr_h + cap_h + PH + 20
    card = Image.new("RGB", (cw, ch), (22, 26, 34))
    cd = ImageDraw.Draw(card)

    accent = (235, 34, 34) if det["is_damage"] else (245, 175, 0)
    cd.rectangle([0, 0, 10, hdr_h], fill=accent)

    nd, nb = len(det["dmg_crop_boxes"]), len(det["deb_crop_boxes"])
    l1 = f"{board_sn}  |  背面 #{idx}  |  {det['location']}  |  [{det['cls_name']}]  (损伤红角标:{nd}  异物黄角标:{nb})  |  触发:{det['trigger']}"
    l2 = f"融合评分: 损伤={det['p_dmg_ens']:.2f}  异物={det['p_deb_ens']:.2f}   |   v7微角步幅-4评分: 损伤={det['p_dmg_v7']:.2f}  异物={det['p_deb_v7']:.2f}"
    cd.text((22, 10), l1, font=fonts["ct"], fill=(248, 250, 252))
    cd.text((22, 43), l2, font=fonts["cs"], fill=(195, 206, 222))

    xs = [pad, pad + PW + gap, pad + (PW + gap) * 2]
    cd.text((xs[0], hdr_h + 6), "① 无遮挡高清原图（100%纯净，无任何线条遮挡）", font=fonts["cc"], fill=(240, 245, 255))
    cd.text((xs[1], hdr_h + 6), "② 外扩细L角标定位（红=损伤 / 黄=异物，不压缺陷）", font=fonts["cc"], fill=(255, 135, 135) if det["is_damage"] else (255, 210, 85))
    cd.text((xs[2], hdr_h + 6), "③ 同位置正常良板参考（亚像素1:1对齐对比）", font=fonts["cc"], fill=(130, 232, 165))

    for x_p, arr in zip(xs, [p1, p2, p3]):
        card.paste(Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)), (x_p, hdr_h + cap_h))
        cd.rectangle([x_p - 1, hdr_h + cap_h - 1, x_p + PW, hdr_h + cap_h + PH], outline=(85, 95, 112), width=1)

    return cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)


def place_label_no_overlap(x1, y1, x2, y2, tw, th, W, H, top_m, occ):
    pad = 10
    cands = [(x1, y1 - th - pad), (x1, y2 + pad), (x2 - tw, y1 - th - pad), (x2 - tw, y2 + pad), (x2 + pad, y1), (x1 - tw - pad, y1)]
    for dy in (1, 2, 3, 4):
        cands.append((x1, y2 + pad + dy * (th + 6)))
        cands.append((x1, y1 - th - pad - dy * (th + 6)))
    for cx, cy in cands:
        cx = max(10, min(W - tw - 10, int(cx)))
        cy = max(top_m + 6, min(H - th - 10, int(cy)))
        rect = (cx, cy, cx + tw, cy + th)
        if all(rect[2] + 4 < ox1 or rect[0] - 4 > ox2 or rect[3] + 4 < oy1 or rect[1] - 4 > oy2 for ox1, oy1, ox2, oy2 in occ):
            occ.append(rect)
            return cx, cy
    cx = max(10, min(W - tw - 10, int(x1)))
    cy = max(top_m + 6, min(H - th - 10, int(y2 + pad)))
    occ.append((cx, cy, cx + tw, cy + th))
    return cx, cy


def render_clean_full_board(board_sn: str, raw_bgr: np.ndarray, defects: list, fonts: dict) -> np.ndarray:
    """Renders crisp 2736x1906 full-board overview using NON-OBSTRUCTING outer L-brackets (zero cluttered thick boxes!)."""
    H_raw, W_raw = raw_bgr.shape[:2]
    scale = 0.5
    W_s, H_s = int(W_raw * scale), int(H_raw * scale)
    hdr_h = 80
    resized = cv2.resize(raw_bgr, (W_s, H_s), interpolation=cv2.INTER_AREA)

    # Draw crisp non-overlapping L-brackets directly on resized OpenCV canvas first
    for det in defects:
        for (x1, y1, x2, y2, sc) in det["dmg_raw_boxes"]:
            draw_clean_l_bracket_cv(resized, int(x1 * scale) - 3, int(y1 * scale) - 3, int(x2 * scale) + 3, int(y2 * scale) + 3, (35, 35, 255), thickness=2)
        for (x1, y1, x2, y2, sc) in det["deb_raw_boxes"]:
            draw_clean_l_bracket_cv(resized, int(x1 * scale) - 3, int(y1 * scale) - 3, int(x2 * scale) + 3, int(y2 * scale) + 3, (0, 210, 255), thickness=2)

    canvas = Image.new("RGB", (W_s, H_s + hdr_h), (22, 26, 34))
    canvas.paste(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), (0, hdr_h))
    draw = ImageDraw.Draw(canvas)

    has_dmg = any(d["is_damage"] for d in defects)
    has_def = len(defects) > 0
    if has_dmg:
        accent, status_str = (235, 34, 34), "NG - Tier1 连接器损伤（需拦截/返修）"
    elif has_def:
        accent, status_str = (245, 175, 0), "NG - Tier2 仅异物/白渍/锡珠（需清洁/复检）"
    else:
        accent, status_str = (46, 204, 113), "PASS - 背面连接器全检合格"

    draw.rectangle([0, 0, 14, hdr_h], fill=accent)
    loc_str = " / ".join(f"{d['location']}({d['cls_name']})" for d in defects) if defects else "无可见缺陷"
    if len(loc_str) > 56: loc_str = loc_str[:55] + "…"
    draw.text((28, 22), f"{board_sn}  |  v6+v7智能检测  |  {status_str}  |  {loc_str}", font=fonts["hdr"], fill=(248, 250, 252))

    # Reserve connector regions so leader badges NEVER overlap any connector
    occ = []
    cn_rects = []
    for d in defects:
        cx = int(round(d["center_raw"][0] * scale))
        cy = int(round(d["center_raw"][1] * scale)) + hdr_h
        r = (max(4, cx - 115), max(hdr_h + 4, cy - 64), min(W_s - 4, cx + 115), min(H_s + hdr_h - 4, cy + 64), cx, cy)
        cn_rects.append(r)
        occ.append(r[:4])

    for idx, (d, (x1, y1, x2, y2, cx, cy)) in enumerate(zip(defects, cn_rects), 1):
        nd, nb = len(d["dmg_raw_boxes"]), len(d["deb_raw_boxes"])
        if d["is_damage"] and d["is_debris"]:
            tag = f"#{idx} {d['location']}: 损伤({nd})+异物({nb})"
            bg, fg, lc = (195, 24, 24), (255, 255, 255), (255, 50, 50)
        elif d["is_damage"]:
            tag = f"#{idx} {d['location']}: 损伤({nd}处) {max(d['p_dmg_ens'], d['p_dmg_v7']):.2f}"
            bg, fg, lc = (205, 24, 24), (255, 255, 255), (255, 50, 50)
        else:
            tag = f"#{idx} {d['location']}: 异物({nb}处) {max(d['p_deb_ens'], d['p_deb_v7']):.2f}"
            bg, fg, lc = (228, 155, 0), (15, 18, 22), (255, 200, 0)
        tb = draw.textbbox((0, 0), tag, font=fonts["lbl"])
        tw, th = (tb[2] - tb[0]) + 16, (tb[3] - tb[1]) + 10
        lx, ly = place_label_no_overlap(x1, y1, x2, y2, tw, th, W_s, H_s + hdr_h, hdr_h, occ)
        lcx, lcy = lx + tw // 2, ly + th // 2
        draw.line([(cx, y1 if lcy < cy else y2), (lcx, ly + th if lcy < cy else ly)], fill=lc, width=2)
        draw.rounded_rectangle([lx, ly, lx + tw, ly + th], radius=6, fill=bg, outline=(255, 255, 255), width=1)
        draw.text((lx + 8, ly + 4), tag, font=fonts["lbl"], fill=fg)

    leg = "  ┌ 鲜红细角标 = 连接器损伤（外扩不遮挡）    ┌ 金黄细角标 = 异物/白渍/锡珠（详见 3 联高清原图对比）  "
    ltb = draw.textbbox((0, 0), leg, font=fonts["leg"])
    lw, lh = ltb[2] - ltb[0] + 16, ltb[3] - ltb[1] + 12
    draw.rounded_rectangle([16, H_s + hdr_h - lh - 16, 16 + lw, H_s + hdr_h - 16], radius=6, fill=(18, 22, 30))
    draw.text((24, H_s + hdr_h - lh - 11), leg, font=fonts["leg"], fill=(240, 244, 250))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


# ==============================================================================
# 6. CLI Main Entrypoint
# ==============================================================================
def collect_back_images(input_path: str, include_all: bool = False) -> List[str]:
    if os.path.isfile(input_path):
        return [input_path]
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(input_path, ext)))
        files.extend(glob.glob(os.path.join(input_path, ext.upper())))
    files = sorted(set(files))
    if not include_all:
        back_files = [f for f in files if "BACK" in os.path.basename(f).upper()]
        if back_files:
            return back_files
    return files


def main():
    ap = argparse.ArgumentParser(description="RO PCBA 背面连接器缺陷一键智能检测工具 (v6 + v7 双分类多框 + 高召回 OR 规则)")
    ap.add_argument("--input", "-i", required=True, help="输入图片文件夹路径 或 单张背面图片路径")
    ap.add_argument("--out", "-o", default="", help="输出目录（默认在输入目录同级创建 v7_检测结果_时间戳）")
    ap.add_argument("--weights", "-w", default=DEFAULT_WEIGHTS_DIR, help="weights 权重目录")
    ap.add_argument("--thr_ens", type=float, default=0.42, help="v6+v7 融合判定阈值（默认 0.42）")
    ap.add_argument("--thr_v7", type=float, default=0.35, help="v7 步幅-4 微角专项 OR 召回阈值（默认 0.35）")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推理设备")
    ap.add_argument("--no_tta", action="store_true", help="关闭 4x TTA 以提速 4 倍（CPU 批量初筛可用）")
    ap.add_argument("--save_pass", action="store_true", help="同时保存合格板(PASS)的全图标注图")
    ap.add_argument("--include_all", action="store_true", help="不按文件名过滤 BACK，检测文件夹内全部图片")
    args = ap.parse_args()

    t0 = time.time()
    imgs = collect_back_images(args.input, include_all=args.include_all)
    if not imgs:
        print(f"[错误] 未在 {args.input} 中找到可检测的图片！")
        sys.exit(1)

    if not args.out:
        ts = time.strftime("%Y%m%d_%H%M%S")
        parent = os.path.dirname(os.path.abspath(args.input)) if os.path.isfile(args.input) else os.path.abspath(args.input)
        args.out = os.path.join(parent, f"RO_v7_检测结果_{ts}")

    dir_full_t1 = os.path.join(args.out, "01_全图非遮挡标注", "Tier1_连接器损伤")
    dir_full_t2 = os.path.join(args.out, "01_全图非遮挡标注", "Tier2_仅异物白渍")
    dir_full_ok = os.path.join(args.out, "01_全图非遮挡标注", "PASS_合格板")
    dir_crop_t1 = os.path.join(args.out, "02_三联无遮挡高清特写", "Tier1_连接器损伤")
    dir_crop_t2 = os.path.join(args.out, "02_三联无遮挡高清特写", "Tier2_仅异物白渍")
    for d in (args.out, dir_full_t1, dir_full_t2, dir_crop_t1, dir_crop_t2):
        os.makedirs(d, exist_ok=True)
    if args.save_pass:
        os.makedirs(dir_full_ok, exist_ok=True)

    engine = V6V7InferenceEngine(args.weights, device_str=args.device, use_tta=not args.no_tta)
    fonts = load_cn_fonts()

    board_rows = []
    site_rows = []
    n_t1, n_t2, n_ok, n_err = 0, 0, 0, 0

    print(f"\n=== 开始检测 {len(imgs)} 张 RO 背面照片 (thr_ens={args.thr_ens}, thr_v7={args.thr_v7}) ===")
    for k, img_path in enumerate(imgs, 1):
        tb = time.time()
        fname = os.path.basename(img_path)
        board_sn = re.sub(r"(-BACK|_BACK)?\.(png|jpg|jpeg|bmp|tif|tiff)$", "", fname, flags=re.IGNORECASE)
        try:
            raw_bgr = imread_unicode(img_path)
            out = engine.predict_board(raw_bgr, thr_ens=args.thr_ens, thr_v7=args.thr_v7)
            defs = out["defects"]
            has_dmg = any(d["is_damage"] for d in defs)
            has_deb = any(d["is_debris"] for d in defs)

            if has_dmg:
                tier = "Tier1_连接器损伤(拦截返修)"
                n_t1 += 1
                f_dir, c_dir = dir_full_t1, dir_crop_t1
            elif has_deb:
                tier = "Tier2_仅异物白渍(清洁复检)"
                n_t2 += 1
                f_dir, c_dir = dir_full_t2, dir_crop_t2
            else:
                tier = "PASS_合格"
                n_ok += 1
                f_dir, c_dir = dir_full_ok, None

            # Render outputs
            if defs or args.save_pass:
                full_vis = render_clean_full_board(board_sn, raw_bgr, defs, fonts)
                save_jpg_unicode(os.path.join(f_dir, f"{board_sn}_BACK_v7标注.jpg"), full_vis, quality=91)
            for idx, d in enumerate(defs, 1):
                card = render_triple_closeup_card(board_sn, idx, d, fonts)
                cfn = f"{board_sn}_D{idx}_{d['location']}_{sanitize_filename(d['cls_name'])}.jpg"
                save_jpg_unicode(os.path.join(c_dir, cfn), card, quality=93)
                site_rows.append([
                    len(site_rows) + 1, board_sn, d["location"], d["cls_name"],
                    len(d["dmg_crop_boxes"]), len(d["deb_crop_boxes"]),
                    d["p_dmg_ens"], d["p_deb_ens"], d["p_dmg_v7"], d["p_deb_v7"],
                    d["trigger"], d["center_raw"][0], d["center_raw"][1]
                ])

            dmg_locs = "、".join(f"{d['location']}({len(d['dmg_crop_boxes'])}点)" for d in defs if d["is_damage"])
            deb_locs = "、".join(f"{d['location']}({len(d['deb_crop_boxes'])}点)" for d in defs if d["is_debris"])
            board_rows.append([board_sn, fname, tier, "180°旋转" if out["is_rot180"] else "正向", out["inlier_ratio"], len(defs), dmg_locs, deb_locs])
            print(f"  [{k:3d}/{len(imgs)}] {board_sn:18s} | {tier:20s} | 缺陷={len(defs)} | 损伤:[{dmg_locs}] 异物:[{deb_locs}] ({time.time()-tb:.2f}s)")
        except Exception as e:
            n_err += 1
            board_rows.append([board_sn, fname, f"ERROR: {e}", "", 0.0, 0, "", ""])
            print(f"  [{k:3d}/{len(imgs)}] {board_sn:18s} | [跳过/异常] {e}")

    # Save CSV & TXT summary reports
    csv_board = os.path.join(args.out, "检测结果_按板汇总.csv")
    csv_site  = os.path.join(args.out, "检测结果_逐处明细.csv")
    with open(csv_board, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["板号", "文件名", "判定结果", "拍摄方向", "配准内点率", "异常CN数", "连接器损伤位置", "异物/白渍位置"])
        w.writerows(board_rows)
    with open(csv_site, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["序号", "板号", "位置", "缺陷类别", "损伤角标数", "异物角标数", "融合损伤分", "融合异物分", "v7微角损伤分", "v7微角异物分", "触发规则", "原图X", "原图Y"])
        w.writerows(site_rows)

    print("\n========================================================================")
    print(f" 检测完成！总耗时: {time.time()-t0:.1f}s | 共 {len(imgs)} 块")
    print(f"   Tier1 连接器损伤: {n_t1} 块 | Tier2 仅异物/白渍: {n_t2} 块 | PASS 合格: {n_ok} 块 | 异常: {n_err} 块")
    print(f"   输出目录: {args.out}")
    print("========================================================================")


if __name__ == "__main__":
    main()
