# -*- coding: utf-8 -*-
"""
Download official VisA dataset PCB subsets (pcb1, pcb2, pcb3, pcb4) RGB images,
ground-truth anomaly masks, and split_csv/1cls.csv from hf-mirror.com
(mirror of imaadd05/visa-anomaly-detection) for public PCBA generalization checks.
"""
import os, sys, csv, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT_DIR = os.environ.get("VISA_DIR", "./data/VisA_pcb")
BASE_URL = "https://hf-mirror.com/datasets/imaadd05/visa-anomaly-detection/resolve/main"
PCB_SUBSETS = ("pcb1", "pcb2", "pcb3", "pcb4")


def collect_visa_pcb_tasks(csv_path):
    """Collect deduplicated relative image and non-empty anomaly mask paths for pcb1-pcb4."""
    img_tasks, mask_tasks = [], []
    seen_imgs, seen_masks = set(), set()
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("object") in PCB_SUBSETS:
                img_rel = (row.get("image") or "").strip()
                if img_rel and img_rel not in seen_imgs:
                    seen_imgs.add(img_rel)
                    img_tasks.append(img_rel)
                mask_rel = (row.get("mask") or "").strip()
                if mask_rel and mask_rel not in seen_masks:
                    seen_masks.add(mask_rel)
                    mask_tasks.append(mask_rel)
    return img_tasks, mask_tasks


def verify_readable_file(dst):
    """Verify file exists, is non-empty, and (when Pillow is available) decodes as an image."""
    if not os.path.exists(dst) or os.path.getsize(dst) <= 100:
        return False
    ext = os.path.splitext(dst)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
        try:
            from PIL import Image
            with Image.open(dst) as im:
                im.verify()
        except ImportError:
            pass
        except Exception:
            return False
    return True


def download_one(rel_path, out_dir=OUT_DIR, retries=4):
    dst = os.path.join(out_dir, rel_path.replace("/", os.sep))
    if verify_readable_file(dst):
        return "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{BASE_URL}/{rel_path}"
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            tmp = dst + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)
            if not verify_readable_file(dst):
                raise RuntimeError("downloaded file failed integrity check")
            return "ok"
        except Exception as e:
            if att == retries - 1:
                return f"err:{rel_path}:{e}"
            time.sleep(0.8 * (att + 1))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    print("[VisA] Downloading split_csv/1cls.csv ...", flush=True)
    st = download_one("split_csv/1cls.csv")
    print("  1cls.csv:", st, flush=True)
    if st.startswith("err:"):
        raise RuntimeError(f"Failed to download split_csv/1cls.csv: {st}")

    csv_path = os.path.join(OUT_DIR, "split_csv", "1cls.csv")
    img_tasks, mask_tasks = collect_visa_pcb_tasks(csv_path)
    tasks = img_tasks + mask_tasks
    print(
        f"[VisA] Official 1cls.csv pcb1-pcb4 targets: "
        f"{len(img_tasks)} images + {len(mask_tasks)} masks = {len(tasks)} files",
        flush=True,
    )
    assert len(img_tasks) == 4416, f"Expected 4416 pcb1-pcb4 images, found {len(img_tasks)}"
    assert len(mask_tasks) == 400, f"Expected 400 pcb1-pcb4 anomaly masks, found {len(mask_tasks)}"

    ok_cnt = skip_cnt = err_cnt = 0
    errs = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(download_one, p) for p in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res == "ok":
                ok_cnt += 1
            elif res == "skip":
                skip_cnt += 1
            else:
                err_cnt += 1
                errs.append(res)
            if idx % 500 == 0 or idx == len(tasks):
                print(
                    f"  progress {idx}/{len(tasks)} | ok={ok_cnt} skip={skip_cnt} err={err_cnt} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    print(f"[VisA] DONE in {time.time()-t0:.1f}s | ok={ok_cnt} skip={skip_cnt} err={err_cnt}", flush=True)
    if errs:
        print("  sample errors:", errs[:5], flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
