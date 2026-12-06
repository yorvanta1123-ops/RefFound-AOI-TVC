# -*- coding: utf-8 -*-
"""
Download official VisA dataset PCB subsets (pcb1, pcb2, pcb3, pcb4) + split_csv/1cls.csv
from hf-mirror.com (mirror of imaadd05/visa-anomaly-detection) for public PCBA generalization check.
"""
import os, csv, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT_DIR = r"D:\pcba_b4_inference_20261123\datasets\VisA_pcb"
BASE_URL = "https://hf-mirror.com/datasets/imaadd05/visa-anomaly-detection/resolve/main"
os.makedirs(OUT_DIR, exist_ok=True)

def download_one(rel_path, retries=4):
    dst = os.path.join(OUT_DIR, rel_path.replace("/", os.sep))
    if os.path.exists(dst) and os.path.getsize(dst) > 100:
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
            return "ok"
        except Exception as e:
            if att == retries - 1:
                return f"err:{rel_path}:{e}"
            time.sleep(0.8 * (att + 1))

t0 = time.time()
print("[VisA] Downloading split_csv/1cls.csv ...", flush=True)
st = download_one("split_csv/1cls.csv")
print("  1cls.csv:", st, flush=True)

csv_path = os.path.join(OUT_DIR, "split_csv", "1cls.csv")
tasks = []
with open(csv_path, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["object"] in ("pcb1", "pcb2", "pcb3", "pcb4"):
            tasks.append(row["image"])

print(f"[VisA] Total pcb1-pcb4 images in official 1cls.csv: {len(tasks)}", flush=True)
ok_cnt = skip_cnt = err_cnt = 0
errs = []
with ThreadPoolExecutor(max_workers=16) as ex:
    futs = [ex.submit(download_one, p) for p in tasks]
    for idx, fut in enumerate(as_completed(futs), 1):
        res = fut.result()
        if res == "ok": ok_cnt += 1
        elif res == "skip": skip_cnt += 1
        else:
            err_cnt += 1
            errs.append(res)
        if idx % 500 == 0 or idx == len(tasks):
            print(f"  progress {idx}/{len(tasks)} | ok={ok_cnt} skip={skip_cnt} err={err_cnt} | {time.time()-t0:.1f}s", flush=True)

print(f"[VisA] DONE in {time.time()-t0:.1f}s | ok={ok_cnt} skip={skip_cnt} err={err_cnt}", flush=True)
if errs:
    print("  sample errors:", errs[:5], flush=True)
