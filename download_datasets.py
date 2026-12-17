"""Fast parallel HTTP-Range downloader for CSE-CIC-IDS2018 (AWS S3) and CIC-IDS2017 (HF).

Uses multi-connection HTTP Range chunking (16 concurrent 16 MB chunks) so high-latency
S3 transfers saturate full local bandwidth instead of stalling on one TCP stream.
Skips files already downloaded with matching exact byte size.
"""

import os
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from huggingface_hub import snapshot_download

S3_BASE = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com"
S3_PREFIX = "Processed Traffic Data for ML Algorithms/"
DIR_2018 = os.path.join("data", "cse-cic-ids2018")
DIR_2017 = os.path.join("data", "cic-ids2017")

CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB per HTTP range chunk
MAX_WORKERS = 16


def list_s3_csvs():
    url = f"{S3_BASE}/?list-type=2&prefix={urllib.parse.quote(S3_PREFIX)}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    items = []
    for c in root.findall("s3:Contents", ns):
        key = c.find("s3:Key", ns).text
        size = int(c.find("s3:Size", ns).text)
        if key.endswith(".csv") and size > 0:
            items.append((key, size))
    return items


def fetch_range(session, url, start, end, retries=5):
    headers = {"Range": f"bytes={start}-{end}"}
    expected = end - start + 1
    for attempt in range(retries):
        try:
            with session.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    raise IOError(f"HTTP {r.status_code}")
                data = r.content
                if len(data) != expected:
                    raise IOError(f"Short read {len(data)} != {expected}")
                return start, data
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def download_s3_multipart(key, expected_size, out_dir):
    fname = os.path.basename(key)
    dest = os.path.join(out_dir, fname)
    part = dest + ".part"

    if os.path.exists(dest) and os.path.getsize(dest) == expected_size:
        print(f"  [cached    ] {fname:55s} {expected_size/1e6:7.1f} MB", flush=True)
        return

    url = f"{S3_BASE}/{urllib.parse.quote(key, safe='/')}"
    ranges = []
    for s in range(0, expected_size, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE - 1, expected_size - 1)
        ranges.append((s, e))

    t0 = time.time()
    # Pre-allocate target file
    with open(part, "wb") as f:
        f.truncate(expected_size)

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=MAX_WORKERS, pool_maxsize=MAX_WORKERS)
    session.mount("https://", adapter)

    done_bytes = 0
    last_log = t0
    with open(part, "r+b") as f:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(fetch_range, session, url, s, e) for s, e in ranges]
            for fut in as_completed(futs):
                start, data = fut.result()
                f.seek(start)
                f.write(data)
                done_bytes += len(data)
                now = time.time()
                if now - last_log >= 15.0 or done_bytes == expected_size:
                    rate = (done_bytes / 1e6) / max(now - t0, 1e-6)
                    pct = 100.0 * done_bytes / expected_size
                    if expected_size > 1_000_000_000:
                        print(f"    {fname}: {pct:5.1f}% ({done_bytes/1e6:6.1f}/{expected_size/1e6:6.1f} MB, {rate:5.1f} MB/s)", flush=True)
                    last_log = now

    actual = os.path.getsize(part)
    if actual != expected_size:
        raise IOError(f"{fname}: expected {expected_size}, got {actual}")
    os.replace(part, dest)
    dt = max(time.time() - t0, 1e-6)
    print(f"  [downloaded] {fname:55s} {expected_size/1e6:7.1f} MB ({expected_size/1e6/dt:5.1f} MB/s, {dt:.0f}s)", flush=True)


def download_2018():
    os.makedirs(DIR_2018, exist_ok=True)
    # Remove any leftover .part files from interrupted runs
    for fn in os.listdir(DIR_2018):
        if fn.endswith(".part"):
            os.remove(os.path.join(DIR_2018, fn))

    items = list_s3_csvs()
    items.sort(key=lambda x: x[1])  # smaller files first for fast progress, then 4 GB file
    total_gb = sum(sz for _, sz in items) / 1e9
    print(f"CSE-CIC-IDS2018: {len(items)} CSV files ({total_gb:.2f} GB total, {MAX_WORKERS}x range streams)", flush=True)
    t_all = time.time()
    for k, sz in items:
        download_s3_multipart(k, sz, DIR_2018)
    print(f"CSE-CIC-IDS2018 done in {time.time() - t_all:.1f}s\n", flush=True)


def download_2017():
    os.makedirs(DIR_2017, exist_ok=True)
    csvs = [f for f in os.listdir(DIR_2017) if f.endswith(".csv")]
    if len(csvs) >= 8:
        total_mb = sum(os.path.getsize(os.path.join(DIR_2017, f)) for f in csvs) / 1e6
        print(f"CIC-IDS2017: cached ({len(csvs)} CSVs, {total_mb:.1f} MB)\n", flush=True)
        return
    print("CIC-IDS2017: downloading CSVs from Hugging Face (c01dsnap/CIC-IDS2017)...", flush=True)
    t0 = time.time()
    snapshot_download(
        "c01dsnap/CIC-IDS2017",
        repo_type="dataset",
        allow_patterns="*.csv",
        local_dir=DIR_2017,
    )
    csvs = [f for f in os.listdir(DIR_2017) if f.endswith(".csv")]
    total_mb = sum(os.path.getsize(os.path.join(DIR_2017, f)) for f in csvs) / 1e6
    print(f"CIC-IDS2017 done in {time.time() - t0:.1f}s ({len(csvs)} CSVs, {total_mb:.1f} MB)\n", flush=True)


if __name__ == "__main__":
    download_2017()
    download_2018()
