"""Download the Match board 2 and 3 recordings listed in data/processed/manifest.csv.

Usage:
    python src/download.py --participants 9 -> small test
    python src/download.py-> everything
"""
import argparse
import http.client
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://physionet.org/files/eeg-eye-gaze-data/1.0.0"


def download(url, dest, retries=5):
    """Download url to dest through a .part file. Complete files are skipped."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                size = int(response.headers["Content-Length"])
                if dest.exists() and dest.stat().st_size == size:
                    return "ok"
                part = dest.with_name(dest.name + ".part")
                with open(part, "wb") as f:
                    shutil.copyfileobj(response, f)
            if part.stat().st_size != size:
                raise ConnectionError("incomplete download")
            part.replace(dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404 or attempt == retries - 1:
                return f"HTTP {e.code}"
        except (OSError, http.client.HTTPException) as e:
            if attempt == retries - 1:
                return type(e).__name__
        time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants", type=int, nargs="*", help="only these participant IDs")
    args = parser.parse_args()

    manifest = pd.read_csv(ROOT / "data" / "processed" / "manifest.csv")
    if args.participants:
        manifest = manifest[manifest["participant_id"].isin(args.participants)]

    jobs = []
    for folder, ext, column in (("EEG", "edf", "eeg_duration_s"), ("EYE", "csv", "eye_duration_s")):
        (ROOT / "data" / "raw" / folder).mkdir(parents=True, exist_ok=True)
        for record in manifest.loc[manifest[column].notna(), "record_id"]:
            jobs.append((record, folder, f"{record}.{ext}"))

    def run(job):
        record, folder, name = job
        status = download(f"{BASE_URL}/{folder}/{name}", ROOT / "data" / "raw" / folder / name)
        print(f"{folder}/{name}: {status}", flush=True)
        return {"record_id": record, "modality": folder, "status": status}

    with ThreadPoolExecutor(max_workers=2) as pool:
        log = pd.DataFrame(pool.map(run, jobs), columns=["record_id", "modality", "status"])

    log.to_csv(ROOT / "data" / "processed" / "download_log.csv", index=False)
    print(f"\n{(log['status'] == 'ok').sum()} of {len(log)} files available")


if __name__ == "__main__":
    main()
