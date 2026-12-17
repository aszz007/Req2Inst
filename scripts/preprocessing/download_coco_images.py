"""Download and SHA-256 verify the 500 MS COCO 2017 images used in Req2Inst.

The Image modality in Req2Inst comprises 500 UI design screenshots (484 from
Design2Code + 16 captured webpages) and 500 MS COCO 2017 images indexed in
`datasets/image/manifest.csv`. Because MS COCO images are governed by the
MS COCO Terms of Use and upstream Flickr image licenses, raw JPEG files are not
redistributed in this repository. This script fetches each MS COCO image
(`source_type == "coco"`) directly from the official MS COCO image server and
verifies its SHA-256 digest against the manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "image" / "manifest.csv"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "raw" / "image" / "coco_500"
COCO_MIRRORS = (
    "http://images.cocodataset.org/train2017/{filename}",
    "http://images.cocodataset.org/val2017/{filename}",
    "http://images.cocodataset.org/test2017/{filename}",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_one(row: dict, output_dir: Path, timeout: int, verify_only: bool) -> tuple[str, str]:
    filename = row.get("filename") or row["coco_filename"]
    expected = row["sha256"].strip().lower()
    target = output_dir / filename

    if target.is_file():
        actual = sha256_file(target)
        if actual == expected:
            return filename, "ok"
        if verify_only:
            return filename, f"sha256_mismatch:{actual}"
        target.unlink()

    if verify_only:
        return filename, "missing"

    last_error = "no_mirror_succeeded"
    for template in COCO_MIRRORS:
        url = template.format(filename=filename)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Req2Inst-Dataset-Downloader/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = response.read()
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                last_error = f"sha256_mismatch({url})"
                continue
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
            return filename, "downloaded"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = f"{type(exc).__name__}:{exc}"
    return filename, f"failed:{last_error}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to datasets/image/manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory for MS COCO JPEG files")
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all", help="Subset split to fetch")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download workers")
    parser.add_argument("--timeout", type=int, default=30, help="Per-request timeout in seconds")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files")
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if (row.get("source_type") or "coco").strip().lower() == "coco"
        ]

    if args.split != "all":
        rows = [row for row in rows if row["split"] == args.split]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "downloaded": 0, "failed": 0}
    failures = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(fetch_one, row, args.output_dir, args.timeout, args.verify_only) for row in rows]
        for idx, future in enumerate(concurrent.futures.as_completed(futures), 1):
            filename, status = future.result()
            if status in ("ok", "downloaded"):
                counts[status] += 1
            else:
                counts["failed"] += 1
                failures.append((filename, status))
            if idx % 100 == 0 or idx == len(rows):
                print(
                    f"[{idx}/{len(rows)}] ok={counts['ok']} downloaded={counts['downloaded']} failed={counts['failed']}",
                    flush=True,
                )

    if failures:
        print("Failed entries (first 20):", file=sys.stderr)
        for filename, reason in failures[:20]:
            print(f"  {filename}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
