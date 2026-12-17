"""Download and SHA-256 verify the 484 Design2Code UI screenshots used in Req2Inst.

The visual subset in Req2Inst comprises 500 UI design screenshots (484 from
SALT-NLP/Design2Code-hf and 16 additional captured webpages) and 500 MS COCO
2017 images, all indexed in `datasets/image/manifest.csv`.

This script downloads the official Design2Code parquet shard directly from
Hugging Face (`https://huggingface.co/datasets/SALT-NLP/Design2Code-hf`),
extracts all 484 PNG screenshots (and optionally their HTML/CSS sources),
and verifies every file's SHA-256 digest against `datasets/image/manifest.csv`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "image" / "manifest.csv"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "raw" / "image" / "design2code_484"
DEFAULT_HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
DESIGN2CODE_PARQUET_PATH = "datasets/SALT-NLP/Design2Code-hf/resolve/main/data/train-00000-of-00001.parquet"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_parquet(url: str, dest: Path, timeout: int, retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    for attempt in range(1, retries + 1):
        existing = tmp.stat().st_size if tmp.is_file() else 0
        headers = {"User-Agent": "Req2Inst-Dataset-Downloader/1.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                expected_total = None
                content_length = resp.headers.get("Content-Length")
                if content_length and content_length.isdigit():
                    expected_total = (existing if status == 206 else 0) + int(content_length)
                mode = "ab" if status == 206 and existing > 0 else "wb"
                with tmp.open(mode) as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
            if expected_total is None or tmp.stat().st_size >= expected_total:
                tmp.replace(dest)
                return
        except Exception:
            if attempt == retries:
                raise
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to datasets/image/manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory for extracted Design2Code PNGs")
    parser.add_argument("--parquet-cache", type=Path, default=None, help="Optional local path for the Design2Code parquet file")
    parser.add_argument("--hf-endpoint", type=str, default=DEFAULT_HF_ENDPOINT, help="Hugging Face endpoint base URL")
    parser.add_argument("--export-html", action="store_true", help="Also write each sample's HTML/CSS source alongside the PNG")
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all", help="Subset split to fetch")
    parser.add_argument("--timeout", type=int, default=180, help="Download timeout in seconds")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-extracted PNG files")
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            r for r in csv.DictReader(handle)
            if (r.get("source_type") or "").strip().lower() == "design2code"
        ]
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    if not rows:
        print("No design2code rows found in manifest.", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        ok = 0
        failures = []
        for row in rows:
            target = args.output_dir / row["filename"]
            expected = row["sha256"].strip().lower()
            if not target.is_file():
                failures.append((row["filename"], "missing"))
            else:
                actual = sha256_file(target)
                if actual == expected:
                    ok += 1
                else:
                    failures.append((row["filename"], f"sha256_mismatch:{actual}"))
        print(f"Verified {ok}/{len(rows)} Design2Code screenshots (failures={len(failures)})")
        if failures:
            for fn, reason in failures[:20]:
                print(f"  {fn}: {reason}", file=sys.stderr)
            return 1
        return 0

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        print(f"pyarrow is required to unpack Design2Code parquet: {exc}", file=sys.stderr)
        return 1

    parquet_path = args.parquet_cache or (args.output_dir / "_cache" / "train-00000-of-00001.parquet")
    if not parquet_path.is_file():
        parquet_url = f"{args.hf_endpoint.rstrip('/')}/{DESIGN2CODE_PARQUET_PATH}"
        print(f"Downloading Design2Code parquet from {parquet_url} -> {parquet_path}", flush=True)
        _download_parquet(parquet_url, parquet_path, args.timeout)

    table = pq.read_table(parquet_path)
    img_col = table["image"]
    txt_col = table["text"] if "text" in table.column_names else None

    ok = 0
    written = 0
    failures = []
    for row in rows:
        idx = int(row["original_id"])
        filename = row["filename"]
        expected = row["sha256"].strip().lower()
        target = args.output_dir / filename

        if target.is_file() and sha256_file(target) == expected:
            ok += 1
        else:
            raw_bytes = img_col[idx].as_py()["bytes"]
            actual = hashlib.sha256(raw_bytes).hexdigest()
            if actual != expected:
                failures.append((filename, f"sha256_mismatch:{actual}"))
                continue
            target.write_bytes(raw_bytes)
            written += 1

        if args.export_html and txt_col is not None:
            html_dir = args.output_dir / "html"
            html_dir.mkdir(exist_ok=True)
            (html_dir / f"{Path(filename).stem}.html").write_text(
                txt_col[idx].as_py() or "", encoding="utf-8"
            )

    print(f"Design2Code ready: ok={ok}, extracted={written}, failed={len(failures)} (total={len(rows)})")
    if failures:
        for fn, reason in failures[:20]:
            print(f"  {fn}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
