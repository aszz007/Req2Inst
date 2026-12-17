"""Download, SHA-256 verify, and extract Req2Inst research artifacts from GitHub Releases.

Reads `artifacts/manifest.json` and supports selective download by artifact group
or individual artifact name. Verifies SHA-256 checksums before extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "artifacts" / "manifest.json"
DEFAULT_DOWNLOAD_DIR = REPO_ROOT / "outputs" / "downloads"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, expected_size: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Req2Inst-Artifact-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        downloaded = 0
        last_pct = -1
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if expected_size:
                pct = int(downloaded * 100 / expected_size)
                if pct >= last_pct + 10:
                    last_pct = pct
                    print(
                        f"  ... {pct:3d}% ({downloaded / (1024*1024):.1f} / {expected_size / (1024*1024):.1f} MB)",
                        flush=True,
                    )
    tmp.replace(dest)


def safe_extract(archive_path: Path, target_dir: Path) -> None:
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        for info in zf.infolist():
            dest = (target_dir / info.filename).resolve()
            if not dest.is_relative_to(target_dir):
                raise ValueError(f"Unsafe path in archive {archive_path}: {info.filename}")
        zf.extractall(target_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--list", action="store_true", help="List available artifacts and sizes")
    parser.add_argument(
        "--group",
        choices=("revision-v4-caches", "caches", "adapters-v4", "adapters-legacy", "adapters-bf16", "datasets-historical", "all"),
        default=None,
        help="Use revision-v4-caches for the independent evaluation suite or caches for non-development archives",
    )
    parser.add_argument("--release", default=None, help="Filter artifacts by release tag (e.g., v1.0.0, v1.0.1, or v1.0.2)")
    parser.add_argument("--artifact", action="append", default=[], help="Specific artifact name(s) to download")
    parser.add_argument("--no-extract", action="store_true", help="Download and verify SHA-256 without extracting")
    parser.add_argument("--keep-archives", action="store_true", help="Keep downloaded ZIP archives after extraction")
    parser.add_argument("--verify-only", action="store_true", help="Verify already-downloaded archives against SHA-256")
    parser.add_argument("--include-development", action="store_true",
                        help="Include archived RoutingDev assets in lists and bulk downloads")
    args = parser.parse_args()

    if args.group == "revision-v4-caches" and args.artifact:
        parser.error("Select either revision-v4-caches or individual artifacts.")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    artifacts = manifest["artifacts"]

    if not args.include_development and args.group != "adapters-bf16":
        artifacts = [
            a for a in artifacts
            if not a.get("experiment_id", "").startswith("Round1-BF16-")
            or a["artifact_name"] in args.artifact
        ]

    if args.list or (args.group is None and not args.artifact and args.release is None):
        shown_tags = {item.get("release_tag", manifest["release_tag"]) for item in artifacts}
        tags = manifest.get("releases", [{"tag": manifest["release_tag"], "url": manifest["release_url"]}])
        for rel in tags:
            if rel["tag"] in shown_tags:
                print(f"Release {rel['tag']} ({rel['url']})")
        if not args.include_development and args.group != "adapters-bf16":
            print("Note: Development-only RoutingDev archives (including v1.0.2) are hidden by default; pass --include-development to list all releases.")
        print()
        print(f"{'Release':<8} {'Group':<20} {'Size (MB)':>10}  {'Artifact Name':<48} {'Extraction Path'}")
        print("-" * 124)
        for item in artifacts:
            tag = item.get("release_tag", manifest["release_tag"])
            mb = item["file_size"] / (1024 * 1024)
            print(f"{tag:<8} {item['group']:<20} {mb:>10.2f}  {item['artifact_name']:<48} {item['extraction_path']}")
        return 0

    selected = []
    for item in artifacts:
        item_tag = item.get("release_tag", manifest["release_tag"])
        if args.release and item_tag != args.release:
            continue
        if (
            args.group == "all"
            or (args.group == "revision-v4-caches" and item["group"] == "caches"
                and item.get("experiment_id") == "RevisionV4-NF4")
            or (args.group is not None and item["group"] == args.group)
            or item["artifact_name"] in args.artifact
            or (args.release is not None and args.group is None and not args.artifact)
        ):
            selected.append(item)
    if not selected:
        print("No matching artifacts found. Run with --list to inspect available artifacts.", file=sys.stderr)
        return 1

    for item in selected:
        name = item["artifact_name"]
        url = item["download_url"]
        expected_sha = item["sha256"].lower()
        expected_size = item["file_size"]
        archive_path = args.download_dir / name
        extract_dir = REPO_ROOT / item["extraction_path"]

        print(f"\n==> {name} ({expected_size / (1024*1024):.2f} MB)", flush=True)
        if archive_path.is_file() and sha256_file(archive_path) == expected_sha:
            print(f"  [OK] Local archive matches SHA-256 ({expected_sha[:16]}...)", flush=True)
        else:
            if args.verify_only:
                print(f"  [FAIL] Missing or checksum mismatch: {archive_path}", file=sys.stderr)
                return 1
            print(f"  Downloading {url}", flush=True)
            download_file(url, archive_path, expected_size=expected_size)
            actual_sha = sha256_file(archive_path)
            if actual_sha != expected_sha:
                archive_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch for {name}: expected {expected_sha}, got {actual_sha}"
                )
            print(f"  [OK] SHA-256 verified ({actual_sha[:16]}...)", flush=True)

        if not args.no_extract and not args.verify_only:
            print(f"  Extracting to {extract_dir}", flush=True)
            safe_extract(archive_path, extract_dir)
            if not args.keep_archives:
                archive_path.unlink(missing_ok=True)

    print("\nAll selected artifacts processed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
