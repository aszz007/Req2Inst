"""Capture or unpack the 16 supplemental webpage UI screenshots used in Req2Inst.

Implements the Design2Code-style headless browser screenshot capture workflow
(1280x1024 desktop viewport, disabled scrollbars, 1x device scale factor) for
capturing webpage HTML files or URLs into PNG screenshots, and also supports
extracting and SHA-256 verifying the 16 archived webpage screenshots from
`datasets/image/webpage_captures.zip`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "image" / "manifest.csv"
DEFAULT_ARCHIVE = REPO_ROOT / "datasets" / "image" / "webpage_captures.zip"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "raw" / "image" / "webpage_captures"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_chromium_binary(explicit: str | None = None) -> str:
    if explicit and Path(explicit).is_file():
        return explicit
    candidates = [
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("chrome"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError(
        "No Chromium/Chrome/Edge executable found. Pass --browser /path/to/chrome."
    )


def capture_target(
    browser: str,
    target_uri: str,
    output_png: Path,
    width: int = 1280,
    height: int = 1024,
    timeout: int = 30,
) -> None:
    output_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        f"--window-size={width},{height}",
        f"--screenshot={output_png}",
        target_uri,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0 or not output_png.is_file():
        raise RuntimeError(f"Headless capture failed for {target_uri}: {res.stderr.strip()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_unpack = sub.add_parser("unpack", help="Extract and SHA-256 verify the 16 archived webpage screenshots")
    p_unpack.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p_unpack.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_unpack.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p_unpack.add_argument("--verify-only", action="store_true")

    p_cap = sub.add_parser("capture", help="Render local HTML files or a URL list into 1280x1024 PNG screenshots")
    p_cap.add_argument("--html-dir", type=Path, default=None, help="Directory of .html files to render")
    p_cap.add_argument("--url", action="append", default=[], help="One or more webpage URLs to capture")
    p_cap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p_cap.add_argument("--browser", type=str, default=None, help="Path to Chrome/Chromium/Edge binary")
    p_cap.add_argument("--width", type=int, default=1280)
    p_cap.add_argument("--height", type=int, default=1024)
    p_cap.add_argument("--timeout", type=int, default=30)

    args = parser.parse_args()

    if args.command == "unpack":
        with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
            rows = [
                r for r in csv.DictReader(handle)
                if (r.get("source_type") or "").strip().lower() == "webpage_capture"
            ]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if not args.verify_only:
            with zipfile.ZipFile(args.archive) as zf:
                zf.extractall(args.output_dir)
        ok = 0
        failures = []
        for row in rows:
            target = args.output_dir / "png" / row["filename"]
            if not target.is_file():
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
        print(f"Verified {ok}/{len(rows)} supplemental webpage screenshots (failures={len(failures)})")
        if failures:
            for fn, reason in failures:
                print(f"  {fn}: {reason}", file=sys.stderr)
            return 1
        return 0

    browser = find_chromium_binary(args.browser)
    targets: list[tuple[str, str]] = []
    if args.html_dir:
        for html_file in sorted(args.html_dir.glob("*.html")):
            targets.append((html_file.stem, html_file.resolve().as_uri()))
    for idx, url in enumerate(args.url, 1):
        targets.append((f"capture_{idx:04d}", url))
    if not targets:
        print("Provide --html-dir or at least one --url.", file=sys.stderr)
        return 2

    png_dir = args.output_dir / "png"
    for stem, uri in targets:
        out_png = png_dir / f"{stem}.png"
        capture_target(browser, uri, out_png, width=args.width, height=args.height, timeout=args.timeout)
        print(f"Captured {out_png.name} (sha256={sha256_file(out_png)[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
