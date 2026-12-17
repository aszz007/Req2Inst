"""Check release selection without network, model imports, or GPU access."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseScopeTest(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/download_artifacts.py"), *args],
            text=True, capture_output=True, check=False,
        )

    def test_default_archive_boundary(self):
        current = self.invoke("--list")
        archive = self.invoke("--list", "--include-development")
        self.assertEqual(current.returncode, 0, current.stderr)
        self.assertEqual(archive.returncode, 0, archive.stderr)
        items = json.loads((ROOT / "artifacts/manifest.json").read_text())["artifacts"]
        for item in items:
            name = item["artifact_name"]
            self.assertIn(name, archive.stdout)
            self.assertEqual(name in current.stdout, "round1-bf16" not in name)

    def test_independent_cache_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.invoke("--group", "revision-v4-caches", "--verify-only", "--download-dir", tmp)
            self.assertEqual(run.returncode, 1)
            self.assertIn("caches-revision-v4-nf4.zip", run.stderr)
            mixed = self.invoke("--group", "revision-v4-caches", "--artifact", "extra", "--verify-only")
            self.assertEqual(mixed.returncode, 2)


if __name__ == "__main__":
    unittest.main()
