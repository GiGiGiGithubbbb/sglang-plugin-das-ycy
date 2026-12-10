import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU Torch")
class SlimQuantCpuEntrypointTests(unittest.TestCase):
    def setUp(self):
        source = os.environ.get("SGLANG_SOURCE_ROOT")
        if not source or not (Path(source) / "python/sglang/srt/model_loader/loader.py").is_file():
            self.skipTest("requires SGLANG_SOURCE_ROOT with SGLang source")

    def run_script(self, name):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tests/runtime" / name)],
            cwd=ROOT,
            env=dict(os.environ, PYTHONUTF8="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_metadata_script(self):
        self.run_script("slimquant_metadata_cpu.py")

    def test_review_script(self):
        self.run_script("slimquant_review_cpu.py")


if __name__ == "__main__":
    unittest.main()
