from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import site
import sys
import unittest


def checked_module(name, root):
    module = importlib.import_module(name)
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError(f"{name} loaded from {path}; expected under {root}")
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-python", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--flashmla-python", type=Path)
    parser.add_argument("--metadata-site", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--unit", action="store_true")
    parser.add_argument("-k")
    parser.add_argument("tests", nargs="*")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = [args.adapter_root, root, args.official_python]
    if args.flashmla_python:
        paths.append(args.flashmla_python)
    if args.metadata_site:
        paths.append(args.metadata_site)
    for path in paths:
        if not path.is_dir():
            parser.error(f"missing source/provider directory: {path}")
    if not (args.official_python / "sglang/__init__.py").is_file():
        parser.error("--official-python must contain sglang/__init__.py")
    if not args.unit and not args.tests:
        parser.error("select runtime test modules or --unit")
    if args.unit and args.tests:
        parser.error("--unit and runtime modules are mutually exclusive")
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    sys.path[:0] = list(map(str, paths))
    sys.path.extend(path for path in site.getsitepackages() if path not in sys.path)
    os.environ["HCU_ADAPTER_HOST"] = "sglang"
    if not args.unit:
        for key in ("SGLANG_USE_LIGHTOP", "SGLANG_USE_LIGHTOP_CHANNEL_FP8"):
            os.environ.setdefault(key, "1")
            if os.environ[key] != "1":
                parser.error(f"MiniMax GPU acceptance requires {key}=1")
        os.environ["HCU_PLUGIN_RUN_GPU_TESTS"] = "1"
    if args.reference_root:
        os.environ["HCU_M3_REFERENCE"] = str(args.reference_root)
    from hcu_adapter.bootstrap import install

    install()
    os.environ["HCU_ADAPTER_HOST"] = "none"
    os.environ.pop("_HCU_ADAPTER_ACTIVE_HOST", None)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("this lane requires a visible HCU GPU, including runtime-dependent unit tests")
    checked_module("hcu_adapter", args.adapter_root)
    checked_module("sglang", args.official_python)
    checked_module("hcu_sglang", root)
    from hcu_sglang.environ import register_envs

    register_envs()
    report = {
        "python": sys.executable,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(),
        "paths": list(map(str, paths)),
        "lightop": {key: os.environ.get(key) for key in
                    ("SGLANG_USE_LIGHTOP", "SGLANG_USE_LIGHTOP_CHANNEL_FP8")},
    }
    if args.flashmla_python:
        flashmla = checked_module("flash_mla", args.flashmla_python)
        for name in ("flash_mla_sparse_fwd", "msa128_expand_block_indexes"):
            if not callable(getattr(flashmla, name, None)):
                raise RuntimeError(f"FlashMLA provider is missing {name}: {flashmla.__file__}")
        report["flashmla"] = {
            str(path.relative_to(args.flashmla_python)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(args.flashmla_python.rglob("*"))
            if path.is_file() and path.suffix in (".so", ".py")
        }
    print("MINIMAX_TEST_ENV " + json.dumps(report, sort_keys=True), flush=True)
    loader = unittest.TestLoader()
    if args.k:
        loader.testNamePatterns = ["*" + value + "*" for value in args.k.split(",")]
    if args.unit:
        suite = loader.discover(str(root / "tests"))
    else:
        sys.path.insert(0, str(root / "tests/runtime"))
        suite = unittest.TestSuite(loader.loadTestsFromName(name) for name in args.tests)
    if not suite.countTestCases():
        raise RuntimeError("no tests selected")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
