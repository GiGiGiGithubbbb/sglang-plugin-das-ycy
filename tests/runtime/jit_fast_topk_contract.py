import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hcu_sglang import jit_overlay_loader as C
from sglang.kernels.jit.utils import load_jit as early_load
from sglang.kernels.jit.utils.compile import loader as N
from sglang.srt.plugins.hook_registry import HookRegistry


class CapturedSpec(Exception):
    pass


class FastTopKBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        HookRegistry.reset()
        with patch.object(C, '_overlay_enabled', return_value=False):
            C.register_hooks()
        HookRegistry.apply_hooks()

    def capture(self, **kwargs):
        captured = []
        def key(spec, build_file):
            captured.append(spec)
            raise CapturedSpec()
        with patch.object(N.cache, 'compute_build_key', side_effect=key):
            with self.assertRaises(CapturedSpec):
                early_load('topk_accuracy_contract', **kwargs)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_native_caller_uses_fixed_topk_source_without_global_overlay(self):
        with patch.object(C, 'is_hcu', return_value=True):
            spec = self.capture(cuda_files=['elementwise/fast_topk.cuh'])
        self.assertEqual(Path(spec.cuda_files[0]), C._OVERLAY_ROOT / 'csrc/elementwise/fast_topk.cuh')
        self.assertNotIn(str(C._OVERLAY_ROOT / 'include'), spec.include_paths)

    def test_non_hcu_and_external_and_other_sources_keep_effective_provider(self):
        with patch.object(C, 'is_hcu', return_value=False):
            spec = self.capture(cuda_files=['elementwise/fast_topk.cuh'])
        self.assertNotEqual(Path(spec.cuda_files[0]), C._OVERLAY_ROOT / 'csrc/elementwise/fast_topk.cuh')
        with tempfile.TemporaryDirectory() as folder:
            external = Path(folder) / 'fast_topk.cuh'
            external.write_text('int caller_owned;\n')
            with patch.object(C, 'is_hcu', return_value=True):
                spec = self.capture(cuda_files=[str(external)])
            self.assertEqual(Path(spec.cuda_files[0]), external)
        with patch.object(C, 'is_hcu', return_value=True):
            spec = self.capture(cuda_files=['deepseek_v4/c_plan.cuh'])
        self.assertNotEqual(Path(spec.cuda_files[0]), C._OVERLAY_ROOT / 'csrc/deepseek_v4/c_plan.cuh')

    def test_kimi_situ_uses_the_hcu_header_only_on_hcu(self):
        source = 'kimi_k3/situ_and_mul.cuh'
        overlay = C._OVERLAY_ROOT / 'csrc' / source
        self.assertTrue(overlay.is_file())
        for is_hcu in (False, True):
            with self.subTest(is_hcu=is_hcu), patch.object(C, 'is_hcu', return_value=is_hcu):
                self.assertEqual(Path(self.capture(cuda_files=[source]).cuda_files[0]) == overlay, is_hcu)


if __name__ == '__main__':
    unittest.main()
