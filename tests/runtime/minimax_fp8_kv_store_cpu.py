import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs
from hcu_sglang.layers.attention import minimax_fp8_kv_store as store


register_envs()


class MiniMaxFp8KvStoreCpuTests(unittest.TestCase):
    @staticmethod
    def _pool(*, marked=True):
        return SimpleNamespace(
            _hcu_m3_scaled_fp8_store=marked,
            is_quantized_kv_cache=False,
            dtype=torch.float8_e4m3fn,
            store_dtype=torch.uint8,
            use_hnd=False,
            k_buffer=[torch.empty((8, 4, 128), dtype=torch.uint8)],
            v_buffer=[torch.empty((8, 4, 128), dtype=torch.uint8)],
            start_layer=0,
            row_dim=512,
            v_row_dim=512,
            size=448,
            page_size=64,
            _check_physical_write_loc=Mock(),
        )

    def test_exact_minimax_pool_uses_stack1_writer(self):
        pool = self._pool()
        layer = SimpleNamespace(layer_id=0)
        loc = torch.tensor([1, 0], dtype=torch.int64)
        k = torch.empty((2, 4, 128), dtype=torch.bfloat16)
        v = torch.empty_like(k)
        original = Mock(return_value="official")
        with patch.dict(
            os.environ, {"SGLANG_ENABLE_M3_STACK1_FP8_KV_STORE": "1"}
        ), patch.object(store, "is_hcu", return_value=True), patch.object(
            store, "_scaled_fp8_set_kv_buffer"
        ) as writer, patch(
            "sglang.srt.utils.async_probe.maybe_detect_oob"
        ) as detect:
            self.assertIsNone(
                store.around_set_kv_buffer(
                    original, pool, layer, loc, k, v, 0.5, 0.25
                )
            )
        original.assert_not_called()
        pool._check_physical_write_loc.assert_called_once_with(
            loc, "set_kv_buffer (MHA)"
        )
        detect.assert_called_once()
        writer.assert_called_once()
        self.assertEqual(writer.call_args.args[7:], (512, 512, 512))

    def test_unmarked_pool_and_disabled_switch_preserve_original(self):
        layer = SimpleNamespace(layer_id=0)
        loc = torch.tensor([1], dtype=torch.int64)
        k = torch.empty((1, 4, 128), dtype=torch.bfloat16)
        original = Mock(return_value="official")
        with patch.object(store, "is_hcu", return_value=True):
            self.assertEqual(
                store.around_set_kv_buffer(
                    original, self._pool(marked=False), layer, loc, k, k, 1.0, 1.0
                ),
                "official",
            )
        original.assert_called_once()

        original.reset_mock()
        with patch.dict(
            os.environ, {"SGLANG_ENABLE_M3_STACK1_FP8_KV_STORE": "0"}
        ), patch.object(store, "is_hcu", return_value=True):
            self.assertEqual(
                store.around_set_kv_buffer(
                    original, self._pool(), layer, loc, k, k, 1.0, 1.0
                ),
                "official",
            )
        original.assert_called_once()


if __name__ == "__main__":
    unittest.main()
