from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.attention import base_backend


class BaseAttentionBackendCpuTests(unittest.TestCase):
    def test_idle_forward_accepts_official_keyword_contract(self):
        q = torch.empty(2, 3, dtype=torch.float32)
        layer = SimpleNamespace(tp_q_head_num=4, v_head_dim=8)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: True)
        )
        original = Mock()

        with patch.object(base_backend, "is_hcu", return_value=True):
            output = base_backend.around_forward(
                original,
                SimpleNamespace(),
                q=q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=batch,
            )

        original.assert_not_called()
        self.assertEqual(output.shape, (2, 32))
        self.assertEqual(output.dtype, torch.bfloat16)

    def test_non_idle_forward_preserves_effective_original_arguments(self):
        backend = SimpleNamespace()
        q = torch.empty(1, 2)
        layer = SimpleNamespace()
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False)
        )
        original = Mock(return_value="official")

        with patch.object(base_backend, "is_hcu", return_value=True):
            result = base_backend.around_forward(
                original,
                backend,
                q=q,
                k="k",
                v="v",
                layer=layer,
                forward_batch=batch,
                marker=7,
            )

        self.assertEqual(result, "official")
        original.assert_called_once_with(
            backend,
            q=q,
            k="k",
            v="v",
            layer=layer,
            forward_batch=batch,
            marker=7,
        )


if __name__ == "__main__":
    unittest.main()
