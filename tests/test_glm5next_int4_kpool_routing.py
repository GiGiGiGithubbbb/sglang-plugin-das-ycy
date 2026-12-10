# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1] / "hcu_sglang"


def backend_with_host_fallback():
    class HostBackend:
        def _resolve_kpool_tail_backend(self, indices, impl):
            return self.host_resolve(indices, impl)

        def _check_kpool_tail_backend(self, indices, impl, phase):
            return self.host_check(indices, impl, phase)

    source = ROOT / "layers/attention/current_dsa/backend.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if getattr(node, "name", "") == "DeepseekSparseAttnBackend")
    owner.bases = [ast.Name(id="HostBackend", ctx=ast.Load())]
    owner.body = [node for node in owner.body if getattr(node, "name", "") in {
        "_resolve_kpool_tail_backend", "_check_kpool_tail_backend",
    }]
    scope = {"HostBackend": HostBackend}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[owner], type_ignores=[])), str(source), "exec"), scope)
    backend = scope[owner.name]()
    backend._hcu_kpool_decode_gather = None
    backend.host_resolve = Mock(return_value="host_backend")
    backend.host_check = Mock(side_effect=NotImplementedError("host guard"))
    return backend


class Int4KPoolRoutingTests(unittest.TestCase):
    def test_int4_sparse_prefill_keeps_vendor_route(self):
        backend = backend_with_host_fallback()
        indices = object()
        self.assertEqual(backend._resolve_kpool_tail_backend(
            indices, "flashmla_sparse", int4_sparse_prefill=True,
        ), "flashmla_sparse")
        backend._check_kpool_tail_backend(indices, "flashmla_sparse", "prefill", int4_sparse_prefill=True)
        backend.host_resolve.assert_not_called()
        backend.host_check.assert_not_called()

    def test_int4_flag_does_not_bypass_decode_guard(self):
        backend = backend_with_host_fallback()
        with self.assertRaisesRegex(NotImplementedError, "host guard"):
            backend._check_kpool_tail_backend(object(), "flashmla_sparse", "decode", int4_sparse_prefill=True)

    def test_int4_flag_does_not_bypass_other_backend_guard(self):
        backend = backend_with_host_fallback()
        with self.assertRaisesRegex(NotImplementedError, "host guard"):
            backend._check_kpool_tail_backend(object(), "fa3", "prefill", int4_sparse_prefill=True)

    def test_fp8_ragged_prefill_contract_is_preserved(self):
        backend = backend_with_host_fallback()
        indices = object()
        self.assertEqual(backend._resolve_kpool_tail_backend(
            indices, "flashmla_sparse", kpool_sparse_prefill=True,
        ), "flashmla_sparse")
        backend._check_kpool_tail_backend(indices, "flashmla_sparse", "prefill", kpool_sparse_prefill=True)
        backend.host_check.assert_not_called()

    def test_existing_gather_contract_is_preserved(self):
        backend = backend_with_host_fallback()
        backend._hcu_kpool_decode_gather = object()
        for impl in ("flashmla_sparse", "flashmla_kv"):
            with self.subTest(impl=impl):
                backend._check_kpool_tail_backend(object(), impl, "decode")
        backend.host_check.assert_not_called()

    def test_unselected_paths_delegate_to_effective_host(self):
        backend = backend_with_host_fallback()
        indices = object()
        self.assertEqual(backend._resolve_kpool_tail_backend(indices, "flashmla_sparse"), "host_backend")
        backend.host_resolve.assert_called_once_with(indices, "flashmla_sparse")
        with self.assertRaisesRegex(NotImplementedError, "host guard"):
            backend._check_kpool_tail_backend(indices, "flashmla_sparse", "prefill")
        backend.host_check.assert_called_once_with(indices, "flashmla_sparse", "prefill")

    def test_indexer_selection_uses_actual_pool_format(self):
        source = ROOT / "layers/attention/current_dsa/kpool_indexer.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if getattr(node, "name", "") == "uses_int8_index_k_cache")
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), scope)
        select = scope[function.name]
        for wrapped in (False, True):
            for enabled in (False, True):
                with self.subTest(wrapped=wrapped, enabled=enabled):
                    pool = SimpleNamespace(use_int8_index_k_cache=enabled)
                    self.assertEqual(select(SimpleNamespace(full_kv_pool=pool) if wrapped else pool), enabled)
        self.assertFalse(select(object()))


if __name__ == "__main__":
    unittest.main()
