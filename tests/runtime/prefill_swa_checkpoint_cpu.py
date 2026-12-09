from __future__ import annotations

import ast
from array import array
from contextvars import ContextVar
from dataclasses import dataclass, replace
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = Path(os.environ["SGLANG_EPD_OFFICIAL_ROOT"]) / "python/sglang/srt"
HOOK_REGISTRY = runpy.run_path(str(OFFICIAL / "plugins/hook_registry.py"))


def load_definitions(path, names, namespace, owner=None):
    parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body = parsed.body
    if owner is not None:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == owner)
    selected = [
        node for node in body
        if getattr(node, "name", None) in names
        or isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names for target in node.targets
        )
    ]
    if owner is not None:
        for node in selected:
            node.decorator_list = []
        parsed.body = [ast.ClassDef(
            name=owner, bases=[], keywords=[], body=selected, decorator_list=[], type_params=[],
        )]
    else:
        parsed.body = selected
    exec(compile(ast.fix_missing_locations(parsed), str(path), "exec"), namespace)


@dataclass
class MatchPrefixParams:
    key: object
    req: object = None
    return_full_match: bool = False


class ReqToTokenPool:
    def __init__(self, tokens):
        self.req_to_token = tokens.unsqueeze(0).clone()

    def write(self, key, values):
        self.req_to_token[key] = values


def fixture(*, replay=True, pages=1, finished=False, tombstone=True):
    page_size = 256
    protected_len = page_size
    extend_end = page_size * pages + 128
    indices = torch.arange(extend_end, dtype=torch.int64)
    disabled = SimpleNamespace(get=lambda: False)
    namespace = dict(
        torch=torch, array=array, dataclasses=SimpleNamespace(replace=replace), replace=replace,
        ContextVar=ContextVar, MatchPrefixParams=MatchPrefixParams, InsertParams=SimpleNamespace,
        BASE_COMPONENT_TYPE="FULL", ComponentType=SimpleNamespace(MAMBA="MAMBA"),
        envs=SimpleNamespace(
            SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=disabled,
            SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=disabled,
        ),
    )
    load_definitions(OFFICIAL / "mem_cache/radix_cache.py", {"RadixKey"}, namespace)
    load_definitions(OFFICIAL / "mem_cache/unified_radix_cache.py",
                     {"checkpoint", "checkpoint_into_tree", "_match_tree"}, namespace, owner="UnifiedRadixCache")
    load_definitions(ROOT / "hcu_sglang/mem_cache/common.py", {"checkpoint_kv_cache"}, namespace)
    load_definitions(ROOT / "hcu_sglang/mem_cache/cache_retention.py", {"source_create_match_validator"}, namespace)
    cache = namespace["UnifiedRadixCache"]()
    cache.page_size = page_size
    cache.disable = False
    cache.linker = None
    cache.enable_session_radix_cache = False
    cache.decoder_swa_bounded_replay = replay
    cache.is_mamba_enabled = False
    cache.swa_reprefill_tail_tokens = lambda req: 128 if replay and not req.borrowed else 0
    cache.session = SimpleNamespace(try_checkpoint=lambda *args, **kwargs: False)
    cache.req_to_token_pool = ReqToTokenPool(indices)
    cache._apply_cache_actions = lambda actions: None
    cache.path_device_indices = lambda node: indices[:node]
    unlocked = []
    cache.lock = lambda node, **kwargs: node
    cache.unlock = unlocked.append
    cache._components_tuple = ()
    cache.insert = lambda params: SimpleNamespace(prefix_len=protected_len, rotation_tail_declined=False)
    swa = SimpleNamespace(sliding_window_size=128, component_type="SWA", gates_prefix_match=True)
    modes = []

    def match_prefix(params):
        modes.append(params.return_full_match)
        validator = namespace["source_create_match_validator"](swa, match_device_only=True)
        window = SimpleNamespace(value=None if tombstone else indices[:page_size], host_value=None)
        node = SimpleNamespace(component_data={"SWA": window}, key=params.key)
        hit = len(params.key) if params.return_full_match or validator(node) else 0
        return SimpleNamespace(last_device_node=hit, cache_actions=())

    cache.tree_core = SimpleNamespace(is_eagle=False, match_prefix=match_prefix)
    token_ids = array("q", range(extend_end))
    req = SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=0, cache_protected_len=protected_len, cache_inserted_len=0),
        finished=lambda: finished, full_untruncated_fill_ids=token_ids, origin_input_ids=token_ids,
        priority=0, session_id=None, kv_rotation_base=None, extra_key=None, cache_salt=None,
        lock=protected_len, last_node=protected_len, rid="bounded-replay", extend_end=extend_end,
        skip_radix_cache_insert=False, prefix_len=protected_len, borrowed=False,
    )
    load_definitions(
        ROOT / "hcu_sglang/mem_cache/prefix_protocol.py",
        {"_active_checkpoint", "around_checkpoint_into_tree", "around_match_tree"},
        namespace,
    )
    for method in ("checkpoint_into_tree", "_match_tree"):
        hook = namespace.get(f"around_{method.removeprefix('_')}")
        if hook is not None:
            native = getattr(type(cache), method)
            wrapped = HOOK_REGISTRY["_wrap_fn"](native, hook, HOOK_REGISTRY["HookType"].AROUND)
            setattr(type(cache), method, wrapped)
    return cache, req, namespace, modes, unlocked, indices


class PrefillSWACheckpointTests(unittest.TestCase):
    def test_checkpoint_of_already_protected_full_prefix(self):
        cache, req, namespace, modes, unlocked, original = fixture()
        checkpoint = namespace["checkpoint_kv_cache"]
        for _ in range(2):
            checkpoint(req, cache)
            self.assertEqual(req.prefix_len, req.extend_end)
            self.assertEqual(req.kv.cache_protected_len, 256)
            self.assertEqual(req.kv.cache_inserted_len, 256)
            self.assertEqual(req.lock, 256)
            self.assertTrue(torch.equal(cache.req_to_token_pool.req_to_token[0], original))
        self.assertEqual(modes, [True, True])
        self.assertEqual(unlocked, [256, 256])

    def test_finished_checkpoint_preserves_already_protected_prefix(self):
        cache, req, _, modes, unlocked, _ = fixture(finished=True)
        cache.checkpoint(req, up_to=req.extend_end)
        self.assertEqual(req.kv.cache_protected_len, 256)
        self.assertEqual(modes, [True])
        self.assertEqual(unlocked, [256])

    def test_checkpoint_of_new_pages_uses_normal_swa_match(self):
        cache, req, _, modes, unlocked, _ = fixture(pages=2, tombstone=False)
        cache.checkpoint(req, up_to=req.extend_end)
        self.assertEqual(req.kv.cache_protected_len, 512)
        self.assertEqual(modes, [False])
        self.assertEqual(unlocked, [256])

    def test_missing_swa_for_new_pages_keeps_native_assertion(self):
        cache, req, _, modes, unlocked, _ = fixture(pages=2)
        with self.assertRaisesRegex(AssertionError, r"cache_protected_len=256, len\(new_indices\)=0"):
            cache.checkpoint(req, up_to=req.extend_end)
        self.assertEqual(modes, [False])
        self.assertEqual(unlocked, [])

    def test_outside_checkpoint_disabling_replay_and_borrowing_use_normal_match(self):
        cache, req, namespace, modes, unlocked, _ = fixture()
        key = namespace["RadixKey"](req.origin_input_ids, None).page_aligned(256)
        params = MatchPrefixParams(key, req)
        self.assertEqual(cache._match_tree(params).last_device_node, 0)
        req.borrowed = True
        with self.assertRaisesRegex(AssertionError, r"cache_protected_len=256, len\(new_indices\)=0"):
            cache.checkpoint(req, up_to=req.extend_end)
        req.borrowed = False
        self.assertEqual(cache._match_tree(params).last_device_node, 0)
        self.assertEqual(modes, [False, False, False])
        self.assertEqual(unlocked, [])
        cache, req, _, modes, _, _ = fixture(replay=False, tombstone=False)
        cache.checkpoint(req, up_to=req.extend_end)
        self.assertEqual(modes, [False])


if __name__ == "__main__":
    unittest.main()
