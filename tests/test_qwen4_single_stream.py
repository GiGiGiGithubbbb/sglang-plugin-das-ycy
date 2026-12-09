# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import unittest
from importlib.util import find_spec
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

from hcu_sglang.models.qwen import qwen4_single_stream as streams
from hcu_sglang.models.qwen.released_config import normalize_released_config


def runner_for_35b():
    raw = normalize_released_config({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": dict(
            hidden_size=2048, num_hidden_layers=40, hc_count=4, hc_lowrank=256,
            num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
            ngram_vocab_size_base=10_000_000,
        ),
    })
    raw["text_config"] = NS(**raw["text_config"])
    layer = NS(alt_stream=object(), linear_attn=NS(alt_stream=object()),
               mlp=NS(alt_stream=object()), ple=NS(_prefetch_stream=object()))
    return NS(
        model_config=NS(hf_config=NS(**raw), is_draft_model=False),
        model=NS(model=NS(layers=[layer])),
        token_to_kv_pool=NS(full_kv_pool=NS(alt_stream=object())),
        is_draft_worker=False,
    )


def as_draft(runner):
    cfg = runner.model_config
    runner.is_draft_worker = cfg.is_draft_model = True
    streams.before_configure_draft(cfg)
    cfg.hf_config.architectures = ["Qwen4ExpForCausalLMMTP"]
    cfg.hf_config.text_config.num_hidden_layers = 1


def state(runner):
    layer = runner.model.model.layers[0]
    pool = runner.token_to_kv_pool
    pool = getattr(pool, "full_kv_pool", pool)
    return (layer.alt_stream, layer.linear_attn.alt_stream, layer.mlp.alt_stream,
            pool.alt_stream, getattr(layer.ple, "_hcu_qwen4_35b_single_stream", False))


class Qwen4SingleStreamTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("sglang"), "SGLang runtime required")
    def test_default_on_and_explicit_opt_out(self):
        from hcu_sglang.environ import register_envs
        from sglang.srt.environ import envs

        register_envs()
        field = getattr(envs, streams.ENV)
        with patch.dict(os.environ):
            os.environ.pop(streams.ENV, None)
            self.assertIs(field.get(), True)
            os.environ[streams.ENV] = "0"
            self.assertIs(field.get(), False)
            os.environ[streams.ENV] = "1"
            self.assertIs(field.get(), True)

    def test_registration_respects_resolved_flag_and_missing_field(self):
        for enabled in (None, False, True):
            registry = Mock()
            field = Mock()
            field.get.return_value = enabled
            modules = {
                "sglang.srt.environ": NS(envs=NS() if enabled is None else NS(**{streams.ENV: field})),
                "sglang.srt.plugins.hook_registry": NS(
                    HookRegistry=registry, HookType=NS(BEFORE="before", AFTER="after"),
                ),
            }
            with patch.dict(sys.modules, modules):
                streams.register_hooks()
            expected = [
                call("sglang.srt.configs.model_config.ModelConfig._config_draft_model",
                     streams.before_configure_draft, "before"),
                call("sglang.srt.model_executor.model_runner.ModelRunner.alloc_memory_pool",
                     streams.after_alloc_memory_pool, "after"),
            ]
            self.assertEqual(registry.register.call_args_list, expected if enabled else [])

    def test_unknown_layout_does_not_partially_change_streams(self):
        for key in ("wrapper", "kv", "moe"):
            runner = runner_for_35b()
            layer = runner.model.model.layers[0]
            pool = runner.token_to_kv_pool.full_kv_pool
            if key == "wrapper":
                runner.model = NS()
            elif key == "kv":
                runner.token_to_kv_pool = NS()
            else:
                del layer.mlp.alt_stream
            before = (layer.alt_stream, layer.linear_attn.alt_stream, pool.alt_stream)
            with self.assertLogs(streams.logger, level="WARNING"):
                streams.after_alloc_memory_pool(None, runner)
            self.assertEqual((layer.alt_stream, layer.linear_attn.alt_stream, pool.alt_stream), before)
            self.assertFalse(hasattr(layer.ple, "_hcu_qwen4_35b_single_stream"))

    def test_target_and_draft_only_change_owned_streams(self):
        for draft in (False, True):
            runner = runner_for_35b()
            if draft:
                as_draft(runner)
                runner.token_to_kv_pool = runner.token_to_kv_pool.full_kv_pool
            layer = runner.model.model.layers[0]
            ple_stream = layer.ple._prefetch_stream
            other = runner_for_35b()
            untouched = state(other)
            marker = object()
            for _ in range(2):
                self.assertIs(streams.after_alloc_memory_pool(marker, runner), marker)
                self.assertEqual(state(runner), (None, None, None, None, True))
                self.assertIs(layer.ple._prefetch_stream, ple_stream)
                self.assertEqual(state(other), untouched)

    def test_flash_next_and_unknown_models_keep_every_stream(self):
        for draft in (False, True):
            for mismatch in (
                dict(source_model_type=None, hidden_size=2560, num_hidden_layers=48,
                     hc_lowrank=320, num_experts=512, num_experts_per_tok=10,
                     moe_intermediate_size=640, ngram_vocab_size_base=20_000_000),
                dict(source_model_type=None),
                dict(source_model_type="qwen4_exp"),
                dict(model_type="qwen3_next"),
                dict(num_hidden_layers=48),
                dict(num_experts=512),
                dict(moe_intermediate_size=640),
            ):
                with self.subTest(draft=draft, mismatch=mismatch):
                    runner = runner_for_35b()
                    vars(runner.model_config.hf_config.text_config).update(mismatch)
                    if draft:
                        as_draft(runner)
                    before = state(runner)
                    streams.after_alloc_memory_pool(None, runner)
                    self.assertEqual(state(runner), before)

    def test_no_match_on_architecture_missing_shape_or_unmarked_mtp(self):
        for key in ("architecture", "shape", "draft"):
            runner = runner_for_35b()
            config = runner.model_config.hf_config
            if key == "architecture":
                config.architectures = ["OtherModel"]
            elif key == "shape":
                del config.text_config.hidden_size
            else:
                as_draft(runner)
                del runner.model_config._hcu_qwen4_35b_draft
            before = state(runner)
            streams.after_alloc_memory_pool(None, runner)
            self.assertEqual(state(runner), before)
