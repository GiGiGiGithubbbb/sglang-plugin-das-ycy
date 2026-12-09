# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging

from hcu_sglang.models.qwen.released_config import MODEL_TYPE

logger = logging.getLogger(__name__)

ENV = "SGLANG_HCU_QWEN4_35B_SINGLE_STREAM"
_TARGET = "Qwen4ExpForConditionalGeneration"
_DRAFT = "Qwen4ExpForCausalLMMTP"
_SHAPE = {
    "hidden_size": 2048,
    "hc_count": 4,
    "hc_lowrank": 256,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "ngram_vocab_size_base": 10_000_000,
}


def _matches(config, *, draft=False):
    text = getattr(config, "text_config", None)
    return (
        getattr(config, "architectures", None) == [_DRAFT if draft else _TARGET]
        and getattr(text, "source_model_type", None) == MODEL_TYPE
        and getattr(text, "model_type", None) == "qwen4_exp_text"
        and getattr(text, "num_hidden_layers", None) == (1 if draft else 40)
        and all(getattr(text, key, None) == value for key, value in _SHAPE.items())
    )


def before_configure_draft(model_config):
    if model_config.is_draft_model and _matches(model_config.hf_config):
        model_config._hcu_qwen4_35b_draft = True


def after_alloc_memory_pool(result, runner, *args, **kwargs):
    config = runner.model_config
    draft = runner.is_draft_worker
    if draft and not getattr(config, "_hcu_qwen4_35b_draft", False):
        return result
    if not _matches(config.hf_config, draft=draft):
        return result

    layers = getattr(getattr(runner.model, "model", None), "layers", None)
    pool = runner.token_to_kv_pool
    pool = getattr(pool, "full_kv_pool", pool)
    if layers is None or not hasattr(pool, "alt_stream"):
        logger.warning("Unsupported Qwen4-35B model or KV pool layout, retaining original streams")
        return result

    modules = dict(attention=[], gdn=[], moe=[], ple=[])
    for layer in layers:
        for name, module in (
            ("attention", layer),
            ("gdn", getattr(layer, "linear_attn", None)),
            ("moe", getattr(layer, "mlp", None)),
        ):
            if hasattr(module, "alt_stream"):
                modules[name].append(module)
        ple = getattr(layer, "ple", None)
        if ple is not None:
            modules["ple"].append(ple)

    if not (modules["attention"] or modules["gdn"]) or not modules["moe"]:
        logger.warning("Unrecognized Qwen4-35B layer layout, retaining original streams")
        return result
    for name in ("attention", "gdn", "moe"):
        for module in modules[name]:
            module.alt_stream = None
    for ple in modules["ple"]:
        ple._hcu_qwen4_35b_single_stream = True
    pool.alt_stream = None
    counts = {name: len(items) for name, items in modules.items()}
    logger.info(
        "Qwen4-35B single stream enabled for %s, layers=%s, KV=%s",
        "MTP" if draft else "target", counts, type(pool).__name__,
    )
    return result


def register_hooks():
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    field = getattr(envs, ENV, None)
    if field is None or not field.get():
        return
    HookRegistry.register(
        "sglang.srt.configs.model_config.ModelConfig._config_draft_model",
        before_configure_draft,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.alloc_memory_pool",
        after_alloc_memory_pool,
        HookType.AFTER,
    )
