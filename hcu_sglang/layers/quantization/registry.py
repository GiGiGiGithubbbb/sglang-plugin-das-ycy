"""Lazy registration for plugin-owned quantization configurations."""

from __future__ import annotations

import sys
from functools import cache, partial
from typing import Any, Callable


QUANTIZATION_NAME = "w4a8_int8"
SLIMQUANT_NAME = "slimquant_w4a8"
SLIMQUANT_MARLIN_NAME = "slimquant_w4a8_marlin"
_HCU_QUANTIZATION_NAMES = {
    QUANTIZATION_NAME,
    SLIMQUANT_NAME,
    SLIMQUANT_MARLIN_NAME,
    "slimquant_marlin",
}


@cache
def _load_config_class():
    from hcu_sglang.layers.quantization.slimquant_w4a8_marlin import (
        SlimQuantW4A8Int8MarlinConfig,
    )

    return SlimQuantW4A8Int8MarlinConfig


@cache
def _load_base_config_class():
    from hcu_sglang.layers.quantization.slimquant_w4a8 import (
        SlimQuantW4A8Int8Config,
    )

    return SlimQuantW4A8Int8Config


class _LazyConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        return _load_config_class()(*args, **kwargs)

    def __getattr__(cls, name):
        return getattr(_load_config_class(), name)


class LazySlimQuantW4A8Int8MarlinConfig(metaclass=_LazyConfigMeta):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        if hf_quant_cfg.get("quant_method") == "slimquant_w4a8" and user_quant in (
            QUANTIZATION_NAME,
            "slimquant_w4a8_marlin",
            "slimquant_marlin",
        ):
            return SLIMQUANT_MARLIN_NAME
        if (
            hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and user_quant == SLIMQUANT_MARLIN_NAME
        ):
            return _load_config_class().override_quantization_method(
                hf_quant_cfg, user_quant
            )
        return None


class _LazyBaseConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        return _load_base_config_class()(*args, **kwargs)

    def __getattr__(cls, name):
        return getattr(_load_base_config_class(), name)


class LazySlimQuantW4A8Int8Config(metaclass=_LazyBaseConfigMeta):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        del hf_quant_cfg, user_quant
        return None



@cache
def _load_compressed_config_class():
    from hcu_sglang.layers.quantization.compressed_marlin import SlimQuantCompressedTensorsMarlinConfig
    return SlimQuantCompressedTensorsMarlinConfig


class _LazyCompressedConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        return _load_compressed_config_class()(*args, **kwargs)

    def __getattr__(cls, name):
        return getattr(_load_compressed_config_class(), name)


class LazySlimQuantCompressedTensorsMarlinConfig(metaclass=_LazyCompressedConfigMeta):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        if hf_quant_cfg.get("quant_method") == "compressed-tensors" and user_quant == "slimquant_marlin":
            return "slimquant_marlin"
        return None


def install_quantization_method() -> bool:
    quantization = sys.modules.get("sglang.srt.layers.quantization")
    if quantization is None:
        return False

    methods = {
        QUANTIZATION_NAME: LazySlimQuantW4A8Int8MarlinConfig,
        SLIMQUANT_NAME: LazySlimQuantW4A8Int8Config,
        SLIMQUANT_MARLIN_NAME: LazySlimQuantW4A8Int8MarlinConfig,
        "slimquant_marlin": LazySlimQuantCompressedTensorsMarlinConfig,
    }
    for name, config in methods.items():
        quantization.BASE_QUANTIZATION_METHODS.setdefault(name, config)
        quantization.QUANTIZATION_METHODS.setdefault(name, config)

    model_config = sys.modules.get("sglang.srt.configs.model_config")
    if model_config is not None:
        for name, config in methods.items():
            model_config.QUANTIZATION_METHODS.setdefault(name, config)
    return True


def around_get_quantization_config(
    original: Callable[..., Any], quantization: str
):
    install_quantization_method()
    return original(quantization)


def around_verify_quantization(original: Callable[..., Any], model_config):
    install_quantization_method()
    name = getattr(model_config, "quantization", None)
    if name is None:
        metadata = getattr(model_config, "hf_quant_config", None) or {}
        name = metadata.get("quant_method")
    if not isinstance(name, str) or name.lower() not in _HCU_QUANTIZATION_NAMES:
        return original(model_config)

    module = sys.modules.get("sglang.srt.configs.model_config")
    if module is None or not hasattr(module, "is_hip"):
        return original(model_config)

    original_is_hip = module.is_hip
    module.is_hip = lambda: False
    try:
        return original(model_config)
    finally:
        module.is_hip = original_is_hip


def _select_glm5next_weights(weights, model):
    model_types = {(cls.__module__, cls.__name__) for cls in type(model).__mro__}
    if (
        "sglang.srt.models.glm5_next_nextn",
        "Glm5NextForConditionalGenerationNextN",
    ) in model_types:
        layer_id = model.config.num_hidden_layers
        prefixes = (
            f"model.layers.{layer_id}.",
            f"model.language_model.layers.{layer_id}.",
        )
        return ((name, tensor) for name, tensor in weights if name.startswith(prefixes))
    if (
        "sglang.srt.models.glm5_next",
        "Glm5NextForConditionalGeneration",
    ) in model_types:
        if getattr(model, "encoder_only", False):
            return ((name, tensor) for name, tensor in weights if "visual" in name)
        if getattr(model, "language_only", False):
            return ((name, tensor) for name, tensor in weights if "visual" not in name)
    return weights


def around_get_all_weights(original, loader, model_config, model):
    weights = original(loader, model_config, model)
    quant_config = getattr(model, "quant_config", None)
    converter = getattr(quant_config, "convert_weights", None)
    if (
        type(quant_config).__module__.startswith("hcu_sglang.layers.quantization.")
        and callable(converter)
    ):
        return converter(_select_glm5next_weights(weights, model))
    return weights


def _slimquant_online_update_error(model):
    config = getattr(model, "quant_config", None)
    if (
        type(config).__module__.startswith("hcu_sglang.layers.quantization.")
        and getattr(config, "get_name", lambda: None)() == SLIMQUANT_NAME
    ):
        return (
            "Online weight updates are unsupported for the HCU SlimQuant provider; "
            "restart the service with the new checkpoint."
        )
    return None


def around_derived_weight_cache_error(original, model=None):
    return _slimquant_online_update_error(model) or original(model)


def around_scheduler_weight_update(original, scheduler, recv_req, *, response_name):
    for role, runner in scheduler._select_runners(getattr(recv_req, "selector", "all")):
        error = _slimquant_online_update_error(runner.weight_updater.get_model())
        if error is not None:
            from sglang.srt.managers import io_struct

            response_type = getattr(io_struct, response_name)
            return response_type(success=False, message=f"{role}: {error}")
    return original(scheduler, recv_req)


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.quantization.get_quantization_config",
        around_get_quantization_config,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.configs.model_config.ModelConfig._verify_quantization",
        around_verify_quantization,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_loader.loader.DefaultModelLoader._get_all_weights",
        around_get_all_weights,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner_components.weight_updater."
        "_unsupported_derived_weight_cache_error",
        around_derived_weight_cache_error,
        HookType.AROUND,
    )
    for method, response in (
        ("update_weights_from_disk", "UpdateWeightFromDiskReqOutput"),
        ("update_weights_from_tensor", "UpdateWeightsFromTensorReqOutput"),
        ("update_weights_from_distributed", "UpdateWeightsFromDistributedReqOutput"),
        ("update_weights_from_ipc", "UpdateWeightsFromIPCReqOutput"),
        ("begin_weight_update", "BeginWeightUpdateReqOutput"),
    ):
        HookRegistry.register(
            "sglang.srt.managers.scheduler_components.weight_updater."
            f"SchedulerWeightUpdaterManager.{method}",
            partial(around_scheduler_weight_update, response_name=response),
            HookType.AROUND,
        )
