import ast
import copy
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from typing import Iterable, cast
from unittest.mock import patch

import torch


state = runpy.run_path(str(Path(__file__).with_name("slimquant_metadata_cpu.py")))
ROOT, SOURCE, Config = state["ROOT"], state["SOURCE"], state["Config"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method(path, class_name, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = tree.body
    if class_name is not None:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = copy.deepcopy(next(n for n in body if getattr(n, "name", None) == name))
    node.decorator_list = []
    exec(compile("from __future__ import annotations\n" + ast.unparse(node), str(path), "exec"), namespace)
    return namespace[name]


registry = load_module("review_quant_registry", ROOT / "hcu_sglang/layers/quantization/registry.py")
hooks = load_module("review_native_hooks", SOURCE / "plugins/hook_registry.py")
registered = []
capture = ModuleType("sglang.srt.plugins.hook_registry")
capture.HookRegistry = SimpleNamespace(register=lambda *args: registered.append(args))
capture.HookType = hooks.HookType
with patch.dict(sys.modules, {capture.__name__: capture}):
    registry.register_hooks()

loader_scope = {"cast": cast, "Iterable": Iterable}
get_all = method(SOURCE / "model_loader/loader.py", "DefaultModelLoader", "_get_all_weights", loader_scope)
updater_module = ModuleType("sglang.srt.model_executor.model_runner_components.weight_updater")
updater_module._unsupported_derived_weight_cache_error = lambda model=None: None
updater_module.logger = SimpleNamespace(info=lambda *_: None)
worker_source = SOURCE / "model_executor/model_runner_components/weight_updater.py"
io_struct = ModuleType("sglang.srt.managers.io_struct")
for name in (
    "BeginWeightUpdateReqOutput",
    "UpdateWeightFromDiskReqOutput",
    "UpdateWeightsFromTensorReqOutput",
    "UpdateWeightsFromDistributedReqOutput",
    "UpdateWeightsFromIPCReqOutput",
):
    setattr(io_struct, name, SimpleNamespace)


class Loader:
    class Source:
        @staticmethod
        def init_new(config, model):
            return config

    _get_all_weights = get_all

    def __init__(self, weights):
        self.weights = weights

    def _get_weights_iterator(self, source):
        yield from self.weights


loader_scope["DefaultModelLoader"] = Loader


class Runner:
    update_weights_from_disk = method(
        worker_source, "WeightUpdater", "update_weights_from_disk", updater_module.__dict__
    )
    update_weights_from_tensor = method(
        worker_source, "WeightUpdater", "update_weights_from_tensor", updater_module.__dict__
    )

    def __init__(self, model):
        self.model = model
        self.device = "cpu"
        self.gpu_id = 0
        self.model_config = SimpleNamespace(model_path="original-checkpoint")

    def get_model(self):
        return self.model

    def _assert_weight_cache_inactive(self, operation):
        pass


def reached_worker_load(*args, **kwargs):
    raise LookupError("original updater reached")


updater_module.get_available_gpu_memory = reached_worker_load
updater_module.monkey_patch_torch_reductions = reached_worker_load
updater_module.WeightUpdater = Runner

scheduler_module = ModuleType("sglang.srt.managers.scheduler_components.weight_updater")
scheduler_source = SOURCE / "managers/scheduler_components/weight_updater.py"
scheduler_scope = dict(vars(io_struct))
scheduler_scope["_parse_runner_selector"] = method(
    scheduler_source, None, "_parse_runner_selector", scheduler_scope
)
scheduler_methods = (
    "update_weights_from_disk",
    "update_weights_from_tensor",
    "update_weights_from_distributed",
    "update_weights_from_ipc",
    "begin_weight_update",
)
scheduler_class = "SchedulerWeightUpdaterManager"
scheduler_module.SchedulerWeightUpdaterManager = type(
    scheduler_class,
    (),
    {name: method(scheduler_source, scheduler_class, name, scheduler_scope)
     for name in (*scheduler_methods, "_select_runners")},
)


modules = {}
for name in ("sglang", "sglang.srt", "sglang.srt.model_loader", "sglang.srt.model_executor",
             "sglang.srt.model_executor.model_runner_components", "sglang.srt.managers",
             "sglang.srt.managers.scheduler_components"):
    module = ModuleType(name)
    module.__path__ = []
    modules[name] = module
loader_module = ModuleType("sglang.srt.model_loader.loader")
loader_module.DefaultModelLoader = Loader
modules[loader_module.__name__] = loader_module
modules[updater_module.__name__] = updater_module
modules[scheduler_module.__name__] = scheduler_module
modules[io_struct.__name__] = io_struct
with patch.dict(sys.modules, modules):
    selected = [(target, callback, kind) for target, callback, kind in registered
                if target.endswith(("._get_all_weights", "._unsupported_derived_weight_cache_error"))
                or ".SchedulerWeightUpdaterManager." in target]
    assert len(selected) == 2 + len(scheduler_methods)
    for target, callback, kind in selected:
        hooks.HookRegistry.register(target, callback, kind)
    hooks.HookRegistry.apply_hooks()

legacy = Config.from_config({"quant_method": "slimquant_w4a8"})
weight = torch.tensor([[4]], dtype=torch.int8)
scale = torch.tensor([[0.25]])
raw = [("linear.weight", weight), ("linear.weight_scale", scale)]
model = torch.nn.Module()
model.linear = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
model.quant_config = legacy
with torch.no_grad():
    model.linear.weight.copy_(weight)
assert model.linear(torch.ones(1, 1, dtype=torch.bfloat16)).item() == 4
for order in (raw, list(reversed(raw))):
    tensors = dict(Loader(order)._get_all_weights(SimpleNamespace(), model))
    assert set(tensors) == {"linear.weight"}
    with torch.no_grad():
        model.linear.weight.copy_(tensors["linear.weight"])
    assert model.linear(torch.ones(1, 1, dtype=torch.bfloat16)).item() == 1
expert = "model.layers.0.mlp.experts.0.gate_proj.weight"
converted = dict(legacy.convert_weights([(expert, weight), (expert + "_scale", scale)]))
assert converted[expert] is weight and converted[expert + "_scale"] is scale
for orphan in ([raw[0]], [raw[1]]):
    try:
        list(legacy.convert_weights(orphan))
    except ValueError as exc:
        assert "Unpaired" in str(exc)
    else:
        raise AssertionError("Incomplete legacy checkpoint accepted")

for config in (legacy, Config.from_config({"w4_dir": True, "moe_int8_layers": [45]})):
    model.quant_config = config
    runner = Runner(model)
    before = model.linear.weight.detach().clone()
    ok, message = runner.update_weights_from_disk("new-checkpoint", "safetensors", recapture_cuda_graph=True)
    assert not ok and "unsupported" in message
    ok, message = runner.update_weights_from_tensor([
        ("linear.qweight", weight), ("linear.scales", scale),
    ])
    assert not ok and "unsupported" in message
    assert runner.model_config.model_path == "original-checkpoint"
    assert torch.equal(model.linear.weight, before)

target = Runner(SimpleNamespace(quant_config=None))
draft = Runner(model)
scheduler = scheduler_module.SchedulerWeightUpdaterManager()
scheduler.tp_worker = SimpleNamespace(weight_update_runners=lambda: [
    ("target", SimpleNamespace(weight_updater=target)),
])
scheduler.draft_worker = SimpleNamespace(weight_update_runners=lambda: [
    ("draft", SimpleNamespace(weight_updater=draft)),
])
scheduler._session = None
scheduler._observe_weight_load = reached_worker_load
with patch.dict(sys.modules, modules):
    for name in scheduler_methods:
        request = SimpleNamespace()
        if name not in ("update_weights_from_disk", "update_weights_from_ipc"):
            request.selector = "all"
        result = getattr(scheduler, name)(request)
        assert not result.success and result.message.startswith("draft:")
    result = scheduler.update_weights_from_tensor(SimpleNamespace(selector="target"))
    assert not result.success and "must run between" in result.message
assert scheduler._session is None

model.quant_config = None
runner = Runner(model)
try:
    runner.update_weights_from_disk("new-checkpoint", "safetensors")
except LookupError as exc:
    assert str(exc) == "original updater reached"
else:
    raise AssertionError("Other providers did not reach the original updater")

print(json.dumps({"legacy_unfixed_output": 4, "legacy_fixed_output": 1,
                  "weights_and_scales_both_orders": True, "experts_preserved": True,
                  "missing_pairs_rejected": True, "actual_upstream_cold_iterator": True,
                  "actual_upstream_online_entry_hooked": True,
                  "online_update_rejected_before_mutation": True,
                  "tensor_update_rejected_before_unpack": True,
                  "scheduler_preflight_rejects_mixed_target_draft": True,
                  "other_provider_fallback": True, "gpu_validation": "not run"}, indent=2))
