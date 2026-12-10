import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

_spec = importlib.util.spec_from_file_location(
    "quant_registry_under_test",
    Path(__file__).resolve().parents[1] / "hcu_sglang/layers/quantization/registry.py",
)
registry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(registry)


def model(name, module, **attrs):
    cls = type(name, (), {"__module__": module})
    obj = cls()
    obj.__dict__.update(attrs)
    return obj


class WeightSelectionTests(unittest.TestCase):
    def run_conversion(self, instance, names, expected):
        seen = []
        class Config:
            __module__ = "hcu_sglang.layers.quantization.slimquant_w4a8"
            def convert_weights(self, weights):
                for name, tensor in weights:
                    self_case.assertIn(name, expected)
                    seen.append(name)
                    yield name, tensor + 1
        self_case = self
        instance.quant_config = Config()
        source = ((name, i) for i, name in enumerate(names))
        result = registry.around_get_all_weights(lambda *args: source, None, None, instance)
        self.assertEqual(seen, [])
        self.assertEqual(list(result), [(name, i + 1) for i, name in enumerate(names) if name in expected])
        self.assertEqual(seen, expected)

    def test_nextn_skips_target_experts_before_conversion(self):
        names = ["model.layers.0.mlp.experts.0.qweight", "model.layers.10.eh_proj.weight", "model.layers.100.mlp.qweight", "model.language_model.layers.10.mlp.qweight", "model.visual.proj.weight"]
        instance = model("Glm5NextForConditionalGenerationNextN", "sglang.srt.models.glm5_next_nextn", config=SimpleNamespace(num_hidden_layers=10))
        self.run_conversion(instance, names, [names[1], names[3]])

    def test_encoder_skips_language_weights_before_conversion(self):
        names = ["model.layers.0.qweight", "model.visual.proj.weight", "visual.patch.weight"]
        instance = model("Glm5NextForConditionalGeneration", "sglang.srt.models.glm5_next", encoder_only=True)
        self.run_conversion(instance, names, names[1:])

    def test_language_only_skips_visual_weights(self):
        names = ["model.layers.0.qweight", "model.visual.proj.weight", "model.layers.1.scales"]
        instance = model("Glm5NextForConditionalGeneration", "sglang.srt.models.glm5_next", language_only=True)
        self.run_conversion(instance, names, [names[0], names[2]])

    def test_combined_model_keeps_all_weights(self):
        names = ["model.layers.0.qweight", "model.visual.proj.weight"]
        instance = model("Glm5NextForConditionalGeneration", "sglang.srt.models.glm5_next")
        self.run_conversion(instance, names, names)

    def test_other_models_keep_all_weights(self):
        names = ["model.layers.0.qweight", "model.layers.10.qweight", "visual.weight"]
        instance = model("OtherNextN", "other.models", encoder_only=True, config=SimpleNamespace(num_hidden_layers=10))
        self.run_conversion(instance, names, names)

    def test_non_plugin_provider_is_unchanged(self):
        source = iter([("model.layers.0.weight", object())])
        instance = model("Glm5NextForConditionalGeneration", "sglang.srt.models.glm5_next", encoder_only=True, quant_config=None)
        self.assertIs(registry.around_get_all_weights(lambda *args: source, None, None, instance), source)


if __name__ == "__main__":
    unittest.main()
