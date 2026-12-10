import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def load_function(path, name, scope):
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


class PagePolicyTests(unittest.TestCase):
    def resolve(
        self,
        *,
        hcu=True,
        glm=True,
        quant="slimquant_w4a8",
        kpool=4,
        fp8=False,
        dsa=True,
        gpu_arch="gfx936",
        hidden_size=4096,
    ):
        plugin = Path(__file__).resolve().parents[1] / "hcu_sglang"
        policy = ModuleType("hcu_sglang.glm5_next_policy")
        policy.uses_glm5_flash_fp8_kpool = lambda args, config: fp8
        policy.uses_glm5_flash_int4_kpool = load_function(
            plugin / "glm5_next_policy.py",
            "uses_glm5_flash_int4_kpool",
            {
                "is_glm5_next_hcu": lambda config: glm,
                "get_dsa_index_kpool": lambda config: kpool,
                "get_gcn_arch": lambda: gpu_arch,
            },
        )
        config = ModuleType("sglang.srt.configs.model_config")
        config.is_deepseek_dsa = lambda value: dsa
        resolve = load_function(
            plugin / "server_args_hooks.py",
            "after_deepseek_family_overrides",
            {"is_hcu": lambda: hcu, "Any": object},
        )
        hf_config = SimpleNamespace(
            hidden_size=hidden_size,
            n_routed_experts=288,
            qk_rope_head_dim=0,
        )
        with patch.dict(sys.modules, {policy.__name__: policy, config.__name__: config}):
            return resolve({}, SimpleNamespace(quantization=quant), hf_config)

    def test_int4_pool4_has_physical_page64(self):
        result = self.resolve()
        self.assertEqual(result["page_size"], 256)
        self.assertEqual(result["page_size"] // 4, 64)

    def test_other_int4_dsa_keeps_page64(self):
        for overrides in ({"glm": False}, {"gpu_arch": "gfx938"}, {"hidden_size": 6144}):
            with self.subTest(**overrides):
                self.assertEqual(self.resolve(**overrides)["page_size"], 64)

    def test_nonpooled_glm_keeps_page64(self):
        self.assertEqual(self.resolve(kpool=1)["page_size"], 64)

    def test_fp8_policy_is_preserved(self):
        self.assertEqual(
            self.resolve(quant="compressed_tensors", fp8=True, gpu_arch="gfx938")["page_size"],
            256,
        )

    def test_non_hcu_and_non_dsa_do_not_override(self):
        self.assertEqual(self.resolve(hcu=False), {})
        self.assertEqual(self.resolve(dsa=False), {})


if __name__ == "__main__":
    unittest.main()
