import contextlib
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from minimax_cp_draft_cpu import MiniMaxCPDraftTests
from sglang.srt.layers import vocab_parallel_embedding as vocab
from sglang.srt.models import llama
from sglang.srt.models.llama_eagle3 import LlamaForCausalLMEagle3
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative.spec_utils import draft_tp_context


class MiniMaxCPDraftSharedTests(unittest.TestCase):
    def setUp(self):
        self.harness = MiniMaxCPDraftTests()
        self.harness.setUp()
        self.addCleanup(self.harness.doCleanups)
        self.parallel = self.harness.parallel
        self.harness.stack.enter_context(patch.object(vocab, "get_parallel", return_value=self.parallel))
        self.harness.stack.enter_context(patch.object(
            vocab, "_resolve_linear_group", side_effect=lambda name: self.parallel.tp_group))
        self.harness.stack.enter_context(patch.object(vocab, "is_allocation_symmetric", return_value=False))
        self.harness.stack.enter_context(patch.object(vocab, "use_symmetric_memory", side_effect=lambda *a, **k: contextlib.nullcontext()))
        self.harness.stack.enter_context(patch.object(llama, "current_platform", SimpleNamespace(
            empty_cache=lambda: None, synchronize=lambda: None)))
        self.full_embed = torch.arange(128 * 8, dtype=torch.float32).reshape(128, 8)
        self.full_head = self.full_embed + 17
        self.target_embed = vocab.VocabParallelEmbedding(128, 8, params_dtype=torch.float32)
        self.target_head = vocab.ParallelLMHead(128, 8, params_dtype=torch.float32)
        self.target_embed.weight.data.copy_(self.full_embed[:16])
        self.target_head.weight.data.copy_(self.full_head[:16])
        with draft_tp_context(True):
            self.model = LlamaForCausalLMEagle3.__new__(LlamaForCausalLMEagle3)
            torch.nn.Module.__init__(self.model)
            self.model.model = torch.nn.Module()
            self.model.model.embed_tokens = vocab.VocabParallelEmbedding(128, 8, params_dtype=torch.float32)
            self.model.lm_head = vocab.ParallelLMHead(128, 8, params_dtype=torch.float32)
        self.model.config = SimpleNamespace(hidden_size=8)
        self.model.load_lm_head_from_target = True
        self.model.hot_token_id = None
        target_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=self.target_embed), lm_head=self.target_head)
        target_model.get_embed_and_head = MethodType(MiniMaxM3SparseForConditionalGeneration.get_embed_and_head, target_model)
        self.harness.target.model_runner.model = target_model
        self.harness.target.model_runner.model_config.model_path = "unused-present-target-embedding"
        self.harness.target.model_runner.model_config.revision = None
        self.harness.target.model_runner.load_config = None
        from hcu_sglang.speculative_minimax_cp import around_draft_init

        self.worker = self.harness.construct(around_draft_init)
        self.worker.draft_runner.model = self.model
        self.worker.hot_token_id = None
        self.gather_calls = []

        def gather(tensor, dim):
            self.assertEqual(dim, 0)
            self.gather_calls.append(tensor)
            if tensor is self.target_embed.weight:
                return self.full_embed.clone()
            self.assertIs(tensor, self.target_head.weight)
            return self.full_head.clone()

        self.harness.target_group.all_gather = gather

    def resolve(self, around=None):
        original = eagle.EagleDraftWorker._resolve_shared_embed_and_head
        return original(self.worker) if around is None else around(original, self.worker)

    def test_official_shard_binding_reproduces_embedding_out_of_range(self):
        embed, head = self.resolve()
        self.assertIs(embed, self.target_embed.weight)
        self.assertEqual(self.model.model.embed_tokens.tp_size, 1)
        self.model.set_embed_and_head(embed, head)
        with self.assertRaisesRegex((IndexError, RuntimeError), "index out of range"):
            self.model.model.embed_tokens(torch.tensor([0, 17, 63, 127]))

    def test_resolved_weights_match_real_embedding_and_lm_head_consumers(self):
        from hcu_sglang import speculative_minimax_cp as candidate

        around = getattr(candidate, "around_resolve_shared_embed_and_head", lambda original, worker: original(worker))
        embed, head = self.resolve(around)
        self.model.set_embed_and_head(embed, head)
        ids = torch.tensor([0, 17, 63, 127])
        with draft_tp_context(True):
            actual = self.model.model.embed_tokens(ids)
        torch.testing.assert_close(actual, self.full_embed[ids], rtol=0, atol=0)
        torch.testing.assert_close(torch.nn.functional.linear(actual, self.model.lm_head.weight),
                                   actual @ self.full_head.T, rtol=0, atol=0)
        self.assertEqual(len(self.gather_calls), 2)
        self.assertIsInstance(embed, torch.nn.Parameter)
        self.assertFalse(embed.requires_grad)
        self.assertEqual(self.target_embed.weight.shape, (16, 8))

    def test_nonsharing_head_and_fallback_keep_effective_results(self):
        from hcu_sglang.speculative_minimax_cp import around_resolve_shared_embed_and_head

        self.model.load_lm_head_from_target = False
        embed, head = self.resolve(around_resolve_shared_embed_and_head)
        self.assertEqual(embed.shape, (128, 8))
        self.assertIs(head, self.target_head.weight)
        self.assertEqual(len(self.gather_calls), 1)
        for obj, name, value in ((self.harness.disagg, "disaggregation_mode", "decode"),
                                 (self.worker, "draft_owns_attention", False)):
            with self.subTest(name=name), patch.object(obj, name, value):
                effective = Mock(return_value=("embed", "head"))
                self.assertEqual(around_resolve_shared_embed_and_head(effective, self.worker), ("embed", "head"))
                effective.assert_called_once_with(self.worker)


if __name__ == "__main__":
    unittest.main()
