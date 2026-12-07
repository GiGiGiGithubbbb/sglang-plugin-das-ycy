from __future__ import annotations

import logging
from typing import Any, Callable

from hcu_sglang.layers.moe.minimax_router_gemv import (
    can_use_minimax_router_gemv,
    minimax_router_gemv,
)
from hcu_sglang.utils.detection import is_hcu


logger = logging.getLogger(__name__)
_logged = False


def around_compute_router_logits(
    original: Callable[..., Any], self: Any, hidden_states: Any
) -> Any:
    from sglang.srt.environ import envs

    if (
        not is_hcu()
        or not envs.SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV.get()
        or not self.bf16_router_gemm
        or not can_use_minimax_router_gemv(hidden_states, self.gate.weight)
    ):
        return original(self, hidden_states)

    global _logged
    block_k = envs.SGLANG_MINIMAX_ROUTER_GEMV_BLOCK_K.get()
    num_warps = envs.SGLANG_MINIMAX_ROUTER_GEMV_NUM_WARPS.get()
    if not _logged:
        logger.info(
            "MiniMax router GEMV selected: M=%s, N=%s, K=%s, block_k=%s, num_warps=%s",
            hidden_states.shape[0],
            self.gate.weight.shape[0],
            hidden_states.shape[1],
            block_k,
            num_warps,
        )
        _logged = True
    return minimax_router_gemv(
        hidden_states,
        self.gate.weight,
        block_k=block_k,
        num_warps=num_warps,
    )


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.minimax_m3.MiniMaxM3MoE._compute_router_logits",
        around_compute_router_logits,
        HookType.AROUND,
    )
