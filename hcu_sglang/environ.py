"""Install HCU/DAS environment fields into official SGLang."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import PurePosixPath
from typing import Any

from sglang.srt.environ import EnvBool, EnvBoolWithAlias, EnvFloat, EnvInt, EnvStr, Envs, _default_hip
from hcu_sglang.utils.detection import is_hcu


logger = logging.getLogger(__name__)

_QWEN36_BF16 = "qwen3.6-35b-a3b"
_QWEN36_CHANNEL_FP8 = "qwen3.6-35b-a3b-channel-fp8"
_QWEN36_SERVE_DEFAULTS = (
    "SGLANG_ENABLE_SPEC_V2",
    "SGLANG_USE_FUSED_TOPK_SOFTMAX",
    "SGLANG_USE_LIGHTOP",
    "SGLANG_USE_CAUSAL_CONV1D",
    "SGLANG_USE_AITER_LINEAR_ATTN",
    "SGLANG_ROCM_USE_AITER_MOE",
)


def apply_qwen36_serve_defaults() -> None:
    entrypoint, *args = sys.argv or [""]
    if args[:1] == ["serve"]:
        args = args[1:]
        positional_model = args[0] if args and not args[0].startswith("-") else ""
    elif PurePosixPath(entrypoint).name == "launch_server.py":
        positional_model = ""
    else:
        return

    from sglang.cli.utils import try_get_model_path

    model_path = positional_model or try_get_model_path(args)
    model_name = PurePosixPath(model_path or "").name.lower()
    if model_name not in (_QWEN36_BF16, _QWEN36_CHANNEL_FP8) or not is_hcu():
        return

    flags = _QWEN36_SERVE_DEFAULTS
    if model_name == _QWEN36_CHANNEL_FP8:
        flags += ("SGLANG_USE_MODELSCOPE",)

    defaults = [flag for flag in flags if flag not in os.environ]
    for flag in defaults:
        os.environ.setdefault(flag, "1")
    if defaults:
        logger.info("Applied HCU Qwen3.6 serve defaults: %s", ", ".join(defaults))


_ENV_SPECS: dict[str, tuple[type, Any]] = {
    "SGLANG_KDA_USE_TILELANG_VERIFY": (EnvBool, False),
    "SGLANG_KDA_REPLAYSSM_DEFER_COMMIT": (EnvBool, False),
    "SGLANG_HCU_GLM5_FLASH_DRAFT_PROBABILITIES": (EnvBool, False),
    "SGLANG_DSV41_VIT_FUSED_KERNELS": (EnvBool, True),
    "SGLANG_DSV41_VIT_CUDA_GRAPH_BUCKET_PATCHES": (EnvInt, 256),
    "SGLANG_DSV41_VIT_CUDA_GRAPH_MAX_PATCHES": (EnvInt, 8192),
    "SGLANG_DSV41_VIT_CUDA_GRAPH_CACHE_CAPACITY": (EnvInt, 24),
    "SGLANG_DSV41_VIT_CUDA_GRAPH_WARMUP_PACKS": (EnvStr,
        "1:1536,1:1792,1:2048,1:2304,1:2560,1:2816,1:3072,1:3328,1:3584,1:3840,"
        "1:4096,1:4608,1:5120,1:6144,1:7168,1:8192,2:1536,2:2304,2:3072,3:2048,3:3584"),
    "SGLANG_HCU_OPT_WO_A_TOKEN_MAJOR": (EnvBool, True),
    "SGLANG_HCU_FUSE_INDEX_Q_ROPE_PACK": (EnvBool, False),
    "SGLANG_DSV41_INT8_SERVICE_OPT": (EnvBool, False),
    "SGLANG_HCU_ENABLE_DSV41_BF16_MEGA_GATE": (EnvBool, False),
    "SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV": (EnvBool, False),
    "SGLANG_MINIMAX_ROUTER_GEMV_BLOCK_K": (EnvInt, 256),
    "SGLANG_MINIMAX_ROUTER_GEMV_NUM_WARPS": (EnvInt, 4),
    "SGLANG_OPT_USE_MINIMAX_FUSED_CHANNEL_FP8_QKV_INDEX": (EnvBool, True),
    "SGLANG_OPT_USE_EAGLE3_LM_HEAD_TOP1": (EnvBool, False),
    "SGLANG_MINIMAX_ACCEPT_TRACE_DIR": (EnvStr, None),
    "SGLANG_MINIMAX_ACCEPT_TRACE_FULL_DRAFT_ARGMAX": (EnvBool, False),
    "SGLANG_OPT_USE_MINIMAX_MULTI_Q_VERIFY_SCORE": (EnvBool, False),
    "SGLANG_ENABLE_M3_GFX938_VERIFY_SHARED_KV": (EnvBool, True),
    "SGLANG_ENABLE_M3_STACK1_QKNORM_ROUTE": (EnvBool, True),
    "SGLANG_ENABLE_M3_STACK1_FP8_KV_STORE": (EnvBool, True),
    "SGLANG_MINIMAX_GQA16_VERIFY_TARGET_PROGRAMS": (EnvInt, 128),
    "SGLANG_MINIMAX_GQA16_VERIFY_MAX_SPLITS_MIN_BS": (EnvInt, 0),
    "SGLANG_OPT_USE_MINIMAX_STACK1_FP8_ACTIVATION": (EnvBool, False),
    "SGLANG_MINIMAX_LEGACY_CHANNEL_FP8_DEEPEP": (EnvBool, True),
    "SGLANG_ENABLE_M3_TRITON_FP8_ATTN_GEMM": (EnvBool, False),
    "SGLANG_M3_TRITON_FP8_P_SCALE": (EnvFloat, 448.0),
    "SGLANG_MINIMAX_PREFILL_MAIN_MAX_QH": (EnvInt, 128),
    "SGLANG_MINIMAX_MTP_NUM_TOPK_CHUNKS": (EnvInt, None),
    "SGLANG_ENABLE_M3_GFX938_PREFILL_INDEXER": (EnvBool, False),
    "SGLANG_MINIMAX_PREFILL_SCORE_CONFIG": (EnvStr, ""),
    "SGLANG_MINIMAX_PREFILL_SCORE_CONFIG_MIN_K": (EnvInt, 131072),
    "SGLANG_MINIMAX_COMPACT_BLOCK_SCORE": (EnvBool, True),
    "SGLANG_MINIMAX_PREFILL_TOPK_BACKEND": (EnvStr, "triton"),
    "SGLANG_MINIMAX_FUSE_AITER_TOPK_PREPARE": (EnvBool, True),
    "SGLANG_MINIMAX_EMPTY_BLOCK_SCORE": (EnvBool, True),
    "SGLANG_MOE_C_NATIVE_SORT": (EnvBool, False),
    "SGLANG_HCU_QWEN_SILU_INT8_FUSION": (EnvBool, False),
    "SGLANG_HCU_QWEN38_TP2_GLUON_AR_RMS_QUANT": (EnvBool, True),
    "SGLANG_HCU_QWEN38_TP2_AR_NORM_BACKEND": (EnvStr, "gluon"),
    "SGLANG_HCU_QWEN4_BF16_TP2_AR_HC": (EnvBool, True),
    "SGLANG_HCU_QWEN4_35B_SINGLE_STREAM": (EnvBool, True),
    "SGLANG_HCU_QWEN4_VERIFY_QSA_GATE_FUSION": (EnvBool, True),
    "SGLANG_QWEN4_COMPACT_PREFILL": (EnvBool, False),
    "SGLANG_QWEN4_LOCAL_ROUTING": (EnvBool, False),
    "SGLANG_QWEN4_ROUTED_INT8": (EnvBool, False),
    "SGLANG_QWEN4_SPLIT_HC_MIX": (EnvBool, False),
    "SGLANG_QWEN4_FLAT_STATE_SCATTER": (EnvBool, False),
    "SGLANG_QWEN4_PREFILL_DIAGNOSTICS": (EnvBool, False),
    "SGLANG_HCU_QSA_PREFILL_LOGITS_MIB": (EnvInt, 0),
    "SGLANG_HCU_QSA_PREFILL_KEY_SPAN": (EnvInt, 0),
    "SGLANG_HCU_QSA_PREFILL_TP_ROWS": (EnvInt, 0),
    "SGLANG_HCU_QSA_DETERMINISTIC": (EnvBool, False),
    "SGLANG_HCU_PD_PREFILL_DRAIN_MODE": (EnvStr, "off"),
    "SGLANG_HCU_PD_BALANCE": (EnvBool, False),
    "SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT": (EnvInt, 0),
    "SGLANG_HCU_PREFILL_MIXED_TIMEOUT": (EnvBool, False),
    "SGLANG_HCU_NMZ_EPD_IMAGE_LAYOUT": (EnvBool, False),
    "SGLANG_HCU_KPOOL_EAGER_HEAD_GATE": (EnvBool, False),
    "SGLANG_HCU_DEEPEP_HIP_PAD_MASK": (EnvBool, False),
    "SGLANG_QWEN4_PLE_PREFILL_INPLACE_SILU": (EnvBool, False),
    "SGLANG_ENABLE_DP_GATHER_INT8": (EnvBool, False),
    "SGLANG_PLE_ETP_REDUCE_SCATTER": (EnvBool, True),
    "SGLANG_PLE_ETP_REDUCE_SCATTER_MIN_TOKENS": (EnvInt, 2048),

    'SGLANG_DP_USE_MAX_LEN': (EnvBool, False),
    'SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE': (EnvBool, False),
    'SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS': (EnvFloat, 0.0),
    'SGLANG_PD_HIDDEN_RECV_POOL_TOKENS': (EnvInt, -1),
    "SGLANG_DCP_PACKED_TRANSFER": (EnvBool, False),
    "SGLANG_DCP_PACK_BUFFER_MB": (EnvInt, 32),
    "SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP": (EnvBool, False),
    "SGLANG_DISAGG_STREAM_DSA_INDEX_K": (EnvBool, True),
    "SGLANG_DISAGG_CP0_ONLY_AUX": (EnvBool, False),
    "SGLANG_ENABLE_CP_V2": (EnvBool, False),
    "SGLANG_GLM_PREFILL_GATE_K1_VECTOR": (EnvBool, False),
    "SGLANG_GLM_PREFILL_K1_INDIRECT_A": (EnvBool, False),
    "SGLANG_GLM_PREFILL_KV_ROPE_STORE": (EnvBool, False),
    "SGLANG_GLM_PREFILL_PACKED_KV_DIRECT_STORE": (EnvBool, False),
    "SGLANG_GLM_DRAFT_PREFILL_TAIL_ROWS": (EnvBool, False),
    "SGLANG_GLM_OPT_PREFILL": (EnvBool, False),
    "SGLANG_GLM_PREFILL_SHARED_OVERLAP": (EnvBool, False),
    "SGLANG_GLM_OPT_DECODE": (EnvBool, False),
    "SGLANG_GLM_HCU_GEMM": (EnvBool, False),
    "SGLANG_GLM_INT8_NORM_QUANT": (EnvBool, False),
    "SGLANG_GLM_INT8_SILU_QUANT": (EnvBool, False),
    "SGLANG_GLM_LIGHTOP_FUSIONS": (EnvBool, False),
    "SGLANG_HISPARSE_HOST_REGISTER_CHUNK_MIB": (EnvInt, None),
    "SGLANG_LIGHTOP_FUSION_PHASES": (EnvStr, "verify,draft_decode,draft_extend"),
    "SGLANG_LIGHTOP_NORM_QUANT": (EnvBool, True),
    "SGLANG_LIGHTOP_MLA_KV_FUSED": (EnvBool, True),
    "SGLANG_HCU_DRAFT_CONCAT": (EnvBool, False),
    "SGLANG_HCU_DRAFT_VP_AITER_GATHER": (EnvBool, False),
    "SGLANG_HCU_PREFILL_CP_SHARDED_EAGLE": (EnvBool, True),
    "SGLANG_HCU_ROPE_MAX_THREADS": (EnvInt, 256),
    "SGLANG_HCU_SHARED_COMBINE_OVERLAP": (EnvBool, False),
    "SGLANG_HCU_COMBINE_OVERLAP_SMS": (EnvInt, 32),
    "SGLANG_PREFILL_SKIP_INTERMEDIATE_LM_HEAD": (EnvBool, False),
    "SGLANG_PREFILL_MIN_SPLIT_TOKENS": (EnvInt, 0),
    "SGLANG_PREFILL_TAIL_ABSORB_SLACK": (EnvInt, 0),
    "SGLANG_HCU_LIGHTOP_PAGED_MQA_NATIVE_SCHEDULE": (EnvBool, None),
    "SGLANG_HCU_GLM53_FP8_DECODE_NATIVE_OPS": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_MTP_SEED_FROM_EXTEND": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_K1_INDIRECT": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_K1_INDIRECT_SO": (EnvStr, None),
    "SGLANG_HCU_GLM53_FP8_EXPERT_INVERSE": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_EXPERT_INVERSE_SO": (EnvStr, None),
    "SGLANG_HCU_GLM53_FP8_EP_GATHER_K8": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_EP_GATHER_K8_SO": (EnvStr, None),
    "SGLANG_HCU_GLM53_FP8_TOKEN_INVERSE": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_TOKEN_INVERSE_SO": (EnvStr, None),
    "SGLANG_HCU_GLM53_FP8_PHYSICAL_KV_COMPACT": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_KV_ROPE_STORE": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_ADD_RMS_ALIGN16": (EnvBool, False),
    "SGLANG_HCU_GLM53_FP8_ADD_RMS_ALIGN16_SO": (EnvStr, None),
    "SGLANG_HCU_W8A8_USE_LIGHTOP": (EnvBool, False),
    "SGLANG_HCU_GLM_CT_BF16_ROUTER": (EnvBool, False),
    "SGLANG_HCU_USE_LIGHTOP_ROPE": (EnvBool, False),
    "SGLANG_LIGHTOP_KVALLOC_KERNEL": (EnvBool, False),
    "SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT": (EnvBool, False),
    "SGLANG_HCU_FUSED_MHC_BOUNDARY": (EnvBool, False),
    "SGLANG_HCU_DSV41_W4A8_HIPC_TUNING": (EnvBool, False),
    "SGLANG_OPT_DSV41_SMALL_OP_FUSION": (EnvBool, False),
    "SGLANG_HCU_OPT_QNORM_STRIDED": (EnvBool, True),
    'SGLANG_HCU_OPT_DSV41_CP_POOL_NORM': (EnvBool, True),
    'SGLANG_HCU_OPT_DSV41_ROPE_FQ_STORE': (EnvBool, True),
    'SGLANG_HCU_ROCBLAS_NN': (EnvBool, True),
    'SGLANG_LPLB_HIP_SOLVER': (EnvStr, 'host'),
    'SGLANG_LPLB_HOST_PASSES': (EnvInt, 4),
    'SGLANG_LPLB_HOST_MIN_PAIRS': (EnvInt, 6144),
    'SGLANG_EXPERIMENTAL_LPLB_STATIC_PROBS': (EnvStr, None),
    'SGLANG_SIMULATED_EXPERT_BALANCE': (EnvBool, False),
    'SGLANG_MOE_ROUTER_USE_CONFIG_DTYPE': (EnvBool, False),

    'SGLANG_USE_FUSED_SILU_MUL_FP8_QUANT': (EnvBool, False),
    "SGLANG_HCU_QWEN_ATTN_SIGMOID_FP8_FUSION": (EnvBool, False),
    "SGLANG_HCU_QWEN_GDN_RMS_FP8_FUSION": (EnvBool, False),
    "SGLANG_HCU_QWEN_RMS_FP8_FUSION": (EnvBool, False),
    'SGLANG_AITER_INTREE_GEMM_TUNE': (EnvBool, True),
    'SGLANG_AITER_INTREE_MHC_TILE_M16': (EnvBool, True),
    'SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS': (EnvInt, 2048),
    'SGLANG_DSV4_DENSE_MXSCALE': (EnvBool, False),
    'SGLANG_USE_LIGHTOP_CHANNEL_FP8': (EnvBool, False),
    'SGLANG_DSV4_DENSE_MXSCALE_SHAPES': (EnvStr, ''),
    'SGLANG_DSV4_FUSE_MHC_REPEAT_CP_SPLIT': (EnvBool, True),
    "SGLANG_DSV41_CP_PRUNE_FINISHING_PREFILL": (EnvBool, True),
    'SGLANG_DSV4_CP_OUTPUT_INPLACE': (EnvBool, True),
    'SGLANG_DSV4_CP_OUTPUT_INPLACE_MAX_CYCLE': (EnvInt, 128),
    'SGLANG_DSV4_HC_BF16X3_MIN_ROWS': (EnvInt, 128),
    'SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION': (EnvBool, False),
    'SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK': (EnvBool, False),
    "SGLANG_W4A8_TPMOE_BACKEND": (EnvStr, "auto"),
    "SGLANG_FORCE_AITER_MOE_C": (EnvBool, False),
    "SGLANG_DSPARK_FORCE_W4A8_TPMOE_BACKEND": (EnvStr, None),
    "SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB": (EnvFloat, None),
    "SGLANG_DSA_HCU_MQA_LOGITS_WORKSPACE_GB": (EnvFloat, 2.0),
    "SGLANG_DSA_MQA_SPLIT_BY_SEQ": (EnvBool, False),
    "SGLANG_DSA_MQA_SPLIT_MIN_SAVED_CELLS": (EnvInt, 2_000_000),
    "SGLANG_DSA_ENABLE_MTP_PRECOMPUTE_METADATA": (EnvBool, True),
    "SGLANG_DSA_HCU_USE_INT8_MQA_LOGITS": (EnvBool, True),
    "SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER": (EnvBool, True),
    "SGLANG_DSA_HCU_USE_TRITON_PAGED_MQA": (EnvBool, False),
    "SGLANG_DSA_KPOOL_AITER_TOPK": (EnvBool, False),
    "SGLANG_DSA_KPOOL_LIGHTOP_TOPK": (EnvBool, False),
    "SGLANG_HCU_TOPK_V2_PAGED": (EnvBool, False),
    'SGLANG_DSV4_COMPRESS_RLC': (EnvBool, False),
    'SGLANG_DSV4_FP4_LOGITS_BUDGET_MB': (EnvInt, 2048),
    'SGLANG_DSV4_PAGED_MQA_LOGITS_FREE_MEM_FRACTION': (EnvFloat, None),
    'SGLANG_HIP_FP4_INDEXER_ROWGROUP': (EnvBool, _default_hip),
    'SGLANG_MQA_PERSISTENT': (EnvBool, False),
    'SGLANG_NSA_INDEX_Q_INT8': (EnvBool, False),
    'SGLANG_OPT_DSV41_BF16_INDEX_LOGITS': (EnvBool, False),
    'SGLANG_PREFILL_CP_MIN_TOKENS_PER_SEQUENCE': (EnvInt, 0),
    'SGLANG_OPT_USE_MINIMAX_QUERY_SHARDED_CP': (EnvBool, False),
    'SGLANG_OPT_USE_MINIMAX_FLASH_MLA_GFX938': (EnvBool, False),

    "SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA": (EnvBool, True),
    "SGLANG_DSV41_HCU_INT8_INDEXER": (EnvBool, False),
    "SGLANG_HCU_DSV41_COMPACT_VERIFY_GATHER": (EnvBool, False),
    "SGLANG_DSV4_HCU_USE_LIGHTOP_BF16_GATHER": (EnvBool, True),
    "SGLANG_DSV4_HCU_BF16_GATHER_DEDUP": (EnvBool, True),
    "SGLANG_DSV4_HCU_BF16_GATHER_DEDUP_MAX_QUERIES": (EnvInt, 8192),
    "SGLANG_DSPARK_SIMULATE_FOLD": (EnvBool, True),
    "SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED": (EnvBool, False),
    "SGLANG_DSV4_HCU_INT8_INDEX_K_CACHE": (EnvBool, False),
    "SGLANG_HIP_DSV41_INDEX_K_PAGE8": (EnvBool, False),
    "SGLANG_HCU_MEGA_MHC_OPT": (EnvBool, True),
    "SGLANG_HCU_HC_MIX_STATS_OPT": (EnvBool, True),
    "SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4": (EnvBool, True),
    "SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER": (EnvBool, True),
    "SGLANG_USE_LIGHTOP_DSV41_CANDIDATE_BLOCKS": (EnvBool, True),
    "SGLANG_HCU_OPT_INDEXER_PREP": (EnvBool, True),
    "SGLANG_HCU_INDEX_Q_ROPE_PACK": (EnvBool, True),
    "SGLANG_HCU_OPT_DSV41_PREFILL_CONSUMER_40352": (EnvBool, True),
    "SGLANG_HCU_PREFILL_PAGED_SPARSE": (EnvBool, True),
    "SGLANG_HCU_PREFILL_SPARSE_FUSION": (EnvBool, True),
    "SGLANG_DSV41_PREFILL_TOPK_KV_WORKSPACE": (EnvBool, True),
    "SGLANG_DSV41_WO_A_QUANT_BEFORE_TRANSPOSE": (EnvBool, True),
    "SGLANG_DSV41_CHANNELWISE_FP8_RUNTIME": (EnvStr, "auto"),
    "SGLANG_DSV41_SKIP_MID_CHUNK_DECODER": (EnvBool, True),
    "SGLANG_HCU_OPT_ENGRAM_HASH_IDS": (EnvBool, True),
    "SGLANG_HCU_OPT_ENGRAM_GATE": (EnvBool, True),
    "SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE": (EnvBool, True),
    "SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT": (EnvStr, "shared"),
    "SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION": (EnvBool, False),
    "SGLANG_DSV41_PAGED_MQA_LOGITS_FREE_MEM_FRACTION": (EnvFloat, None),
    "SGLANG_CUTLASS_MOE": (EnvBool, False),
    "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK": (EnvBool, False),
    "SGLANG_DSV4_FIX_TP_ATTN_A2A_SCATTER": (EnvBool, True),
    "SGLANG_DSV4_MHC_PREWARM": (EnvBool, True),
    "SGLANG_DSV4_PD_PREFILL_USE_FULL_TOKEN_POOL": (EnvBool, True),
    "SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA": (EnvBool, False),
    "SGLANG_ENABLE_CUSTOM_ALL_REDUCE_V2_MULTINODE": (EnvBool, False),
    "SGLANG_ENABLE_DP_ATTENTION_LOCAL_CONTROL_BROADCAST": (EnvBool, False),
    "SGLANG_ENABLE_EPLB_BALANCEDNESS_METRIC": (EnvBool, False),
    "SGLANG_ENABLE_NVFP4_GEMM_SWIGLU_FUSION": (EnvBool, True),
    "SGLANG_FIX_MTP_HC_HIDDEN": (EnvBool, False),
    "SGLANG_HACK_SKIP_FP4_FP8_GEMM": (EnvBool, False),
    "SGLANG_HCU_MEGA_MOE_RUNTIME": (EnvStr, "deep_gemm"),
    "SGLANG_K3_DENSE_MLP_ATTN_TP": (EnvBool, False),
    "SGLANG_K3_SHARED_EXPERTS_ATTN_TP": (EnvBool, False),
    # HCU FA page-major KV layout: opt-in only. 2026-11 reversed the 2025
    # default — official pool layouts (token-major 3D / official paged) are
    # the default now; this layout stays for perf A/B with the vllm_-prefixed
    # HCU FA attention kernels that consume it.
    "SGLANG_KV_LAYOUT_HCU_FA": (EnvBool, False),
    # Fork-source JIT overlay: opt-in only. The adapter already owns DTK
    # compile-time shims for official sources; the overlay's global header
    # shadowing breaks official-source JIT builds in stacked runs.
    "SGLANG_HCU_JIT_OVERLAY": (EnvBool, False),
    "SGLANG_LIGHTOP_TOPK": (EnvBool, False),
    "SGLANG_NPU_FUSED_MOE_MODE": (EnvInt, 1),
    "SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_FP4_ACTS": (EnvBool, False),
    "SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_MXF4_KIND": (EnvBool, False),
    "SGLANG_OPT_DPSK_V4_RADIX": (EnvBool, True),
    "SGLANG_OPT_FIX_MEGA_MOE_MEMORY": (EnvBool, False),
    "SGLANG_OPT_SWA_EVICT_DROP_PAGE_MARGIN": (EnvBool, False),
    "SGLANG_OPT_SWIGLU_CLAMP_FUSION": (EnvBool, True),
    "SGLANG_OPT_USE_AITER_MHC_POST": (EnvBool, True),
    "SGLANG_OPT_USE_AITER_MHC_PRE": (EnvBool, True),
    "SGLANG_OPT_USE_COMPRESSOR_V2": (EnvBool, True),
    "SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE": (EnvBool, False),
    "SGLANG_OPT_USE_FUSED_CLAMP_ACT_MUL": (EnvBool, True),
    "SGLANG_OPT_USE_FUSED_COMPRESS": (EnvBool, False),
    "SGLANG_OPT_USE_FUSED_COMPRESS_TRITON": (EnvBool, False),
    "SGLANG_OPT_USE_FUSED_STORE_CACHE": (EnvBool, True),
    "SGLANG_OPT_USE_JIT_EP_ACTIVATION": (EnvBool, True),
    "SGLANG_OPT_USE_JIT_KERNEL_FUSED_TOPK": (EnvBool, True),
    "SGLANG_OPT_USE_JIT_NORM": (EnvBool, True),
    "SGLANG_OPT_USE_OLD_COMPRESSOR": (EnvBool, False),
    "SGLANG_OPT_USE_TRITON_FUSED_MHC": (EnvBool, True),
    "SGLANG_OPT_USE_TRITON_SWA_PREPARE": (EnvBool, True),
    "SGLANG_PREP_IN_CUDA_GRAPH": (EnvBool, True),
    "SGLANG_ROCM_USE_AITER_TILELANG_MHC": (EnvBool, False),
    "SGLANG_TOPK_TRANSFORM_512_TORCH": (EnvBool, False),
    "SGLANG_TRTLLM_GEN_MOE_CUBIN_POOL": (EnvStr, None),
    "SGLANG_USE_AITER_LINEAR_ATTN": (EnvBool, False),
    "SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE": (EnvBool, False),
    "SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM": (EnvBool, False),
    "SGLANG_USE_FAST_HADAMARD_TRANSFORM": (EnvBool, False),
    "SGLANG_USE_FUSED_BAILING_RMS_QUANT": (EnvBool, False),
    "SGLANG_USE_FUSED_BAILING_SILU_MUL_FP8_QUANT": (EnvBool, False),
    "SGLANG_USE_FUSED_DPSKV4_QNORM_ROPE_KV_ROPE_QUANT": (EnvBool, False),
    "SGLANG_USE_FUSED_DPSKV4_SILU_MUL_FP8_QUANT": (EnvBool, False),
    "SGLANG_USE_FUSED_MLA_CAT": (EnvBool, False),
    "SGLANG_USE_FUSED_RESHAPE_TO_FLOAT": (EnvBool, False),
    "SGLANG_USE_FUSED_RMS_QUANT": (EnvBool, False),
    "SGLANG_USE_FUSED_RMS_ROTARY": (EnvBool, False),
    "SGLANG_USE_FUSED_SILU_MUL_QUANT": (EnvBool, False),
    "SGLANG_USE_LEGACY_FUSED_RMS_QUANT": (EnvBool, False),
    "SGLANG_USE_FUSED_TOPK_SOFTMAX": (EnvBool, False),
    "SGLANG_USE_LIGHTOP": (EnvBool, False),
    "SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT": (EnvBool, False),
    "SGLANG_USE_LIGHTOP_MOE_SUM_MUL_ADD": (EnvBool, False),
    "SGLANG_USE_LINEAR_BF16_FP32_USE_BLASLT": (EnvBool, False),
    "SGLANG_USE_OPT_CAT": (EnvBool, False),
    "SGLANG_HCU_AUTO_NUMA_BIND": (EnvBool, True),
}

_HCU_DEFAULT_OVERRIDES: dict[str, tuple[type, Any]] = {
    "SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD": (EnvInt, 0),
    "SGLANG_HACK_FLASHMLA_BACKEND": (EnvStr, "kernel"),
    "SGLANG_OPT_FP8_WO_A_GEMM": (EnvBool, False),
    "SGLANG_OPT_FUSE_MHC_POST_PRE": (EnvBool, False),
}


def _install_field(name: str, field_type: type, default: Any, *, replace: bool) -> None:
    if not replace and hasattr(Envs, name):
        return
    field = field_type(default)
    field.name = name
    setattr(Envs, name, field)


def glm_prefill_k1_indirect_enabled():
    from sglang.srt.environ import envs

    if envs.SGLANG_GLM_PREFILL_K1_INDIRECT_A.is_set():
        return envs.SGLANG_GLM_PREFILL_K1_INDIRECT_A.get()
    return (
        envs.SGLANG_GLM_OPT_PREFILL.get()
        or envs.SGLANG_HCU_GLM53_FP8_K1_INDIRECT.get()
        or envs.SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD.get()
    )


def register_envs() -> None:
    """Install fork-only fields and HCU-specific default overrides."""
    for name, alias in {
        "SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK": "SGLANG_USE_LIGHTOP_MASK_TOPK",
        "SGLANG_DSA_HCU_REUSE_SORTED_TOPK": "SGLANG_NSA_HCU_REUSE_SORTED_TOPK",
        "SGLANG_DSA_HCU_INT8_INDEX_K_CACHE": "SGLANG_NSA_HCU_INT8_INDEX_K_CACHE",
    }.items():
        if not hasattr(Envs, name):
            field = EnvBoolWithAlias(False, deprecated_name=alias)
            field.name = name
            setattr(Envs, name, field)

    for name, (field_type, default) in _ENV_SPECS.items():
        _install_field(name, field_type, default, replace=False)

    if is_hcu():
        for name, (field_type, default) in _HCU_DEFAULT_OVERRIDES.items():
            _install_field(name, field_type, default, replace=True)
