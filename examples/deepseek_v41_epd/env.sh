#!/usr/bin/env bash

export PLUGIN_ROOT="${PLUGIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export ADAPTER_ROOT="${ADAPTER_ROOT:-${PLUGIN_ROOT}/../adapter-das}"
export PYTHON="${PYTHON:-python3}"
export ROUTER_PYTHON="${ROUTER_PYTHON:-$PYTHON}"
export PROVIDER_PYTHONPATH="${PROVIDER_PYTHONPATH:-}"
export MOONCAKE_ROOT="${MOONCAKE_ROOT:-}"
export BLAS_TUNING_ROOT="${BLAS_TUNING_ROOT:-/public/home/songbaoyu/sby_work/gemm_missing_gfx936_80cu_20261115}"
export PREFILL_EXPERT_LOCATION="${PREFILL_EXPERT_LOCATION:-/public/home/songbaoyu/sby_work/prefill_static_load.pt}"
export DECODE_EXPERT_LOCATION="${DECODE_EXPERT_LOCATION:-/public/home/songbaoyu/sby_work/decode_static_load.pt}"
export MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head}"

export ENCODER_HOST="${ENCODER_HOST:-10.6.14.7}"
export PREFILL_HOST="${PREFILL_HOST:-10.6.14.6}"
export DECODE_HOST="${DECODE_HOST:-10.6.14.4}"
export ROUTER_BIND_HOST="${ROUTER_BIND_HOST:-$ENCODER_HOST}"
export ENCODER_PORT="${ENCODER_PORT:-30010}"
export PREFILL_PORT="${PREFILL_PORT:-30000}"
export DECODE_PORT="${DECODE_PORT:-30000}"
export ENCODER_BOOTSTRAP_PORT="${ENCODER_BOOTSTRAP_PORT:-8997}"
export BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
export ROUTER_PORT="${ROUTER_PORT:-30003}"
export ROUTER_METRICS_PORT="${ROUTER_METRICS_PORT:-29003}"
export ENCODER_DEVICES="${ENCODER_DEVICES:-0}"
export PREFILL_DEVICES="${PREFILL_DEVICES:-0,1,2,3,4,5,6,7}"
export DECODE_DEVICES="${DECODE_DEVICES:-0,1,2,3,4,5,6,7}"
export ENCODER_TRANSFER_BACKEND="${ENCODER_TRANSFER_BACKEND:-zmq_to_scheduler}"

epd_find_paths() {
    "$PYTHON" -S "$PLUGIN_ROOT/examples/deepseek_v41_epd/find_paths.py" "$@"
}

epd_runtime_env() {
    : "${ADAPTER_ROOT:?set ADAPTER_ROOT}"
    : "${PLUGIN_ROOT:?set PLUGIN_ROOT}"
    : "${PREFILL_HOST:?set PREFILL_HOST}"
    : "${DECODE_HOST:?set DECODE_HOST}"
    case "${ENCODER_TRANSFER_BACKEND:-zmq_to_scheduler}" in
        zmq_to_scheduler|mooncake) ;;
        *) printf 'ENCODER_TRANSFER_BACKEND must be zmq_to_scheduler or mooncake\n' >&2; exit 2 ;;
    esac
    if (( ! EPD_DRY_RUN )); then
        test -f "${ADAPTER_ROOT}/sitecustomize.py"
        test -f "${PLUGIN_ROOT}/hcu_sglang/__init__.py"
        if [[ -n "$MOONCAKE_ROOT" ]]; then
            test -s "${MOONCAKE_ROOT}/sdk/lib/libibverbs.so.1"
            test -s "${MOONCAKE_ROOT}/sdk/lib/libshca-rdmav34.so"
            test -d "${MOONCAKE_ROOT}/sdk/include"
            test -d "${MOONCAKE_ROOT}/site/mooncake"
        fi
    fi
    export HCU_ADAPTER_HOST=sglang
    unset _HCU_ADAPTER_ACTIVE_HOST
    export SGLANG_PLUGINS=hcu
    export HCU_DISABLE_OPS=aiter_ar
    export HCU_DEEPEP_BRIDGE=0
    export SGLANG_HACK_FLASHMLA_BACKEND="${SGLANG_HACK_FLASHMLA_BACKEND:-torch}"
    export SGLANG_ENABLE_NAN_LOGITS_CHECK=1
    export PYTHONPATH="${ADAPTER_ROOT}:${PLUGIN_ROOT}${MOONCAKE_ROOT:+:${MOONCAKE_ROOT}/site}${PROVIDER_PYTHONPATH:+:${PROVIDER_PYTHONPATH}}"
    export CUDA_VISIBLE_DEVICES="$EPD_DEVICES"
    export HIP_VISIBLE_DEVICES="$EPD_DEVICES"
    export ROCR_VISIBLE_DEVICES="$EPD_DEVICES"
    export PREFILL_TP_SIZE=8 DECODE_TP_SIZE=8
    export PYTHONUNBUFFERED=1
    if [[ -n "$MOONCAKE_ROOT" ]]; then
        export LD_PRELOAD="${MOONCAKE_ROOT}/sdk/lib/libibverbs.so.1:${MOONCAKE_ROOT}/sdk/lib/libshca-rdmav34.so"
        export LD_LIBRARY_PATH="${MOONCAKE_ROOT}/sdk/lib:${MOONCAKE_ROOT}/site/mooncake${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        export CPATH="${MOONCAKE_ROOT}/sdk/include${CPATH:+:${CPATH}}"
    fi
}
