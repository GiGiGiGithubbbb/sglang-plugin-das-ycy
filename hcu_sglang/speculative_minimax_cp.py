def _uses_cp_draft(target_worker):
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec

    parallel = get_parallel()
    return (
        parallel.attn_cp_size > 1
        and parallel.attn_tp_size == 1
        and not parallel.attn_dp_enabled
        and parallel.pp_size == 1
        and get_disagg().disaggregation_mode == "prefill"
        and get_spec().speculative_algorithm == "EAGLE3"
        and target_worker.model_config.hf_config.model_type == "minimax_m3_vl"
    )


def around_draft_init(
    original, worker, server_args, gpu_id, nccl_port, target_worker
):
    from sglang.srt.speculative.spec_utils import draft_tp_context

    if not _uses_cp_draft(target_worker):
        return original(worker, server_args, gpu_id, nccl_port, target_worker)

    with draft_tp_context(True):
        result = original(worker, server_args, gpu_id, nccl_port, target_worker)
    worker.draft_owns_attention = True
    return result


def _replicate_vocab(weight, destination, group):
    import torch

    if (
        destination.tp_size != 1
        or destination.num_embeddings != destination.org_vocab_size
        or weight.ndim != 2
        or weight.shape[0] * group.world_size != destination.num_embeddings_padded
        or weight.shape[1] != destination.embedding_dim
    ):
        raise RuntimeError("MiniMax CP draft shared vocabulary layout is inconsistent")
    with torch.no_grad():
        replicated = group.all_gather(weight, dim=0)
    if replicated.shape != destination.weight.shape:
        raise RuntimeError("MiniMax CP draft shared vocabulary gather has an invalid shape")
    return torch.nn.Parameter(replicated, requires_grad=weight.requires_grad)


def around_resolve_shared_embed_and_head(original, worker):
    embed, head = original(worker)
    if not worker.draft_owns_attention or not _uses_cp_draft(worker.target_worker):
        return embed, head

    from sglang.srt.runtime_context import get_parallel

    model = worker.draft_runner.model
    group = get_parallel().tp_group
    embed = _replicate_vocab(embed, model.model.embed_tokens, group)
    if model.load_lm_head_from_target:
        head = _replicate_vocab(head, model.lm_head, group)
    return embed, head


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker.__init__",
        around_draft_init,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._resolve_shared_embed_and_head",
        around_resolve_shared_embed_and_head,
        HookType.AROUND,
    )
