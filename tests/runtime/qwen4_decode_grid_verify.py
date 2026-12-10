"""Independent HCU operator checks for linear Qwen4-35B TP2 VERIFY."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

from qwen4_attention_prep import EPS, K_SCALE, V_SCALE
from qwen4_kv_fp4_e5m2 import reference_round_trip
from qwen4_qsa_mrope_ring import reference as native_qsa_prepare, rope_positions


def random_bf16(generator, *shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator)


def exact(got, want, name):
    if got.shape != want.shape or got.dtype != want.dtype:
        raise AssertionError(f"{name}: {got.shape}/{got.dtype} vs {want.shape}/{want.dtype}")
    if got.dtype == torch.bfloat16:
        got, want = got.view(torch.int16), want.view(torch.int16)
    if got.dtype == torch.float8_e5m2:
        got, want = got.view(torch.uint8), want.view(torch.uint8)
    if not torch.equal(got, want):
        mismatches = (got != want).nonzero()
        idx = tuple(mismatches[0].tolist())
        raise AssertionError(
            f"{name}: {len(mismatches)} mismatches, first at {idx}: "
            f"{got[idx].item()} vs {want[idx].item()}"
        )


def layout(lengths):
    ends = [0]
    for n in lengths:
        ends.append(ends[-1] + n)
    dev = {"device": "cuda", "dtype": torch.int64}
    req = torch.tensor([i for i, n in enumerate(lengths) for _ in range(n)], **dev)
    offset = torch.tensor([j for n in lengths for j in range(n)], **dev)
    return torch.tensor(ends, **dev).int(), req, offset


def capture(run):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = run()
    return graph, result


def compare_prep(lengths, *, ragged, replay, seed, coupled=False):
    from hcu_sglang.kernels.attention.qwen4_attention_prep import prepare_qwen4_verify
    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
        fused_qk_gemma_rmsnorm_rope_gate,
    )
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    try:
        from sglang.kernels.ops.attention.dsv4.torch_quant import fake_quant_compressed_kv
    except ModuleNotFoundError as e:
        if e.name != "sglang.kernels.ops.attention.dsv4.torch_quant":
            raise
        from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv

    b, m, width = len(lengths), sum(lengths), max(lengths)
    ring = 32 if replay and not ragged else 1 << (width + 2).bit_length()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    offs, req, offset = layout(lengths)
    physical = 1 + torch.randperm(b, device="cuda", generator=gen)
    if replay and b > 1:
        physical[-1] = 0
    phys = physical[req]
    base = (4246 if coupled else 32) + (torch.arange(b, device="cuda") + seed) % 8
    theta = torch.randn(1024, 64, device="cuda", generator=gen)
    weights = [random_bf16(gen, n) for n in (256, 256, 128, 128)]
    key_ring = random_bf16(gen, (b + 1) * ring, 1, 128)
    compressed_stride = 1088 if coupled else 32
    compressed = random_bf16(gen, (b + 1) * compressed_stride, 1, 128)
    slots = torch.arange(len(key_ring), device="cuda")
    phys_base = torch.zeros(b + 1, dtype=torch.long, device="cuda")
    phys_base[physical] = base
    prior = phys_base[slots // ring] - 1
    prior = prior - (prior - slots % ring) % ring
    rope_ring = rope_positions(prior, slots // ring).T.contiguous()
    locations = torch.zeros((m, 2), device="cuda", dtype=torch.int64)[:, 1]
    projected = random_bf16(gen, m, 5248)
    storage = [torch.randint(0, 256, (2 * m + 1, 1, 256), dtype=torch.uint8,
                             generator=gen, device="cuda") for _ in range(2)]
    buffers = [key_ring, rope_ring, compressed, *storage]
    expected = [t.clone() for t in buffers]

    if coupled:
        from flash_attn.flash_attn_interface import qsa_paged_select_tokens_func
        from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens

        pages_per_req = compressed_stride // 16
        table = torch.zeros(b, 1152, dtype=torch.int32, device="cuda")
        table[:, :pages_per_req] = physical[:, None] * pages_per_req + torch.arange(pages_per_req, device="cuda")
        selector_req = torch.empty(m, dtype=torch.int32, device="cuda")
        selector_sizes = torch.empty(b, dtype=torch.int32, device="cuda")
        selector_pos = torch.empty(m, dtype=torch.int64, device="cuda")
        selector_caps = torch.empty_like(selector_pos)

    def metadata():
        pos = torch.where(phys != 0, base[req] + offset, 0)
        coords = rope_positions(pos, phys)
        state = phys * ring + pos % ring
        member = (pos[:, None] - torch.arange(3, -1, -1, device="cuda")).clamp_min(0)
        group = (phys[:, None] * ring + member % ring).int()
        write = torch.where((phys != 0) & ((pos + 1) % 4 == 0), phys * compressed_stride + pos // 4, 0)
        locations.copy_(torch.where(phys != 0, torch.randperm(2 * m, device="cuda",
                                                              generator=gen)[:m] + 1, 0))
        if coupled:
            selector_req.copy_(req)
            selector_sizes.copy_(torch.where(physical != 0, base + torch.tensor(lengths, device="cuda"), 0))
            selector_pos.copy_(pos)
            selector_caps.copy_(pos + 1)
            selector_caps[::7] -= 1
        return coords, state, group, write.int()

    meta = metadata()
    def run():
        prepared = prepare_qwen4_verify(
            projected, meta[0], theta, *weights, *meta[1:], *buffers[:3],
            tokens_per_request=width, row_offsets=offs if ragged else None, ring_stride=ring,
            out_cache_loc=locations, key_cache=storage[0], value_cache=storage[1],
            k_scale=K_SCALE, v_scale=V_SCALE,
        )
        selected = None
        if coupled:
            selected = select_qwen4_qsa_tokens(
                prepared.index_query, compressed.view(-1, 16, 1, 128), table,
                selector_req, selector_pos, selector_sizes, deterministic=True,
                row_sequence_lengths=selector_caps,
            )
        return prepared, selected

    if replay:
        graph, (actual, selected) = capture(run)
        for a, e in zip(buffers, expected):
            a.copy_(e)
    axis_map = torch.arange(32, device="cuda", dtype=torch.int32) % 3
    for step in range(3 if replay else 1):
        if step:
            # Accepting one token forces the following proposal to reuse speculative slots.
            base.add_(1 if step == 1 else 3)
            if ragged:
                lengths = lengths[1:] + lengths[:1]
                new_offsets, req, offset = layout(lengths)
                offs.copy_(new_offsets)
                phys = physical[req]
            for old, new in zip(meta, metadata()):
                old.copy_(new)
            projected.normal_(generator=gen)
        if replay:
            graph.replay()
        else:
            actual, selected = run()
        q, k, gate = fused_qk_gemma_rmsnorm_rope_gate(
            projected[:, :4096], projected[:, 4096:4352], *weights[:2], theta, meta[0],
            EPS, 8, 1, 256, 64, has_gate=True, mrope_axis_map=axis_map,
        )
        k = reference_round_trip(k.reshape(m, 1, 256), K_SCALE, fake_quant_compressed_kv)
        v = reference_round_trip(projected[:, 4352:4608].reshape(m, 1, 256),
                                 V_SCALE, fake_quant_compressed_kv)
        store_cache(k.view(torch.uint8).reshape(m, 256), v.view(torch.uint8).reshape(m, 256),
                    expected[3].reshape(-1, 256), expected[4].reshape(-1, 256), locations,
                    row_bytes=256, v_row_bytes=256, size_limit=len(storage[0]))
        exact(actual.query, q.reshape(m, 8, 256), "main Q")
        exact(actual.gate, gate.reshape(m, 2048), "gate")
        exact(actual.key, expected[3], "whole K cache")
        exact(actual.value, expected[4], "whole V cache")
        index_q = torch.empty_like(actual.index_query)
        for i in range((width + 3) // 4):
            rows = (offset // 4 == i).nonzero().flatten()
            index_q[rows] = native_qsa_prepare(
                projected[rows, 4608:], meta[0][:, rows], theta, *weights[2:],
                *(t[rows] for t in meta[1:]), expected[:3],
            )
        exact(actual.index_query, index_q, "index Q")
        for a, e, label in zip(buffers, expected, ("pending K", "pending RoPE", "compressed K")):
            exact(a, e, label)
        if coupled:
            ids = qsa_paged_select_tokens_func(
                index_q, expected[2].view(-1, 16, 1, 128), table, selector_req,
                selector_pos, selector_sizes, 2048, 4, deterministic=True,
            )
            exact(selected, ids.masked_fill(ids >= selector_caps[:, None], -1),
                  "two-kernel Graph vs independent native chain")


def compare_selector(lengths, *, ragged, replay, seed):
    from flash_attn.flash_attn_interface import qsa_paged_select_tokens_func
    from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens

    gen = torch.Generator(device="cuda").manual_seed(seed)
    b, m = len(lengths), sum(lengths)
    _, req, offset = layout(lengths)
    req = req.int()
    # Shared prefix pages are legal. A small pool makes exhaustive coverage inexpensive.
    keys = random_bf16(gen, 173, 16, 1, 128)
    table = torch.randint(1, len(keys), (b, 1152), device="cuda", dtype=torch.int32, generator=gen)
    prefix_cases = torch.tensor([4246, 0, 2043, 2047, 55, 2048, 4101, 8191], device="cuda")
    prefixes = prefix_cases[(torch.arange(b, device="cuda") + seed) % len(prefix_cases)]
    prefixes[0] = 4246
    n_per_req = torch.tensor(lengths, device="cuda")
    q = random_bf16(gen, m, 4, 128)
    q[::7] = 0
    pos = prefixes[req.long()] + offset
    sizes = (prefixes + n_per_req).int()
    limits = pos + 1
    limits[::5] //= 2
    def run():
        return select_qwen4_qsa_tokens(q, keys, table, req, pos, sizes,
                                       deterministic=True, row_sequence_lengths=limits)
    if replay:
        graph, actual = capture(run)
    for step in range(3 if replay else 1):
        if step:
            prefixes.add_(step)
            if ragged:
                lengths = lengths[1:] + lengths[:1]
                _, new_req, offset = layout(lengths)
                req.copy_(new_req)
                n_per_req.copy_(torch.tensor(lengths, device="cuda"))
            pos.copy_(prefixes[req.long()] + offset)
            sizes.copy_(prefixes + n_per_req)
            limits.copy_(pos + 1)
            limits[::5] //= 2
            q.normal_(generator=gen)
            q[::7] = 0
        if replay:
            graph.replay()
        else:
            actual = run()
        expected = qsa_paged_select_tokens_func(
            q, keys, table, req, pos, sizes, 2048, 4, deterministic=True,
        )
        expected = expected.masked_fill(expected >= limits[:, None], -1)
        exact(actual, expected, "deterministic FA indices")


def cases(suite):
    if suite == "chain":
        yield 8, 8, False, True
        yield 32, 16, True, True
    elif suite == "full":
        for b in range(1, 129):
            for n in range(4, 17):
                yield b, n, False, False
            yield b, 16, True, False
    elif suite == "graph":
        for b, n in ((1, 4), (2, 5), (11, 6), (32, 13), (64, 14), (128, 16)):
            yield b, n, False, True
            yield b, n, True, True
    else:
        for b, n in ((1, 4), (2, 5), (3, 6), (11, 13), (32, 14), (128, 16)):
            yield b, n, False, False
        yield 13, 16, True, False
        yield 13, 16, True, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("smoke", "graph", "full", "chain"), required=True)
    parser.add_argument("--only", choices=("both", "prep", "selector"), default="both")
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41069)
    args = parser.parse_args()
    checks = {"prep": compare_prep, "selector": compare_selector}
    if args.suite == "chain":
        if args.only == "selector":
            parser.error("the chain test requires prep and selector")
        checks = {"prep": compare_prep}
    with args.output.open("x", encoding="utf-8") as out:
        for b, n, ragged, replay in cases(args.suite):
            if not args.min_batch <= b <= args.max_batch:
                continue
            lengths = ([n] * b if not ragged else
                       [4 + (i * 5 + b) % (n - 3) for i in range(b)])
            if ragged:
                lengths[-1] = n
            for stage, check in checks.items():
                if args.only not in ("both", stage):
                    continue
                seed = args.seed + b * 97 + n + int(ragged)
                record = dict(suite=args.suite, batch=b, tokens=n, lengths=lengths, ragged=ragged,
                              graph=replay, stage=stage, seed=seed)
                if stage == "prep":
                    record["ring_stride"] = 32 if replay and not ragged else 1 << (max(lengths) + 2).bit_length()
                start = time.monotonic()
                try:
                    extra = {"coupled": True} if args.suite == "chain" else {}
                    check(lengths, ragged=ragged, replay=replay, seed=seed, **extra)
                    torch.cuda.synchronize()
                    record["passed"] = True
                except Exception:
                    record.update(passed=False, error=traceback.format_exc())
                    print(record["error"], file=sys.stderr, flush=True)
                record["seconds"] = time.monotonic() - start
                print(json.dumps(record), file=out, flush=True)
                if not record["passed"]:
                    return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
