import argparse
import json
import os
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import torch


BATCH = 32
ROWS = 4 * BATCH
TOKEN_TOPK = 2048
RATIO = 4
PAGE_SIZE = 16
TABLE_WIDTH = 73728 // (PAGE_SIZE * RATIO)
CASES = ("long", "mixed", "ties")


def make_inputs(case, seed=716):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    request = torch.arange(BATCH, device="cuda")
    prefix = 4246 + request % 4
    if case == "mixed":
        prefix = torch.tensor(
            [0, 1, 2, 3, 63, 64, 2044, 2047, 2048, 2049,
             2051, 4092, 4096, 4246, 8188, 2222] * 2,
            device="cuda",
        )
    row_pos = prefix[:, None] + torch.arange(4, device="cuda")
    if case == "mixed":
        row_pos[-1].zero_()
    pos = row_pos.reshape(-1)
    lengths = (pos + 1).int()
    capacity = 4609
    used_pages = 128 if case == "mixed" else 67
    physical = torch.randperm(capacity - 1, device="cuda", generator=generator)
    table = torch.zeros(BATCH, TABLE_WIDTH, dtype=torch.int32, device="cuda")
    table[:, :used_pages] = (physical[:BATCH * used_pages] + 1).reshape(BATCH, used_pages)
    table = table.repeat_interleave(4, dim=0)
    q = torch.randn(ROWS, 4, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    k = torch.randn(capacity, PAGE_SIZE, 1, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    if case == "ties":
        q.zero_()
        q[16:, 0, 0] = 1
        k.zero_()
        k[:, :, 0, 0] = torch.arange(capacity * PAGE_SIZE, device="cuda").reshape(capacity, PAGE_SIZE) % 7
    elif case not in ("long", "mixed"):
        raise ValueError(case)
    return q, k, table, torch.arange(ROWS, device="cuda", dtype=torch.int32), pos, lengths


def reference(inputs, *, deterministic, row_limits=None):
    from flash_attn.flash_attn_interface import qsa_paged_select_tokens_func

    indices = qsa_paged_select_tokens_func(*inputs, TOKEN_TOPK, RATIO, deterministic=deterministic)
    if row_limits is not None:
        indices = indices.masked_fill(indices >= row_limits[:, None], -1)
    return indices


def candidate(inputs, *, deterministic, row_limits=None):
    from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens

    return select_qwen4_qsa_tokens(*inputs, max_visible_groups=2048, deterministic=deterministic,
                                   row_sequence_lengths=row_limits)


def index_differences(got, expected):
    assert got.dtype == expected.dtype == torch.int32
    assert got.shape == expected.shape == (ROWS, TOKEN_TOPK + RATIO - 1)
    different = got != expected
    mismatch = different.nonzero()
    if mismatch.numel() == 0:
        return {"different": 0, "elements": expected.numel()}
    first_row, first_col = mismatch[0].tolist()
    sorted_differences = got.sort(dim=-1).values != expected.sort(dim=-1).values
    return {
        "different": mismatch.shape[0],
        "elements": expected.numel(),
        "rows": int(different.any(dim=-1).sum()),
        "rows_with_different_multiset": int(sorted_differences.any(dim=-1).sum()),
        "first": [first_row, first_col, got[first_row, first_col].item(),
                  expected[first_row, first_col].item()],
    }


def validate(case, seed, deterministic, repeats=8, baseline_only=False):
    inputs = make_inputs(case, seed)
    expected = reference(inputs, deterministic=deterministic).clone()
    old_repeats = [
        index_differences(reference(inputs, deterministic=deterministic), expected)
        for _ in range(repeats)
    ]
    report = {"case": case, "seed": seed, "deterministic": deterministic, "old_repeats": old_repeats}
    if not baseline_only:
        report["new_vs_old"] = index_differences(candidate(inputs, deterministic=deterministic), expected)
    return report


@pytest.mark.skipif(torch.version.hip is None, reason="requires the HCU FlashAttention extension")
@pytest.mark.parametrize("case", CASES)
def test_selector_indices(case):
    report = validate(case, 716, deterministic=True)
    assert all(r["different"] == 0 for r in report["old_repeats"]), report
    assert report["new_vs_old"]["different"] == 0, report


@pytest.mark.skipif(torch.version.hip is None, reason="requires the HCU FlashAttention extension")
def test_short_default_and_streaming_deterministic():
    from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens

    q, keys, table, requests, positions, lengths = make_inputs("long")
    short_pos = positions.remainder(2048)
    short = (q, keys, table, requests, short_pos, (short_pos + 1).int())
    assert torch.equal(candidate(short, deterministic=False), reference(short, deterministic=False))
    inputs = (q, keys, table, requests, positions, lengths)
    tiled = select_qwen4_qsa_tokens(*inputs, max_visible_groups=512, deterministic=True)
    assert torch.equal(tiled, reference(inputs, deterministic=True))


@pytest.mark.skipif(torch.version.hip is None, reason="requires the HCU FlashAttention extension")
def test_selector_flash_attention_reference():
    from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens

    inputs = make_inputs("mixed")
    limits = inputs[-1] // 2
    got = select_qwen4_qsa_tokens(*inputs, deterministic=True, row_sequence_lengths=limits, backend="fa")
    assert torch.equal(got, reference(inputs, deterministic=True, row_limits=limits))


@pytest.mark.parametrize("rows,invalid_request", [(4, -3), (128, 2)])
def test_main_page_table_rejects_out_of_bounds_request_on_replay(rows, invalid_request):
    if (torch.version.hip is None or not torch.cuda.is_available()
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx936"):
        pytest.skip("requires a gfx936 HCU")

    program = """
import resource
import sys

import torch

from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
rows, invalid_request = map(int, sys.argv[1:])
q = torch.zeros((rows, 4, 128), device="cuda", dtype=torch.bfloat16)
keys = torch.zeros((1, 16, 1, 128), device="cuda", dtype=torch.bfloat16)
pages = torch.zeros((rows, 1152), device="cuda", dtype=torch.int32)
row_ids = torch.arange(rows, device="cuda", dtype=torch.int32)
positions = torch.zeros_like(row_ids)
lengths = torch.ones_like(row_ids)
requests = row_ids.remainder(4) - 2
slots = torch.arange(-65, 65, device="cuda", dtype=torch.int32).view(2, 65)
main_pages = slots.new_empty((rows, 2))

def run():
    select_qwen4_qsa_tokens(
        q, keys, pages, row_ids, positions, lengths,
        deterministic=True, row_sequence_lengths=lengths,
        main_page_metadata=(slots, requests, main_pages),
    )

run()
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    run()
graph.replay()
assert torch.equal(main_pages, slots[requests.long(), ::64] // 64)
requests[0] = invalid_request
print("replaying invalid main KV request", flush=True)
graph.replay()
torch.cuda.synchronize()
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, str(rows), str(invalid_request)],
        env={**os.environ, "TRITON_DEBUG": "0"}, capture_output=True, text=True,
        errors="replace", timeout=180,
    )
    output = result.stdout + result.stderr
    assert "replaying invalid main KV request" in result.stdout, output
    assert result.returncode != 0, output
    assert ("main KV request index is out of bounds" in output
            or "device-side assert triggered" in output.lower()), output


@pytest.mark.skipif(torch.version.hip is None, reason="requires the HCU FlashAttention extension")
@pytest.mark.parametrize("rows,case", [
    (0, "default"), (0, "alias"), (0, "fa"), (1, "default"), (127, "default"),
    (127, "alias"), (127, "fa"), (128, "default"), (129, "alias"),
    (127, "compact_table"), (127, "other_width"), (127, "unmasked"), (127, "unordered"),
])
def test_selector_dispatch(rows, case, monkeypatch):
    import flash_attn.flash_attn_interface as fa
    from hcu_sglang.kernels.attention import qwen4_qsa_grouped as parallel
    from hcu_sglang.kernels.attention import qwen4_qsa_selector as selector

    q, k, table, _, positions, lengths = make_inputs("long")
    ids = torch.arange(rows, device=q.device) % q.shape[0]
    positions = positions[ids]
    if case == "compact_table":
        table = table[::4].contiguous()
        requests = (ids // 4).int()
        lengths = lengths[3::4].contiguous()
    else:
        table = table[ids]
        requests = torch.arange(rows, dtype=torch.int32, device=q.device)
        lengths = lengths[ids]
    if case == "other_width":
        table = table[:, :-1].contiguous()
    args = q[ids], k, table, requests, positions, lengths
    limits = None if case == "unmasked" else (positions + 1).int() // 2
    deterministic = case != "unordered"
    options = dict(deterministic=deterministic, row_sequence_lengths=limits)
    if rows == 0:
        expected = torch.empty((0, 2051), dtype=torch.int32, device=q.device)
    elif deterministic:
        expected = reference(args, deterministic=True, row_limits=limits)
    else:
        # FA's default result has an unspecified order. Check the existing
        # Triton order for the unordered mode.
        expected = selector.select_qwen4_qsa_tokens(*args, **options)

    routes = []
    native = fa.qsa_paged_select_tokens_func

    def call_fa(*a, **kw):
        routes.append("fa")
        return native(*a, **kw)

    class RecordLaunch:
        def __init__(self, name, kernel):
            self.name = name
            self.kernel = kernel

        def __getitem__(self, grid):
            routes.append(self.name)
            return self.kernel[grid]

    monkeypatch.setattr(fa, "qsa_paged_select_tokens_func", call_fa)
    for module, name in ((selector, "_qsa_select_score_expand"), (parallel, "_grouped_score"),
                         (parallel, "_top512_expand_mask")):
        monkeypatch.setattr(module, name, RecordLaunch(name, getattr(module, name)))
    if case == "alias":
        options["backend"] = "auto_4k"
    elif case == "fa":
        options["backend"] = "fa"
    got = selector.select_qwen4_qsa_tokens(*args, **options)
    arch = getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", "").split(":")[0]
    if rows == 0:
        assert routes == []
    elif case == "fa":
        assert routes == ["fa"]
    elif arch == "gfx936" and rows < 128 and case in ("default", "alias"):
        assert routes == ["_grouped_score", "_top512_expand_mask"]
    else:
        assert routes == ["_qsa_select_score_expand"]
    assert got.dtype == torch.int32
    assert torch.equal(got, expected)


@pytest.mark.skipif(torch.version.hip is None, reason="requires the HCU FlashAttention extension")
def test_fa_mmac_rounding_at_topk_cutoff():
    from qwen4_decode_grid_verify import compare_selector

    # At the 512th group on query 74, changing the MMAC fragment order
    # exchanges groups 1642 and 1869 despite the FP32 difference being small.
    compare_selector([4] * 20, ragged=False, replay=False, seed=43013)


@pytest.mark.skipif(torch.version.hip is None, reason="requires the HCU FlashAttention extension")
@pytest.mark.parametrize("deterministic", (False, True))
def test_selector_applies_row_limit_to_groups_and_tail(deterministic):
    inputs = make_inputs("mixed")
    full = candidate(inputs, deterministic=deterministic)
    lengths = inputs[-1].to(torch.int64)
    limit_storage = torch.stack((lengths, lengths.clone()), dim=-1)
    limits = limit_storage[:, 1]
    limits[::4] = 0
    limits[1::4] //= 2
    limits[2::4] -= 1
    expected = full.masked_fill(full >= limits[:, None], -1)
    assert torch.equal(candidate(inputs, deterministic=deterministic, row_limits=limits), expected)
    if deterministic:
        assert torch.equal(reference(inputs, deterministic=True, row_limits=limits), expected)


def capture(fn, inputs, calls):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            fn(inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(calls):
            output = fn(inputs)
    return graph, output


def time_graph(graph, replays, calls):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (replays * calls)


def profile_launches(fn, inputs, output_path):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profiler:
        result = fn(inputs)
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(output_path))
    events = json.loads(output_path.read_text())["traceEvents"]
    return [
        {"name": event["name"], "us": event["dur"]}
        for event in events if event.get("cat") == "kernel" and event.get("ph") == "X"
    ]


def benchmark(seed, samples, calls, trace_dir, deterministic, with_row_mask=False):
    inputs = make_inputs("long", seed)
    row_limits = inputs[-1] if with_row_mask else None
    fns = {"old": partial(reference, deterministic=deterministic, row_limits=row_limits),
           "new": partial(candidate, deterministic=deterministic, row_limits=row_limits)}
    graphs = {name: capture(fn, inputs, calls) for name, fn in fns.items()}
    for graph, _ in graphs.values():
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    graph_diff = index_differences(graphs["new"][1], graphs["old"][1])
    baseline_graph, baseline_output = graphs["old"]
    snapshot = baseline_output.clone()
    graph_repeats = []
    for _ in range(8):
        baseline_graph.replay()
        graph_repeats.append(index_differences(baseline_output, snapshot))
    times = {name: [] for name in fns}
    for i in range(samples):
        for name in (("old", "new") if i % 2 == 0 else ("new", "old")):
            times[name].append(time_graph(graphs[name][0], replays=4, calls=calls))
    summary = {}
    for name, values in times.items():
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
        summary[name] = {"median_us": statistics.median(values), "q1_us": q1, "q3_us": q3}
    report = {
        "seed": seed, "deterministic": deterministic, "paired_samples": samples, "calls_per_sample": calls * 4,
        "graph_index_differences": graph_diff, "summary": summary, "samples_us": times,
        "old_graph_repeats": graph_repeats,
    }
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)
        for name, fn in fns.items():
            mode = "deterministic" if deterministic else "default"
            path = trace_dir / f"qsa-selector-{mode}-{name}.trace.json"
            report.setdefault("launches", {})[name] = profile_launches(fn, inputs, path)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validate", "baseline", "benchmark", "all"), default="all")
    parser.add_argument("--selection-mode", choices=("default", "deterministic", "both"), default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[716, 941, 1209])
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--with-row-mask", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    modes = [False, True] if args.selection_mode == "both" else [args.selection_mode == "deterministic"]
    report = {}
    exact = True
    for deterministic in modes:
        result = {}
        mode_exact = True
        if args.mode != "benchmark":
            validations = []
            for case in CASES:
                for seed in args.seeds:
                    row = validate(case, seed, deterministic, baseline_only=args.mode == "baseline")
                    print(json.dumps(row), flush=True)
                    validations.append(row)
                    mode_exact &= all(r["different"] == 0 for r in row["old_repeats"])
                    mode_exact &= row.get("new_vs_old", {}).get("different", 0) == 0
            result["validation"] = validations
        if args.mode in ("all", "benchmark"):
            bench = benchmark(args.seeds[0], args.samples, args.calls, args.trace_dir, deterministic,
                              args.with_row_mask)
            print(json.dumps(bench), flush=True)
            result["benchmark"] = bench
            mode_exact &= bench["graph_index_differences"]["different"] == 0
            mode_exact &= all(row["different"] == 0 for row in bench["old_graph_repeats"])
        result["bitwise_repeatable_and_exact"] = mode_exact
        report["deterministic" if deterministic else "default"] = result
        exact &= mode_exact
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
