import argparse
import json
import math
from pathlib import Path
import statistics

import torch

from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens


PAGE_SIZE = 64
CONTEXT_LENGTH = 73728
TOKEN_TABLE_WIDTH = CONTEXT_LENGTH + 71
INDEX_TABLE_WIDTH = CONTEXT_LENGTH // PAGE_SIZE
LAYERS = 10
PHYSICAL_PAGES = 193
DEVICE = "cuda"


class Fixture:
    def __init__(self, rows, layer_count):
        self.rows = rows
        self.layer_count = layer_count
        self.generator = torch.Generator(device=DEVICE).manual_seed(7101 + rows)
        requests = max(1, math.ceil(rows / 4))
        self.row_ids = torch.arange(rows, device=DEVICE, dtype=torch.int32)
        self.request_rows = self.row_ids.clone()
        self.slot_table = torch.zeros(
            (requests + 1, TOKEN_TABLE_WIDTH), dtype=torch.int32, device=DEVICE,
        )
        self.main_table = torch.empty(
            (rows, math.ceil(TOKEN_TABLE_WIDTH / PAGE_SIZE)), dtype=torch.int32, device=DEVICE,
        )
        self.index_table = torch.empty((rows, INDEX_TABLE_WIDTH), dtype=torch.int32, device=DEVICE)
        self.positions = self.row_ids.clone()
        self.lengths = self.row_ids.clone()
        self.bounds = self.row_ids.clone()
        self.index_queries = self.random_bf16((layer_count, rows, 4, 128))
        self.index_keys = self.random_bf16((layer_count, PHYSICAL_PAGES, 16, 1, 128))
        self.queries = self.random_bf16((layer_count, rows, 8, 256))
        kv_shape = (layer_count, PHYSICAL_PAGES, PAGE_SIZE, 1, 256)
        self.keys = self.random_bf16(kv_shape).to(torch.float8_e5m2)
        self.values = self.random_bf16(kv_shape).to(torch.float8_e5m2)
        self.key_scale = torch.tensor([0.5], device=DEVICE, dtype=torch.float32)
        self.value_scale = torch.tensor([1.5], device=DEVICE, dtype=torch.float32)
        self.update(0, "benchmark")

    def random_bf16(self, shape):
        return torch.randn(
            shape, device=DEVICE, generator=self.generator, dtype=torch.bfloat16,
        ).mul_(0.125)

    def update(self, iteration, scenario):
        if scenario not in ("benchmark", "mixed", "padding"):
            raise ValueError(f"unsupported scenario {scenario}")
        usable_requests = self.slot_table.shape[0] - 1
        request_rows = (self.row_ids // 4 + iteration) % usable_requests + 1
        lengths = 4246 + (request_rows + iteration) % 5 + self.row_ids % 4
        if scenario == "mixed":
            request_rows = torch.where(self.row_ids % 11 == 0, 0, request_rows)
            lengths = torch.where(request_rows == 0, 1, lengths)
            if self.rows > 1:
                lengths[1] = CONTEXT_LENGTH - (iteration % 4)
            if self.rows > 2:
                lengths[2] = 60 + iteration
        elif scenario == "padding":
            request_rows.zero_()
            lengths.fill_(1)
        self.request_rows.copy_(request_rows)
        self.positions.copy_(lengths - 1)
        self.lengths.copy_(lengths)
        self.bounds.copy_(torch.where(request_rows == 0, 0, lengths))
        first_slots = self.slot_table[:, ::PAGE_SIZE]
        page_ids = torch.randint(
            1, PHYSICAL_PAGES, first_slots.shape, device=DEVICE, dtype=torch.int32,
            generator=self.generator,
        )
        page_ids[0].zero_()
        first_slots.copy_(page_ids * PAGE_SIZE)
        if scenario != "benchmark":
            sentinels = torch.tensor(
                [-1, -63, -64, -65, -127, -129, -(2 ** 31), 2 ** 31 - 1],
                dtype=torch.int32, device=DEVICE,
            )
            if scenario == "mixed":
                first_slots[0, :sentinels.numel()].copy_(sentinels)
            first_slots[:, -2:].copy_(
                sentinels[(torch.arange(first_slots.shape[0], device=DEVICE)[:, None]
                           + torch.arange(2, device=DEVICE) + iteration) % sentinels.numel()]
            )
        index_pages = first_slots[self.request_rows.long(), :INDEX_TABLE_WIDTH] // PAGE_SIZE
        self.index_table.copy_(index_pages.clamp_min(0))

    def select(self, layer, optimized):
        metadata = ()
        if optimized and layer == 0:
            metadata = (self.slot_table, self.request_rows, self.main_table)
        kw = {"main_page_metadata": metadata} if metadata else {}
        return select_qwen4_qsa_tokens(
            self.index_queries[layer], self.index_keys[layer], self.index_table, self.row_ids,
            self.positions, self.lengths, deterministic=True, row_sequence_lengths=self.bounds,
            **kw,
        )

    def block_metadata(self, optimized):
        if optimized:
            return self.main_table, self.row_ids
        return (
            (self.slot_table[self.request_rows.long(), ::PAGE_SIZE] // PAGE_SIZE)
            .to(torch.int32).contiguous(),
            torch.arange(self.rows, device=DEVICE, dtype=torch.int32),
        )

    def run(self, optimized, attention):
        indices_per_layer = []
        outputs = []
        for layer in range(self.layer_count):
            indices = self.select(layer, optimized)
            pages, ids = self.block_metadata(optimized)
            indices_per_layer.append(indices)
            if attention is None:
                continue
            output = attention(
                self.queries[layer], self.keys[layer], self.values[layer], indices, pages, ids,
                k_scale=self.key_scale, v_scale=self.value_scale,
            )
            output.masked_fill_((indices < 0).all(dim=-1)[:, None, None], float("nan"))
            outputs.append(output)
        return pages, ids, indices_per_layer, outputs


def assert_exact(expected, actual, label):
    if (
        expected.shape != actual.shape or expected.dtype != actual.dtype
        or expected.stride() != actual.stride()
    ):
        raise AssertionError(
            f"{label}: expected shape/dtype/stride "
            f"{expected.shape}/{expected.dtype}/{expected.stride()}, "
            f"got {actual.shape}/{actual.dtype}/{actual.stride()}"
        )
    old = expected.view(torch.int16) if expected.dtype == torch.bfloat16 else expected
    new = actual.view(torch.int16) if actual.dtype == torch.bfloat16 else actual
    if not torch.equal(old, new):
        differences = (old != new).nonzero()
        sample = tuple(differences[0].tolist())
        raise AssertionError(
            f"{label}: {len(differences)} mismatches, first at {sample}: "
            f"{old[sample].item()} != {new[sample].item()}"
        )


def compare(expected, actual, label):
    assert_exact(expected[0], actual[0], f"{label} main pages")
    assert_exact(expected[1], actual[1], f"{label} row ids")
    for index, (old, new) in enumerate(zip(expected[2], actual[2], strict=True)):
        assert_exact(old, new, f"{label} layer {index} selector")
    for index, (old, new) in enumerate(zip(expected[3], actual[3], strict=True)):
        assert_exact(old, new, f"{label} layer {index} attention")


def capture(fixture, optimized, attention):
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        fixture.run(optimized, attention)
    torch.cuda.current_stream().wait_stream(side_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fixture.run(optimized, attention)
    return graph, result


def verify(fixture, attention):
    shape_before = fixture.slot_table.data_ptr(), fixture.request_rows.data_ptr()
    graphs = [capture(fixture, optimized, attention) for optimized in (False, True)]
    checked = 0
    for iteration, scenario in enumerate(("mixed", "mixed", "padding", "mixed"), 1):
        fixture.update(iteration, scenario)
        assert shape_before == (fixture.slot_table.data_ptr(), fixture.request_rows.data_ptr())
        reference = fixture.run(False, attention)
        fixture.main_table.zero_()
        compare(reference, fixture.run(True, attention), f"eager {scenario} {iteration}")
        for optimized, (graph, result) in enumerate(graphs):
            if optimized:
                fixture.main_table.zero_()
            graph.replay()
            compare(reference, result, f"Graph {scenario} {iteration}")
        if scenario == "padding":
            for output in graphs[1][1][3]:
                assert torch.isnan(output).all().item()
        checked += 1
    return checked


def elapsed_us(graph, replay_count):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(replay_count):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * begin.elapsed_time(end) / replay_count


def benchmark(fixture, attention, sample_count, replay_count):
    fixture.update(0, "benchmark")
    captures = [capture(fixture, optimized, attention) for optimized in (False, True)]
    graphs = [graph for graph, _ in captures]
    fixture.update(1, "benchmark")
    for graph in graphs:
        for _ in range(3):
            graph.replay()
    compare(captures[0][1], captures[1][1], "timing replay")
    paired = []
    for sample in range(sample_count):
        elapsed = [0.0, 0.0]
        for i in (range(2) if sample % 2 == 0 else range(1, -1, -1)):
            elapsed[i] = elapsed_us(graphs[i], replay_count)
        paired.append(elapsed)
    delta = [old - new for old, new in paired]
    return {
        "baseline_us": statistics.median(row[0] for row in paired),
        "candidate_us": statistics.median(row[1] for row in paired),
        "saved_us": statistics.median(delta),
        "speedup": statistics.median(old / new for old, new in paired),
        "paired_samples_us": paired,
    }


def main():
    from flash_attn.flash_attn_interface import sparse_gqa_paged_attn_fp8_func

    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", nargs="+", type=int, default=[4, 32, 96, 128, 192])
    parser.add_argument("--attention-rows", nargs="*", type=int, default=[128])
    parser.add_argument("--samples", type=int, default=13)
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(*args.rows, args.samples, args.replays) < 1:
        parser.error("rows, samples and replays must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "layers": LAYERS,
        "page_size": PAGE_SIZE,
        "index_pages": INDEX_TABLE_WIDTH,
        "main_pages": math.ceil(TOKEN_TABLE_WIDTH / PAGE_SIZE),
        "samples": args.samples,
        "replays": args.replays,
        "results": [],
    }
    for rows in args.rows:
        print(f"validating rows={rows}", flush=True)
        row = {"rows": rows}
        check = Fixture(rows, 1)
        row["eager_and_graph_cases"] = verify(check, sparse_gqa_paged_attn_fp8_func)
        del check
        if not args.check_only:
            print(f"timing rows={rows}, {LAYERS} full attention layers", flush=True)
            fixture = Fixture(rows, LAYERS)
            row["select_and_metadata"] = benchmark(fixture, None, args.samples, args.replays)
            if rows in args.attention_rows:
                row["select_metadata_and_attention"] = benchmark(
                    fixture, sparse_gqa_paged_attn_fp8_func, args.samples, args.replays,
                )
            del fixture
        info["results"].append(row)
        args.output.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v if not isinstance(v, dict) else v["saved_us"]
                          for k, v in row.items()}), flush=True)


if __name__ == "__main__":
    main()
