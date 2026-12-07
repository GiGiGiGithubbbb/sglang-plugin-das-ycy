import os
import unittest

import torch

from hcu_sglang.layers.attention.minimax_draft_window import (
    generate_draft_decode_kv_indices_windowed_topk1,
)


def expected_rows(rows, seq_lens, steps, window_size, transform):
    packed = []
    indptr = []
    for step in range(steps):
        cursor = 0
        current = [0]
        values = []
        num_step_tokens = step + 1
        for row, seq_len in zip(rows, seq_lens):
            prefix_len = min(seq_len, window_size - num_step_tokens)
            positions = list(range(seq_len - prefix_len, seq_len + num_step_tokens))
            values.extend(transform(row, position) for position in positions)
            cursor += len(positions)
            current.append(cursor)
        packed.append(values)
        indptr.append(current)
    return packed, indptr


@unittest.skipUnless(
    os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1",
    "explicit HCU opt-in required",
)
class MiniMaxDraftWindowKernelTests(unittest.TestCase):
    def run_case(
        self,
        ids,
        row_ids,
        seq_lens,
        transform,
        *,
        row_stride,
        entry_page_size,
        v2p=None,
    ):
        steps = 3
        window_size = 4096
        width = len(seq_lens) * window_size
        kv_indices = torch.empty(
            (steps, width), device="cuda", dtype=torch.int64
        )
        kv_indptr = torch.zeros(
            (steps, len(seq_lens) + 1), device="cuda", dtype=torch.int32
        )
        seq_lens_tensor = torch.tensor(
            seq_lens, device="cuda", dtype=torch.int32
        )
        row_ids_tensor = torch.tensor(row_ids, device="cuda", dtype=torch.int64)
        generate_draft_decode_kv_indices_windowed_topk1[
            (steps, len(seq_lens))
        ](
            row_ids_tensor,
            ids,
            seq_lens_tensor,
            kv_indices,
            kv_indptr,
            row_stride,
            width,
            len(seq_lens) + 1,
            4,
            4,
            window_size,
            64,
            ENTRY_PAGE_SIZE=entry_page_size,
            v2p=v2p,
            TRANSLATE=v2p is not None,
        )
        torch.cuda.synchronize()

        packed, indptr = expected_rows(
            row_ids, seq_lens, steps, window_size, transform
        )
        for step in range(steps):
            actual_indptr = kv_indptr[step].cpu().tolist()
            self.assertEqual(actual_indptr, indptr[step])
            actual = kv_indices[step, : actual_indptr[-1]].cpu().tolist()
            self.assertEqual(actual, packed[step])

    def test_token_page_and_translated_sources(self):
        row_ids = [2, 0, 1]
        seq_lens = [5, 4098, 8190]
        token_stride = max(seq_lens) + 3
        token_rows = torch.stack(
            [
                torch.arange(token_stride, dtype=torch.int64) + row * 20000
                for row in range(3)
            ]
        ).cuda()
        self.run_case(
            token_rows,
            row_ids,
            seq_lens,
            lambda row, position: row * 20000 + position,
            row_stride=token_stride,
            entry_page_size=1,
        )

        num_pages = (3 * 20000 + token_stride + 63) // 64
        v2p = torch.arange(num_pages - 1, -1, -1, device="cuda", dtype=torch.int64)
        self.run_case(
            token_rows,
            row_ids,
            seq_lens,
            lambda row, position: (
                num_pages - 1 - ((row * 20000 + position) // 64)
            )
            * 64
            + (row * 20000 + position) % 64,
            row_stride=token_stride,
            entry_page_size=1,
            v2p=v2p,
        )

        page_stride = (token_stride + 63) // 64
        page_rows = torch.stack(
            [
                torch.arange(page_stride, dtype=torch.int64) + row * 1000
                for row in range(3)
            ]
        ).cuda()
        self.run_case(
            page_rows,
            row_ids,
            seq_lens,
            lambda row, position: (row * 1000 + position // 64) * 64
            + position % 64,
            row_stride=page_stride,
            entry_page_size=64,
        )


if __name__ == "__main__":
    from hcu_sglang.environ import register_envs

    register_envs()
    unittest.main()
