import torch
import torch.nn.functional as F


HIDDEN_SIZE = 2048
QKVG_WIDTH = 4608
INDEX_QK_WIDTH = 640
PACKED_WIDTH = QKVG_WIDTH + INDEX_QK_WIDTH


def pack_qkvg_qsa_weights(
    qkvg_weight: torch.Tensor, index_weight: torch.Tensor
) -> torch.Tensor:
    """Pack the already shard-loaded QKVG and replicated QSA weights once."""
    if qkvg_weight.shape != (QKVG_WIDTH, HIDDEN_SIZE):
        raise ValueError("expected TP2 QKVG weight [4608, 2048]")
    if index_weight.shape != (INDEX_QK_WIDTH, HIDDEN_SIZE):
        raise ValueError("expected QSA index weight [640, 2048]")
    if qkvg_weight.dtype != torch.bfloat16 or index_weight.dtype != torch.bfloat16:
        raise TypeError("QKVG and QSA index weights must be BF16")
    if qkvg_weight.device != index_weight.device:
        raise ValueError("QKVG and QSA index weights must be on the same device")

    # Preserve the native interleaved Q/gate rows and the K/V rows as loaded.
    return torch.cat((qkvg_weight.detach(), index_weight.detach()), dim=0)


def project_qkvg_qsa_packed(
    hidden_states: torch.Tensor, packed_weight: torch.Tensor
) -> torch.Tensor:
    """Run one linear projection and retain its packed output."""
    if hidden_states.ndim != 2 or hidden_states.shape[1] != HIDDEN_SIZE:
        raise ValueError("expected hidden states [M, 2048]")
    if packed_weight.shape != (PACKED_WIDTH, HIDDEN_SIZE):
        raise ValueError("expected packed weight [5248, 2048]")
    if hidden_states.dtype != torch.bfloat16 or packed_weight.dtype != torch.bfloat16:
        raise TypeError("hidden states and packed weight must be BF16")
    if hidden_states.device != packed_weight.device:
        raise ValueError("hidden states and packed weight must be on the same device")
    if not hidden_states.is_contiguous() or not packed_weight.is_contiguous():
        raise ValueError("hidden states and packed weight must be contiguous")

    return F.linear(hidden_states, packed_weight)
