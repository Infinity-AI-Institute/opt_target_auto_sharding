"""Single-stream batched matrix multiplication.

THIS IS THE FILE TO OPTIMIZE.

The current implementation processes the entire batch on a single CUDA stream
with no parallelism, pipelining, or sharding. For large batches and/or
multi-GPU systems, this leaves significant performance on the table.

Key optimization opportunities:
1. Multi-stream parallelism: Split batch across CUDA streams
2. Compute/memory overlap: Pipeline data loading with computation
3. Multi-GPU sharding: Split across devices if available
4. Chunk size tuning: Find optimal partition size
5. Double buffering: Pre-allocate output chunks for overlap
"""

import torch
from typing import Optional


# ============================================================================
# SINGLE-STREAM IMPLEMENTATION - Intentionally serialized
# ============================================================================

def batched_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched matrix multiplication on a SINGLE CUDA stream.

    Args:
        A: [batch, M, K] input tensor
        B: [K, N] weight matrix (shared across batch)
        bias: Optional [N] bias vector

    Returns:
        C: [batch, M, N] output tensor

    This is deliberately suboptimal:
    - All batch elements processed on one stream (serialized)
    - No chunking or pipelining
    - Single monolithic cublas call
    - No multi-device support
    """
    # Single monolithic operation on default stream
    # For very large batches, this serializes all work
    C = torch.matmul(A, B)

    if bias is not None:
        # Another serialized operation on the same stream
        C = C + bias

    return C


def batched_mlp_block(
    x: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    """Two-layer MLP block: x -> Linear1 -> GELU -> Linear2.

    All operations on a single stream with no sharding.

    Args:
        x: [batch, seq_len, hidden_dim]
        W1: [intermediate_dim, hidden_dim] (up-projection)
        b1: [intermediate_dim]
        W2: [hidden_dim, intermediate_dim] (down-projection)
        b2: [hidden_dim]

    Returns:
        out: [batch, seq_len, hidden_dim]
    """
    # Reshape for batch matmul
    batch, seq_len, hidden = x.shape

    # Flatten batch and seq dimensions
    x_flat = x.reshape(-1, hidden)

    # Up-projection (single stream)
    h = torch.matmul(x_flat, W1.T) + b1

    # Activation (single stream)
    h = torch.nn.functional.gelu(h, approximate="tanh")

    # Down-projection (single stream)
    out = torch.matmul(h, W2.T) + b2

    return out.reshape(batch, seq_len, hidden)


# ============================================================================
# SHARDED ENTRY POINT
# ============================================================================

def sharded_batched_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    num_streams: int = 1,
    num_devices: Optional[int] = None,
) -> torch.Tensor:
    """Sharded batched matmul — currently just calls the single-stream version.

    The agent should implement actual sharding here:
    1. If num_streams > 1: split batch across CUDA streams
    2. If num_devices > 1: split across GPUs
    3. Tune chunk sizes for optimal throughput

    Args:
        A: [batch, M, K] input tensor
        B: [K, N] weight matrix
        bias: Optional [N] bias vector
        num_streams: Number of CUDA streams to use (currently ignored)
        num_devices: Number of GPUs to use (currently ignored)

    Returns:
        C: [batch, M, N] output tensor
    """
    # TODO: Implement actual sharding
    # Currently just falls through to single-stream
    return batched_matmul(A, B, bias)
