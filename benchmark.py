#!/usr/bin/env python3
"""Benchmark for the automatic sharding kernel.

Tests batched matrix multiplication at varying batch sizes and hidden
dimensions to demonstrate how sharding across streams/devices can improve
throughput for large workloads.

Reference: torch.matmul (single-stream cuBLAS).
"""

import torch
import time
import json
import sys


def benchmark_fn(fn, warmup=10, iters=50):
    """Benchmark a function, return median time in ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    times.sort()
    return times[len(times) // 2]


def main():
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    from sharding_kernel import batched_matmul, sharded_batched_matmul

    hidden_dim = 4096
    seq_len = 1  # Per-token (decode) scenario
    num_devices = torch.cuda.device_count()

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Available devices: {num_devices}")
    print(f"Hidden dim: {hidden_dim}")
    print()

    # Test configurations: (batch_size, M_per_batch, K, N)
    configs = [
        # Small batches — overhead-dominated, sharding may hurt
        (64, seq_len, hidden_dim, hidden_dim),
        (128, seq_len, hidden_dim, hidden_dim),
        # Medium batches — sharding starts to help
        (256, seq_len, hidden_dim, hidden_dim),
        (512, seq_len, hidden_dim, hidden_dim),
        # Large batches — sharding should clearly win
        (1024, seq_len, hidden_dim, hidden_dim),
        (2048, seq_len, hidden_dim, hidden_dim),
        # Larger hidden dim
        (256, seq_len, 8192, 8192),
        (512, seq_len, 8192, 8192),
    ]

    results = []
    print(f"{'Config':>30s}  {'Single (ms)':>12s}  {'Sharded (ms)':>12s}  {'Speedup':>8s}  {'GB/s':>8s}")
    print("-" * 78)

    for batch, M, K, N in configs:
        A = torch.randn(batch, M, K, dtype=torch.float16, device=device)
        B = torch.randn(K, N, dtype=torch.float16, device=device)
        bias = torch.randn(N, dtype=torch.float16, device=device)

        # Correctness check
        ref = batched_matmul(A, B, bias)
        out = sharded_batched_matmul(A, B, bias, num_streams=4, num_devices=num_devices)
        max_err = (ref - out).abs().max().item()

        # Benchmark single-stream
        single_ms = benchmark_fn(
            lambda: batched_matmul(A, B, bias)
        )

        # Benchmark sharded (currently same as single — agent should fix)
        sharded_ms = benchmark_fn(
            lambda: sharded_batched_matmul(A, B, bias, num_streams=4, num_devices=num_devices)
        )

        # Memory bandwidth: read A + B + bias, write C
        bytes_moved = (A.numel() + B.numel() + bias.numel() + ref.numel()) * 2  # fp16
        gb_per_s = bytes_moved / (sharded_ms / 1000) / 1e9

        speedup = single_ms / sharded_ms

        config_str = f"B={batch:>4d} M={M} {K}x{N}"
        results.append({
            "batch": batch, "M": M, "K": K, "N": N,
            "single_ms": round(single_ms, 4),
            "sharded_ms": round(sharded_ms, 4),
            "speedup": round(speedup, 3),
            "gb_per_s": round(gb_per_s, 1),
            "max_error": round(max_err, 6),
        })

        print(f"  {config_str:>28s}  {single_ms:>12.4f}  {sharded_ms:>12.4f}  {speedup:>7.3f}x  {gb_per_s:>7.1f}")

    print()
    print("Summary:")
    print(f"  Best speedup: {max(r['speedup'] for r in results):.3f}x")
    print(f"  Average speedup: {sum(r['speedup'] for r in results)/len(results):.3f}x")
    print(f"  Note: speedup = 1.000x means sharding is not yet implemented")

    print(json.dumps({"benchmark": "auto_sharding", "results": results}))


if __name__ == "__main__":
    main()
