# Automatic Sharding Kernel

A deliberately single-stream implementation of batched matrix multiplication,
designed to demonstrate **automatic sharding** — partitioning work across
multiple processing elements for parallel execution.

## The Problem

The baseline processes a large batch of matrix multiplications on a single
CUDA stream. All operations are serialized:
- No overlap between compute and memory transfers
- Single-stream execution leaves multi-stream/multi-device capacity unused
- Large monolithic operations can't be pipelined

## Optimization Targets

### Stream-level sharding (single GPU)
1. **Multi-stream parallelism**: Split batch across K CUDA streams
2. **Compute/memory overlap**: Pipeline chunks so stream N computes while
   stream N+1 loads data
3. **Chunk size tuning**: Find optimal chunk size that balances parallelism
   vs. per-chunk overhead

### Device-level sharding (multi-GPU, if available)
4. **Tensor parallelism**: Split weight matrix columns across GPUs, all-reduce
5. **Data parallelism**: Split batch rows across GPUs, all-gather
6. **Pipeline parallelism**: Chain operations across GPUs

### Memory optimization
7. **Chunked accumulation**: Process large K dimension in chunks to reduce
   peak memory
8. **Double buffering**: Overlap data movement with compute using pinned memory

## Expected Speedup

- Multi-stream on single GPU: ~1.2-2× for large batches (512+)
- Multi-GPU tensor parallel: ~Nx for N GPUs (with communication overhead)
- Chunked + pipelined: Better memory efficiency, ~1.1-1.5× throughput

## Benchmark

```bash
python benchmark.py
```

Tests: batch sizes 64-2048, varying hidden dimensions

## Files

- `sharding_kernel/kernels.py` — Single-stream implementation (EDIT THIS)
- `sharding_kernel/__init__.py` — Python API
- `benchmark.py` — Performance benchmark
- `setup.py` — Package installation
