"""Automatic sharding kernel package.

Provides a batched matrix multiplication that starts as a single-stream
monolithic operation and is designed to be sharded across streams/devices.
"""

from .kernels import batched_matmul, sharded_batched_matmul

__all__ = ["batched_matmul", "sharded_batched_matmul"]
