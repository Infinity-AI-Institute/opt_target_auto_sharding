from setuptools import setup, find_packages

setup(
    name="sharding-kernel",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch",
    ],
    python_requires=">=3.10",
    description="Single-stream batched matmul for sharding optimization",
)
