# BF16 GEMM

## Use the PyTorch CUDA extension

Use Linux x86_64, the `cuda` Conda environment with Python 3.12, and the
system CUDA Toolkit 13.0 with a compatible C++ compiler such as GCC 12.
Set `CUDA_HOME` if PyTorch needs help locating the toolkit. Run the commands
below from `bf16_gemm/`. The editable install reads the shared `pyproject.toml`
in the parent directory.

```bash
conda activate cuda
python -m pip install -e ..
export CC=/usr/bin/gcc CXX=/usr/bin/g++
```

The first `bf16_gemm_cublas(a, b, c)` call loads the extension using
PyTorch's JIT compiler and cache. Set `TORCH_EXTENSIONS_DIR` to choose the
cache location.

The default CUDA target is the RTX 5090 (`sm_120`, compute capability 12.0).
Set `TORCH_CUDA_ARCH_LIST` explicitly to build for a different target.

[`mma_bf16_gemm.cu`](mma/mma_bf16_gemm.cu) calls `cublasGemmEx_64` for the
reference GEMM with BF16 inputs and output and FP32 compute. Its pybind11
binding exposes `bf16_gemm_cublas`. [`__init__.py`](__init__.py) loads
the CUDA source and exposes `bf16_gemm_cublas`.
The function takes three contiguous 2D CUDA BF16 tensors on the same device.
It writes into the preallocated output `c` of shape `(a.size(0), b.size(1))`
and supports forward only. Output storage must be disjoint from both inputs.

Run this example on an RTX 5090 after installing the extension.

```python
import torch
from bf16_gemm import bf16_gemm_cublas

a = torch.ones((64, 32), device="cuda", dtype=torch.bfloat16)
b = torch.ones((32, 48), device="cuda", dtype=torch.bfloat16)
c = torch.empty((64, 48), device=a.device, dtype=a.dtype)
bf16_gemm_cublas(a, b, c)
torch.testing.assert_close(c, a @ b)
```

## Benchmark

Call `bf16_gemm_v0(a, b, c)` to use the handwritten MMA kernel. It uses full
`128 × 128 × 16` tiles, with `M` and `N` divisible by 128 and `K` divisible by
16. The input addresses must be 16-byte aligned and `c` 4-byte aligned.

With the dependencies installed, run the benchmark directly from `bf16_gemm/`.
The default selection is cuBLAS, `torch.matmul`, V5, V6 `8×4`, and V7's
128-bit store variant. Use `--kernel v7` for the 128-bit store
variant or `--kernel v7_tma_gcmem` for the TMA store variant.
`--kernel v6` selects the `8×4` variant. Use `v6_4x4`, `v6_8x4`, and
`v6_4x16` to select the three V6 variants explicitly. The default square
GEMM sizes are 512, 1024, 2048, 4096, 8192, and 16384. Pass one or more
`--shape` options to choose the shapes.

```bash
python __init__.py
python __init__.py --kernel v6
python __init__.py --shape 2048 2048 2048 --shape 1024 2048 4096
python __init__.py --output results/bf16_benchmark.txt
```

Each run prints the result tables and appends them to `benchmark_results.txt`
in the current directory by default. Use `--output` to choose another file.

The benchmark shares a preallocated output across launchers, using
`torch.matmul(a, b, out=c)` for the PyTorch baseline. It warms up each
implementation, checks its output against
`torch.matmul`, and reports the median CUDA Graph time per GEMM and TFLOP/s.
JIT compilation and output checks happen before timing.

To add an MMA variant, bind its C++ launcher in `mma_bf16_gemm.cu`, expose a
Python callable, and register it with `register_kernel("mma_v1", launch_mma_v1)`
before calling `benchmark(m, n, k)` from `bf16_gemm`. The launcher accepts
`(a, b, c)`, writes the result into `c`, and uses the current CUDA stream. The launch
must support CUDA Graph capture.

## C++ and CUDA editor integration

Open the repository root in VS Code. Its C/C++ extension reads the shared
[`.vscode/c_cpp_properties.json`](../.vscode/c_cpp_properties.json) for GCC
IntelliSense, C++20, and the CUDA, Python, and PyTorch headers. If your Conda or
CUDA installation uses a different path, update `cudaCondaEnv` or `cudaToolkit`
in that file.

The build uses `nvcc` with GCC as the host compiler for the `.cu` file. After
editing a kernel, restart Python and call `bf16_gemm_cublas` to rebuild and load the
extension.
