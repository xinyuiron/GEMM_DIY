import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median

# from torch import Tensor
import torch
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _load_extension():

    source = Path(__file__).resolve().parent / "mma" / "mma_bf16_gemm.cu"
    cuda_flags = ["-O3"]
    if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        cuda_flags.append("-gencode=arch=compute_120,code=sm_120")
    return load(
        name="gemm_diy_bf16_cuda",
        sources=[str(source)],
        extra_cuda_cflags=cuda_flags,
        extra_ldflags=["-lcublas", "-lcuda"],
    )


def bf16_gemm_cublas(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into a preallocated contiguous CUDA bfloat16 tensor c."""
    _load_extension().bf16_gemm_cublas(a, b, c)


def bf16_gemm_v0(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using the v0 MMA kernel for full 128×128×16 tiles."""
    _load_extension().bf16_gemm_v0(a, b, c)


def bf16_gemm_v1(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using the v1 TMA kernel for full 128×128×16 tiles."""
    _load_extension().bf16_gemm_v1(a, b, c)


def bf16_gemm_v2(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using the v2 TMA kernel for full 128×128×64 tiles."""
    _load_extension().bf16_gemm_v2(a, b, c)


def bf16_gemm_v3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using the double-buffered v3 TMA kernel."""
    _load_extension().bf16_gemm_v3(a, b, c)


bf16_gemm = bf16_gemm_cublas


Launch = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]


def _torch_matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    torch.matmul(a, b, out=c)


_launchers: dict[str, Launch] = {
    "bf16_gemm_cublas": bf16_gemm_cublas,
    "torch.matmul": _torch_matmul,
    "bf16_gemm_v0": bf16_gemm_v0,
}


def register_kernel(name: str, launch: Launch) -> None:
    """Register a launcher that writes into c on the current CUDA stream."""
    if name in _launchers:
        raise ValueError(f"A launcher named {name!r} is already registered")
    _launchers[name] = launch


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    latency_us: float
    tflops: float


@torch.inference_mode()
def benchmark(
    m: int,
    n: int,
    k: int,
    *,
    device: str = "cuda",
    warmup: int = 20,
    iterations: int = 100,
    samples: int = 7,
) -> list[BenchmarkResult]:
    """Measure median GPU time per GEMM across CUDA Graph replays."""
    if min(m, n, k, warmup, iterations, samples) < 1:
        raise ValueError("Matrix dimensions and benchmark counts must be positive")
    cuda_device = torch.device(device)
    if cuda_device.type != "cuda":
        raise ValueError("The BF16 GEMM benchmark requires a CUDA device")

    results = []
    stream = torch.cuda.Stream(device=cuda_device)
    with torch.cuda.stream(stream):
        generator = torch.Generator(device=stream.device).manual_seed(0)
        a = torch.randn((m, k), dtype=torch.bfloat16, device=stream.device, generator=generator)
        b = torch.randn((k, n), dtype=torch.bfloat16, device=stream.device, generator=generator)
        c = torch.empty((m, n), dtype=torch.bfloat16, device=stream.device)
        reference = torch.matmul(a, b)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        for name, launch in _launchers.items():
            if launch is bf16_gemm_v0 and (m % 128 or n % 128 or k % 16):
                continue
            for _ in range(warmup):
                launch(a, b, c)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(iterations):
                    launch(a, b, c)

            c.fill_(float("nan"))
            graph.replay()
            try:
                torch.testing.assert_close(c, reference, rtol=0.02, atol=0.02)
            except AssertionError as error:
                raise AssertionError(f"{name} failed the BF16 correctness check:\n{error}") from error

            times_ms = []
            for _ in range(samples):
                start.record(stream)
                graph.replay()
                end.record(stream)
                end.synchronize()
                times_ms.append(start.elapsed_time(end))

            latency_us = median(times_ms) * 1_000 / iterations
            results.append(BenchmarkResult(name, latency_us, 2 * m * n * k / (latency_us * 1e6)))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare BF16 GEMM launchers on CUDA.")
    parser.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "N", "K"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()

    for m, n, k in args.shape or [(2048, 2048, 2048)]:
        results = benchmark(
            m, n, k, device=args.device, warmup=args.warmup,
            iterations=args.iterations, samples=args.samples,
        )
        print(f"M={m} N={n} K={k}")
        print(f"{'Implementation':<24} {'µs/GEMM':>12} {'TFLOP/s':>12}")
        for result in results:
            print(f"{result.name:<24} {result.latency_us:>12.3f} {result.tflops:>12.3f}")


if __name__ == "__main__":
    main()
