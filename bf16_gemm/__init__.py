import argparse
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from statistics import median

# from torch import Tensor
import torch
from torch.utils.cpp_extension import load


_DEFAULT_SHAPES = (
    (512, 512, 512),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
)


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


def bf16_gemm_v4(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using the double-buffered TMA kernel with 128B swizzle."""
    _load_extension().bf16_gemm_v4(a, b, c)


def bf16_gemm_v5(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 4×8 groups of output tiles."""
    _load_extension().bf16_gemm_v5(a, b, c)


def bf16_gemm_v6_4x4(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 4×4 groups of output tiles."""
    _load_extension().bf16_gemm_v6_4x4(a, b, c)


def bf16_gemm_v6_8x4(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 8×4 groups of output tiles."""
    _load_extension().bf16_gemm_v6_8x4(a, b, c)


def bf16_gemm_v6_4x16(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 4×16 groups of output tiles."""
    _load_extension().bf16_gemm_v6_4x16(a, b, c)


def bf16_gemm_v6_5(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into 16-byte aligned c using 128-bit global stores."""
    _load_extension().bf16_gemm_v6_5(a, b, c)


def bf16_gemm_v6_7(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into 16-byte aligned c using x4 B fragment loads and 128-bit global stores."""
    _load_extension().bf16_gemm_v6_7(a, b, c)


def bf16_gemm_v7(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 8×4 tile groups and x4 B loads."""
    _load_extension().bf16_gemm_v7(a, b, c)


def bf16_gemm_v8(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 8×4 tile groups and a TMA store."""
    _load_extension().bf16_gemm_v8(a, b, c)


def bf16_gemm_v9(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 64×128×64 tiles and x4 B loads."""
    _load_extension().bf16_gemm_v9(a, b, c)


def bf16_gemm_v10(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into c using 64×128×64 tiles and stripes of eight N tiles."""
    _load_extension().bf16_gemm_v10(a, b, c)


def bf16_gemm_v10_5(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    """Write a @ b into 16-byte aligned c using N stripes and 128-bit global stores."""
    _load_extension().bf16_gemm_v10_5(a, b, c)


bf16_gemm = bf16_gemm_cublas


Launch = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]

_swizzled_launchers = (
    bf16_gemm_v4,
    bf16_gemm_v5,
    bf16_gemm_v6_4x4,
    bf16_gemm_v6_8x4,
    bf16_gemm_v6_4x16,
    bf16_gemm_v6_5,
    bf16_gemm_v6_7,
    bf16_gemm_v7,
    bf16_gemm_v8,
)

def _torch_matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    torch.matmul(a, b, out=c)


_launchers: dict[str, Launch] = {
    "bf16_gemm_cublas": bf16_gemm_cublas,
    "torch.matmul": _torch_matmul,
    "bf16_gemm_v0": bf16_gemm_v0,
    "bf16_gemm_v1": bf16_gemm_v1,
    "bf16_gemm_v2": bf16_gemm_v2,
    "bf16_gemm_v3": bf16_gemm_v3,
    **{launch.__name__: launch for launch in _swizzled_launchers},
    "bf16_gemm_v9": bf16_gemm_v9,
    "bf16_gemm_v10": bf16_gemm_v10,
    "bf16_gemm_v10_5": bf16_gemm_v10_5,
}

_optional_kernel_names = frozenset(f"bf16_gemm_v{version}" for version in range(5))


def register_kernel(name: str, launch: Launch) -> None:
    """Register a launcher that writes into c on the current CUDA stream."""
    if name in _launchers:
        raise ValueError(f"A launcher named {name!r} is already registered")
    _launchers[name] = launch


def _select_launchers(kernels: Sequence[str] | None) -> dict[str, Launch]:
    if kernels is None:
        return {name: launch for name, launch in _launchers.items() if name not in _optional_kernel_names}
    if isinstance(kernels, str):
        kernels = (kernels,)

    selected: dict[str, Launch] = {}
    for name in kernels:
        full_name = name if name in _launchers or name.startswith("bf16_gemm_") else f"bf16_gemm_{name}"
        if full_name.startswith("bf16_gemm_v") and full_name not in _launchers:
            full_name = full_name.replace(".", "_")
        if full_name in _launchers:
            selected[full_name] = _launchers[full_name]
            continue

        variants = {key: launch for key, launch in _launchers.items() if key.startswith(f"{full_name}_")}
        if not variants:
            choices = ", ".join(key.removeprefix("bf16_gemm_") for key in _launchers)
            raise ValueError(f"Unknown kernel {name!r}. Choose from {choices}.")
        selected.update(variants)
    return selected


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
    kernels: Sequence[str] | None = None,
) -> list[BenchmarkResult]:
    """Measure selected kernels across CUDA Graph replays."""
    if min(m, n, k, warmup, iterations, samples) < 1:
        raise ValueError("Matrix dimensions and benchmark counts must be positive")
    cuda_device = torch.device(device)
    if cuda_device.type != "cuda":
        raise ValueError("The BF16 GEMM benchmark requires a CUDA device")

    launchers = _select_launchers(kernels)
    results = []
    stream = torch.cuda.Stream(device=cuda_device)
    supports_tma = torch.cuda.get_device_capability(stream.device)[0] >= 9
    with torch.cuda.stream(stream):
        generator = torch.Generator(device=stream.device).manual_seed(0)
        a = torch.randn((m, k), dtype=torch.bfloat16, device=stream.device, generator=generator)
        b = torch.randn((k, n), dtype=torch.bfloat16, device=stream.device, generator=generator)
        c = torch.empty((m, n), dtype=torch.bfloat16, device=stream.device)
        reference = torch.matmul(a, b)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        for name, launch in launchers.items():
            tile_m, tile_n = 128, 128
            if launch is bf16_gemm_v0 or launch is bf16_gemm_v1:
                tile_k = 16
            elif launch is bf16_gemm_v2 or launch is bf16_gemm_v3:
                tile_k = 64
            elif any(launch is kernel for kernel in _swizzled_launchers):
                tile_n, tile_k = 64, 64
            elif launch is bf16_gemm_v9 or launch is bf16_gemm_v10 or launch is bf16_gemm_v10_5:
                tile_m, tile_k = 64, 64
            else:
                tile_k = None

            if tile_k is not None and (
                m % tile_m or n % tile_n or k % tile_k or (launch is not bf16_gemm_v0 and not supports_tma)
            ):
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
    parser.add_argument(
        "--kernel",
        nargs="+",
        action="extend",
        metavar="NAME",
        help="Select kernels by name, including v6 for all V6 variants. Defaults to cuBLAS, torch.matmul, and V5 onward.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_results.txt"),
        help="Append benchmark results to this file (default: %(default)s).",
    )
    args = parser.parse_args()
    try:
        kernels = tuple(_select_launchers(args.kernel))
    except ValueError as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        print(
            f"\n{datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"device={args.device} warmup={args.warmup} "
            f"iterations={args.iterations} samples={args.samples} kernels={','.join(kernels)}",
            file=output,
            flush=True,
        )
        for m, n, k in args.shape or _DEFAULT_SHAPES:
            results = benchmark(
                m, n, k, device=args.device, warmup=args.warmup,
                iterations=args.iterations, samples=args.samples, kernels=kernels,
            )
            lines = [
                f"M={m} N={n} K={k}",
                f"{'Implementation':<24} {'µs/GEMM':>12} {'TFLOP/s':>12}",
            ]
            lines.extend(
                f"{result.name:<24} {result.latency_us:>12.3f} {result.tflops:>12.3f}"
                for result in results
            )
            report = "\n".join(lines)
            print(report)
            print(report, file=output, flush=True)
    print(f"Results appended to {args.output.resolve()}")


if __name__ == "__main__":
    main()
