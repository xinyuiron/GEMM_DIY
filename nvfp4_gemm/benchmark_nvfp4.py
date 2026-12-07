#!/usr/bin/env python3
"""Benchmark the local NVFP4 GEMMs and CUTLASS 79a on an SM120 GPU."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
CUTLASS_SUBDIR = Path("examples/79_blackwell_geforce_gemm")
CUTLASS_EXAMPLE = "79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
KERNELS = (
    "nvfp4_gemm",
    "nvfp4_gemm_dbuf",
    "nvfp4_gemm_dbuf_swizzle",
    "nvfp4_gemm_dbuf_swizzle_l2cache",
    "nvfp4_gemm_cublaslt",
    "cutlass_79a",
)
DEFAULT_SHAPES = (
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
)
MEASUREMENT = "CUDA Graph benchmark, 7 samples of 200 GEMMs (50 direct warmups + 1 graph warmup)"
LATENCY = re.compile(r"GEMM latency \(us\), median ([\d.]+), min ([\d.]+), max ([\d.]+)")
LT_ALGO = re.compile(r"cuBLASLt algorithm ID (\d+), workspace (\d+) bytes")
LT_VERSION = re.compile(r"cuBLASLt (\d+)")

# Wrap the stock 79a kernel and use the same CUDA Graph harness as the DIY kernels.
CUTLASS_RUNNER = r"""
#define main cutlass_example_main
#include "79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
#undef main

#include "benchmark_reference.cuh"

using namespace nvfp4_reference;

#include <cstring>
#include <type_traits>

static_assert(std::is_same_v<ElementD, cutlass::bfloat16_t>);
static_assert(std::is_same_v<LayoutDTag, cutlass::layout::RowMajor>);
static_assert(sizeof(ElementD) == sizeof(bf16));

template<class DataTensor, class ScaleTensor, class ScaleLayout>
void upload_operand(DataTensor& data, ScaleTensor& scales, const ScaleLayout& layout,
                    const Nvfp4Operand& input, int outer_size, int k) {
    std::memcpy(data.host_data(), input.packed.data(), input.packed.size());
    auto* scale_bytes = reinterpret_cast<std::uint8_t*>(scales.host_data());
    const std::size_t k_tiles = (static_cast<std::size_t>(k) + kScaleTileK - 1) / kScaleTileK;
    for (int outer = 0; outer < outer_size; ++outer) {
        for (int group = 0; group < k / kBlockSize; ++group) {
            scale_bytes[layout(outer, group * kBlockSize, 0)] =
                input.scales[scale_offset(outer, group, k_tiles)];
        }
    }
    data.sync_device();
    scales.sync_device();
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            throw std::invalid_argument("Usage: cutlass_79a_graph M N K");
        }
        Options options;
        options.m = nvfp4_benchmark::parse_dimension(argv[1]);
        options.n = nvfp4_benchmark::parse_dimension(argv[2]);
        options.k = nvfp4_benchmark::parse_dimension(argv[3]);
        const int m = options.m, n = options.n, k = options.k;

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        std::vector<__half> a(static_cast<std::size_t>(m) * k);
        std::vector<__half> b(static_cast<std::size_t>(k) * n);
        for (auto& value : a) value = __float2half(distribution(rng));
        for (auto& value : b) value = __float2half(distribution(rng));
        const auto a_nvfp4 = quantize_along_k(a, m, k, k, 1);
        const auto b_nvfp4 = quantize_along_k(b, n, k, 1, n);
        options.alpha = a_nvfp4.tensor_scale * b_nvfp4.tensor_scale;
        options.beta = 0.0f;

        initialize(options);
        upload_operand(block_A, block_SFA, layout_SFA, a_nvfp4, m, k);
        upload_operand(block_B, block_SFB, layout_SFB, b_nvfp4, n, k);
        const auto arguments = args_from_options(options);
        cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(arguments));

        nvfp4_benchmark::BenchmarkResources bench;
        NVFP4_CUDA_CHECK(cudaStreamCreateWithFlags(&bench.stream, cudaStreamNonBlocking));
        Gemm gemm;
        CUTLASS_CHECK(gemm.can_implement(arguments));
        CUTLASS_CHECK(gemm.initialize(arguments, workspace.get(), bench.stream));
        const auto launch = [&] {
            CUTLASS_CHECK(gemm.run(bench.stream));
            return cudaGetLastError();
        };

        std::vector<bf16> result(static_cast<std::size_t>(m) * n);
        const std::size_t output_bytes = result.size() * sizeof(bf16);
        NVFP4_CUDA_CHECK(cudaMemsetAsync(block_D.device_data(), 0xff, output_bytes, bench.stream));
        NVFP4_CUDA_CHECK(launch());
        NVFP4_CUDA_CHECK(cudaStreamSynchronize(bench.stream));
        NVFP4_CUDA_CHECK(cudaMemcpy(result.data(), block_D.device_data(), output_bytes, cudaMemcpyDeviceToHost));
        std::cout << "CUTLASS 79a (row-major BF16)\n";
        if (!check_result(result, a_nvfp4, b_nvfp4, m, n, k)) {
            return 1;
        }

        nvfp4_benchmark::warmup(bench.stream, launch);
        nvfp4_benchmark::report(bench, launch, m, n, k);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
"""


@dataclass
class Measurement:
    median: float
    minimum: float
    maximum: float
    algorithm: tuple[int, int] | None
    library_version: str | None


def run_command(command, timeout=600):
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=timeout,
    )
    if completed.returncode:
        raise RuntimeError(f"{shlex.join(map(str, command))}\n{completed.stdout.strip()}")
    return completed.stdout


def parse_shape(value):
    match = re.fullmatch(r"([1-9]\d*)[xX]([1-9]\d*)[xX]([1-9]\d*)", value)
    if not match:
        raise argparse.ArgumentTypeError("expected MxNxK, for example 2048x2048x2048")
    return tuple(map(int, match.groups()))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutlass-root", type=Path, default=Path.home() / "cutlass")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc"))
    parser.add_argument("--kernel", choices=KERNELS, action="append",
                        help="repeat to select kernels (default: all implementations)")
    parser.add_argument("--shape", type=parse_shape, action="append", metavar="MxNxK",
                        help="repeat for multiple shapes (default: four preset shapes)")
    parser.add_argument("--rounds", type=int, default=3,
                        help="independent executable invocations per kernel and shape (default: 3)")
    parser.add_argument("--output", type=Path, default=HERE / "benchmark_results.md")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.kernel and len(set(args.kernel)) != len(args.kernel):
        parser.error("duplicate --kernel")
    if args.shape and len(set(args.shape)) != len(args.shape):
        parser.error("duplicate --shape")
    return args


def write_cutlass_runner(directory):
    # Copy only the host helpers. Including the DIY kernel and the CUTLASS
    # example in one translation unit can collide in NVCC's generated stubs.
    source = (HERE / "nvfp4_gemm.cu").read_text()
    helpers = source[:source.index("class DeviceBuffer")]
    helpers = helpers.replace("namespace {", "namespace nvfp4_reference {", 1)
    helpers += source[source.index("float dequantize_element("):source.index("bool run_gemm(")]
    (directory / "benchmark_reference.cuh").write_text(helpers + "} // namespace nvfp4_reference\n")
    (directory / "cutlass_runner.cu").write_text(CUTLASS_RUNNER)


def build_kernels(args, directory, kernels):
    cutlass = args.cutlass_root.expanduser().resolve()
    if "cutlass_79a" in kernels:
        example = cutlass / CUTLASS_SUBDIR / CUTLASS_EXAMPLE
        if not example.is_file():
            raise RuntimeError(f"CUTLASS 79a source missing: {example}")
        write_cutlass_runner(directory)
    flags = [args.nvcc, "-std=c++17", "-O3", "-gencode=arch=compute_120a,code=sm_120a"]

    def build(name):
        print(f"Building {name}", flush=True)
        binary = directory / name
        if name == "cutlass_79a":
            includes = [cutlass / path for path in
                        ("include", "tools/util/include", "examples/common", CUTLASS_SUBDIR)]
            source = directory / "cutlass_runner.cu"
            extra = ["--expt-relaxed-constexpr", "--expt-extended-lambda"]
            extra += [f"-I{path}" for path in includes]
            libraries = ["-lcuda"]
        else:
            source = HERE / f"{name}.cu"
            extra = []
            libraries = ["-lcublasLt", "-lcublas"] if name == "nvfp4_gemm_cublaslt" else ["-lcuda"]
        run_command([*flags, *extra, source, "-o", binary, *libraries])
        return binary

    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(zip(kernels, pool.map(build, kernels)))


def measure(name, binary, shape):
    if name == "cutlass_79a":
        flags = []
    elif name == "nvfp4_gemm_cublaslt":
        flags = ["--benchmark", "--row-major"]
    else:
        flags = ["--benchmark"]
    stdout = run_command([binary, *flags, *map(str, shape)], timeout=180)
    timing = LATENCY.search(stdout)
    if not timing or MEASUREMENT not in stdout or "[PASS]" not in stdout or "(row-major BF16)" not in stdout:
        raise RuntimeError(f"Missing BF16 verification or expected timing for {name}\n{stdout.strip()}")
    algo = LT_ALGO.search(stdout)
    version = LT_VERSION.search(stdout)
    return Measurement(*map(float, timing.groups()),
                       tuple(map(int, algo.groups())) if algo else None,
                       version.group(1) if version else None)


def throughput_tflops(shape, elapsed_us):
    m, n, k = shape
    return (2.0 * m * n * k) / (elapsed_us * 1e6)


def write_results(args, shapes, kernels, results, errors):
    gpu = ", ".join(run_command(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    ).splitlines())
    nvcc = " ".join(run_command([args.nvcc, "--version"]).splitlines()[-2:])
    cutlass_path = args.cutlass_root.expanduser().resolve()
    library_notes = []
    if "nvfp4_gemm_cublaslt" in kernels:
        versions = sorted({sample.library_version for samples in results.values()
                           for sample in samples if sample.library_version})
        library_notes.append(f"- cuBLASLt — {', '.join(versions) or 'unavailable'}")
    if "cutlass_79a" in kernels:
        revision = subprocess.run(
            ["git", "-C", cutlass_path, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip() or "unknown"
        library_notes.append(f"- CUTLASS — {revision}, `{CUTLASS_SUBDIR / CUTLASS_EXAMPLE}`")
        library_notes.append("- CUTLASS 79a uses the stock kernel with this script's timing harness.")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    lines = [
        "# NVFP4 GEMM benchmark",
        "",
        f"- Time (Asia/Shanghai) — {stamp}",
        f"- GPU and driver — {gpu}",
        f"- CUDA — {nvcc}",
        *library_notes,
        "- All kernels use the same seeded NVFP4 inputs, FP32 accumulation and row-major BF16 output.",
        "- All shapes use the same sampled CPU reference.",
        f"- {args.rounds} independent rounds per shape. Kernel order rotates between rounds.",
        "- Each round uses 50 direct warmups, 1 graph warmup and 7 timed graph replays of 200 GEMMs.",
        "- Median throughput is the median of round medians. The range covers every timed sample. "
        "Throughput uses 2 × M × N × K operations, with quantization, transfers and validation outside the timed region.",
        "",
        "| M × N × K | Kernel | Median TFLOP/s | Min–max TFLOP/s | Passed rounds | cuBLASLt algorithm / workspace |",
        "|---|---|---:|---:|---:|---|",
    ]
    for shape in shapes:
        m, n, k = shape
        size = f"{m} × {n} × {k}"
        for name in kernels:
            samples = results[(shape, name)]
            passed = f"{len(samples)}/{args.rounds}"
            if not samples:
                lines.append(f"| {size} | {name} | — | — | {passed} | — |")
                continue
            median = statistics.median(sample.median for sample in samples)
            minimum = min(sample.minimum for sample in samples)
            maximum = max(sample.maximum for sample in samples)
            median_tflops = throughput_tflops(shape, median)
            min_tflops = throughput_tflops(shape, maximum)
            max_tflops = throughput_tflops(shape, minimum)
            algorithms = sorted({sample.algorithm for sample in samples if sample.algorithm})
            algo_text = ", ".join(f"{algo} / {workspace:,} B" for algo, workspace in algorithms)
            lines.append(f"| {size} | {name} | {median_tflops:.2f} | {min_tflops:.2f}–{max_tflops:.2f} | "
                         f"{passed} | {algo_text or '—'} |")

    lines.extend(["", "Source SHA-256 prefixes", ""])
    for name in kernels:
        source = cutlass_path / CUTLASS_SUBDIR / CUTLASS_EXAMPLE if name == "cutlass_79a" else HERE / f"{name}.cu"
        lines.append(f"- `{source.name}` — `{sha256(source.read_bytes()).hexdigest()[:16]}`")

    if errors:
        lines.extend(["", "## Failed runs", ""])
        for entry, detail in errors:
            lines.extend([f"- {entry}", "", "```text", detail, "```", ""])

    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Results written to {args.output.resolve()}", flush=True)


def main():
    args = parse_args()
    shapes = args.shape or DEFAULT_SHAPES
    kernels = tuple(args.kernel) if args.kernel else KERNELS
    results = {(shape, name): [] for shape in shapes for name in kernels}
    errors = []
    try:
        with tempfile.TemporaryDirectory(prefix="nvfp4-benchmark-") as directory:
            binaries = build_kernels(args, Path(directory), kernels)
            for shape in shapes:
                for round_index in range(args.rounds):
                    shift = round_index % len(kernels)
                    for name in kernels[shift:] + kernels[:shift]:
                        entry = f"{'x'.join(map(str, shape))} {name} round {round_index + 1}"
                        try:
                            sample = measure(name, binaries[name], shape)
                        except (RuntimeError, subprocess.TimeoutExpired) as error:
                            errors.append((entry, str(error)))
                            print(f"{entry} FAILED\n{error}", file=sys.stderr, flush=True)
                        else:
                            results[(shape, name)].append(sample)
                            print(f"{entry} {throughput_tflops(shape, sample.median):.2f} TFLOP/s", flush=True)
        write_results(args, shapes, kernels, results, errors)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(error, file=sys.stderr)
        return 1
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
