// Build on the RTX 5090 host with CUDA 12.8 Update 1 or newer:
// nvcc -std=c++17 -O3 -gencode=arch=compute_120a,code=sm_120a nvfp4_gemm_cublaslt.cu -lcublasLt -lcublas -o nvfp4_gemm_cublaslt
// Usage: ./nvfp4_gemm_cublaslt [--benchmark|--profile] [--row-major] [M N K]
// ncu --profile-from-start off --set basic ./nvfp4_gemm_cublaslt --profile M N K

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using bf16 = __nv_bfloat16;

constexpr int kBlockSize = 16;
constexpr float kFp4Max = 6.0f;
constexpr float kFp8Max = 448.0f;
constexpr std::size_t kScaleTileOuter = 128;
constexpr std::size_t kScaleTileGroups = 4;
constexpr std::size_t kScaleTileBytes = kScaleTileOuter * kScaleTileGroups;

void check_cuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, const char* call) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(call) + ": " + cublasGetStatusString(status));
    }
}

#define CUDA_CHECK(call) check_cuda((call), #call)
#define CUBLAS_CHECK(call) check_cublas((call), #call)

struct Nvfp4Operand {
    std::vector<std::uint8_t> packed;
    std::vector<std::uint8_t> scales;
    float tensor_scale;
};

// cuBLASLt groups the scale bytes into row-major tiles of 128 outer indices
// by 4 K-groups. Within each tile, groups of 32 outer indices are interleaved.
std::size_t scale_offset(std::size_t outer, std::size_t group, std::size_t k_tiles) {
    const std::size_t tile = (outer / kScaleTileOuter) * k_tiles + group / kScaleTileGroups;
    const std::size_t row = outer % kScaleTileOuter;
    const std::size_t within_tile = (row % 32) * 16 + (row / 32) * 4 + group % kScaleTileGroups;
    return tile * kScaleTileBytes + within_tile;
}

// The source strides select a row of A or a column of B. The packed output
// always stores its K dimension contiguously, with the first FP4 in the low nibble.
Nvfp4Operand quantize_along_k(const std::vector<__half>& input, std::size_t outer_size,
                             std::size_t k, std::size_t outer_stride, std::size_t k_stride) {
    float tensor_amax = 0.0f;
    for (__half value : input) {
        tensor_amax = std::max(tensor_amax, std::abs(__half2float(value)));
    }
    const auto k_groups = k / kBlockSize;
    const auto k_tiles = (k_groups + kScaleTileGroups - 1) / kScaleTileGroups;
    const auto outer_tiles = (outer_size + kScaleTileOuter - 1) / kScaleTileOuter;
    Nvfp4Operand result{
        std::vector<std::uint8_t>(outer_size * (k / 2)),
        std::vector<std::uint8_t>(outer_tiles * k_tiles * kScaleTileBytes),
        tensor_amax == 0.0f ? 1.0f : tensor_amax / (kFp4Max * kFp8Max),
    };

    for (std::size_t outer = 0; outer < outer_size; ++outer) {
        for (std::size_t group = 0; group < k_groups; ++group) {
            const std::size_t first_k = group * kBlockSize;
            const std::size_t input_offset = outer * outer_stride + first_k * k_stride;
            float values[kBlockSize];
            float block_amax = 0.0f;
            for (int i = 0; i < kBlockSize; ++i) {
                values[i] = __half2float(input[input_offset + i * k_stride]);
                block_amax = std::max(block_amax, std::abs(values[i]));
            }

            const float raw = block_amax / (kFp4Max * result.tensor_scale);
            const __nv_fp8_e4m3 block_scale(std::min(raw, kFp8Max));
            result.scales[scale_offset(outer, group, k_tiles)] = block_scale.__x;
            const float effective_scale = static_cast<float>(block_scale) * result.tensor_scale;
            if (effective_scale == 0.0f) {
                continue;
            }

            const std::size_t packed_offset = (outer * k + first_k) / 2;
            for (int i = 0; i < kBlockSize; i += 2) {
                const __nv_fp4_e2m1 low(values[i] / effective_scale);
                const __nv_fp4_e2m1 high(values[i + 1] / effective_scale);
                result.packed[packed_offset + i / 2] = (low.__x & 0x0f) | ((high.__x & 0x0f) << 4);
            }
        }
    }
    return result;
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        if (bytes != 0) {
            CUDA_CHECK(cudaMalloc(&data, bytes));
        }
    }

    explicit DeviceBuffer(const std::vector<std::uint8_t>& bytes) : DeviceBuffer(bytes.size()) {
        CUDA_CHECK(cudaMemcpy(data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }

    void* data = nullptr;
};

struct LtDescriptors {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t matmul = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t output = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;

    ~LtDescriptors() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (output) cublasLtMatrixLayoutDestroy(output);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (matmul) cublasLtMatmulDescDestroy(matmul);
        if (handle) cublasLtDestroy(handle);
    }
};

template <typename T>
void set_matmul_attribute(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attribute,
                          const T& value) {
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, attribute, &value, sizeof(value)));
}

enum class RunMode { Verify, Benchmark, Profile };

struct BenchmarkResources {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    ~BenchmarkResources() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (stream) cudaStreamDestroy(stream);
    }
};

// A column-major (A * B)^T occupies the same memory as a row-major A * B.
// Swap the operand buffers and their scales to compute B^T * A^T in TN order.
std::vector<bf16> gemm_cublaslt(const Nvfp4Operand& a, const Nvfp4Operand& b,
                               int m, int n, int k, RunMode mode, bool row_major) {
    const auto& lhs = row_major ? b : a;
    const auto& rhs = row_major ? a : b;
    const int output_rows = row_major ? n : m;
    const int output_cols = row_major ? m : n;
    constexpr std::size_t alignment = 16 / sizeof(bf16);
    const std::size_t output_ld =
        (static_cast<std::size_t>(output_rows) + alignment - 1) / alignment * alignment;
    const std::size_t output_pitch = output_ld * sizeof(bf16);
    const std::size_t row_bytes = static_cast<std::size_t>(output_rows) * sizeof(bf16);

    // BF16 requires the logical row extent to be aligned as well as the stride.
    // The scale buffer already includes padding to a multiple of 128 rows.
    const std::size_t lhs_bytes = output_ld * (k / 2);
    const DeviceBuffer a_data(lhs_bytes);
    if (lhs_bytes != lhs.packed.size()) {
        auto* padding = static_cast<std::uint8_t*>(a_data.data) + lhs.packed.size();
        CUDA_CHECK(cudaMemset(padding, 0, lhs_bytes - lhs.packed.size()));
    }
    CUDA_CHECK(cudaMemcpy(a_data.data, lhs.packed.data(), lhs.packed.size(), cudaMemcpyHostToDevice));
    const DeviceBuffer b_data(rhs.packed);
    const DeviceBuffer a_scales(lhs.scales);
    const DeviceBuffer b_scales(rhs.scales);
    std::vector<bf16> result(static_cast<std::size_t>(m) * n);
    const DeviceBuffer output(output_pitch * output_cols);

    LtDescriptors lt;
    CUBLAS_CHECK(cublasLtCreate(&lt.handle));
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&lt.matmul, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    set_matmul_attribute(lt.matmul, CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    set_matmul_attribute(lt.matmul, CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
    set_matmul_attribute(lt.matmul, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    set_matmul_attribute(lt.matmul, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    set_matmul_attribute(lt.matmul, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, a_scales.data);
    set_matmul_attribute(lt.matmul, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, b_scales.data);
    // FP4 leading dimensions are in logical elements, even though the pointers address packed bytes.
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lt.a, CUDA_R_4F_E2M1, k, output_ld, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lt.b, CUDA_R_4F_E2M1, k, output_cols, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lt.output, CUDA_R_16BF, output_ld, output_cols, output_ld));

    constexpr std::size_t workspace_limit = 32 * 1024 * 1024;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&lt.preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        lt.preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_limit, sizeof(workspace_limit)));
    cublasLtMatmulHeuristicResult_t heuristic{};
    int num_algos = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt.handle, lt.matmul, lt.a, lt.b, lt.output, lt.output, lt.preference, 1, &heuristic, &num_algos));
    if (num_algos == 0) {
        throw std::runtime_error("No cuBLASLt NVFP4 algorithm for this shape and library version");
    }
    CUBLAS_CHECK(heuristic.state);

    const DeviceBuffer workspace(heuristic.workspaceSize);
    const float alpha = a.tensor_scale * b.tensor_scale;
    const float beta = 0.0f;
    BenchmarkResources bench;
    const auto launch_matmul = [&] {
        return cublasLtMatmul(
            lt.handle, lt.matmul, &alpha, a_data.data, lt.a, b_data.data, lt.b,
            &beta, output.data, lt.output, output.data, lt.output, &heuristic.algo,
            workspace.data, heuristic.workspaceSize, bench.stream);
    };

    constexpr int warmup_launches = 50;
    if (mode != RunMode::Verify) {
        int algo_id = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(
            &heuristic.algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id), nullptr));
        std::cout << "cuBLASLt algorithm ID " << algo_id
                  << ", workspace " << heuristic.workspaceSize << " bytes\n";
        CUDA_CHECK(cudaStreamCreateWithFlags(&bench.stream, cudaStreamNonBlocking));
        for (int i = 0; i < warmup_launches; ++i) {
            CUBLAS_CHECK(launch_matmul());
        }
        CUDA_CHECK(cudaStreamSynchronize(bench.stream));
    }

    if (mode == RunMode::Benchmark) {
        constexpr int launches_per_sample = 200;
        constexpr int sample_count = 7;
        CUDA_CHECK(cudaEventCreate(&bench.start));
        CUDA_CHECK(cudaEventCreate(&bench.stop));

        // Replay a batch so individual GPU launches do not wait for host submissions.
        CUDA_CHECK(cudaStreamBeginCapture(bench.stream, cudaStreamCaptureModeThreadLocal));
        cublasStatus_t capture_status = CUBLAS_STATUS_SUCCESS;
        for (int i = 0; i < launches_per_sample && capture_status == CUBLAS_STATUS_SUCCESS; ++i) {
            capture_status = launch_matmul();
        }
        const auto end_capture_status = cudaStreamEndCapture(bench.stream, &bench.graph);
        CUBLAS_CHECK(capture_status);
        CUDA_CHECK(end_capture_status);
        CUDA_CHECK(cudaGraphInstantiate(&bench.graph_exec, bench.graph, 0));
        CUDA_CHECK(cudaGraphUpload(bench.graph_exec, bench.stream));
        CUDA_CHECK(cudaGraphLaunch(bench.graph_exec, bench.stream));
        CUDA_CHECK(cudaStreamSynchronize(bench.stream));

        double latency_us[sample_count];
        for (double& sample : latency_us) {
            CUDA_CHECK(cudaEventRecord(bench.start, bench.stream));
            CUDA_CHECK(cudaGraphLaunch(bench.graph_exec, bench.stream));
            CUDA_CHECK(cudaEventRecord(bench.stop, bench.stream));
            CUDA_CHECK(cudaEventSynchronize(bench.stop));
            float batch_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&batch_ms, bench.start, bench.stop));
            sample = 1000.0 * batch_ms / launches_per_sample;
        }
        std::sort(latency_us, latency_us + sample_count);
        const double median_us = latency_us[sample_count / 2];
        const double tflops = (2.0 * m * n * k) / (median_us * 1e6);
        std::cout << "CUDA Graph benchmark, " << sample_count << " samples of "
                  << launches_per_sample << " GEMMs (" << warmup_launches
                  << " direct warmups + 1 graph warmup)\n"
                  << std::fixed << std::setprecision(3)
                  << "GEMM latency (us), median " << median_us
                  << ", min " << latency_us[0] << ", max " << latency_us[sample_count - 1] << '\n'
                  << "Effective GEMM throughput (2*M*N*K): " << tflops << " TFLOP/s\n"
                  << std::defaultfloat << std::setprecision(6);
    } else if (mode == RunMode::Profile) {
        CUDA_CHECK(cudaProfilerStart());
        const auto profiled_status = launch_matmul();
        const auto sync_status = cudaStreamSynchronize(bench.stream);
        const auto stop_status = cudaProfilerStop();
        CUBLAS_CHECK(profiled_status);
        CUDA_CHECK(sync_status);
        CUDA_CHECK(stop_status);
    } else {
        CUBLAS_CHECK(launch_matmul());
    }

    CUDA_CHECK(cudaMemcpy2D(result.data(), row_bytes, output.data, output_pitch,
                            row_bytes, output_cols, cudaMemcpyDeviceToHost));
    return result;
}

float dequantize_element(const Nvfp4Operand& input, std::size_t outer, std::size_t inner,
                         std::size_t k, std::size_t k_tiles) {
    constexpr float magnitudes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const std::size_t index = outer * k + inner;
    const std::uint8_t code = (input.packed[index / 2] >> ((index % 2) * 4)) & 0x0f;
    const float value = (code & 8) ? -magnitudes[code & 7] : magnitudes[code & 7];
    __nv_fp8_e4m3 scale;
    scale.__x = input.scales[scale_offset(outer, inner / kBlockSize, k_tiles)];
    return value * (static_cast<float>(scale) * input.tensor_scale);
}

bool check_result(const std::vector<bf16>& result, const Nvfp4Operand& a, const Nvfp4Operand& b,
                  int m, int n, int k, bool row_major) {
    const std::size_t k_tiles = (static_cast<std::size_t>(k) + 63) / 64;
    const int rows = std::min(m, 16);
    const int cols = std::min(n, 16);
    double max_abs_error = 0.0;
    bool passed = true;
    // Evenly sample the output so checking is cheap for large matrices.
    for (int i = 0; i < rows; ++i) {
        const auto row = static_cast<std::size_t>(i) * (m - 1) / std::max(1, rows - 1);
        for (int j = 0; j < cols; ++j) {
            const auto col = static_cast<std::size_t>(j) * (n - 1) / std::max(1, cols - 1);
            double expected = 0.0;
            for (int inner = 0; inner < k; ++inner) {
                const double lhs = dequantize_element(a, row, inner, k, k_tiles);
                const double rhs = dequantize_element(b, col, inner, k, k_tiles);
                expected += lhs * rhs;
            }
            const auto index = row_major ? row * n + col : col * m + row;
            const float actual = __bfloat162float(result[index]);
            const double error = std::abs(actual - expected);
            max_abs_error = std::max(max_abs_error, error);

            // Allow the FP32 computation tolerance before rounding to BF16.
            const double tolerance = 1e-3 + 1e-3 * std::abs(expected);
            const float lower = __bfloat162float(__float2bfloat16_rn(static_cast<float>(expected - tolerance)));
            const float upper = __bfloat162float(__float2bfloat16_rn(static_cast<float>(expected + tolerance)));
            passed &= std::isfinite(actual) && actual >= lower && actual <= upper;
        }
    }
    std::cout << "CPU reference (" << rows * cols << " outputs), max abs error vs unrounded reference: "
              << max_abs_error << (passed ? " [PASS]\n" : " [FAIL]\n");
    return passed;
}

int parse_dimension(const char* argument) {
    const std::string text(argument);
    std::size_t end = 0;
    const int value = std::stoi(text, &end);
    if (end != text.size() || value <= 0) {
        throw std::invalid_argument("M, N and K must be positive integers");
    }
    return value;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        RunMode mode = RunMode::Verify;
        int first_dimension = 1;
        if (argc > 1 && std::string(argv[1]) == "--benchmark") {
            mode = RunMode::Benchmark;
            ++first_dimension;
        } else if (argc > 1 && std::string(argv[1]) == "--profile") {
            mode = RunMode::Profile;
            ++first_dimension;
        }
        const bool row_major = argc > first_dimension && std::string(argv[first_dimension]) == "--row-major";
        if (row_major) {
            ++first_dimension;
        }
        const int dimension_count = argc - first_dimension;
        if (dimension_count != 0 && dimension_count != 3) {
            throw std::invalid_argument("Usage: nvfp4_gemm_cublaslt [--benchmark|--profile] [--row-major] [M N K]");
        }
        const int m = dimension_count ? parse_dimension(argv[first_dimension]) : 256;
        const int n = dimension_count ? parse_dimension(argv[first_dimension + 1]) : 192;
        const int k = dimension_count ? parse_dimension(argv[first_dimension + 2]) : 256;
        if (m % 4 != 0 || k % 32 != 0) {
            throw std::invalid_argument("Require M divisible by 4 and K by 32 to match the DIY kernels");
        }

        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        if (properties.major < 10) {
            throw std::runtime_error("Native cuBLASLt NVFP4 requires a Blackwell GPU, such as the RTX 5090");
        }
        std::cout << properties.name << " (SM " << properties.major << '.' << properties.minor
                  << "), cuBLASLt " << cublasLtGetVersion() << '\n';

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        // Generate both source matrices in conventional row-major order.
        std::vector<__half> a(static_cast<std::size_t>(m) * k);
        std::vector<__half> b(static_cast<std::size_t>(k) * n);
        for (auto& value : a) value = __float2half(distribution(rng));
        for (auto& value : b) value = __float2half(distribution(rng));

        const Nvfp4Operand a_nvfp4 = quantize_along_k(a, m, k, k, 1);
        const Nvfp4Operand b_nvfp4 = quantize_along_k(b, n, k, 1, n);
        const auto result = gemm_cublaslt(a_nvfp4, b_nvfp4, m, n, k, mode, row_major);
        std::cout << "A[" << m << ',' << k << "] @ B[" << k << ',' << n << "] -> D["
                  << m << ',' << n << "] (" << (row_major ? "row-major" : "column-major") << " BF16)\n";
        return check_result(result, a_nvfp4, b_nvfp4, m, n, k, row_major) ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
