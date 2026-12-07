// nvcc -std=c++17 -O3 -gencode=arch=compute_120a,code=sm_120a nvfp4_gemm_dbuf_swizzle_l2cache.cu -o nvfp4_gemm_dbuf_swizzle_l2cache -lcuda
// Usage: ./nvfp4_gemm_dbuf_swizzle_l2cache [--benchmark|--profile] [M N K]

#include <cuda.h>
#include <cuda/barrier>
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
#include <type_traits>
#include <vector>

namespace nvfp4_benchmark {

inline void check_cuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

#define NVFP4_CUDA_CHECK(call) ::nvfp4_benchmark::check_cuda((call), #call)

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

inline int parse_dimension(const char* argument) {
    const std::string text(argument);
    std::size_t end = 0;
    const int value = std::stoi(text, &end);
    if (end != text.size() || value <= 0) {
        throw std::invalid_argument("M, N and K must be positive integers");
    }
    return value;
}

inline constexpr int warmup_launches = 50;

template<class Launch>
void warmup(cudaStream_t stream, const Launch& launch) {
    for (int i = 0; i < warmup_launches; ++i) {
        NVFP4_CUDA_CHECK(launch());
    }
    NVFP4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

template<class Launch>
void report(BenchmarkResources& bench, const Launch& launch, int m, int n, int k) {
    constexpr int launches_per_sample = 200;
    constexpr int sample_count = 7;
    NVFP4_CUDA_CHECK(cudaEventCreate(&bench.start));
    NVFP4_CUDA_CHECK(cudaEventCreate(&bench.stop));
    NVFP4_CUDA_CHECK(cudaStreamBeginCapture(bench.stream, cudaStreamCaptureModeThreadLocal));
    cudaError_t launch_status = cudaSuccess;
    for (int i = 0; i < launches_per_sample && launch_status == cudaSuccess; ++i) {
        launch_status = launch();
    }
    const auto end_capture_status = cudaStreamEndCapture(bench.stream, &bench.graph);
    NVFP4_CUDA_CHECK(launch_status);
    NVFP4_CUDA_CHECK(end_capture_status);
    NVFP4_CUDA_CHECK(cudaGraphInstantiate(&bench.graph_exec, bench.graph, 0));
    NVFP4_CUDA_CHECK(cudaGraphUpload(bench.graph_exec, bench.stream));
    NVFP4_CUDA_CHECK(cudaGraphLaunch(bench.graph_exec, bench.stream));
    NVFP4_CUDA_CHECK(cudaStreamSynchronize(bench.stream));

    double latency_us[sample_count];
    for (double& sample : latency_us) {
        NVFP4_CUDA_CHECK(cudaEventRecord(bench.start, bench.stream));
        NVFP4_CUDA_CHECK(cudaGraphLaunch(bench.graph_exec, bench.stream));
        NVFP4_CUDA_CHECK(cudaEventRecord(bench.stop, bench.stream));
        NVFP4_CUDA_CHECK(cudaEventSynchronize(bench.stop));
        float batch_ms = 0.0f;
        NVFP4_CUDA_CHECK(cudaEventElapsedTime(&batch_ms, bench.start, bench.stop));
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
              << "Effective GEMM throughput (2*M*N*K): " << tflops << " TFLOP/s\n";
}

}  // namespace nvfp4_benchmark

namespace {

using bf16 = __nv_bfloat16;

constexpr int kCtaGroupM = 8;
constexpr int kBlockSize = 16;
constexpr float kFp4Max = 6.0f;
constexpr float kFp8Max = 448.0f;
constexpr std::size_t kScaleTileOuter = 128;
constexpr std::size_t kScaleTileGroups = 4;
constexpr int kScaleTileK = kBlockSize * kScaleTileGroups;
constexpr std::size_t kScaleTileBytes = kScaleTileOuter * kScaleTileGroups;
constexpr cuuint32_t kScaleRowsPerTile = 32;
constexpr cuuint32_t kScaleBytesPerRow = kScaleTileBytes / kScaleRowsPerTile;

struct Nvfp4Operand {
    std::vector<std::uint8_t> packed;
    std::vector<std::uint8_t> scales;
    float tensor_scale;
};

// cuBLASLt groups the scale bytes into row-major tiles of 128 outer indices
// by 4 K-groups. Within each tile, groups of 32 outer indices are interleaved.
__host__ __device__ std::size_t scale_offset(std::size_t outer, std::size_t group, std::size_t k_tiles) {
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
            NVFP4_CUDA_CHECK(cudaMalloc(&data, bytes));
        }
    }

    explicit DeviceBuffer(const std::vector<std::uint8_t>& bytes) : DeviceBuffer(bytes.size()) {
        NVFP4_CUDA_CHECK(cudaMemcpy(data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }

    void* data = nullptr;
};

CUtensorMap make_packed_tensor_map(void* data, int outer_size, int k, int tile_outer, int tile_k) {
    const cuuint64_t global_dims[] = {static_cast<cuuint64_t>(k / 2), static_cast<cuuint64_t>(outer_size)};
    const cuuint64_t global_strides[] = {static_cast<cuuint64_t>(k / 2)};

    const cuuint32_t box_dims[] = {static_cast<cuuint32_t>(tile_k / 2), static_cast<cuuint32_t>(tile_outer)};
    const cuuint32_t element_strides[] = {1, 1};

    CUtensorMap map{};
    const CUresult status = cuTensorMapEncodeTiled(
        &map,                               // tensorMap
        CU_TENSOR_MAP_DATA_TYPE_UINT8,      // tensorDataType
        2,                                  // tensorRank
        data,                               // globalAddress
        global_dims,                        // globalDim
        global_strides,                     // globalStrides
        box_dims,                           // boxDim
        element_strides,                    // elementStrides
        CU_TENSOR_MAP_INTERLEAVE_NONE,      // interleave
        CU_TENSOR_MAP_SWIZZLE_64B,          // swizzle
        CU_TENSOR_MAP_L2_PROMOTION_NONE,    // l2Promotion
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); // oobFill
    
    if (status != CUDA_SUCCESS){
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(std::string("cuTensorMapEncodeTiled: ") +
                                 (message ? message : "unknown CUDA driver error"));
    }
    return map;
}

CUtensorMap make_scale_tensor_map(void* data, int outer_size, int k, int tile_k) {
    // Each outer tile has its own K extent so the final copy zero-fills missing K rows.
    const cuuint64_t k_tiles = (static_cast<cuuint64_t>(k) + kScaleTileK - 1) / kScaleTileK;
    const cuuint64_t outer_tiles = (static_cast<cuuint64_t>(outer_size) + kScaleTileOuter - 1) / kScaleTileOuter;
    const cuuint64_t global_dims[] = {kScaleBytesPerRow, k_tiles * kScaleRowsPerTile, outer_tiles};
    const cuuint64_t global_strides[] = {kScaleBytesPerRow, k_tiles * kScaleTileBytes};
    const cuuint32_t box_dims[] = {
        kScaleBytesPerRow, kScaleRowsPerTile * static_cast<cuuint32_t>(tile_k / kScaleTileK), 1};
    const cuuint32_t element_strides[] = {1, 1, 1};

    CUtensorMap map{};
    const CUresult status = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, data, global_dims, global_strides,
        box_dims, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(std::string("cuTensorMapEncodeTiled (block scales): ") +
                                 (message ? message : "unknown CUDA driver error"));
    }
    return map;
}

// Kernel inputs: A packs each row and B packs each column, with K contiguous
// in both buffers. Each byte contains two FP4 E2M1 values, low nibble first.
// The FP8 scale buffers use the layout described by scale_offset() above.
// alpha is the product of the two tensor-wide scales.
// Write the row-major BF16 result at d[row * n + col], including partial edge tiles.
template<int BM, int BN, int BK>
__global__ void nvfp4_gemm_kernel(const __grid_constant__ CUtensorMap a_map,
                                  const __grid_constant__ CUtensorMap b_map,
                                  const __grid_constant__ CUtensorMap a_scale_map,
                                  const __grid_constant__ CUtensorMap b_scale_map,
                                  float alpha, bf16* d, int m, int n, int k) {

    static_assert(BM == kScaleTileOuter && BN == kScaleTileOuter,
                  "Each CTA covers one outer scale tile per operand");
    static_assert(BK >= kScaleTileK && BK % kScaleTileK == 0,
                  "Each CTA K tile must hold a whole number of scale tiles");
    static_assert(BK == 128, "The 64-byte swizzle requires 64 bytes per packed row");
    constexpr int kSlicesPerTile = BK / kScaleTileK;

    // launch 256 threads = 8 warps

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int lane_group = lane_id / 4;
    const int lane_in_group = lane_id % 4;

    __shared__ __align__(512) std::uint8_t a_data_tile_smem[2][BM][BK / 2];
    __shared__ __align__(512) std::uint8_t b_data_tile_smem[2][BN][BK / 2];
    // TMA preserves the interleaved scale byte order in shared memory.
    __shared__ __align__(128) std::uint8_t a_scale_tile_smem[2][kSlicesPerTile][kScaleRowsPerTile][kScaleBytesPerRow];
    __shared__ __align__(128) std::uint8_t b_scale_tile_smem[2][kSlicesPerTile][kScaleRowsPerTile][kScaleBytesPerRow];

    // Keep the same group of A tiles as x advances across N.
    const int group_offset = static_cast<int>(blockIdx.y) * kCtaGroupM;
    const int x = static_cast<int>(blockIdx.x);
    const int m_tile = group_offset + x % kCtaGroupM;
    const int n_tile = x / kCtaGroupM;
    if (m_tile > (m - 1) / BM) {
        return;
    }
    const int m_start = m_tile * BM;
    const int n_start = n_tile * BN;

    std::uint32_t a_fragment[4][4];
    std::uint32_t b_fragment[4][2];

    std::uint32_t a_scale_reg[4];
    std::uint32_t b_scale_reg[4];

    float accum[4][4][4]{};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ cuda::barrier<cuda::thread_scope_block> tma_ready[2];
    #pragma nv_diagnostic pop

    namespace cde = cuda::device::experimental;

    if (tid == 0) {
        init(&tma_ready[0], blockDim.x);
        init(&tma_ready[1], blockDim.x);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    const auto load_tile = [&](int stage, std::size_t k_start) {
        constexpr std::uint32_t bytes_per_stage =
            sizeof(a_data_tile_smem[0]) + sizeof(b_data_tile_smem[0]) +
            sizeof(a_scale_tile_smem[0]) + sizeof(b_scale_tile_smem[0]);
        const int k_byte = static_cast<int>(k_start / 2);
        const int scale_row = static_cast<int>((k_start / kScaleTileK) * kScaleRowsPerTile);
        const auto barrier_addr = static_cast<std::uint32_t>(
            __cvta_generic_to_shared(cuda::device::barrier_native_handle(tma_ready[stage])));
        asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
                     : : "r"(barrier_addr), "r"(bytes_per_stage) : "memory");

        const auto copy_data = [barrier_addr, k_byte](void* dst, const CUtensorMap* map, int outer) {
            const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                "[%0], [%1, {%2, %3}], [%4];"
                : : "r"(addr), "l"(map), "r"(k_byte), "r"(outer), "r"(barrier_addr) : "memory");
        };
        const auto copy_scales = [barrier_addr, scale_row](void* dst, const CUtensorMap* map, int outer) {
            const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                "[%0], [%1, {%2, %3, %4}], [%5];"
                : : "r"(addr), "l"(map), "r"(0), "r"(scale_row), "r"(outer), "r"(barrier_addr) : "memory");
        };
        copy_data(a_data_tile_smem[stage], &a_map, m_start);
        copy_data(b_data_tile_smem[stage], &b_map, n_start);
        copy_scales(a_scale_tile_smem[stage], &a_scale_map, m_tile);
        copy_scales(b_scale_tile_smem[stage], &b_scale_map, n_tile);
    };

    const auto k_extent = static_cast<std::size_t>(k);
    if (tid == 0 && k_extent != 0) {
        load_tile(0, 0);
    }

    int stage = 0;
    for (std::size_t k_start = 0; k_start < k_extent; k_start += BK) {
        tma_ready[stage].arrive_and_wait();

        // All threads finished reading the other slot before arriving on this one.
        // Start the next TMA transfer while the CTA consumes the current slot.
        if (tid == 0 && k_start + BK < k_extent) {
            load_tile(stage ^ 1, k_start + BK);
        }

        // Each MMA consumes 64 K elements and its own four scale factors per row.
        #pragma unroll
        for (int k_slice = 0; k_slice < kSlicesPerTile; ++k_slice) {
            if (k_slice != 0 && k_start + k_slice * kScaleTileK >= k_extent) {
                break;
            }
            const int k_byte_offset = k_slice * (kScaleTileK / 2);
            // Each A fragment and its scales are shared across all four N subtiles.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int a_smem_load_row_start = warp_id / 4 * 64 + i * 16;
                const int a_smem_load_row = a_smem_load_row_start + lane_id % 16;
                int a_smem_load_col = k_byte_offset + (lane_id / 16) * 16;
                a_smem_load_col ^= (a_smem_load_row % 8) / 2 * 16;
                const auto a_addr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_data_tile_smem[stage][a_smem_load_row][a_smem_load_col]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(a_fragment[i][0]), "=r"(a_fragment[i][1]),
                      "=r"(a_fragment[i][2]), "=r"(a_fragment[i][3])
                    : "r"(a_addr)
                    : "memory");
                a_scale_reg[i] = 0;
                if (lane_in_group < 2) {
                    const int a_row = a_smem_load_row_start + lane_group + 8 * lane_in_group;
                    const int byte_start = (a_row / 32) * 4;
                    for (int g = 0; g < 4; ++g) {
                        const auto byte = a_scale_tile_smem[stage][k_slice][a_row % 32][byte_start + g];
                        a_scale_reg[i] |= static_cast<std::uint32_t>(byte) << (8 * g);
                    }
                }
            }

            // Each B fragment and its scales are shared across all four M subtiles.
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b_smem_load_row_start = (warp_id % 4) * 32 + j * 8;
                const int b_smem_load_row = b_smem_load_row_start + lane_id % 8;
                int b_smem_load_col = k_byte_offset + ((lane_id % 16) / 8) * 16;
                b_smem_load_col ^= (b_smem_load_row % 8) / 2 * 16;
                const auto b_addr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_data_tile_smem[stage][b_smem_load_row][b_smem_load_col]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                    : "=r"(b_fragment[j][0]), "=r"(b_fragment[j][1])
                    : "r"(b_addr)
                    : "memory");
                b_scale_reg[j] = 0;
                if (lane_in_group == 0) {
                    const int b_row = b_smem_load_row_start + lane_group;
                    const int byte_start = (b_row / 32) * 4;
                    for (int g = 0; g < 4; ++g) {
                        const auto byte = b_scale_tile_smem[stage][k_slice][b_row % 32][byte_start + g];
                        b_scale_reg[j] |= static_cast<std::uint32_t>(byte) << (8 * g);
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
                        "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                        "{%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(accum[i][j][0]), "+f"(accum[i][j][1]), "+f"(accum[i][j][2]), "+f"(accum[i][j][3])
                        : "r"(a_fragment[i][0]), "r"(a_fragment[i][1]), "r"(a_fragment[i][2]), "r"(a_fragment[i][3]),
                          "r"(b_fragment[j][0]), "r"(b_fragment[j][1]), "r"(a_scale_reg[i]), "r"(b_scale_reg[j]));
                }
            }
        }
        stage ^= 1;
    }

    /* Original scalar BF16 writeback
    // store to global memory
    for (int i = 0; i < 4; ++i)
    {
        const int row_start = m_start + (warp_id / 4) * 64 + i * 16;
        for (int j = 0; j < 4; ++j)
        {
            const int col_start = n_start + (warp_id % 4) * 32 + j * 8;

            for (int r = 0; r < 4; ++r)
            {
                const int row = row_start + lane_group + (r / 2) * 8;
                const int col = col_start + 2 * lane_in_group + r % 2;

                if (row < m && col < n)
                {
                    d[static_cast<std::size_t>(row) * n + col] =
                        __float2bfloat16_rn(alpha * accum[i][j][r]);
                }
            }
        }
    }
    */

    // Even N keeps the address of each BF16 pair 4-byte aligned.
    const auto store_output = [&](auto packed) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row_start = m_start + (warp_id / 4) * 64 + i * 16 + lane_group;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n_start + (warp_id % 4) * 32 + j * 8 + 2 * lane_in_group;
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int row = row_start + 8 * pair;
                    if (row < m && col < n) {
                        auto* dst = d + static_cast<std::size_t>(row) * n + col;
                        const float first = alpha * accum[i][j][2 * pair];
                        if constexpr (decltype(packed)::value) {
                            const float second = alpha * accum[i][j][2 * pair + 1];
                            *reinterpret_cast<__nv_bfloat162*>(dst) =
                                __floats2bfloat162_rn(first, second);
                        } else {
                            dst[0] = __float2bfloat16_rn(first);
                            if (col + 1 < n) {
                                dst[1] = __float2bfloat16_rn(alpha * accum[i][j][2 * pair + 1]);
                            }
                        }
                    }
                }
            }
        }
    };

    if ((n & 1) == 0) {
        store_output(std::true_type{});
    } else {
        store_output(std::false_type{});
    }
}

enum class RunMode { Verify, Benchmark, Profile };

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
                  int m, int n, int k) {
    // A NaN sentinel marks every output location before the validation launch.
    const auto nonfinite = std::find_if(result.begin(), result.end(),
                                        [](bf16 value) { return !std::isfinite(__bfloat162float(value)); });
    if (nonfinite != result.end()) {
        const auto index = static_cast<std::size_t>(nonfinite - result.begin());
        std::cerr << "[FAIL] Non-finite or unwritten D[" << index / n
                  << ',' << index % n << "]\n";
        return false;
    }

    const std::size_t k_tiles = (static_cast<std::size_t>(k) + kScaleTileK - 1) / kScaleTileK;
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
            const float actual = __bfloat162float(result[row * n + col]);
            const double error = std::abs(actual - expected);
            max_abs_error = std::max(max_abs_error, error);

            // Allow the FP32 computation tolerance before rounding to BF16.
            const double tolerance = 1e-3 + 1e-3 * std::abs(expected);
            const float lower = __bfloat162float(__float2bfloat16_rn(static_cast<float>(expected - tolerance)));
            const float upper = __bfloat162float(__float2bfloat16_rn(static_cast<float>(expected + tolerance)));
            if (passed && (actual < lower || actual > upper)) {
                std::cerr << "First sampled mismatch at D[" << row << ',' << col
                          << "]: GPU " << actual << ", CPU " << expected << '\n';
                passed = false;
            }
        }
    }
    std::cout << "CPU reference (" << rows * cols << " outputs), max abs error vs unrounded reference: "
              << max_abs_error << (passed ? " [PASS]\n" : " [FAIL]\n");
    return passed;
}

bool run_gemm(const Nvfp4Operand& a, const Nvfp4Operand& b,
              int m, int n, int k, RunMode mode) {
    const DeviceBuffer a_data(a.packed);
    const DeviceBuffer b_data(b.packed);
    const DeviceBuffer a_scales(a.scales);
    const DeviceBuffer b_scales(b.scales);
    std::vector<bf16> result(static_cast<std::size_t>(m) * n);
    const std::size_t output_bytes = result.size() * sizeof(bf16);
    const DeviceBuffer output(output_bytes);
    const float alpha = a.tensor_scale * b.tensor_scale;

    nvfp4_benchmark::BenchmarkResources bench;
    NVFP4_CUDA_CHECK(cudaStreamCreateWithFlags(&bench.stream, cudaStreamNonBlocking));

    constexpr int tile_m = 128;
    constexpr int tile_n = 128;
    constexpr int tile_k = 128;
    const auto a_map = make_packed_tensor_map(a_data.data, m, k, tile_m, tile_k);
    const auto b_map = make_packed_tensor_map(b_data.data, n, k, tile_n, tile_k);
    const auto a_scale_map = make_scale_tensor_map(a_scales.data, m, k, tile_k);
    const auto b_scale_map = make_scale_tensor_map(b_scales.data, n, k, tile_k);
    const dim3 block(256);
    const int m_tiles = (m - 1) / tile_m + 1;
    const int n_tiles = (n - 1) / tile_n + 1;
    const int m_groups = (m_tiles - 1) / kCtaGroupM + 1;
    const dim3 grid(kCtaGroupM * n_tiles, m_groups);
    const auto launch = [&] {
        nvfp4_gemm_kernel<tile_m, tile_n, tile_k><<<grid, block, 0, bench.stream>>>(
            a_map, b_map, a_scale_map, b_scale_map,
            alpha, static_cast<bf16*>(output.data), m, n, k);
        return cudaGetLastError();
    };

    NVFP4_CUDA_CHECK(cudaMemsetAsync(output.data, 0xff, output_bytes, bench.stream));
    NVFP4_CUDA_CHECK(launch());
    NVFP4_CUDA_CHECK(cudaStreamSynchronize(bench.stream));
    NVFP4_CUDA_CHECK(cudaMemcpy(result.data(), output.data, output_bytes, cudaMemcpyDeviceToHost));
    if (!check_result(result, a, b, m, n, k)) {
        return false;
    }
    if (mode == RunMode::Verify) {
        return true;
    }

    nvfp4_benchmark::warmup(bench.stream, launch);

    if (mode == RunMode::Profile) {
        NVFP4_CUDA_CHECK(cudaProfilerStart());
        const auto launch_status = launch();
        const auto sync_status = cudaStreamSynchronize(bench.stream);
        const auto stop_status = cudaProfilerStop();
        NVFP4_CUDA_CHECK(launch_status);
        NVFP4_CUDA_CHECK(sync_status);
        NVFP4_CUDA_CHECK(stop_status);
        return true;
    }

    nvfp4_benchmark::report(bench, launch, m, n, k);
    return true;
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
        const int dimension_count = argc - first_dimension;
        if (dimension_count != 0 && dimension_count != 3) {
            throw std::invalid_argument(std::string("Usage: ") + argv[0] + " [--benchmark|--profile] [M N K]");
        }
        const int m = dimension_count ? nvfp4_benchmark::parse_dimension(argv[first_dimension]) : 256;
        const int n = dimension_count ? nvfp4_benchmark::parse_dimension(argv[first_dimension + 1]) : 192;
        const int k = dimension_count ? nvfp4_benchmark::parse_dimension(argv[first_dimension + 2]) : 256;
        if (m % 4 != 0 || k % 32 != 0) {
            throw std::invalid_argument("Require M divisible by 4 and K by 32 to match the cuBLASLt baseline");
        }

        int device = 0;
        NVFP4_CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        NVFP4_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        if (properties.major != 12 || properties.minor != 0) {
            throw std::runtime_error("This sm_120a build requires a GPU with compute capability 12.0");
        }
        std::cout << properties.name << " (SM " << properties.major << '.' << properties.minor
                  << ")" << '\n';

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        // Generate both source matrices in conventional row-major order.
        std::vector<__half> a(static_cast<std::size_t>(m) * k);
        std::vector<__half> b(static_cast<std::size_t>(k) * n);
        for (auto& value : a) value = __float2half(distribution(rng));
        for (auto& value : b) value = __float2half(distribution(rng));

        const Nvfp4Operand a_nvfp4 = quantize_along_k(a, m, k, k, 1);
        const Nvfp4Operand b_nvfp4 = quantize_along_k(b, n, k, 1, n);
        std::cout << "A[" << m << ',' << k << "] @ B[" << k << ',' << n << "] -> D["
                  << m << ',' << n << "] (row-major BF16)\n";
        return run_gemm(a_nvfp4, b_nvfp4, m, n, k, mode) ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
