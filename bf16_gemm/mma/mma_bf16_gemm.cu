#include <ATen/MemoryOverlap.h>
#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <utility>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <cuda_bf16.h>
#include <cuda.h>

#define WARP_SIZE 32

namespace {

constexpr int V0_BLOCK_M = 128;
constexpr int V0_BLOCK_N = 128;
constexpr int V0_BLOCK_K = 16;
constexpr int V0_THREADS = 256;

constexpr int V1_BLOCK_M = 128;
constexpr int V1_BLOCK_N = 128;
constexpr int V1_BLOCK_K = 16;
constexpr int V1_THREADS = 256;

constexpr int V2_BLOCK_M = 128;
constexpr int V2_BLOCK_N = 128;
constexpr int V2_BLOCK_K = 64;
constexpr int V2_THREADS = 256;

constexpr int V3_BLOCK_M = 128;
constexpr int V3_BLOCK_N = 128;
constexpr int V3_BLOCK_K = 64;
constexpr int V3_THREADS = 256;
constexpr std::size_t V3_DYNAMIC_SHARED_BYTES =
    2 * (V3_BLOCK_M + V3_BLOCK_N) * V3_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V4_BLOCK_M = 128;
constexpr int V4_BLOCK_N = 64;
constexpr int V4_BLOCK_K = 64;
constexpr int V4_THREADS = 128;
constexpr std::size_t V4_DYNAMIC_SHARED_BYTES =
    2 * (V4_BLOCK_M + V4_BLOCK_N) * V4_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V5_BLOCK_M = 128;
constexpr int V5_BLOCK_N = 64;
constexpr int V5_BLOCK_K = 64;
constexpr int V5_THREADS = 128;
constexpr std::size_t V5_DYNAMIC_SHARED_BYTES =
    2 * (V5_BLOCK_M + V5_BLOCK_N) * V5_BLOCK_K * sizeof(__nv_bfloat16);
constexpr std::size_t V5_GROUP_M = 4;
constexpr std::size_t V5_GROUP_N = 8;

constexpr int V6_BLOCK_M = 128;
constexpr int V6_BLOCK_N = 64;
constexpr int V6_BLOCK_K = 64;
constexpr int V6_THREADS = 128;
constexpr std::size_t V6_DYNAMIC_SHARED_BYTES =
    2 * (V6_BLOCK_M + V6_BLOCK_N) * V6_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V6_5_BLOCK_M = 128;
constexpr int V6_5_BLOCK_N = 64;
constexpr int V6_5_BLOCK_K = 64;
constexpr int V6_5_THREADS = 128;
constexpr std::size_t V6_5_DYNAMIC_SHARED_BYTES =
    2 * (V6_5_BLOCK_M + V6_5_BLOCK_N) * V6_5_BLOCK_K * sizeof(__nv_bfloat16);
constexpr int V6_6_BLOCK_M = 128;
constexpr int V6_6_BLOCK_N = 64;
constexpr int V6_6_BLOCK_K = 64;
constexpr int V6_6_THREADS = 128;
constexpr std::size_t V6_6_DYNAMIC_SHARED_BYTES =
    2 * (V6_6_BLOCK_M + V6_6_BLOCK_N) * V6_6_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V7_BLOCK_M = 128;
constexpr int V7_BLOCK_N = 64;
constexpr int V7_BLOCK_K = 64;
constexpr int V7_THREADS = 128;
constexpr std::size_t V7_DYNAMIC_SHARED_BYTES =
    2 * (V7_BLOCK_M + V7_BLOCK_N) * V7_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V8_BLOCK_M = 128;
constexpr int V8_BLOCK_N = 64;
constexpr int V8_BLOCK_K = 64;
constexpr int V8_THREADS = 128;
constexpr std::size_t V8_DYNAMIC_SHARED_BYTES =
    2 * (V8_BLOCK_M + V8_BLOCK_N) * V8_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V9_BLOCK_M = 64;
constexpr int V9_BLOCK_N = 128;
constexpr int V9_BLOCK_K = 64;
constexpr int V9_THREADS = 128;
constexpr int V9_B_PANEL_N = 64;
constexpr std::size_t V9_DYNAMIC_SHARED_BYTES =
    2 * (V9_BLOCK_M + V9_BLOCK_N) * V9_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V10_BLOCK_M = 64;
constexpr int V10_BLOCK_N = 128;
constexpr int V10_BLOCK_K = 64;
constexpr int V10_THREADS = 128;
constexpr int V10_B_PANEL_N = 64;
constexpr std::size_t V10_N_STRIPE = 8;
constexpr std::size_t V10_DYNAMIC_SHARED_BYTES =
    2 * (V10_BLOCK_M + V10_BLOCK_N) * V10_BLOCK_K * sizeof(__nv_bfloat16);

constexpr int V10_5_BLOCK_M = 64;
constexpr int V10_5_BLOCK_N = 128;
constexpr int V10_5_BLOCK_K = 64;
constexpr int V10_5_THREADS = 128;
constexpr int V10_5_B_PANEL_N = 64;
constexpr std::size_t V10_5_N_STRIPE = 8;
constexpr std::size_t V10_5_DYNAMIC_SHARED_BYTES =
    2 * (V10_5_BLOCK_M + V10_5_BLOCK_N) * V10_5_BLOCK_K * sizeof(__nv_bfloat16);


CUtensorMap make_tensor_map(const at::BFloat16* data, cuuint64_t cols, cuuint64_t rows, 
                            cuuint32_t tile_cols, cuuint32_t tile_rows)
{
    const cuuint64_t global_dims[] = {cols, rows};
    const cuuint64_t global_strides[] = {cols * sizeof(at::BFloat16)};
    const cuuint32_t box_dims[] = {tile_cols, tile_rows};
    const cuuint32_t element_strides[] = {1, 1};

    CUtensorMap tensor_map{};

    const CUresult status = cuTensorMapEncodeTiled(
        &tensor_map,                                // tensorMap(*)
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,           // tensorDataType
        2,                                          // tensorRank
        const_cast<at::BFloat16*>(data),            // globalAddress(void*)
        &global_dims[0],                            // globalDim(*)
        &global_strides[0],                         // globalStrides(*)
        &box_dims[0],                               // boxDim(*)
        &element_strides[0],                        // elementStrides(*)
        CU_TENSOR_MAP_INTERLEAVE_NONE,              // interleave
        CU_TENSOR_MAP_SWIZZLE_NONE,                 // swizzle
        CU_TENSOR_MAP_L2_PROMOTION_NONE,            // l2Promotion
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE           // oobFill
    );

    if (status != CUDA_SUCCESS)
    {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(std::string("cuTensorMapEncodeTiled: ") +
                                 (message ? message : "unknown CUDA driver error"));
    }

    return tensor_map;
}

CUtensorMap make_tensor_map_swizzle_128B(const at::BFloat16* data, cuuint64_t cols, cuuint64_t rows,
                                       cuuint32_t tile_cols, cuuint32_t tile_rows)
{
    const cuuint64_t global_dims[] = {cols, rows};
    const cuuint64_t global_strides[] = {cols * sizeof(at::BFloat16)};
    const cuuint32_t box_dims[] = {tile_cols, tile_rows};
    const cuuint32_t element_strides[] = {1, 1};

    CUtensorMap tensor_map{};

    const CUresult status = cuTensorMapEncodeTiled(
        &tensor_map,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        const_cast<at::BFloat16*>(data),
        global_dims,
        global_strides,
        box_dims,
        element_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    if (status != CUDA_SUCCESS)
    {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(std::string("cuTensorMapEncodeTiled: ") +
                                 (message ? message : "unknown CUDA driver error"));
    }

    return tensor_map;
}

void bf16_gemm_kernel_cublas(const at::BFloat16* A, const at::BFloat16* B,
                             at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K) {
    const auto handle = at::cuda::getCurrentCUDABlasHandle();
    const at::cuda::blas::PointerModeGuard pointer_mode(handle, CUBLAS_POINTER_MODE_HOST);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    const auto blas_m = static_cast<std::int64_t>(M);
    const auto blas_n = static_cast<std::int64_t>(N);
    const auto blas_k = static_cast<std::int64_t>(K);

    // The row-major buffers represent C^T = B^T A^T in cuBLAS column-major order.
    TORCH_CUDABLAS_CHECK(cublasGemmEx_64(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, blas_n, blas_m, blas_k, &alpha,
        B, CUDA_R_16BF, blas_n, A, CUDA_R_16BF, blas_k, &beta,
        C, CUDA_R_16BF, blas_n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

template<const int BM = V0_BLOCK_M, const int BN = V0_BLOCK_N, const int BK = V0_BLOCK_K>
__global__ void __launch_bounds__(V0_THREADS)
    bf16_gemm_kernel_v0(const at::BFloat16* A, const at::BFloat16* B,
                                    at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
    // block contains 256 threads
    const int bx  = blockIdx.x;
    const int by  = blockIdx.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int bm = bx;
    const int bn = by;
    const int warp_id = tid / WARP_SIZE;    // 0 ~ 7
    const int lane_id = tid % WARP_SIZE;    // 0 ~ 31
    const int warp_m = warp_id / 4;         // 0 ~ 1
    const int warp_n = warp_id % 4;         // 0 ~ 3
    const std::size_t GLOBAL_NUM_K_TILES = K / BK;

    __shared__ __align__(16) __nv_bfloat16 a_smem[BM][BK];
    __shared__ __align__(16) __nv_bfloat16 b_smem[BK][BN];

    const std::size_t a_global_start_m = static_cast<std::size_t>(bm) * BM;
    const std::size_t b_global_start_n = static_cast<std::size_t>(bn) * BN;

    // all threads collaborate to move data from global memory to shared memory
    const int a_smem_m = tid / 2;
    const int a_smem_k = (tid % 2) * 8;

    const int b_smem_k = tid / 16;
    const int b_smem_n = (tid % 16) * 8;

    const std::size_t a_global_m = a_global_start_m + a_smem_m;
    const std::size_t b_global_n = b_global_start_n + b_smem_n;

    std::uint32_t a_reg[4][4] = {};
    std::uint32_t b_reg[4][2] = {};

    float c_reg[4][4][4] = {};

    for (std::size_t k_start = 0; k_start < GLOBAL_NUM_K_TILES; ++k_start)
    {
        const std::size_t a_global_k = k_start * BK + a_smem_k;
        const std::size_t b_global_k = k_start * BK + b_smem_k;
        const std::size_t a_global_addr = a_global_m * K + a_global_k;
        const std::size_t b_global_addr = b_global_k * N + b_global_n;

        std::uint32_t a_smem_load_ptr = __cvta_generic_to_shared(&a_smem[a_smem_m][a_smem_k]);
        std::uint32_t b_smem_load_ptr = __cvta_generic_to_shared(&b_smem[b_smem_k][b_smem_n]);

        asm volatile(
            "cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(a_smem_load_ptr), "l"(&A[a_global_addr]), "n"(16)
        );

        asm volatile(
            "cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(b_smem_load_ptr), "l"(&B[b_global_addr]), "n"(16)
        );

        asm volatile("cp.async.wait_all;\n" ::: "memory");
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
            int a_smem_lane_k = (lane_id / 16) * 8;

            std::uint32_t a_smem_lane_ptr = __cvta_generic_to_shared(&a_smem[a_smem_lane_m][a_smem_lane_k]);

            asm volatile(
                "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                : "r"(a_smem_lane_ptr)
                : "memory"
            );
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int b_smem_lane_k = lane_id % 16;
            int b_smem_lane_n = warp_n * 32 + j * 8 + 0;

            std::uint32_t b_smem_lane_ptr = __cvta_generic_to_shared(&b_smem[b_smem_lane_k][b_smem_lane_n]);

            asm volatile(
                "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                : "r"(b_smem_lane_ptr)
                : "memory"
            );
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                auto& acc = c_reg[i][j];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                      "r"(b_reg[j][0]), "r"(b_reg[j][1])
                );
            }
        }
        __syncthreads();
    }

    // store c_reg back to global memory
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_start_m + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_start_n + warp_n * 32 + j * 8 + (lane_id % 4) * 2;

            const std::size_t c_global_addr_1 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr_2 = (c_global_m + 8) * N + c_global_n;

            reinterpret_cast<__nv_bfloat162 *>(&C[c_global_addr_1])[0] = __floats2bfloat162_rn(c_reg[i][j][0], c_reg[i][j][1]);
            reinterpret_cast<__nv_bfloat162 *>(&C[c_global_addr_2])[0] = __floats2bfloat162_rn(c_reg[i][j][2], c_reg[i][j][3]);
        }
    }
}

template<const int BM = V1_BLOCK_M, const int BN = V1_BLOCK_N, const int BK = V1_BLOCK_K>
__global__ void __launch_bounds__(V1_THREADS)
    bf16_gemm_kernel_v1(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bm = bx;
    const int bn = by;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m  = warp_id / 4;
    const int warp_n  = warp_id % 4;
    const std::size_t num_k_tiles = K / BK;

    __shared__ __align__(128) __nv_bfloat16 a_smem[BM][BK];
    __shared__ __align__(128) __nv_bfloat16 b_smem[BK][BN];
    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ BlockBarrier tma_ready;
    #pragma nv_diagnostic pop

    constexpr std::size_t tile_bytes = sizeof(a_smem) + sizeof(b_smem);

    const std::size_t a_global_m_start = static_cast<std::size_t>(bx) * BM;
    const std::size_t b_global_n_start = static_cast<std::size_t>(by) * BN;

    const auto a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(a_smem));
    const auto b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(b_smem));
    const auto barrier_addr = static_cast<std::uint32_t>(
        __cvta_generic_to_shared(cuda::device::barrier_native_handle(tma_ready)));

    std::uint32_t a_reg[4][4] = {};
    std::uint32_t b_reg[4][2] = {};
    float c_reg[4][4][4] = {};

    if (tid == 0)
    {
        init(&tma_ready, blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    for (std::size_t k_tile_idx = 0; k_tile_idx < num_k_tiles; ++k_tile_idx)
    {
        BlockBarrier::arrival_token token;
        if (tid == 0)
        {
            const auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);
            const auto m0 = static_cast<std::int32_t>(a_global_m_start);
            const auto n0 = static_cast<std::int32_t>(b_global_n_start);

            // TMA coordinates follow the tensor maps: column first, then row.
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            // Register both copies and this thread's one arrival.
            token = cuda::device::barrier_arrive_tx(tma_ready, 1, tile_bytes);
        }
        else
        {
            token = tma_ready.arrive();
        }
        tma_ready.wait(std::move(token));

        // load a_smem to lane registers
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
            int a_smem_lane_k = (lane_id / 16) * 8;

            std::uint32_t a_smem_lane_ptr = __cvta_generic_to_shared(&a_smem[a_smem_lane_m][a_smem_lane_k]);

            asm volatile(
                "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                : "r"(a_smem_lane_ptr)
                : "memory"
            );
        }

        // load b_smem to lane registers
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int b_smem_lane_k = lane_id % 16;
            int b_smem_lane_n = warp_n * 32 + j * 8 + 0;

            std::uint32_t b_smem_lane_ptr = __cvta_generic_to_shared(&b_smem[b_smem_lane_k][b_smem_lane_n]);

            asm volatile(
                "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                : "r"(b_smem_lane_ptr)
                : "memory"
            );
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                auto& acc= c_reg[i][j]; 
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                      "r"(b_reg[j][0]), "r"(b_reg[j][1])
                );
            }
        }

        // Wait for the block to finish reading before the next TMA load.
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_m_start + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_n_start + warp_n * 32 + j * 8 + (lane_id % 4) * 2;

            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(c_reg[i][j][0], c_reg[i][j][1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(c_reg[i][j][2], c_reg[i][j][3]);
        }
    }
#endif
}


template<const int BM = V2_BLOCK_M, const int BN = V2_BLOCK_N, const int BK = V2_BLOCK_K>
__global__ void __launch_bounds__(V2_THREADS)
    bf16_gemm_kernel_v2(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bm = bx;
    const int bn = by;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 4;
    const int warp_n = warp_id % 4;
    const std::size_t NUM_K_TILES = K / BK;
    const std::size_t NUM_BK_TILES = BK / 16; // m16n8k16 -> k 16

    __shared__ __align__(128) __nv_bfloat16 a_smem[BM][BK];
    __shared__ __align__(128) __nv_bfloat16 b_smem[BK][BN];
    
    constexpr std::size_t tile_bytes = sizeof(a_smem) + sizeof(b_smem);

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready;
    #pragma nv_diagnostic pop

    const std::size_t a_global_start_m = static_cast<std::size_t>(bm) * BM;
    const std::size_t b_global_start_n = static_cast<std::size_t>(bn) * BN;

    const auto a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(a_smem));
    const auto b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(b_smem));
    const auto barrier_addr = static_cast<std::uint32_t>(
        __cvta_generic_to_shared(cuda::device::barrier_native_handle(tma_ready)));

    std::uint32_t a_reg[4][4] = {};
    std::uint32_t b_reg[4][2] = {};
    float c_reg[4][4][4] = {};
    
    if (tid == 0)
    {
        init(&tma_ready, blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    for (int k_start = 0; k_start < NUM_K_TILES; ++k_start)
    {
        BlockBarrier::arrival_token token;

        if (tid == 0)
        {
            const auto m0 = static_cast<std::int32_t>(a_global_start_m);
            const auto n0 = static_cast<std::int32_t>(b_global_start_n);
            const auto k0 = static_cast<std::int32_t>(BK) * k_start;

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            token = cuda::device::barrier_arrive_tx(tma_ready, 1, tile_bytes);
        }
        else
        {
            token = tma_ready.arrive();
        }
        tma_ready.wait(std::move(token));
    
        #pragma unroll
        for (int bk_tile = 0; bk_tile < NUM_BK_TILES; ++bk_tile)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                int a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16; 
                int a_smem_lane_k = 16 * bk_tile + (lane_id / 16) * 8;

                std::uint32_t a_smem_lane_ptr = __cvta_generic_to_shared(&a_smem[a_smem_lane_m][a_smem_lane_k]);

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );

            }

            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int b_smem_lane_k = 16 * bk_tile + lane_id % 16;
                int b_smem_lane_n = warp_n * 32 + j * 8 + 0;

                std::uint32_t b_smem_lane_ptr = __cvta_generic_to_shared(&b_smem[b_smem_lane_k][b_smem_lane_n]);

                asm volatile(
                    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                        "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
            // __syncthreads();
        }
        __syncthreads();
    }
    
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_start_m + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_start_n + warp_n * 32 + j * 8  + (lane_id % 4) * 2;

            const auto c_global_addr0 = c_global_m * N + c_global_n;
            const auto c_global_addr1 = (c_global_m + 8) * N + c_global_n;

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(c_reg[i][j][0], c_reg[i][j][1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(c_reg[i][j][2], c_reg[i][j][3]);
        }
    }
#endif
}

template<const int BM = V3_BLOCK_M, const int BN = V3_BLOCK_N, const int BK = V3_BLOCK_K>
__global__ void __launch_bounds__(V3_THREADS)
    bf16_gemm_kernel_v3(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bm = bx;
    const int bn = by;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 4;
    const int warp_n = warp_id % 4;
    const std::size_t num_k_tiles = K / BK;
    constexpr int num_bk_tiles = BK / 16;
    if (num_k_tiles == 0) {
        return;
    }

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(128) unsigned char smem[];
    auto* a_smem = reinterpret_cast<ATile*>(smem);
    auto* b_smem = reinterpret_cast<BTile*>(smem + 2 * sizeof(ATile));

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    const std::size_t a_global_start_m = static_cast<std::size_t>(bm) * BM;
    const std::size_t b_global_start_n = static_cast<std::size_t>(bn) * BN;
    constexpr std::size_t tile_bytes = sizeof(ATile) + sizeof(BTile);

    std::uint32_t a_reg[4][4] = {};
    std::uint32_t b_reg[4][2] = {};
    float c_reg[4][4][4] = {};

    const auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            const auto a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            const auto b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            const auto barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));
            const auto m0 = static_cast<std::int32_t>(a_global_start_m);
            const auto n0 = static_cast<std::int32_t>(b_global_start_n);
            const auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    int curr_stage = 0;
    auto token = load_tile(curr_stage, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < num_k_tiles; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        const int next_stage = curr_stage ^ 1;
        if (k_tile_idx + 1 < num_k_tiles) {
            token = load_tile(next_stage, k_tile_idx + 1);
        }

        // Read a_smem[curr_stage] and b_smem[curr_stage] for this tile.
        #pragma unroll
        for (int bk_tile = 0; bk_tile < num_bk_tiles; ++bk_tile)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const auto a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
                const auto a_smem_lane_k = bk_tile * 16 + (lane_id / 16) * 8;

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const auto b_smem_lane_k = bk_tile * 16 + lane_id % 16;
                const auto b_smem_lane_n = warp_n * 32 + j * 8;

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n]));

                asm volatile(
                    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        // All warps must finish reading before this stage can be reused.
        __syncthreads();
        curr_stage = next_stage;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_start_m + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_start_n + warp_n * 32 + j * 8 + (lane_id % 4) * 2;
            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;
            const auto& acc = c_reg[i][j];

            *reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0]) = __floats2bfloat162_rn(acc[0], acc[1]);
            *reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1]) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
#endif
}

template<int BM = V4_BLOCK_M, int BN = V4_BLOCK_N, int BK = V4_BLOCK_K>
__global__ void __launch_bounds__(V4_THREADS)
    bf16_gemm_kernel_v4(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    const std::size_t bm = blockIdx.x;
    const std::size_t bn = blockIdx.y;

    static_assert(BM == 128 && BN == 64 && BK == 64,
                  "The swizzled kernel uses a 128x64x64 tile with 128-byte rows");
    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[4][4];
    std::uint32_t b_reg[4][2];
    float c_reg[4][4][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const auto a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = warp_n * 32 + j * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_m_start + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_n_start + warp_n * 32 + j * 8 + (lane_id % 4) * 2;
            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;
            const auto& acc = c_reg[i][j];

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(acc[0], acc[1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
#endif
}

__global__ void __launch_bounds__(V5_THREADS)
    bf16_gemm_kernel_v5(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V5_BLOCK_M;
    constexpr int BN = V5_BLOCK_N;
    constexpr int BK = V5_BLOCK_K;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    const auto groups_n = (tiles_n + V5_GROUP_N - 1) / V5_GROUP_N;
    const auto group_m = blockIdx.y / groups_n;
    const auto group_n = blockIdx.y % groups_n;

    // Consecutive blocks within a group visit M tiles first and share the same B tile.
    const auto bm = group_m * V5_GROUP_M + blockIdx.x % V5_GROUP_M;
    const auto bn = group_n * V5_GROUP_N + blockIdx.x / V5_GROUP_M;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[4][4];
    std::uint32_t b_reg[4][2];
    float c_reg[4][4][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const auto a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = warp_n * 32 + j * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_m_start + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_n_start + warp_n * 32 + j * 8 + (lane_id % 4) * 2;
            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;
            const auto& acc = c_reg[i][j];

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(acc[0], acc[1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
#endif
}

template<std::size_t GroupM, std::size_t GroupN>
__global__ void __launch_bounds__(V6_THREADS)
    bf16_gemm_kernel_v6(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V6_BLOCK_M;
    constexpr int BN = V6_BLOCK_N;
    constexpr int BK = V6_BLOCK_K;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    const auto groups_n = (tiles_n + GroupN - 1) / GroupN;
    const auto group_m = blockIdx.y / groups_n;
    const auto group_n = blockIdx.y % groups_n;

    // Consecutive blocks within a group visit M tiles first and share the same B tile.
    const auto bm = group_m * GroupM + blockIdx.x % GroupM;
    const auto bn = group_n * GroupN + blockIdx.x / GroupM;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[4][4];
    std::uint32_t b_reg[4][2];
    float c_reg[4][4][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const auto a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = warp_n * 32 + j * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_m_start + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_n_start + warp_n * 32 + j * 8 + (lane_id % 4) * 2;
            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;
            const auto& acc = c_reg[i][j];

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(acc[0], acc[1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
#endif
}

template<std::size_t GroupM, std::size_t GroupN>
__global__ void __launch_bounds__(V6_5_THREADS)
    bf16_gemm_kernel_v6_5(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V6_5_BLOCK_M;
    constexpr int BN = V6_5_BLOCK_N;
    constexpr int BK = V6_5_BLOCK_K;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    const auto groups_n = (tiles_n + GroupN - 1) / GroupN;
    const auto group_m = blockIdx.y / groups_n;
    const auto group_n = blockIdx.y % groups_n;

    // Consecutive blocks within a group visit M tiles first and share the same B tile.
    const auto bm = group_m * GroupM + blockIdx.x % GroupM;
    const auto bn = group_n * GroupN + blockIdx.x / GroupM;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[4][4];
    std::uint32_t b_reg[4][2];
    float c_reg[4][4][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const auto a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = warp_n * 32 + j * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; j += 2)
        {
            const auto& acc0 = c_reg[i][j];
            const auto& acc1 = c_reg[i][j + 1];

            const int c_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
            const int c_smem_lane_n_logic = warp_n * 32 + j * 8 + (lane_id / 16) * 8;
            const int c_smem_lane_n_physical = c_smem_lane_n_logic ^ ((c_smem_lane_m & 7) * 8);

            const std::uint32_t c_smem_lane_ptr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&a_smem[0][c_smem_lane_m][c_smem_lane_n_physical])
            );

            std::uint32_t packed0, packed1, packed2, packed3;
            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed0) : "f"(acc0[0]), "f"(acc0[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed1) : "f"(acc0[2]), "f"(acc0[3])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed2) : "f"(acc1[0]), "f"(acc1[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed3) : "f"(acc1[2]), "f"(acc1[3])
            );

            asm volatile(
                "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :
                : "r"(c_smem_lane_ptr), "r"(packed0), "r"(packed1), "r"(packed2), "r"(packed3)
                : "memory"
            );
        }
    }


    __syncthreads();

    constexpr int STORE_ELEMENTS = 16 / sizeof(__nv_bfloat16);
    constexpr int CHUNKS_PER_ROW = BN / STORE_ELEMENTS;
    const int c_smem_n = (tid % CHUNKS_PER_ROW) * STORE_ELEMENTS;

    // Each lane owns one 16-byte segment of an output row.
    #pragma unroll
    for (int c_smem_m = tid / CHUNKS_PER_ROW; c_smem_m < BM;
         c_smem_m += V6_5_THREADS / CHUNKS_PER_ROW)
    {
        const int c_smem_n_physical = c_smem_n ^ ((c_smem_m & 7) * 8);
        const auto c_smem_ptr = static_cast<std::uint32_t>(
            __cvta_generic_to_shared(&a_smem[0][c_smem_m][c_smem_n_physical]));
        auto* c_global_ptr = &C[(a_global_m_start + c_smem_m) * N + b_global_n_start + c_smem_n];
        std::uint32_t packed0, packed1, packed2, packed3;

        asm volatile(
            "ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(packed0), "=r"(packed1), "=r"(packed2), "=r"(packed3)
            : "r"(c_smem_ptr)
            : "memory"
        );
        asm volatile(
            "st.global.v4.b32 [%0], {%1, %2, %3, %4};\n"
            :
            : "l"(c_global_ptr), "r"(packed0), "r"(packed1), "r"(packed2), "r"(packed3)
            : "memory"
        );
    }
#endif
}

template<std::size_t GroupM, std::size_t GroupN>
__global__ void __launch_bounds__(V6_6_THREADS)
    bf16_gemm_kernel_v6_6(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V6_6_BLOCK_M;
    constexpr int BN = V6_6_BLOCK_N;
    constexpr int BK = V6_6_BLOCK_K;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    const auto groups_n = (tiles_n + GroupN - 1) / GroupN;
    const auto group_m = blockIdx.y / groups_n;
    const auto group_n = blockIdx.y % groups_n;

    // Consecutive blocks within a group visit M tiles first and share the same B tile.
    const auto bm = group_m * GroupM + blockIdx.x % GroupM;
    const auto bn = group_n * GroupN + blockIdx.x / GroupM;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    constexpr int A_FRAGMENTS = 4;
    std::uint32_t a_reg[2][4];
    std::uint32_t b_reg[4][2];
    float c_reg[4][4][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    const int a_smem_lane_m = warp_m * 64 + lane_id % 16;
    const int a_smem_lane_k0 = ((lane_id / 16) * 8) ^ ((a_smem_lane_m & 7) * 8);
    const auto a_smem_lane_base = static_cast<std::uint32_t>(
        __cvta_generic_to_shared(&a_smem[0][a_smem_lane_m][a_smem_lane_k0]));

    auto load_a_fragment = [&](int stage, int bk_tile_idx, int i, std::uint32_t (&fragment)[4]) {
        const auto stage_row_base = a_smem_lane_base + static_cast<std::uint32_t>(
            stage * sizeof(ATile) + i * 16 * BK * sizeof(__nv_bfloat16));
        // Stage and row offsets are multiples of 128 bytes. The k16 step only flips column bits.
        const std::uint32_t a_smem_lane_ptr = stage_row_base ^ (bk_tile_idx * 16 * sizeof(__nv_bfloat16));

        asm volatile(
            "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
            : "r"(a_smem_lane_ptr)
            : "memory"
        );
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        load_a_fragment(curr_stage, 0, 0, a_reg[0]);

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = warp_n * 32 + j * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < A_FRAGMENTS; ++i)
            {
                const auto& a_fragment = a_reg[i & 1];
                // Prefetch one A fragment between the two pairs of MMA instructions.
                const int next_a = bk_tile_idx * A_FRAGMENTS + i + 1;

                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    if (j == 2 && next_a < NUM_BK_TILES * A_FRAGMENTS)
                    {
                        load_a_fragment(curr_stage, next_a / A_FRAGMENTS, next_a % A_FRAGMENTS,
                                        a_reg[(i + 1) & 1]);
                    }

                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_fragment[0]), "r"(a_fragment[1]), "r"(a_fragment[2]), "r"(a_fragment[3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; j += 2)
        {
            const auto& acc0 = c_reg[i][j];
            const auto& acc1 = c_reg[i][j + 1];

            const int c_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
            const int c_smem_lane_n_logic = warp_n * 32 + j * 8 + (lane_id / 16) * 8;
            const int c_smem_lane_n_physical = c_smem_lane_n_logic ^ ((c_smem_lane_m & 7) * 8);

            const std::uint32_t c_smem_lane_ptr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&a_smem[0][c_smem_lane_m][c_smem_lane_n_physical])
            );

            std::uint32_t packed0, packed1, packed2, packed3;
            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed0) : "f"(acc0[0]), "f"(acc0[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed1) : "f"(acc0[2]), "f"(acc0[3])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed2) : "f"(acc1[0]), "f"(acc1[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed3) : "f"(acc1[2]), "f"(acc1[3])
            );

            asm volatile(
                "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :
                : "r"(c_smem_lane_ptr), "r"(packed0), "r"(packed1), "r"(packed2), "r"(packed3)
                : "memory"
            );
        }
    }


    __syncthreads();

    constexpr int STORE_ELEMENTS = 16 / sizeof(__nv_bfloat16);
    constexpr int CHUNKS_PER_ROW = BN / STORE_ELEMENTS;
    const int c_smem_n = (tid % CHUNKS_PER_ROW) * STORE_ELEMENTS;

    // Each lane owns one 16-byte segment of an output row.
    #pragma unroll
    for (int c_smem_m = tid / CHUNKS_PER_ROW; c_smem_m < BM;
         c_smem_m += V6_6_THREADS / CHUNKS_PER_ROW)
    {
        const int c_smem_n_physical = c_smem_n ^ ((c_smem_m & 7) * 8);
        const auto c_smem_ptr = static_cast<std::uint32_t>(
            __cvta_generic_to_shared(&a_smem[0][c_smem_m][c_smem_n_physical]));
        auto* c_global_ptr = &C[(a_global_m_start + c_smem_m) * N + b_global_n_start + c_smem_n];
        std::uint32_t packed0, packed1, packed2, packed3;

        asm volatile(
            "ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(packed0), "=r"(packed1), "=r"(packed2), "=r"(packed3)
            : "r"(c_smem_ptr)
            : "memory"
        );
        asm volatile(
            "st.global.v4.b32 [%0], {%1, %2, %3, %4};\n"
            :
            : "l"(c_global_ptr), "r"(packed0), "r"(packed1), "r"(packed2), "r"(packed3)
            : "memory"
        );
    }
#endif
}

template<std::size_t GroupM, std::size_t GroupN>
__global__ void __launch_bounds__(V7_THREADS)
    bf16_gemm_kernel_v7(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V7_BLOCK_M;
    constexpr int BN = V7_BLOCK_N;
    constexpr int BK = V7_BLOCK_K;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    const auto groups_n = (tiles_n + GroupN - 1) / GroupN;
    const auto group_m = blockIdx.y / groups_n;
    const auto group_n = blockIdx.y % groups_n;

    // Consecutive blocks within a group visit M tiles first and share the same B tile.
    const auto bm = group_m * GroupM + blockIdx.x % GroupM;
    const auto bn = group_n * GroupN + blockIdx.x / GroupM;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[4][4];
    std::uint32_t b_reg[4][2];
    float c_reg[4][4][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const auto a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < 4; j += 2)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = warp_n * 32 + j * 8 + (lane_id / 16) * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1]), "=r"(b_reg[j+1][0]), "=r"(b_reg[j+1][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::size_t c_global_m = a_global_m_start + warp_m * 64 + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_n_start + warp_n * 32 + j * 8 + (lane_id % 4) * 2;
            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;
            const auto& acc = c_reg[i][j];

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(acc[0], acc[1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
#endif
}

template<std::size_t GroupM, std::size_t GroupN>
__global__ void __launch_bounds__(V8_THREADS)
    bf16_gemm_kernel_v8(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        const __grid_constant__ CUtensorMap c_map,
                        std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V8_BLOCK_M;
    constexpr int BN = V8_BLOCK_N;
    constexpr int BK = V8_BLOCK_K;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    const auto groups_n = (tiles_n + GroupN - 1) / GroupN;
    const auto group_m = blockIdx.y / groups_n;
    const auto group_n = blockIdx.y % groups_n;

    // Consecutive blocks within a group visit M tiles first and share the same B tile.
    const auto bm = group_m * GroupM + blockIdx.x % GroupM;
    const auto bn = group_n * GroupN + blockIdx.x / GroupM;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BK][BN];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[4][4];
    std::uint32_t b_reg[4][2];
    float c_reg[4][4][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const auto a_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < 4; j += 2)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = warp_n * 32 + j * 8 + (lane_id / 16) * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1]), "=r"(b_reg[j+1][0]), "=r"(b_reg[j+1][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 4; j+=2)
        {
            const auto& acc0 = c_reg[i][j];
            const auto& acc1 = c_reg[i][j+1];

            const int c_smem_lane_m = warp_m * 64 + i * 16 + lane_id % 16;
            const int c_smem_lane_n_logic = warp_n * 32 + j * 8  + (lane_id / 16) * 8;
            const int c_smem_lane_n_physical = c_smem_lane_n_logic ^ ((c_smem_lane_m & 7) * 8);

            const std::uint32_t c_smem_lane_ptr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&a_smem[0][c_smem_lane_m][c_smem_lane_n_physical])
            );

            std::uint32_t packed0, packed1, packed2, packed3;
            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed0) : "f"(acc0[0]), "f"(acc0[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed1) : "f"(acc0[2]), "f"(acc0[3])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed2) : "f"(acc1[0]), "f"(acc1[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed3) : "f"(acc1[2]), "f"(acc1[3])
            );

            asm volatile(
                "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :
                : "r"(c_smem_lane_ptr), "r"(packed0), "r"(packed1), "r"(packed2), "r"(packed3)
                : "memory"
            );
        }
    }

    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    __syncthreads();

    if (tid == 0)
    {
        const auto m0 = static_cast<std::int32_t>(a_global_m_start);
        const auto n0 = static_cast<std::int32_t>(b_global_n_start);

        const auto c_src = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[0]));
        
        asm volatile(
            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];\n"
            :
            : "l"(&c_map), "r"(n0), "r"(m0), "r"(c_src)
            : "memory"
        );

        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
#endif
}

template<std::size_t GroupM, std::size_t GroupN>
__global__ void __launch_bounds__(V9_THREADS)
    bf16_gemm_kernel_v9(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V9_BLOCK_M;
    constexpr int BN = V9_BLOCK_N;
    constexpr int BK = V9_BLOCK_K;
    constexpr int B_PANEL_N = V9_B_PANEL_N;
    constexpr int WARP_TILE_M = BM / 2;
    constexpr int MMA_TILES_M = WARP_TILE_M / 16;
    constexpr int MMA_TILES_N = B_PANEL_N / 8;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    const auto groups_n = (tiles_n + GroupN - 1) / GroupN;
    const auto group_m = blockIdx.y / groups_n;
    const auto group_n = blockIdx.y % groups_n;

    // Consecutive blocks within a group visit M tiles first and share the same B tile.
    const auto bm = group_m * GroupM + blockIdx.x % GroupM;
    const auto bn = group_n * GroupN + blockIdx.x / GroupM;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BN / B_PANEL_N][BK][B_PANEL_N];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[MMA_TILES_M][4];
    std::uint32_t b_reg[MMA_TILES_N][2];
    float c_reg[MMA_TILES_M][MMA_TILES_N][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage][0]));
            std::uint32_t b_dst1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage][1]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto n1 = static_cast<std::int32_t>(b_global_n_start + B_PANEL_N);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst0), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst1), "l"(&b_map), "r"(n1), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < MMA_TILES_M; ++i)
            {
                const auto a_smem_lane_m = warp_m * WARP_TILE_M + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < MMA_TILES_N; j += 2)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = (j + lane_id / 16) * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][warp_n][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1]),
                      "=r"(b_reg[j + 1][0]), "=r"(b_reg[j + 1][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < MMA_TILES_M; ++i)
            {
                #pragma unroll
                for (int j = 0; j < MMA_TILES_N; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < MMA_TILES_M; ++i)
    {
        #pragma unroll
        for (int j = 0; j < MMA_TILES_N; ++j)
        {
            const std::size_t c_global_m = a_global_m_start + warp_m * WARP_TILE_M + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_n_start + warp_n * B_PANEL_N + j * 8 + (lane_id % 4) * 2;
            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;
            const auto& acc = c_reg[i][j];

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(acc[0], acc[1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
#endif
}

__global__ void __launch_bounds__(V10_THREADS)
    bf16_gemm_kernel_v10(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V10_BLOCK_M;
    constexpr int BN = V10_BLOCK_N;
    constexpr int BK = V10_BLOCK_K;
    constexpr int B_PANEL_N = V10_B_PANEL_N;
    constexpr int WARP_TILE_M = BM / 2;
    constexpr int MMA_TILES_M = WARP_TILE_M / 16;
    constexpr int MMA_TILES_N = B_PANEL_N / 8;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    // Each grid row spans all M tiles across one stripe of N tiles.
    const auto bm = blockIdx.x / V10_N_STRIPE;
    const auto bn = blockIdx.y * V10_N_STRIPE + blockIdx.x % V10_N_STRIPE;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BN / B_PANEL_N][BK][B_PANEL_N];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[MMA_TILES_M][4];
    std::uint32_t b_reg[MMA_TILES_N][2];
    float c_reg[MMA_TILES_M][MMA_TILES_N][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage][0]));
            std::uint32_t b_dst1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage][1]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto n1 = static_cast<std::int32_t>(b_global_n_start + B_PANEL_N);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst0), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst1), "l"(&b_map), "r"(n1), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < MMA_TILES_M; ++i)
            {
                const auto a_smem_lane_m = warp_m * WARP_TILE_M + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < MMA_TILES_N; j += 2)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = (j + lane_id / 16) * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][warp_n][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1]),
                      "=r"(b_reg[j + 1][0]), "=r"(b_reg[j + 1][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < MMA_TILES_M; ++i)
            {
                #pragma unroll
                for (int j = 0; j < MMA_TILES_N; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < MMA_TILES_M; ++i)
    {
        #pragma unroll
        for (int j = 0; j < MMA_TILES_N; ++j)
        {
            const std::size_t c_global_m = a_global_m_start + warp_m * WARP_TILE_M + i * 16 + lane_id / 4;
            const std::size_t c_global_n = b_global_n_start + warp_n * B_PANEL_N + j * 8 + (lane_id % 4) * 2;
            const std::size_t c_global_addr0 = c_global_m * N + c_global_n;
            const std::size_t c_global_addr1 = (c_global_m + 8) * N + c_global_n;
            const auto& acc = c_reg[i][j];

            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr0])) = __floats2bfloat162_rn(acc[0], acc[1]);
            *(reinterpret_cast<__nv_bfloat162*>(&C[c_global_addr1])) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
#endif
}

__global__ void __launch_bounds__(V10_5_THREADS)
    bf16_gemm_kernel_v10_5(const __grid_constant__ CUtensorMap a_map,
                        const __grid_constant__ CUtensorMap b_map,
                        at::BFloat16* C, std::size_t M, std::size_t N, std::size_t K)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    constexpr int BM = V10_5_BLOCK_M;
    constexpr int BN = V10_5_BLOCK_N;
    constexpr int BK = V10_5_BLOCK_K;
    constexpr int B_PANEL_N = V10_5_B_PANEL_N;
    static_assert(BK == B_PANEL_N && BN == 2 * B_PANEL_N);
    constexpr int WARP_TILE_M = BM / 2;
    constexpr int MMA_TILES_M = WARP_TILE_M / 16;
    constexpr int MMA_TILES_N = B_PANEL_N / 8;

    const auto tiles_m = M / BM;
    const auto tiles_n = N / BN;
    // Each grid row spans all M tiles across one stripe of N tiles.
    const auto bm = blockIdx.x / V10_5_N_STRIPE;
    const auto bn = blockIdx.y * V10_5_N_STRIPE + blockIdx.x % V10_5_N_STRIPE;
    if (bm >= tiles_m || bn >= tiles_n) {
        return;
    }

    using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_m = warp_id / 2;
    const int warp_n = warp_id % 2;
    const std::size_t NUM_K_TILES = K / BK;
    const int NUM_BK_TILES = BK / 16;
    if (NUM_K_TILES == 0) {
        return;
    }
    int curr_stage = 0;

    using ATile = __nv_bfloat16[BM][BK];
    using BTile = __nv_bfloat16[BN / B_PANEL_N][BK][B_PANEL_N];
    extern __shared__ __align__(1024) unsigned char swizzled_smem[];
    auto* a_smem = reinterpret_cast<ATile*>(swizzled_smem);
    auto* b_smem = reinterpret_cast<BTile*>(swizzled_smem + 2 * sizeof(ATile));

    const auto tile_bytes = sizeof(a_smem[0]) + sizeof(b_smem[0]);
    const auto a_global_m_start = bm * BM;
    const auto b_global_n_start = bn * BN;

    std::uint32_t a_reg[MMA_TILES_M][4];
    std::uint32_t b_reg[MMA_TILES_N][2];
    float c_reg[MMA_TILES_M][MMA_TILES_N][4] = {};

    #pragma nv_diagnostic push
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ __align__(8) BlockBarrier tma_ready[2];
    #pragma nv_diagnostic pop

    auto load_tile = [&](int stage, std::size_t k_tile_idx) {
        auto& ready = tma_ready[stage];
        if (tid == 0)
        {
            std::uint32_t a_dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(&a_smem[stage]));
            std::uint32_t b_dst0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage][0]));
            std::uint32_t b_dst1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(&b_smem[stage][1]));
            std::uint32_t barrier_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(cuda::device::barrier_native_handle(ready)));

            auto m0 = static_cast<std::int32_t>(a_global_m_start);
            auto n0 = static_cast<std::int32_t>(b_global_n_start);
            auto n1 = static_cast<std::int32_t>(b_global_n_start + B_PANEL_N);
            auto k0 = static_cast<std::int32_t>(k_tile_idx * BK);

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(a_dst), "l"(&a_map), "r"(k0), "r"(m0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst0), "l"(&b_map), "r"(n0), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile."
                "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(b_dst1), "l"(&b_map), "r"(n1), "r"(k0), "r"(barrier_addr)
                : "memory"
            );

            return cuda::device::barrier_arrive_tx(ready, 1, tile_bytes);
        }
        return ready.arrive();
    };

    if (tid == 0)
    {
        init(&tma_ready[0], blockDim.x * blockDim.y);
        init(&tma_ready[1], blockDim.x * blockDim.y);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    auto token = load_tile(0, 0);

    for (std::size_t k_tile_idx = 0; k_tile_idx < NUM_K_TILES; ++k_tile_idx)
    {
        tma_ready[curr_stage].wait(std::move(token));
        if (k_tile_idx + 1 < NUM_K_TILES)
        {
            token = load_tile(curr_stage ^ 1, k_tile_idx + 1);
        }

        #pragma unroll
        for (int bk_tile_idx = 0; bk_tile_idx < NUM_BK_TILES; ++bk_tile_idx)
        {
            #pragma unroll
            for (int i = 0; i < MMA_TILES_M; ++i)
            {
                const auto a_smem_lane_m = warp_m * WARP_TILE_M + i * 16 + lane_id % 16;
                const auto a_smem_lane_k_logic = bk_tile_idx * 16 + (lane_id / 16) * 8;
                // XOR the 16-byte chunk index with the tile-local row modulo 8.
                const auto a_smem_lane_k_physical = a_smem_lane_k_logic ^ ((a_smem_lane_m & 7) * 8);

                const auto a_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&a_smem[curr_stage][a_smem_lane_m][a_smem_lane_k_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_reg[i][0]), "=r"(a_reg[i][1]), "=r"(a_reg[i][2]), "=r"(a_reg[i][3])
                    : "r"(a_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int j = 0; j < MMA_TILES_N; j += 2)
            {
                const auto b_smem_lane_k = bk_tile_idx * 16 + lane_id % 16;
                const auto b_smem_lane_n_logic = (j + lane_id / 16) * 8;
                const auto b_smem_lane_n_physical = b_smem_lane_n_logic ^ ((b_smem_lane_k & 7) * 8);

                const auto b_smem_lane_ptr = static_cast<std::uint32_t>(
                    __cvta_generic_to_shared(&b_smem[curr_stage][warp_n][b_smem_lane_k][b_smem_lane_n_physical]));

                asm volatile(
                    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_reg[j][0]), "=r"(b_reg[j][1]),
                      "=r"(b_reg[j + 1][0]), "=r"(b_reg[j + 1][1])
                    : "r"(b_smem_lane_ptr)
                    : "memory"
                );
            }

            #pragma unroll
            for (int i = 0; i < MMA_TILES_M; ++i)
            {
                #pragma unroll
                for (int j = 0; j < MMA_TILES_N; ++j)
                {
                    auto& acc = c_reg[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]),
                          "r"(b_reg[j][0]), "r"(b_reg[j][1])
                    );
                }
            }
        }
        __syncthreads();
        curr_stage ^= 1;
    }

    // Reuse the two A stages as the two swizzled panels of C.
    #pragma unroll
    for (int i = 0; i < MMA_TILES_M; ++i)
    {
        #pragma unroll
        for (int j = 0; j < MMA_TILES_N; j += 2)
        {
            const auto& acc0 = c_reg[i][j];
            const auto& acc1 = c_reg[i][j + 1];

            const int c_smem_lane_m = warp_m * WARP_TILE_M + i * 16 + lane_id % 16;
            const int c_smem_lane_n_logic = (j + lane_id / 16) * 8;
            const int c_smem_lane_n_physical = c_smem_lane_n_logic ^ ((c_smem_lane_m & 7) * 8);

            const std::uint32_t c_smem_lane_ptr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&a_smem[warp_n][c_smem_lane_m][c_smem_lane_n_physical])
            );

            std::uint32_t packed0, packed1, packed2, packed3;
            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed0) : "f"(acc0[0]), "f"(acc0[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed1) : "f"(acc0[2]), "f"(acc0[3])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed2) : "f"(acc1[0]), "f"(acc1[1])
            );

            asm volatile(
                "cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed3) : "f"(acc1[2]), "f"(acc1[3])
            );

            asm volatile(
                "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :
                : "r"(c_smem_lane_ptr), "r"(packed0), "r"(packed1), "r"(packed2), "r"(packed3)
                : "memory"
            );
        }
    }


    __syncthreads();

    constexpr int STORE_ELEMENTS = 16 / sizeof(__nv_bfloat16);
    constexpr int CHUNKS_PER_ROW = BN / STORE_ELEMENTS;
    const int c_smem_n = (tid % CHUNKS_PER_ROW) * STORE_ELEMENTS;
    const int c_panel = c_smem_n / B_PANEL_N;
    const int c_panel_n = c_smem_n % B_PANEL_N;

    // Each lane owns one 16-byte segment of an output row.
    #pragma unroll
    for (int c_smem_m = tid / CHUNKS_PER_ROW; c_smem_m < BM;
         c_smem_m += V10_5_THREADS / CHUNKS_PER_ROW)
    {
        const int c_smem_n_physical = c_panel_n ^ ((c_smem_m & 7) * 8);
        const auto c_smem_ptr = static_cast<std::uint32_t>(
            __cvta_generic_to_shared(&a_smem[c_panel][c_smem_m][c_smem_n_physical]));
        auto* c_global_ptr = &C[(a_global_m_start + c_smem_m) * N + b_global_n_start + c_smem_n];
        std::uint32_t packed0, packed1, packed2, packed3;

        asm volatile(
            "ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(packed0), "=r"(packed1), "=r"(packed2), "=r"(packed3)
            : "r"(c_smem_ptr)
            : "memory"
        );
        asm volatile(
            "st.global.v4.b32 [%0], {%1, %2, %3, %4};\n"
            :
            : "l"(c_global_ptr), "r"(packed0), "r"(packed1), "r"(packed2), "r"(packed3)
            : "memory"
        );
    }
#endif
}

void check_gemm_tensors(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda(), "a, b and c must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device() && a.device() == c.device(),
                "a, b and c must be on the same GPU");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
                    c.scalar_type() == at::kBFloat16,
                "a, b and c must have dtype torch.bfloat16");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2, "a, b and c must be matrices");
    TORCH_CHECK(a.size(1) == b.size(0), "a.size(1) must equal b.size(0)");
    TORCH_CHECK(c.size(0) == a.size(0) && c.size(1) == b.size(1),
                "c must have shape (a.size(0), b.size(1))");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && c.is_contiguous(),
                "a, b and c must be contiguous");
    TORCH_CHECK(!c.is_neg(), "c must have a materialized sign (call resolve_neg() first)");
    TORCH_CHECK(!at::GradMode::is_enabled() ||
                    (!a.requires_grad() && !b.requires_grad() && !c.requires_grad()),
                "bf16_gemm supports forward only");

    at::assert_no_overlap(c, a);
    at::assert_no_overlap(c, b);
}

}  // namespace

void bf16_gemm_cublas(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    check_gemm_tensors(a, b, c);
    const c10::cuda::CUDAGuard guard(a.device());
    const auto M = static_cast<std::size_t>(a.size(0));
    const auto N = static_cast<std::size_t>(b.size(1));
    const auto K = static_cast<std::size_t>(a.size(1));
    if (c.numel() == 0) {
        return;
    }
    if (K == 0) {
        c.zero_();
        return;
    }

    const auto left = a.resolve_neg();
    const auto right = b.resolve_neg();
    // Let PyTorch track the in-place write through c's data pointer.
    c.unsafeGetTensorImpl()->bump_version();
    bf16_gemm_kernel_cublas(
        left.const_data_ptr<at::BFloat16>(), right.const_data_ptr<at::BFloat16>(),
        c.mutable_data_ptr<at::BFloat16>(), M, N, K);
}

void bf16_gemm_v0(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    check_gemm_tensors(a, b, c);
    const c10::cuda::CUDAGuard guard(a.device());
    const auto M = static_cast<std::size_t>(a.size(0));
    const auto N = static_cast<std::size_t>(b.size(1));
    const auto K = static_cast<std::size_t>(a.size(1));
    if (c.numel() == 0) {
        return;
    }
    if (K == 0) {
        c.zero_();
        return;
    }
    TORCH_CHECK(M % V0_BLOCK_M == 0 && N % V0_BLOCK_N == 0 && K % V0_BLOCK_K == 0,
                "bf16_gemm_v0 requires M and N to be multiples of 128 and K a multiple of 16");

    const auto grid_x = M / V0_BLOCK_M;
    const auto grid_y = N / V0_BLOCK_N;
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(grid_x <= static_cast<std::size_t>(properties->maxGridSize[0]) &&
                    grid_y <= static_cast<std::size_t>(properties->maxGridSize[1]),
                "bf16_gemm_v0 exceeds the CUDA grid dimensions");

    const auto left = a.resolve_neg();
    const auto right = b.resolve_neg();
    const auto* A = left.const_data_ptr<at::BFloat16>();
    const auto* B = right.const_data_ptr<at::BFloat16>();
    auto* C = c.mutable_data_ptr<at::BFloat16>();
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(A) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(B) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(C) % 4 == 0,
                "bf16_gemm_v0 needs 16-byte aligned a and b and 4-byte aligned c");

    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    c.unsafeGetTensorImpl()->bump_version();
    bf16_gemm_kernel_v0<><<<grid, V0_THREADS, 0, stream>>>(A, B, C, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

template<int BM, int BN, int BK, int Threads, auto Kernel,
         std::size_t DynamicSharedBytes = 0, auto MakeTensorMap = make_tensor_map,
         std::size_t GroupM = 1, std::size_t GroupN = 1, bool TmaStore = false,
         int BTileCols = BN, std::size_t NStripe = 1, std::size_t CAlignment = TmaStore ? 16 : 4>
void launch_bf16_gemm_tma(const at::Tensor& a, const at::Tensor& b, at::Tensor& c,
                         const char* name) {
    check_gemm_tensors(a, b, c);
    const c10::cuda::CUDAGuard guard(a.device());
    const auto M = static_cast<std::size_t>(a.size(0));
    const auto N = static_cast<std::size_t>(b.size(1));
    const auto K = static_cast<std::size_t>(a.size(1));
    if (c.numel() == 0) {
        return;
    }
    if (K == 0) {
        c.zero_();
        return;
    }
    TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % BK == 0,
                name, " requires M, N and K to be multiples of ", BM, ", ", BN,
                " and ", BK, " respectively");

    constexpr auto max_tma_coord = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    TORCH_CHECK(M - BM <= max_tma_coord && N - BTileCols <= max_tma_coord && K - BK <= max_tma_coord,
                name, " tile coordinates must fit in signed 32-bit integers");

    auto grid_x = M / BM;
    auto grid_y = N / BN;
    if constexpr (NStripe > 1) {
        grid_x *= NStripe;
        grid_y = (grid_y + NStripe - 1) / NStripe;
    } else if constexpr (GroupM != 1 || GroupN != 1) {
        const auto groups_m = (grid_x + GroupM - 1) / GroupM;
        const auto groups_n = (grid_y + GroupN - 1) / GroupN;
        grid_x = GroupM * GroupN;
        grid_y = groups_m * groups_n;
    }
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(properties->major >= 9, name, " requires CUDA compute capability 9.0 or newer for TMA");
    TORCH_CHECK(grid_x <= static_cast<std::size_t>(properties->maxGridSize[0]) &&
                    grid_y <= static_cast<std::size_t>(properties->maxGridSize[1]),
                name, " exceeds the CUDA grid dimensions");

    const auto left = a.resolve_neg();
    const auto right = b.resolve_neg();
    const auto* A = left.const_data_ptr<at::BFloat16>();
    const auto* B = right.const_data_ptr<at::BFloat16>();
    auto* C = c.mutable_data_ptr<at::BFloat16>();
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(A) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(B) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(C) % CAlignment == 0,
                name, " needs 16-byte aligned a and b and ", CAlignment, "-byte aligned c");

    const auto a_map = MakeTensorMap(A, K, M, BK, BM);
    const auto b_map = MakeTensorMap(B, N, K, BTileCols, BK);
    if constexpr (DynamicSharedBytes > 0) {
        cudaFuncAttributes attributes{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, Kernel));
        constexpr auto requested_bytes = static_cast<int>(DynamicSharedBytes);
        if (attributes.maxDynamicSharedSizeBytes < requested_bytes) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, requested_bytes));
        }
    }

    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    if constexpr (TmaStore) {
        const auto c_map = MakeTensorMap(C, N, M, BN, BM);
        c.unsafeGetTensorImpl()->bump_version();
        Kernel<<<grid, Threads, DynamicSharedBytes, stream>>>(a_map, b_map, c_map, M, N, K);
    } else {
        c.unsafeGetTensorImpl()->bump_version();
        Kernel<<<grid, Threads, DynamicSharedBytes, stream>>>(a_map, b_map, C, M, N, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void bf16_gemm_v1(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V1_BLOCK_M, V1_BLOCK_N, V1_BLOCK_K, V1_THREADS, bf16_gemm_kernel_v1<>>(
        a, b, c, "bf16_gemm_v1");
}

void bf16_gemm_v2(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V2_BLOCK_M, V2_BLOCK_N, V2_BLOCK_K, V2_THREADS, bf16_gemm_kernel_v2<>>(
        a, b, c, "bf16_gemm_v2");
}

void bf16_gemm_v3(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V3_BLOCK_M, V3_BLOCK_N, V3_BLOCK_K, V3_THREADS,
                        bf16_gemm_kernel_v3<>, V3_DYNAMIC_SHARED_BYTES>(a, b, c, "bf16_gemm_v3");
}

void bf16_gemm_v4(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V4_BLOCK_M, V4_BLOCK_N, V4_BLOCK_K, V4_THREADS,
                         bf16_gemm_kernel_v4<>, V4_DYNAMIC_SHARED_BYTES, make_tensor_map_swizzle_128B>(
        a, b, c, "bf16_gemm_v4");
}

void bf16_gemm_v5(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V5_BLOCK_M, V5_BLOCK_N, V5_BLOCK_K, V5_THREADS,
                         bf16_gemm_kernel_v5, V5_DYNAMIC_SHARED_BYTES, make_tensor_map_swizzle_128B,
                         V5_GROUP_M, V5_GROUP_N>(a, b, c, "bf16_gemm_v5");
}

template<std::size_t GroupM, std::size_t GroupN>
void bf16_gemm_v6(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    static const auto name = "bf16_gemm_v6_" + std::to_string(GroupM) + "x" + std::to_string(GroupN);
    launch_bf16_gemm_tma<V6_BLOCK_M, V6_BLOCK_N, V6_BLOCK_K, V6_THREADS,
                         bf16_gemm_kernel_v6<GroupM, GroupN>, V6_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, GroupM, GroupN>(
        a, b, c, name.c_str());
}

void bf16_gemm_v6_5(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V6_5_BLOCK_M, V6_5_BLOCK_N, V6_5_BLOCK_K, V6_5_THREADS,
                         bf16_gemm_kernel_v6_5<8, 4>, V6_5_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, 8, 4, false, V6_5_BLOCK_N, 1, 16>(
        a, b, c, "bf16_gemm_v6_5");
}

void bf16_gemm_v6_6(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V6_6_BLOCK_M, V6_6_BLOCK_N, V6_6_BLOCK_K, V6_6_THREADS,
                         bf16_gemm_kernel_v6_6<8, 4>, V6_6_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, 8, 4, false, V6_6_BLOCK_N, 1, 16>(
        a, b, c, "bf16_gemm_v6_6");
}

void bf16_gemm_v7(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V7_BLOCK_M, V7_BLOCK_N, V7_BLOCK_K, V7_THREADS,
                         bf16_gemm_kernel_v7<8, 4>, V7_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, 8, 4>(a, b, c, "bf16_gemm_v7");
}

void bf16_gemm_v8(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V8_BLOCK_M, V8_BLOCK_N, V8_BLOCK_K, V8_THREADS,
                         bf16_gemm_kernel_v8<8, 4>, V8_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, 8, 4, true>(a, b, c, "bf16_gemm_v8");
}

void bf16_gemm_v9(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V9_BLOCK_M, V9_BLOCK_N, V9_BLOCK_K, V9_THREADS,
                         bf16_gemm_kernel_v9<8, 4>, V9_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, 8, 4, false, V9_B_PANEL_N>(
        a, b, c, "bf16_gemm_v9");
}

void bf16_gemm_v10(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V10_BLOCK_M, V10_BLOCK_N, V10_BLOCK_K, V10_THREADS,
                         bf16_gemm_kernel_v10, V10_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, 1, 1, false, V10_B_PANEL_N, V10_N_STRIPE>(
        a, b, c, "bf16_gemm_v10");
}

void bf16_gemm_v10_5(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    launch_bf16_gemm_tma<V10_5_BLOCK_M, V10_5_BLOCK_N, V10_5_BLOCK_K, V10_5_THREADS,
                         bf16_gemm_kernel_v10_5, V10_5_DYNAMIC_SHARED_BYTES,
                         make_tensor_map_swizzle_128B, 1, 1, false,
                         V10_5_B_PANEL_N, V10_5_N_STRIPE, 16>(a, b, c, "bf16_gemm_v10_5");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_gemm_cublas", &bf16_gemm_cublas,
          "Write the cuBLAS BF16 GEMM result into c (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v0", &bf16_gemm_v0,
          "Write the tiled BF16 MMA GEMM result into c (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v1", &bf16_gemm_v1,
          "Write the TMA-tiled BF16 MMA GEMM result into c (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v2", &bf16_gemm_v2,
          "Write the BF16 TMA GEMM result into c using 128x128x64 tiles (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v3", &bf16_gemm_v3,
          "Write the double-buffered BF16 TMA GEMM result into c (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v4", &bf16_gemm_v4,
          "Write the BF16 TMA GEMM result into c using 128B swizzled input tiles (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v5", &bf16_gemm_v5,
          "Write the BF16 TMA GEMM result into c using 4x8 groups of output tiles (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v6_4x4", &bf16_gemm_v6<4, 4>,
          "Write the BF16 TMA GEMM result into c using 4x4 groups of output tiles (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v6_8x4", &bf16_gemm_v6<8, 4>,
          "Write the BF16 TMA GEMM result into c using 8x4 groups of output tiles (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v6_4x16", &bf16_gemm_v6<4, 16>,
          "Write the BF16 TMA GEMM result into c using 4x16 groups of output tiles (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v6_5", &bf16_gemm_v6_5,
          "Write the BF16 GEMM result into 16-byte aligned c using 128-bit global stores (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v6_6", &bf16_gemm_v6_6,
          "Write the BF16 GEMM result into c using interleaved A fragment loads and 128-bit global stores (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v7", &bf16_gemm_v7,
          "Write the BF16 GEMM result into c using 8x4 tile groups and x4 B loads (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v8", &bf16_gemm_v8,
          "Write the BF16 GEMM result into c using 8x4 tile groups and TMA stores (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v9", &bf16_gemm_v9,
          "Write the BF16 GEMM result into c using 64x128x64 tiles and x4 B loads (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v10", &bf16_gemm_v10,
          "Write the BF16 GEMM result into c using x4 B loads and stripes of eight N tiles (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
    m.def("bf16_gemm_v10_5", &bf16_gemm_v10_5,
          "Write the BF16 GEMM result into 16-byte aligned c using N stripes and 128-bit global stores (forward only).",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"));
}
