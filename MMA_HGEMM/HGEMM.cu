#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <stdint.h>

#define WARP_SIZE 32
#define DEVICE_INLINE __device__ inline
#define HOST_DEVICE_INLINE __device__ __host__ inline
#define INT4(value) (reinterpret_cast<int4 *>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])
#define BFLOAT2(value) (reinterpret_cast<__nv_bfloat162 *>(&(value))[0])
#define LDST32BITS(value) (reinterpret_cast<half2 *>(&(value))[0])
#define LDST64BITS(value) (reinterpret_cast<float2 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n)                                                 \
  asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
// ca(cache all, L1 + L2): support 4, 8, 16 bytes, cg(cache global, L2): only
// support 16 bytes.
#define CP_ASYNC_CA(dst, src, bytes)                                           \
  asm volatile(                                                                \
      "cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst),       \
      "l"(src), "n"(bytes))
#define CP_ASYNC_CG(dst, src, bytes)                                           \
  asm volatile(                                                                \
      "cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst),       \
      "l"(src), "n"(bytes))
#define LDMATRIX_X1(R, addr)                                                   \
  asm volatile("ldmatrix.sync.aligned.x1.m8n8.shared.b16 {%0}, [%1];\n"        \
               : "=r"(R)                                                       \
               : "r"(addr))
#define LDMATRIX_X2(R0, R1, addr)                                              \
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"    \
               : "=r"(R0), "=r"(R1)                                            \
               : "r"(addr))
#define LDMATRIX_X4(R0, R1, R2, R3, addr)                                      \
  asm volatile(                                                                \
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"     \
      : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)                                 \
      : "r"(addr))
#define LDMATRIX_X1_T(R, addr)                                                 \
  asm volatile("ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];\n"  \
               : "=r"(R)                                                       \
               : "r"(addr))
#define LDMATRIX_X2_T(R0, R1, addr)                                            \
  asm volatile(                                                                \
      "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"       \
      : "=r"(R0), "=r"(R1)                                                     \
      : "r"(addr))
#define LDMATRIX_X4_T(R0, R1, R2, R3, addr)                                    \
  asm volatile(                                                                \
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, "      \
      "[%4];\n"                                                                \
      : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)                                 \
      : "r"(addr))
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1)            \
  asm volatile(                                                                \
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, "  \
      "%4, %5}, {%6, %7}, {%8, %9};\n"                                         \
      : "=r"(RD0), "=r"(RD1)                                                   \
      : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0),  \
        "r"(RC1))

HOST_DEVICE_INLINE
int div_ceil(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

// i: row index; j: col index.
// e.g kColStride = 16, kStep = 8 -> load 8 half as 128 bits memory issue.
template <const int kColStride = 16, const int kStep = 8>
static __device__ __forceinline__ int swizzle_permuted_j(int i, int j) {
  // for col_stride > 16, we have to permute it using col major ZigZag order.
  // e.g, A smem logical layout [Br,d]=[Br,64] -> store layout [4][Br][16].
  static_assert(kColStride <= 16, "kColStride must <= 16");
  // swizzle: ((int(j / kStep) ^ int(i / 4)) % int(kColStride / kStep)) * kStep;
  static_assert(kStep == 4 || kStep == 8, "kStep must be 8 or 4.");
  static_assert(kColStride % kStep == 0,
                "kColStride must be multiple of kStep.");
  if constexpr (kStep == 8) {
    return (((j >> 3) ^ (i >> 2)) % (kColStride >> 3)) << 3;
  } else {
    static_assert(kStep == 4);
    return (((j >> 2) ^ (i >> 2)) % (kColStride >> 2)) << 2;
  }
}

// i: row index; j: col index
template <const int kMmaAtomK = 16>
static __device__ __forceinline__ int swizzle_permuted_A_j(int i, int j) {
  // -------------------
  // -col 0~16, step 8--
  // -------------------
  // | row 0  | (0, 8) |
  // | row 1  | (0, 8) |
  // | row 2  | (0, 8) |
  // | row 3  | (0, 8) |
  // -------------------
  // | row 4  | (8, 0) |
  // | row 5  | (8, 0) |
  // | row 6  | (8, 0) |
  // | row 7  | (8, 0) |
  // -------------------
  // | row 8  | (0, 8) |
  // | row 9  | (0, 8) |
  // | row 10 | (0, 8) |
  // | row 11 | (0, 8) |
  // -------------------
  // | row 12 | (8, 0) |
  // | row 13 | (8, 0) |
  // | row 14 | (8, 0) |
  // | row 15 | (8, 0) |
  // -------------------
  return swizzle_permuted_j<kMmaAtomK, 8>(i, j);
}

// only 1 warp per block(32 threads), m16n8k16. A, B, C: all row_major.
template <const int MMA_M = 16, const int MMA_N = 8, const int MMA_K = 16>
__global__ void hgemm_mma_m16n8k16_V1_kernel(half *A, half *B, half *C,
                                                int M, int N, int K) {
    constexpr int BM = MMA_M;
    constexpr int BN = MMA_N;
    constexpr int BK = MMA_K;
    int global_m = blockIdx.y * BM;
    int global_n = blockIdx.x * BN;
    // for A-tile, it is 16 * 16, so 32 threads need move 16*16 elements
    // for single thread, 16*16/32 = 8, 8 fp16 elememts need be moved
    // for B-tile, it is 16 * 8, so, 16*8/32 = 4, 4fp16 elements need be moved
    int num_k = div_ceil(K, BK);
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int load_a_m = tid / (BM / 8);
    int load_a_k = tid % (BM / 8) * 8;
    int load_b_k = tid / (BN / 4);
    int load_b_n = tid % (BN / 4) * 4;
    uint32_t reg_a[MMA_M * MMA_K / WARP_SIZE / 2];// 32(fp32) / 16(fp16) = 2
    uint32_t reg_b[MMA_K * MMA_N / WARP_SIZE / 2];
    uint32_t reg_c[MMA_M * MMA_N / WARP_SIZE / 2] = {0};
    __shared__ half s_a[MMA_M][MMA_K], s_b[MMA_K][MMA_N], s_c[MMA_M][MMA_N];
    for(int k = 0; k < num_k; k ++){
        LDST128BITS(s_a[load_a_m][load_a_k]) =
            LDST128BITS(A[(global_m + load_a_m) * K + k * BK + load_a_k]);
        LDST64BITS(s_b[load_b_k][load_b_n]) =
            LDST64BITS(B[(k * BK + load_b_k) * N + global_n + load_b_n]);
        __syncthreads();
        uint32_t s_a_ptr = __cvta_generic_to_shared(&s_a[tid % 16][(tid / 16) * 8]);
        //无敌了这个排布机制
        LDMATRIX_X4(reg_a[0], reg_a[1], reg_a[2], reg_a[3], s_a_ptr);
        uint32_t  s_b_ptr = __cvta_generic_to_shared(&s_b[tid % 16][(tid / 16) * 4]);
        LDMATRIX_X2_T(reg_b[0], reg_b[1], s_b_ptr);
        HMMA16816(reg_c[0],reg_c[1],reg_a[0],reg_a[1],reg_a[2],reg_a[3],
                        reg_b[0],reg_b[1],reg_c[0],reg_c[1]);
        __syncthreads();
    }
    LDST32BITS(s_c[tid / 4][tid % 4 * 2]) = 
        LDST32BITS(reg_c[0]);
    LDST32BITS(s_c[tid / 4 + 8][tid % 4 * 2]) = 
        LDST32BITS(reg_c[1]);
    __syncthreads();
    if (tid < 16) {
        int row = tid; // 每个线程负责一行
        // 一行有 8 个 half (fp16)，正好 128 bits
        int store_gmem_c_addr = (global_m + row) * N + global_n;
    
        // 用 float4 一次搬运 128 位数据，这是显存带宽的“满速”状态
        LDST128BITS(C[store_gmem_c_addr]) = LDST128BITS(s_c[row][0]);
    }
}

// 128x128, mma2x4, warp4x4(64,32,16), stages, block swizzle
template <const int MMA_M = 16, const int MMA_N = 8, const int MMA_K = 16,
          const int MMA_TILE_M = 2, const int MMA_TILE_N = 4,
          const int WARP_TILE_M = 4, const int WARP_TILE_N = 4,
          const int A_PAD = 0, const int B_PAD = 0, const int K_STAGE = 2,
          const bool BLOCK_SWIZZLE = true>
__global__ void __launch_bounds__(256)
    hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel(half *A, half *B, half *C,
                                                    int M, int N, int K) {
    // BLOCK_SWIZZLE 0/1 control use block swizzle or not.
    int bx = int(BLOCK_SWIZZLE) * gridDim.x * blockIdx.z + blockIdx.x;
    int by = blockIdx.y; 
    constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M;
    constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N;
    constexpr int BK = MMA_K;
    int global_m = by * BM;
    int global_n = bx * BN;
    const int num_k = div_ceil(K, BK);
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int lane_id = tid % WARP_SIZE;
    int load_a_m = tid / (BK / 8);
    int load_a_k = tid % (BK / 8) * 8;
    int load_b_k = tid / (BN / 8);
    int load_b_n = tid % (BN / 8) * 8;
    __shared__ half s_a[K_STAGE][BM][BK + A_PAD], s_b[K_STAGE][BK][BN + B_PAD], s_c[BM][BN];
    uint32_t reg_a[WARP_TILE_M][MMA_M * MMA_K / WARP_SIZE / 2];// 32(fp32) / 16(fp16) = 2
    uint32_t reg_b[WARP_TILE_N][MMA_K * MMA_N / WARP_SIZE / 2];
    uint32_t reg_c[WARP_TILE_M][WARP_TILE_N][MMA_M * MMA_N / WARP_SIZE / 2];
    int warp_id = tid / WARP_SIZE;
    int warp_m = warp_id / MMA_TILE_N;
    int warp_n = warp_id % MMA_TILE_N;
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        for(int j = 0; j < WARP_TILE_N; j ++){
            reg_c[i][j][0] = 0;
            reg_c[i][j][1] = 0;
        }
    }
    #pragma unroll
    for(int k = 0; k < K_STAGE - 1; k ++){
        uint32_t s_a_ptr = __cvta_generic_to_shared(&s_a[k][load_a_m][load_a_k]);
        CP_ASYNC_CG(s_a_ptr, &A[(global_m + load_a_m) * K + k * BK + load_a_k], 16);
        uint32_t s_b_ptr = __cvta_generic_to_shared(&s_b[k][load_b_k][load_b_n]);
        CP_ASYNC_CG(s_b_ptr, &B[(k * BK + load_b_k) * N + global_n + load_b_n], 16);
        CP_ASYNC_COMMIT_GROUP();
    }
    CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
    __syncthreads();
    #pragma unroll
    for(int k = K_STAGE - 1; k < num_k; k ++){
        int k_idx = k % K_STAGE;
        int cal_k_idx = (k - K_STAGE + 1) % K_STAGE;
        uint32_t s_a_ptr = __cvta_generic_to_shared(&s_a[k_idx][load_a_m][load_a_k]);
        CP_ASYNC_CG(s_a_ptr, &A[(global_m + load_a_m) * K + k * BK + load_a_k], 16);
        uint32_t s_b_ptr = __cvta_generic_to_shared(&s_b[k_idx][load_b_k][load_b_n]);
        CP_ASYNC_CG(s_b_ptr, &B[(k * BK + load_b_k) * N + global_n + load_b_n], 16);
        CP_ASYNC_COMMIT_GROUP();
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            uint32_t s_r_a_ptr = __cvta_generic_to_shared(&s_a[cal_k_idx]
                    [i * MMA_M + lane_id % 16 + warp_m * MMA_M * WARP_TILE_M][(lane_id / 16) * 8]);
            LDMATRIX_X4(reg_a[i][0],reg_a[i][1],reg_a[i][2],reg_a[i][3],s_r_a_ptr);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            uint32_t s_r_b_ptr = __cvta_generic_to_shared(&s_b[cal_k_idx]
                    [lane_id % 16][(lane_id / 16) * 4 + j * MMA_N + warp_n * MMA_N * WARP_TILE_N]);
            LDMATRIX_X2_T(reg_b[j][0],reg_b[j][1],s_r_b_ptr);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            #pragma unroll
            for(int j = 0; j < WARP_TILE_N; j ++){
                HMMA16816(reg_c[i][j][0],reg_c[i][j][1],reg_a[i][0],reg_a[i][1],
                            reg_a[i][2],reg_a[i][3],reg_b[j][0],reg_b[j][1],
                            reg_c[i][j][0],reg_c[i][j][1]);
            }
        }
        CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
        __syncthreads();
    }

    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
    #pragma unroll
    for(int k = num_k - K_STAGE + 1; k < num_k; k ++){
        int cal_k_idx = k % K_STAGE;
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            uint32_t s_r_a_ptr = __cvta_generic_to_shared(&s_a[cal_k_idx]
                    [i * MMA_M + lane_id % 16 + warp_m * MMA_M * WARP_TILE_M][(lane_id / 16) * 8]);
            LDMATRIX_X4(reg_a[i][0],reg_a[i][1],reg_a[i][2],reg_a[i][3],s_r_a_ptr);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            uint32_t s_r_b_ptr = __cvta_generic_to_shared(&s_b[cal_k_idx]
                    [lane_id % 16][(lane_id / 16) * 4 + j * MMA_N + warp_n * MMA_N * WARP_TILE_N]);
            LDMATRIX_X2_T(reg_b[j][0],reg_b[j][1],s_r_b_ptr);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                HMMA16816(reg_c[i][j][0],reg_c[i][j][1],reg_a[i][0],reg_a[i][1],
                            reg_a[i][2],reg_a[i][3],reg_b[j][0],reg_b[j][1],
                            reg_c[i][j][0],reg_c[i][j][1]);
            }
        }
        
        
        
    }
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            LDST32BITS(s_c[warp_m * MMA_M * WARP_TILE_M + i * MMA_M + lane_id / 4]
                [warp_n * MMA_N * WARP_TILE_N + j * MMA_N + lane_id % 4 * 2]) = 
                LDST32BITS(reg_c[i][j][0]);
            LDST32BITS(s_c[warp_m * MMA_M * WARP_TILE_M + i * MMA_M + lane_id / 4 + 8]
                [warp_n * MMA_N * WARP_TILE_N + j * MMA_N + lane_id % 4 * 2]) = 
                LDST32BITS(reg_c[i][j][1]);
            
        }
    }
    __syncthreads();
    int load_c_m = tid / (BM / 64);
    int load_c_n = tid % (BN / 64) * 64;
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n]) = 
                LDST128BITS(s_c[load_c_m][load_c_n]);
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n + 8]) = 
                LDST128BITS(s_c[load_c_m][load_c_n + 8]);
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n + 16]) = 
                LDST128BITS(s_c[load_c_m][load_c_n + 16]);
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n + 24]) = 
                LDST128BITS(s_c[load_c_m][load_c_n + 24]);
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n + 32]) = 
                LDST128BITS(s_c[load_c_m][load_c_n + 32]);
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n + 40]) = 
                LDST128BITS(s_c[load_c_m][load_c_n + 40]);
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n + 48]) = 
                LDST128BITS(s_c[load_c_m][load_c_n + 48]);
    LDST128BITS(C[(global_m + load_c_m) * N + global_n + load_c_n + 56]) = 
                LDST128BITS(s_c[load_c_m][load_c_n + 56]);
}

// In order to reduce bank conflicts, we will save the K(16x2=32)
// dimension by half according to the stage dimension. For example,
// stages=3, warp_tile_k=2, it will be saved as [3*2][BM][16].
// 128x128, mma2x4, warp4x4(64,32,32), stages, block swizzle, dsmem,
// k32 with reg double buffers
template <const int MMA_M = 16, const int MMA_N = 8, const int MMA_K = 16,
          const int MMA_TILE_M = 2, const int MMA_TILE_N = 4,
          const int WARP_TILE_M = 4, const int WARP_TILE_N = 4,
          const int WARP_TILE_K = 2, const int A_PAD = 0, const int B_PAD = 0,
          const int K_STAGE = 2, const bool BLOCK_SWIZZLE = true,
          const bool WARP_SWIZZLE = true>
__global__ void __launch_bounds__(256)
    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel(
        const half *__restrict__ A, const half *__restrict__ B,
        half *__restrict__ C, int M, int N, int K) {
    // BLOCK_SWIZZLE 0/1 control use block swizzle or not.
    const int bx = ((int)BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
    const int by = blockIdx.y;
    //const int NUM_K_TILES = div_ceil(K, MMA_K * WARP_TILE_K);
    constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M; // 16*2*4=128
    constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N; // 8*4*4=128
    constexpr int BK = MMA_K;                            // 16x2=32
    
    extern __shared__ half smem[];
    half *s_a = smem;
    half *s_b = smem + K_STAGE * BM * (BK * WARP_TILE_K + A_PAD);
    int global_m = by * BM;
    int global_n = bx * BN;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int lane_id = tid % WARP_SIZE;
    int load_a_m = tid / ((BK * WARP_TILE_K) / 16);
    int load_a_k = tid % ((BK * WARP_TILE_K) / 16) * 16;
    int load_b_k = tid / (BN / 16);
    int load_b_n = tid % (BN / 16) * 16;
    uint32_t reg_a[2][WARP_TILE_M][MMA_M * MMA_K / WARP_SIZE / 2];// 32(fp32) / 16(fp16) = 2
    uint32_t reg_b[2][WARP_TILE_N][MMA_K * MMA_N / WARP_SIZE / 2];
    uint32_t reg_c[WARP_TILE_M][WARP_TILE_N][MMA_M * MMA_N / WARP_SIZE / 2];
    int warp_id = tid / WARP_SIZE;
    int warp_m = warp_id / MMA_TILE_N;
    int warp_n = warp_id % MMA_TILE_N;
    const int num_k = div_ceil(K, BK * WARP_TILE_K);
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        for(int j = 0; j < WARP_TILE_N; j ++){
            reg_c[i][j][0] = 0;
            reg_c[i][j][1] = 0;
        }
    }
    uint32_t s_a_base = __cvta_generic_to_shared(s_a);
    uint32_t s_b_base = __cvta_generic_to_shared(s_b);
    #pragma unroll
    for(int k = 0; k < K_STAGE - 1; k ++){
        //s_a.shape = [k_stage][BM][BK * warp_tile_k + A_PAD]
        //s_a_local = [k][load_a_m][load_a_k]
        uint32_t s_a_ptr_1 = s_a_base +
                            (k * BM * (BK * WARP_TILE_K + A_PAD)
                            + load_a_m * (BK * WARP_TILE_K + A_PAD)
                            + (load_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>(load_a_m, load_a_k % 16)) * sizeof(half);
        CP_ASYNC_CG(s_a_ptr_1, &A[(global_m + load_a_m) * K + k * BK * WARP_TILE_K
                        + load_a_k], 16);
        uint32_t s_a_ptr_2 = s_a_base +
                            (k * BM * (BK * WARP_TILE_K + A_PAD)
                            + load_a_m * (BK * WARP_TILE_K + A_PAD)
                            + ((load_a_k + 8) / 16) * 16 + swizzle_permuted_A_j<MMA_K>(load_a_m, (load_a_k + 8) % 16)) * sizeof(half);
        CP_ASYNC_CG(s_a_ptr_2, &A[(global_m + load_a_m) * K 
                        + k * BK * WARP_TILE_K + load_a_k + 8], 16);
        //s_b.shape = [k_stage][BK * warp_tile_k][BN + B_PAD]
        //s_b_local = [k][load_b_k][load_b_n]
        uint32_t s_b_ptr = s_b_base +
                            (k * (BK * WARP_TILE_K) * (BN + B_PAD)
                            + load_b_k * (BN + B_PAD)
                            + load_b_n) * sizeof(half);
        CP_ASYNC_CG(s_b_ptr, &B[(k * BK * WARP_TILE_K + load_b_k) * N 
                        + global_n + load_b_n], 16);
        CP_ASYNC_CG(s_b_ptr + 16, &B[(k * BK * WARP_TILE_K + load_b_k) * N 
                        + global_n + load_b_n + 8], 16);
        CP_ASYNC_COMMIT_GROUP();
    }
    CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
    __syncthreads();
    int reg_load_idx = 1;
    int reg_save_idx = 0;
    {
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            //s_a[0][i * MMA_M + lane_id % 16 + warp_m * MMA * WARP_TILE_M][(lane_id / 16) * 8]
            int s_r_a_m = i * MMA_M + lane_id % 16 + warp_m * MMA_M * WARP_TILE_M;
            int s_r_a_k = (lane_id / 16) * 8 + reg_save_idx * MMA_K;
            uint32_t s_r_a_ptr = s_a_base + ((s_r_a_m * (BK * WARP_TILE_K + A_PAD))
                                    + (s_r_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>(s_r_a_m, s_r_a_k % 16)) * sizeof(half);
            LDMATRIX_X4(reg_a[reg_save_idx][i][0],reg_a[reg_save_idx][i][1], reg_a[reg_save_idx][i][2], 
                            reg_a[reg_save_idx][i][3], s_r_a_ptr);  
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            int s_r_b_k = lane_id % 16 + reg_save_idx * MMA_K;
            int s_r_b_n = (lane_id / 16) * 4 + j * MMA_N + warp_n * MMA_N * WARP_TILE_N;
            uint32_t s_r_b_ptr = s_b_base + ((s_r_b_k * (BN + B_PAD))
                                                            +s_r_b_n) * sizeof(half);
            LDMATRIX_X2_T(reg_b[reg_save_idx][j][0], reg_b[reg_save_idx][j][1], s_r_b_ptr);
        }
    }
    #pragma unroll
    for(int k = K_STAGE - 1; k < num_k; k ++){
        int k_idx = k % K_STAGE;
        int cal_k_idx = (k - K_STAGE + 1) % K_STAGE;
        //s_a.shape = [k_stage][BM][BK * warp_tile_k + A_PAD]
        //s_a_local = [k][load_a_m][load_a_k]
        uint32_t s_a_ptr_1 = s_a_base +
                            (k_idx * BM * (BK * WARP_TILE_K + A_PAD)
                            + load_a_m * (BK * WARP_TILE_K + A_PAD)
                            + (load_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>(load_a_m, load_a_k % 16)) * sizeof(half);
        CP_ASYNC_CG(s_a_ptr_1, &A[(global_m + load_a_m) * K + k * BK * WARP_TILE_K
                        + load_a_k], 16);
        uint32_t s_a_ptr_2 = s_a_base +
                            (k_idx * BM * (BK * WARP_TILE_K + A_PAD)
                            + load_a_m * (BK * WARP_TILE_K + A_PAD)
                            + ((load_a_k + 8) / 16) * 16 + swizzle_permuted_A_j<MMA_K>(load_a_m, (load_a_k + 8) % 16)) * sizeof(half);
        CP_ASYNC_CG(s_a_ptr_2, &A[(global_m + load_a_m) * K 
                        + k * BK * WARP_TILE_K + load_a_k + 8], 16);
        //s_b.shape = [k_stage][BK * warp_tile_k][BN + B_PAD]
        //s_b_local = [k][load_b_k][load_b_n]
        uint32_t s_b_ptr = s_b_base +
                            (k_idx * (BK * WARP_TILE_K) * (BN + B_PAD)
                            + load_b_k * (BN + B_PAD)
                            + load_b_n) * sizeof(half);
        CP_ASYNC_CG(s_b_ptr, &B[(k * BK * WARP_TILE_K + load_b_k) * N 
                        + global_n + load_b_n], 16);
        CP_ASYNC_CG(s_b_ptr + 16, &B[(k * BK * WARP_TILE_K + load_b_k) * N 
                        + global_n + load_b_n + 8], 16);
        CP_ASYNC_COMMIT_GROUP();
        
        reg_load_idx ^= 1;
        reg_save_idx ^= 1;
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            int s_r_a_index = cal_k_idx;
            int s_r_a_m = i * MMA_M + lane_id % 16 + warp_m * MMA_M * WARP_TILE_M;
            int s_r_a_k = (lane_id / 16) * 8 + reg_save_idx * MMA_K;
            uint32_t s_r_a_ptr = s_a_base + (s_r_a_index * (BK * WARP_TILE_K + A_PAD) * BM
                                    + (s_r_a_m * (BK * WARP_TILE_K + A_PAD))
                                    + (s_r_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>(s_r_a_m, s_r_a_k % 16)) * sizeof(half);
            LDMATRIX_X4(reg_a[reg_save_idx][i][0],reg_a[reg_save_idx][i][1], reg_a[reg_save_idx][i][2], 
                            reg_a[reg_save_idx][i][3], s_r_a_ptr);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            int s_r_b_index = cal_k_idx;
            int s_r_b_k = lane_id % 16 + reg_save_idx * MMA_K;
            int s_r_b_n = (lane_id / 16) * 4 + j * MMA_N + warp_n * MMA_N * WARP_TILE_N;
            uint32_t s_r_b_ptr = s_b_base + (s_r_b_index * (BN + B_PAD) * BK * WARP_TILE_K + 
                                            (s_r_b_k * (BN + B_PAD)) + 
                                            s_r_b_n) * sizeof(half);
            LDMATRIX_X2_T(reg_b[reg_save_idx][j][0], reg_b[reg_save_idx][j][1], s_r_b_ptr);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                HMMA16816(reg_c[i][j][0],reg_c[i][j][1],
                            reg_a[reg_load_idx][i][0],reg_a[reg_load_idx][i][1],
                            reg_a[reg_load_idx][i][2],reg_a[reg_load_idx][i][3],
                            reg_b[reg_load_idx][j][0],reg_b[reg_load_idx][j][1],
                            reg_c[i][j][0],reg_c[i][j][1]);
            }
        }
        
        CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
        __syncthreads();


        reg_load_idx ^= 1;
        reg_save_idx ^= 1;
        for(int i = 0; i < WARP_TILE_M; i ++){
            int s_r_a_index = (cal_k_idx + 1) % K_STAGE;
            int s_r_a_m = i * MMA_M + lane_id % 16 + warp_m * MMA_M * WARP_TILE_M;
            int s_r_a_k = (lane_id / 16) * 8 + reg_save_idx * MMA_K;
            uint32_t s_r_a_ptr = s_a_base + (s_r_a_index * (BK * WARP_TILE_K + A_PAD) * BM
                                    + (s_r_a_m * (BK * WARP_TILE_K + A_PAD))
                                    + (s_r_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>(s_r_a_m, s_r_a_k % 16)) * sizeof(half);
            LDMATRIX_X4(reg_a[reg_save_idx][i][0],reg_a[reg_save_idx][i][1], reg_a[reg_save_idx][i][2], 
                            reg_a[reg_save_idx][i][3], s_r_a_ptr);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            int s_r_b_index = (cal_k_idx + 1) % K_STAGE;
            int s_r_b_k = lane_id % 16 + reg_save_idx * MMA_K;
            int s_r_b_n = (lane_id / 16) * 4 + j * MMA_N + warp_n * MMA_N * WARP_TILE_N;
            uint32_t s_r_b_ptr = s_b_base + (s_r_b_index * (BN + B_PAD) * BK *WARP_TILE_K + 
                                            (s_r_b_k * (BN + B_PAD)) + 
                                            s_r_b_n) * sizeof(half);
            LDMATRIX_X2_T(reg_b[reg_save_idx][j][0], reg_b[reg_save_idx][j][1], s_r_b_ptr);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                HMMA16816(reg_c[i][j][0],reg_c[i][j][1],
                            reg_a[reg_load_idx][i][0],reg_a[reg_load_idx][i][1],
                            reg_a[reg_load_idx][i][2],reg_a[reg_load_idx][i][3],
                            reg_b[reg_load_idx][j][0],reg_b[reg_load_idx][j][1],
                            reg_c[i][j][0],reg_c[i][j][1]);
            }
        }
        
    }

    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();

    #pragma unroll
    for(int k = num_k - K_STAGE + 1; k < num_k; k ++){
        int cal_k_idx = k % K_STAGE;
        reg_load_idx ^= 1;
        reg_save_idx ^= 1;
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            int s_r_a_index = cal_k_idx;
            int s_r_a_m = i * MMA_M + lane_id % 16 + warp_m * MMA_M * WARP_TILE_M;
            int s_r_a_k = (lane_id / 16) * 8 + reg_save_idx * MMA_K;
            uint32_t s_r_a_ptr = s_a_base + (s_r_a_index * (BK * WARP_TILE_K + A_PAD) * BM
                                    + (s_r_a_m * (BK * WARP_TILE_K + A_PAD))
                                    + (s_r_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>(s_r_a_m, s_r_a_k % 16)) * sizeof(half);
            LDMATRIX_X4(reg_a[reg_save_idx][i][0],reg_a[reg_save_idx][i][1], reg_a[reg_save_idx][i][2], 
                            reg_a[reg_save_idx][i][3], s_r_a_ptr);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            int s_r_b_index = cal_k_idx;
            int s_r_b_k = lane_id % 16 + reg_save_idx * MMA_K;
            int s_r_b_n = (lane_id / 16) * 4 + j * MMA_N + warp_n * MMA_N * WARP_TILE_N;
            uint32_t s_r_b_ptr = s_b_base + (s_r_b_index * (BN + B_PAD) * BK * WARP_TILE_K + 
                                            (s_r_b_k * (BN + B_PAD)) + 
                                            s_r_b_n) * sizeof(half);
            LDMATRIX_X2_T(reg_b[reg_save_idx][j][0], reg_b[reg_save_idx][j][1], s_r_b_ptr);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                HMMA16816(reg_c[i][j][0],reg_c[i][j][1],
                            reg_a[reg_load_idx][i][0],reg_a[reg_load_idx][i][1],
                            reg_a[reg_load_idx][i][2],reg_a[reg_load_idx][i][3],
                            reg_b[reg_load_idx][j][0],reg_b[reg_load_idx][j][1],
                            reg_c[i][j][0],reg_c[i][j][1]);
            }
        }
        reg_load_idx ^= 1;
        reg_save_idx ^= 1;
        for(int i = 0; i < WARP_TILE_M; i ++){
            int s_r_a_index = (cal_k_idx + 1) % K_STAGE;
            int s_r_a_m = i * MMA_M + lane_id % 16 + warp_m * MMA_M * WARP_TILE_M;
            int s_r_a_k = (lane_id / 16) * 8 + reg_save_idx * MMA_K;
            uint32_t s_r_a_ptr = s_a_base + (s_r_a_index * (BK * WARP_TILE_K + A_PAD) * BM
                                    + (s_r_a_m * (BK * WARP_TILE_K + A_PAD))
                                    + (s_r_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>(s_r_a_m, s_r_a_k % 16)) * sizeof(half);
            LDMATRIX_X4(reg_a[reg_save_idx][i][0],reg_a[reg_save_idx][i][1], reg_a[reg_save_idx][i][2], 
                            reg_a[reg_save_idx][i][3], s_r_a_ptr);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            int s_r_b_index = (cal_k_idx + 1) % K_STAGE;
            int s_r_b_k = lane_id % 16 + reg_save_idx * MMA_K;
            int s_r_b_n = (lane_id / 16) * 4 + j * MMA_N + warp_n * MMA_N * WARP_TILE_N;
            uint32_t s_r_b_ptr = s_b_base + (s_r_b_index * (BN + B_PAD) * BK * WARP_TILE_K + 
                                            (s_r_b_k * (BN + B_PAD)) + 
                                            s_r_b_n) * sizeof(half);
            LDMATRIX_X2_T(reg_b[reg_save_idx][j][0], reg_b[reg_save_idx][j][1], s_r_b_ptr);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                HMMA16816(reg_c[i][j][0],reg_c[i][j][1],
                            reg_a[reg_load_idx][i][0],reg_a[reg_load_idx][i][1],
                            reg_a[reg_load_idx][i][2],reg_a[reg_load_idx][i][3],
                            reg_b[reg_load_idx][j][0],reg_b[reg_load_idx][j][1],
                            reg_c[i][j][0],reg_c[i][j][1]);
            }
        }
    }
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        for(int j = 0; j < WARP_TILE_N; j ++){
            reg_a[0][j][0] = reg_c[i][j][0];
            reg_a[1][j][0] = reg_c[i][j][1];
            reg_a[0][j][1] = __shfl_sync(0xffffffff, reg_c[i][j][0], lane_id + 1);
            reg_a[1][j][1] = __shfl_sync(0xffffffff, reg_c[i][j][1], lane_id + 1);
            reg_a[0][j][2] = __shfl_sync(0xffffffff, reg_c[i][j][0], lane_id + 2);
            reg_a[1][j][2] = __shfl_sync(0xffffffff, reg_c[i][j][1], lane_id + 2);
            reg_a[0][j][3] = __shfl_sync(0xffffffff, reg_c[i][j][0], lane_id + 3);
            reg_a[1][j][3] = __shfl_sync(0xffffffff, reg_c[i][j][1], lane_id + 3);
        }
        if(lane_id % 4 == 0){
            int save_c_m = global_m + warp_m * MMA_M * WARP_TILE_M + i * MMA_M + lane_id / 4;
            int save_c_n = global_n + warp_n * MMA_N * WARP_TILE_N;
            for(int j = 0; j < WARP_TILE_N; j ++){
                LDST128BITS(C[save_c_m * N + save_c_n + j * MMA_N]) =
                    LDST128BITS(reg_a[0][j][0]);
                LDST128BITS(C[(save_c_m + 8) * N + save_c_n + j * MMA_N]) =
                    LDST128BITS(reg_a[1][j][0]);
            }
        }
    }
    
}

// In order to reduce bank conflicts, we will save the K(16x2=32)
// dimension by half according to the stage dimension. For example,
// stages=3, warp_tile_k=2, it will be saved as [3*2][BM][16].
// 128x128, mma2x4, warp4x4(64,32,32), stages, block swizzle, dsmem,
// k32 with reg double buffers
template <const int MMA_M = 16, const int MMA_N = 8, const int MMA_K = 16,
          const int MMA_TILE_M = 2, const int MMA_TILE_N = 4,
          const int WARP_TILE_M = 4, const int WARP_TILE_N = 4,
          const int WARP_TILE_K = 2, const int A_PAD = 0, const int B_PAD = 0,
          const int K_STAGE = 2, const bool BLOCK_SWIZZLE = true,
          const bool WARP_SWIZZLE = true>
__global__ void __launch_bounds__(256)
    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_v4_kernel(
        const half *__restrict__ A, const half *__restrict__ B,
        half *__restrict__ C, int M, int N, int K) {
  // BLOCK_SWIZZLE 0/1 control use block swizzle or not.
  const int bx = ((int)BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
  const int by = blockIdx.y;
  const int NUM_K_TILES = div_ceil(K, MMA_K * WARP_TILE_K);
  constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M; // 16*2*4=128
  constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N; // 8*4*4=128
  constexpr int BK = MMA_K;                            // 16x2=32

  extern __shared__ half smem[];
  half *s_a = smem;
  half *s_b = smem + K_STAGE * BM * (BK + A_PAD) * WARP_TILE_K;
  constexpr int s_a_stage_offset = BM * (BK + A_PAD); // 128x16
  constexpr int s_b_stage_offset = BK * (BN + B_PAD); // 16x128
  constexpr int s_a_mma_k_store_offset = K_STAGE * BM * (BK + A_PAD);
  constexpr int s_b_mma_k_store_offset = K_STAGE * BK * (BN + B_PAD);

  const int tid = threadIdx.y * blockDim.x + threadIdx.x; // within block
  const int warp_id = tid / WARP_SIZE; // 0~7 warp_id within block
  const int lane_id = tid % WARP_SIZE; // 0~31
  const int warp_m = warp_id % 2;      // 0,1
  const int warp_n = warp_id / 2;      // 0,1,2,3

  int load_smem_a_m = tid / 2;                 // row 0~127
  int load_smem_a_k = (tid % 2 == 0) ? 0 : 8;  // col 0,8
  int load_smem_b_k = tid / 16;                // row 0~15
  int load_smem_b_n = (tid % 16) * 8;          // col 0,8,16,...
  int load_gmem_a_m = by * BM + load_smem_a_m; // global row of a and c
  int load_gmem_b_n = bx * BN + load_smem_b_n; // global col of b and c
  if (load_gmem_a_m >= M || load_gmem_b_n >= N)
    return;

  uint32_t RC[WARP_TILE_M][WARP_TILE_N][2];
#pragma unroll
  for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      RC[i][j][0] = 0;
      RC[i][j][1] = 0;
    }
  }

  uint32_t smem_a_base_ptr = __cvta_generic_to_shared(s_a);
  uint32_t smem_b_base_ptr = __cvta_generic_to_shared(s_b);

#pragma unroll
  for (int k = 0; k < (K_STAGE - 1); ++k) { // 0, 1
    // k * WMMA_K, WMMA_K=16 -> (k << 4)
    int load_gmem_a_k = k * BK * WARP_TILE_K + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * BK * WARP_TILE_K + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

    uint32_t load_smem_a_ptr =
        (smem_a_base_ptr +
         (k * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) +
          swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
             sizeof(half));
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16); // MMA_K 0
    uint32_t load_smem_a_mma_k_ptr =
        (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
         (k * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) +
          swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
             sizeof(half));
    CP_ASYNC_CG(load_smem_a_mma_k_ptr, &A[load_gmem_a_addr + 16],
                16); // MMA_K 1

    uint32_t load_smem_b_ptr =
        (smem_b_base_ptr +
         (k * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n) *
             sizeof(half));
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

    int load_gmem_b_k_mma_k = k * BK * WARP_TILE_K + MMA_K + load_smem_b_k;
    int load_gmem_b_addr_mma_k = load_gmem_b_k_mma_k * N + load_gmem_b_n;
    uint32_t load_smem_b_mma_k_ptr =
        (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
         (k * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n) *
             sizeof(half));
    CP_ASYNC_CG(load_smem_b_mma_k_ptr, &B[load_gmem_b_addr_mma_k], 16);

    CP_ASYNC_COMMIT_GROUP();
  }

  CP_ASYNC_WAIT_GROUP(K_STAGE - 2); // s2->0, s3->1, s4->2
  __syncthreads();

  uint32_t RA[2][WARP_TILE_M][4];
  uint32_t RB[2][WARP_TILE_N][2];

  int reg_store_idx = 0;
  int reg_load_idx = 1;

  {
// ldmatrix for s_a, ldmatrix.trans for s_b.
// smem -> reg buffers 0, first MMA_K, 0~15
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16; // 0~15
      int lane_smem_a_k = (lane_id / 16) * 8;           // 0,8
      uint32_t lane_smem_a_ptr =
          (smem_a_base_ptr +
           (0 * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(half));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                  lane_smem_a_ptr);
    }

#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_k = lane_id % 16;  // 0~15, 0~15
      int lane_smem_b_n = warp_smem_b_n; // 0, MMA_N=8
      uint32_t lane_smem_b_ptr =
          (smem_b_base_ptr + (0 * s_b_stage_offset +
                              lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) *
                                 sizeof(half));
      // may use .x4.trans to load 4 matrix for reg double buffers at once?
      LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                    lane_smem_b_ptr);
    }
  }

#pragma unroll
  for (int k = (K_STAGE - 1); k < NUM_K_TILES; ++k) {
    reg_store_idx ^= 1;               // 0->1
    reg_load_idx ^= 1;                // 1->0
    int smem_sel = (k + 1) % K_STAGE; // s3 k 2->0, k 3->1, k 4->2...
    int smem_sel_next = k % K_STAGE;  // s3 k 2->2, k 3->0, k 4->1...

    // stage gmem -> smem
    int load_gmem_a_k = k * BK * WARP_TILE_K + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * BK * WARP_TILE_K + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

    uint32_t load_smem_a_ptr =
        (smem_a_base_ptr +
         (smem_sel_next * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) +
          swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
             sizeof(half));
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16); // MMA_K 0
    uint32_t load_smem_a_mma_k_ptr =
        (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
         (smem_sel_next * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) +
          swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
             sizeof(half));
    CP_ASYNC_CG(load_smem_a_mma_k_ptr, &A[load_gmem_a_addr + 16],
                16); // MMA_K 1

    uint32_t load_smem_b_ptr =
        (smem_b_base_ptr + (smem_sel_next * s_b_stage_offset +
                            load_smem_b_k * (BN + B_PAD) + load_smem_b_n) *
                               sizeof(half));
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

    int load_gmem_b_k_mma_k = k * BK * WARP_TILE_K + MMA_K + load_smem_b_k;
    int load_gmem_b_addr_mma_k = load_gmem_b_k_mma_k * N + load_gmem_b_n;
    uint32_t load_smem_b_mma_k_ptr =
        (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
         (smem_sel_next * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) +
          load_smem_b_n) *
             sizeof(half));
    CP_ASYNC_CG(load_smem_b_mma_k_ptr, &B[load_gmem_b_addr_mma_k], 16);
    CP_ASYNC_COMMIT_GROUP();

// ldmatrix for s_a, ldmatrix.trans for s_b.
// smem -> reg buffers 1, second MMA_K, 16~31
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16; // 0~15
      int lane_smem_a_k = (lane_id / 16) * 8;           // 0,8
      uint32_t lane_smem_a_ptr =
          (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
           (smem_sel * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(half));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                  lane_smem_a_ptr);
    }

#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_k = lane_id % 16;  // 0~15
      int lane_smem_b_n = warp_smem_b_n; // 0, MMA_N=8
      uint32_t lane_smem_b_ptr =
          (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
           (smem_sel * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) +
            lane_smem_b_n) *
               sizeof(half));
      // may use .x4.trans to load 4 matrix for reg double buffers at once?
      LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                    lane_smem_b_ptr);
    }

// MMA compute, first MMA_K
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        // Warp swizzle: Right -> Left -> Right -> Left
        int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
        HMMA16816(RC[i][j_s][0], RC[i][j_s][1], RA[reg_load_idx][i][0],
                  RA[reg_load_idx][i][1], RA[reg_load_idx][i][2],
                  RA[reg_load_idx][i][3], RB[reg_load_idx][j_s][0],
                  RB[reg_load_idx][j_s][1], RC[i][j_s][0], RC[i][j_s][1]);
      }
    }

    reg_store_idx ^= 1; // 1 -> 0
    reg_load_idx ^= 1;  // 0 -> 1
// MMA compute, second MMA_K
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        // Warp swizzle: Right -> Left -> Right -> Left
        int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
        HMMA16816(RC[i][j_s][0], RC[i][j_s][1], RA[reg_load_idx][i][0],
                  RA[reg_load_idx][i][1], RA[reg_load_idx][i][2],
                  RA[reg_load_idx][i][3], RB[reg_load_idx][j_s][0],
                  RB[reg_load_idx][j_s][1], RC[i][j_s][0], RC[i][j_s][1]);
      }
    }

    CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
    __syncthreads();

    // load next k iters to reg buffers.
    // smem -> reg buffers 0, first MMA_K, 0~15
    // int smem_sel_reg = (k + 2) % K_STAGE; // vs smem_sel k=2->(0)1, k=3->(1)2
    int smem_sel_reg =
        (smem_sel + 1) % K_STAGE; // vs smem_sel k=2->(0)1, k=3->(1)2
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16; // 0~15
      int lane_smem_a_k = (lane_id / 16) * 8;           // 0,8
      uint32_t lane_smem_a_ptr =
          (smem_a_base_ptr +
           (smem_sel_reg * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(half));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                  lane_smem_a_ptr);
    }

#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_k = lane_id % 16;  // 0~15, 0~15
      int lane_smem_b_n = warp_smem_b_n; // 0, MMA_N=8
      uint32_t lane_smem_b_ptr =
          (smem_b_base_ptr + (smem_sel_reg * s_b_stage_offset +
                              lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) *
                                 sizeof(half));
      // may use .x4.trans to load 4 matrix for reg double buffers at once?
      LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                    lane_smem_b_ptr);
    }
  }

  // make sure all memory issues ready.
  if constexpr ((K_STAGE - 2) > 0) {
    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
  }

  // processing last (K_STAGE-1) k iters.
  {
#pragma unroll
    for (int k = 0; k < (K_STAGE - 1); k++) {
      reg_store_idx ^= 1; // 0->1
      reg_load_idx ^= 1;  // 1->0

      int stage_sel = ((NUM_K_TILES - (K_STAGE - 1) + k) % K_STAGE);
// ldmatrix for s_a, ldmatrix.trans for s_b.
// smem -> reg buffers 1, second MMA_K
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
        int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
        int lane_smem_a_m = warp_smem_a_m + lane_id % 16; // 0~15
        int lane_smem_a_k = (lane_id / 16) * 8;           // 0,8
        uint32_t lane_smem_a_ptr =
            (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
             (stage_sel * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
              swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                 sizeof(half));
        LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                    RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                    lane_smem_a_ptr);
      }

#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
        int lane_smem_b_k = lane_id % 16;  // 0~15
        int lane_smem_b_n = warp_smem_b_n; // 0, MMA_N=8
        uint32_t lane_smem_b_ptr =
            (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
             (stage_sel * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) +
              lane_smem_b_n) *
                 sizeof(half));
        LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                      lane_smem_b_ptr);
      }

// MMA compute, first MMA_K
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
          // Warp swizzle: Right -> Left -> Right -> Left
          int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
          HMMA16816(RC[i][j_s][0], RC[i][j_s][1], RA[reg_load_idx][i][0],
                    RA[reg_load_idx][i][1], RA[reg_load_idx][i][2],
                    RA[reg_load_idx][i][3], RB[reg_load_idx][j_s][0],
                    RB[reg_load_idx][j_s][1], RC[i][j_s][0], RC[i][j_s][1]);
        }
      }

      reg_store_idx ^= 1; // 1 -> 0
      reg_load_idx ^= 1;  // 0 -> 1

// MMA compute, second MMA_K
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
          // Warp swizzle: Right -> Left -> Right -> Left
          int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
          HMMA16816(RC[i][j_s][0], RC[i][j_s][1], RA[reg_load_idx][i][0],
                    RA[reg_load_idx][i][1], RA[reg_load_idx][i][2],
                    RA[reg_load_idx][i][3], RB[reg_load_idx][j_s][0],
                    RB[reg_load_idx][j_s][1], RC[i][j_s][0], RC[i][j_s][1]);
        }
      }

      // load next k iters to reg buffers.
      // smem -> reg buffers 0, first MMA_K, 0~15
      // int stage_sel_reg = ((NUM_K_TILES - K_STAGE + k) % K_STAGE);
      int stage_sel_reg = (stage_sel + 1) % K_STAGE;
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
        int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
        int lane_smem_a_m = warp_smem_a_m + lane_id % 16; // 0~15
        int lane_smem_a_k = (lane_id / 16) * 8;           // 0,8
        uint32_t lane_smem_a_ptr =
            (smem_a_base_ptr +
             (stage_sel_reg * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
              swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                 sizeof(half));
        LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                    RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                    lane_smem_a_ptr);
      }

#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
        int lane_smem_b_k = lane_id % 16;  // 0~15, 0~15
        int lane_smem_b_n = warp_smem_b_n; // 0, MMA_N=8
        uint32_t lane_smem_b_ptr =
            (smem_b_base_ptr + (stage_sel_reg * s_b_stage_offset +
                                lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) *
                                   sizeof(half));
        LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                      lane_smem_b_ptr);
      }
    }
  }

  // collective store with reg reuse & warp shuffle
  for (int i = 0; i < WARP_TILE_M; ++i) {
// reuse RA[2][4][4] reg here, this may boost 0.3~0.5 TFLOPS up.
// may not put 'if' in N loop, it will crash the 'pragma unroll' hint ?
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      // How to use LDST128BITS here? __shfl_sync -> lane 0 -> store 8 half.
      // thus, we only need 8 memory issues with 128 bits after shfl_sync.
      RA[0][j][0] = RC[i][j][0];
      RA[1][j][0] = RC[i][j][1];
      RA[0][j][1] = __shfl_sync((0xffffffff), RC[i][j][0], lane_id + 1);
      RA[0][j][2] = __shfl_sync((0xffffffff), RC[i][j][0], lane_id + 2);
      RA[0][j][3] = __shfl_sync((0xffffffff), RC[i][j][0], lane_id + 3);
      RA[1][j][1] = __shfl_sync((0xffffffff), RC[i][j][1], lane_id + 1);
      RA[1][j][2] = __shfl_sync((0xffffffff), RC[i][j][1], lane_id + 2);
      RA[1][j][3] = __shfl_sync((0xffffffff), RC[i][j][1], lane_id + 3);
    }

    if (lane_id % 4 == 0) {
      int store_warp_smem_c_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int store_lane_gmem_c_m = by * BM + store_warp_smem_c_m + lane_id / 4;
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        int store_warp_smem_c_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
        int store_lane_gmem_c_n = bx * BN + store_warp_smem_c_n;
        int store_gmem_c_addr_0 = store_lane_gmem_c_m * N + store_lane_gmem_c_n;
        int store_gmem_c_addr_1 =
            (store_lane_gmem_c_m + 8) * N + store_lane_gmem_c_n;
        LDST128BITS(C[store_gmem_c_addr_0]) = LDST128BITS(RA[0][j][0]);
        LDST128BITS(C[store_gmem_c_addr_1]) = LDST128BITS(RA[1][j][0]);
      }
    }
  }
}