#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
using namespace nvcuda;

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
// gmem -> smem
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
// smem -> gmem: requires sm_90 or higher.
#define CP_ASYNC_BULK_COMMIT_GROUP()                                           \
  asm volatile("cp.async.bulk.commit_group;\n" ::)
#define CP_ASYNC_BULK_WAIT_ALL() asm volatile("cp.async.bulk.wait_all;\n" ::)
#define CP_ASYNC_BULK_WAIT_GROUP(n)                                            \
  asm volatile("cp.async.bulk.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_BULK(dst, src, bytes)                                         \
  asm volatile(                                                                \
      "cp.async.bulk.global.shared::cta.bulk_group.L2::128B [%0], [%1], "      \
      "%2;\n" ::"r"(dst),                                                      \
      "l"(src), "n"(bytes))
// ldmatrix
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
// stmatrix: requires sm_90 or higher.
#define STMATRIX_X1(addr, R)                                                   \
  asm volatile(                                                                \
      "stmatrix.sync.aligned.x1.m8n8.shared.b16 [%0], {%1};\n" ::"r"(addr),    \
      "r"(R))
#define STMATRIX_X2(addr, R0, R1)                                              \
  asm volatile(                                                                \
      "stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n" ::"r"(      \
          addr),                                                               \
      "r"(R0), "r"(R1))
#define STMATRIX_X4(addr, R0, R1, R2, R3)                                      \
  asm volatile(                                                                \
      "stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1, %2, %3, %4};\n" ::  \
          "r"(addr),                                                           \
      "r"(R0), "r"(R1), "r"(R2), "r"(R3))
#define STMATRIX_X1_T(addr, R)                                                 \
  asm volatile(                                                                \
      "stmatrix.sync.aligned.x1.trans.m8n8.shared.b16 [%0], {%1};\n" ::"r"(    \
          addr),                                                               \
      "r"(R))
#define STMATRIX_X2_T(addr, R0, R1)                                            \
  asm volatile(                                                                \
      "stmatrix.sync.aligned.x2.trans.m8n8.shared.b16 [%0], {%1, %2};\n" ::    \
          "r"(addr),                                                           \
      "r"(R0), "r"(R1))
#define STMATRIX_X4_T(addr, R0, R1, R2, R3)                                    \
  asm volatile(                                                                \
      "stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1, %2, %3, "     \
      "%4};\n" ::"r"(addr),                                                    \
      "r"(R0), "r"(R1), "r"(R2), "r"(R3))
// mma m16n8k16
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1)            \
  asm volatile(                                                                \
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, "  \
      "%4, %5}, {%6, %7}, {%8, %9};\n"                                         \
      : "=r"(RD0), "=r"(RD1)                                                   \
      : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0),  \
        "r"(RC1))

// warp 内每 4 个线程求最大�?
#define WARP_REDUCE_MAX_4(val)                                                 \
  do {                                                                         \
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 1));                     \
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 2));                     \
  } while (0)

// warp 内每 4 个线程求�?
#define WARP_REDUCE_SUM_4(val)                                                 \
  do {                                                                         \
    val += __shfl_xor_sync(0xffffffff, val, 1);                                \
    val += __shfl_xor_sync(0xffffffff, val, 2);                                \
  } while (0)
  
HOST_DEVICE_INLINE
int div_ceil(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }



template <
    const int kHeadDim,          // Headdim, 32,64,128
    const int kMmaAtomM,         // MMA Atom M, 16
    const int kMmaAtomN,         // MMA Atom N, 8
    const int kMmaAtomK,         // MMA Atom K, 16
    const int kWarpTileSeqLenQ = 1,  // 1, more values, M, Br=64*1=64, matmul M
    const int kWarpTileSeqLenK = 2 //
    >
__global__ void __launch_bounds__(WARP_SIZE)
    flash_attn_mma_naive_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    //Q.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //K.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //V.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //O.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //Q[QKV_head][Tr * Br][0]
    //K[QKV_head][0][0]
    //V[QKV_head][0][0]
    //O[QKV_head][Tr * Br][0]
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[Br][kHeadDim], s_k[Bc][kHeadDim], 
                    s_p[Br][Bc], s_v[Bc][kHeadDim];
    int lane_id = threadIdx.x;
    for(int g_r_dim = 0; g_r_dim < (kHeadDim * Br) / (WARP_SIZE * 8); g_r_dim ++){
      int row = lane_id / 2;
      int col = (lane_id % 2) * 8 + g_r_dim * 16;
      if (Tr * Br + row < QKV_seqlen) {
        LDST128BITS(s_q[row][col]) 
              = LDST128BITS(Q[Q_addr_offset + row * kHeadDim + col]);
      } else {
        float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
        LDST128BITS(s_q[row][col]) = zero;
      }
    }
    uint32_t R_Q[4];
    uint32_t R_K[2];
    
    // 初始化用于累�?P @ V 的结果的 R_O
    uint32_t R_O[kHeadDim / kMmaAtomN][2];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_O[i][0] = 0;
        R_O[i][1] = 0;
    }

    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2] = {{0, 0},{0, 0}};
      // g(K) -> s(K)
      for(int g_r_dim = 0; g_r_dim < (kHeadDim * Bc) / (WARP_SIZE * 8); g_r_dim ++){
        int row = lane_id / 2;
        int col = (lane_id % 2) * 8 + g_r_dim * 16;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_k[row][col]) 
                = LDST128BITS(K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_k[row][col]) = zero;
        }
      }
      //g(V) -> s(V)
      for(int g_r_dim = 0; g_r_dim < (kHeadDim * Bc) / (WARP_SIZE * 8); g_r_dim ++){
        int row = lane_id / 2;
        int col = (lane_id % 2) * 8 + g_r_dim * 16;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_v[row][col]) 
                = LDST128BITS(V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_v[row][col]) = zero;
        }
      }
      __syncthreads();
      //calculate Q@K^T
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomK; i_dim ++){
        //s -> r
        int q_row = lane_id % kMmaAtomM;
        int q_col = (int)((lane_id) / kMmaAtomM) * 8 + i_dim * kMmaAtomK;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        //
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN;
          int k_col = (int)(((lane_id) / kMmaAtomN) % 2) * 8 + i_dim * kMmaAtomK;
          //15-31 is free!
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);

          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
      }

      // --- 解析出多�?tile 的数�?(转成 float2) ---
      float2 f_res[kWarpTileSeqLenK][2];
      float scale = 1.0f / sqrtf((float)kHeadDim);
      
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0] = __half22float2(HALF2(R_S[k_tile][0]));
        f_res[k_tile][1] = __half22float2(HALF2(R_S[k_tile][1]));
        
        f_res[k_tile][0].x *= scale; f_res[k_tile][0].y *= scale;
        f_res[k_tile][1].x *= scale; f_res[k_tile][1].y *= scale;

        // 掩码越界部分
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        
        if (k_col_x >= QKV_seqlen) { f_res[k_tile][0].x = -INFINITY; f_res[k_tile][1].x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f_res[k_tile][0].y = -INFINITY; f_res[k_tile][1].y = -INFINITY; }
      }

      // --- 1. 计算本地线程的最大�?(横跨所有块) ---
      float m_row_0 = -INFINITY;
      float m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        m_row_0 = fmaxf(m_row_0, fmaxf(f_res[k_tile][0].x, f_res[k_tile][0].y));
        m_row_1 = fmaxf(m_row_1, fmaxf(f_res[k_tile][1].x, f_res[k_tile][1].y));
      }

      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);

      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = expf(row_max[1] - m_new_1); 
      
      // --- 2. 减去新最大值并逐元素求指数 ---
      // --- 3. 计算求和用于分母 ---
      float l_row_sum_0 = 0.0f;
      float l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0].x = expf(f_res[k_tile][0].x - m_new_0);
        f_res[k_tile][0].y = expf(f_res[k_tile][0].y - m_new_0);
        f_res[k_tile][1].x = expf(f_res[k_tile][1].x - m_new_1);
        f_res[k_tile][1].y = expf(f_res[k_tile][1].y - m_new_1);

        l_row_sum_0 += f_res[k_tile][0].x + f_res[k_tile][0].y;
        l_row_sum_1 += f_res[k_tile][1].x + f_res[k_tile][1].y;
      }

      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);

      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;

      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // 先把旧的 O 按新�?row_max 衰减，后�?HMMA 直接继续累加
      #pragma unroll
      for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        float2 f_o_0 = __half22float2(HALF2(R_O[i][0]));
        float2 f_o_1 = __half22float2(HALF2(R_O[i][1]));
        f_o_0.x *= exp_m_old_minus_m_new_0;
        f_o_0.y *= exp_m_old_minus_m_new_0;
        f_o_1.x *= exp_m_old_minus_m_new_1;
        f_o_1.y *= exp_m_old_minus_m_new_1;
        HALF2(R_O[i][0]) = __float22half2_rn(f_o_0);
        HALF2(R_O[i][1]) = __float22half2_rn(f_o_1);
      }

      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim ++){
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          // P 的形状是 16x(kWarpTileSeqLenK*8)，即 16xBc。每次取 16x16
          int p_row = lane_id % kMmaAtomM;
          int p_col = (int)((lane_id) / kMmaAtomM) * 8 + p_step * kMmaAtomK; 
          uint32_t p_addr = __cvta_generic_to_shared(&s_p[p_row][p_col]);
          LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], p_addr);

          // �?s_v 中加载对�?16x8 �?B (V 的维度是 Bc x kHeadDim)
          // V 行偏移为 p_step * kMmaAtomK (kMmaAtomK = 16)
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8 + i_dim * kMmaAtomN;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);

          // 计算 P @ V 
          HMMA16816(R_O[i_dim][0], R_O[i_dim][1], 
                    R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
                    R_K[0], R_K[1], 
                    R_O[i_dim][0], R_O[i_dim][1]);
        }
      }

      __syncthreads();

    }
    // 最后一次归一化后写回 HBM
    float inv_l_0 = __frcp_rn(row_l[0]);
    //快速求倒数近似值，得到 inv_l_0 �?inv_l_1
    float inv_l_1 = __frcp_rn(row_l[1]);

    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float2 f_o_0 = __half22float2(HALF2(R_O[i_dim][0]));
      float2 f_o_1 = __half22float2(HALF2(R_O[i_dim][1]));
      f_o_0.x *= inv_l_0;
      f_o_0.y *= inv_l_0;
      f_o_1.x *= inv_l_1;
      f_o_1.y *= inv_l_1;

      int o_row = lane_id / 4;
      int o_col = (lane_id % 4) * 2 + i_dim * kMmaAtomN;
      
      int g_row_o_0 = Tr * Br + o_row + 0;
      int g_row_o_8 = Tr * Br + o_row + 8;
      
      if (g_row_o_0 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }

  }



template <
    const int kHeadDim,          // Headdim, 32,64,128
    const int kMmaAtomM = 16,         // MMA Atom M, 16
    const int kMmaAtomN = 8,         // MMA Atom N, 8
    const int kMmaAtomK = 16,         // MMA Atom K, 16
    const int kMmaTileSeqLenQ = 4,   // 4, more MMA(warp), M=16*4=64, Q@K^T=[Br(M),
                                 // d(K)]@[d(K),  Bc(N)]
    const int kMmaTileSeqLenK = 1,   // 1, more MMA(warp), N=8*1 =8,  Q@K^T=[Br(M),
                                 // d(K)]@[d(K),  Bc(N)]这里最好是1，不然每行的数据会分布在不同的warp里面
    const int kWarpTileSeqLenQ = 1,  // 1, more values, M, Br=64*1=64, matmul M
    const int kWarpTileSeqLenK = 8 //  8,
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK)
    flash_attn_mma_41warp_18mma_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    //Q.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //K.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //V.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //O.shape = [QKV_head][QKV_seqlen][kHeadDim]
    //Q[QKV_head][Tr * Br][0]
    //K[QKV_head][0][0]
    //V[QKV_head][0][0]
    //O[QKV_head][Tr * Br][0]
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[Br][kHeadDim], s_k[Bc][kHeadDim], 
                    s_p[Br][Bc], s_v[Bc][kHeadDim];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQ = kHeadDim / kHalfPer128Bit; 
    constexpr int kItersQ = (Br * kHeadDim) / kHalfPer128Bit / NumThreads; 

    // g(Q) -> s(Q)
    #pragma unroll
    for (int iter = 0; iter < kItersQ; ++iter) {
      int vec_idx = iter * NumThreads + thread_id; 
      int row = vec_idx / kVecPerRowQ; 
      int col = (vec_idx % kVecPerRowQ) * kHalfPer128Bit;
      
      if (Tr * Br + row < QKV_seqlen) {
        LDST128BITS(s_q[row][col]) = LDST128BITS(Q[Q_addr_offset + row * kHeadDim + col]);
      } else {
        float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
        LDST128BITS(s_q[row][col]) = zero;
      }
    }
    uint32_t R_Q[4];
    uint32_t R_K[2];
    
    // 初始化用于累�?P @ V 的结果的 R_O
    uint32_t R_O[kHeadDim / kMmaAtomN][2];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_O[i][0] = 0;
        R_O[i][1] = 0;
    }

    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};
    
    constexpr int kVecPerRowK = kHeadDim / kHalfPer128Bit; 
    constexpr int kItersK = (Bc * kHeadDim) / kHalfPer128Bit / NumThreads; 
    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;
    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }
      // g(K) -> s(K)
      #pragma unroll
      for (int iter = 0; iter < kItersK; ++iter) {
        int vec_idx = iter * NumThreads + thread_id; 
        int row = vec_idx / kVecPerRowK; 
        int col = (vec_idx % kVecPerRowK) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_k[row][col]) = LDST128BITS(K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_k[row][col]) = zero;
        }
      }
      //g(V) -> s(V)
      #pragma unroll
      for (int iter = 0; iter < kItersK; ++iter) {
        int vec_idx = iter * NumThreads + thread_id; 
        int row = vec_idx / kVecPerRowK; 
        int col = (vec_idx % kVecPerRowK) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_v[row][col]) = LDST128BITS(V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_v[row][col]) = zero;
        }
      }
      __syncthreads();
      //calculate Q@K^T
      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomK; i_dim ++){
        //s -> r
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (int)((lane_id) / kMmaAtomM) * 8 + i_dim * kMmaAtomK;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        //
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = (int)(((lane_id) / kMmaAtomN) % 2) * 8 + i_dim * kMmaAtomK;
          //15-31 is free!
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);

          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
      }

      // --- 解析出多�?tile 的数�?(转成 float2) ---
      float2 f_res[kWarpTileSeqLenK][2];
      float scale = 1.0f / sqrtf((float)kHeadDim);
      
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0] = __half22float2(HALF2(R_S[k_tile][0]));
        f_res[k_tile][1] = __half22float2(HALF2(R_S[k_tile][1]));
        
        f_res[k_tile][0].x *= scale; f_res[k_tile][0].y *= scale;
        f_res[k_tile][1].x *= scale; f_res[k_tile][1].y *= scale;

        // 掩码越界部分
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        
        if (k_col_x >= QKV_seqlen) { f_res[k_tile][0].x = -INFINITY; f_res[k_tile][1].x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f_res[k_tile][0].y = -INFINITY; f_res[k_tile][1].y = -INFINITY; }
      }

      // --- 1. 计算本地线程的最大�?(横跨所有块) ---
      float m_row_0 = -INFINITY;
      float m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        m_row_0 = fmaxf(m_row_0, fmaxf(f_res[k_tile][0].x, f_res[k_tile][0].y));
        m_row_1 = fmaxf(m_row_1, fmaxf(f_res[k_tile][1].x, f_res[k_tile][1].y));
      }

      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);

      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = expf(row_max[1] - m_new_1); 
      
      // --- 2. 减去新最大值并逐元素求指数 ---
      // --- 3. 计算求和用于分母 ---
      float l_row_sum_0 = 0.0f;
      float l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0].x = expf(f_res[k_tile][0].x - m_new_0);
        f_res[k_tile][0].y = expf(f_res[k_tile][0].y - m_new_0);
        f_res[k_tile][1].x = expf(f_res[k_tile][1].x - m_new_1);
        f_res[k_tile][1].y = expf(f_res[k_tile][1].y - m_new_1);

        l_row_sum_0 += f_res[k_tile][0].x + f_res[k_tile][0].y;
        l_row_sum_1 += f_res[k_tile][1].x + f_res[k_tile][1].y;
      }

      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);

      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;

      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
       
      // --- 4. 转换�?f16 格式 (half2) 放回 R_S �?s_p �?---
      int p_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int p_col = (lane_id % 4) * 2;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        HALF2(R_S[k_tile][0]) = __float22half2_rn(f_res[k_tile][0]);
        HALF2(R_S[k_tile][1]) = __float22half2_rn(f_res[k_tile][1]);
        
        LDST32BITS(s_p[p_row][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][0]);
        LDST32BITS(s_p[p_row + 8][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][1]);
      }
      __syncthreads();

      // 先把旧的 O 按新�?row_max 衰减，后�?HMMA 直接继续累加
      #pragma unroll
      for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        float2 f_o_0 = __half22float2(HALF2(R_O[i][0]));
        float2 f_o_1 = __half22float2(HALF2(R_O[i][1]));
        f_o_0.x *= exp_m_old_minus_m_new_0;
        f_o_0.y *= exp_m_old_minus_m_new_0;
        f_o_1.x *= exp_m_old_minus_m_new_1;
        f_o_1.y *= exp_m_old_minus_m_new_1;
        HALF2(R_O[i][0]) = __float22half2_rn(f_o_0);
        HALF2(R_O[i][1]) = __float22half2_rn(f_o_1);
      }

      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim ++){
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          // P 的形状是 16x(kWarpTileSeqLenK*8)，即 16xBc。每次取 16x16
          int p_row = lane_id % kMmaAtomM + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
          int p_col = (int)((lane_id) / kMmaAtomM) * 8 + p_step * kMmaAtomK; 
          uint32_t p_addr = __cvta_generic_to_shared(&s_p[p_row][p_col]);
          LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], p_addr);

          // �?s_v 中加载对�?16x8 �?B (V 的维度是 Bc x kHeadDim)
          // V 行偏移为 p_step * kMmaAtomK (kMmaAtomK = 16)
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8 + i_dim * kMmaAtomN;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);

          // 计算 P @ V 
          HMMA16816(R_O[i_dim][0], R_O[i_dim][1], 
                    R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
                    R_K[0], R_K[1], 
                    R_O[i_dim][0], R_O[i_dim][1]);
        }
      }

      __syncthreads();

    }
    // 最后一次归一化后写回 HBM
    float inv_l_0 = __frcp_rn(row_l[0]);
    //快速求倒数近似值，得到 inv_l_0 �?inv_l_1
    float inv_l_1 = __frcp_rn(row_l[1]);

    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float2 f_o_0 = __half22float2(HALF2(R_O[i_dim][0]));
      float2 f_o_1 = __half22float2(HALF2(R_O[i_dim][1]));
      f_o_0.x *= inv_l_0;
      f_o_0.y *= inv_l_0;
      f_o_1.x *= inv_l_1;
      f_o_1.y *= inv_l_1;
      
      int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int o_col = (lane_id % 4) * 2 + i_dim * kMmaAtomN;
      
      int g_row_o_0 = Tr * Br + o_row + 0;
      int g_row_o_8 = Tr * Br + o_row + 8;
      
      if (g_row_o_0 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }

  }


// ============================================================================
// Optimized variant: A + B
//   A: __launch_bounds__(128, 2) — occupancy hint for better register allocation
//   B: __expf() replaces expf() — faster MUFU.EX2 instruction for softmax
// ============================================================================
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 4,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 8
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 2)
    flash_attn_mma_41warp_opt_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[Br][kHeadDim], s_k[Bc][kHeadDim], 
                    s_p[Br][Bc], s_v[Bc][kHeadDim];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQ = kHeadDim / kHalfPer128Bit; 
    constexpr int kItersQ = (Br * kHeadDim) / kHalfPer128Bit / NumThreads; 

    #pragma unroll
    for (int iter = 0; iter < kItersQ; ++iter) {
      int vec_idx = iter * NumThreads + thread_id; 
      int row = vec_idx / kVecPerRowQ; 
      int col = (vec_idx % kVecPerRowQ) * kHalfPer128Bit;
      if (Tr * Br + row < QKV_seqlen) {
        LDST128BITS(s_q[row][col]) = LDST128BITS(Q[Q_addr_offset + row * kHeadDim + col]);
      } else {
        float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
        LDST128BITS(s_q[row][col]) = zero;
      }
    }
    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_O[kHeadDim / kMmaAtomN][2];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_O[i][0] = 0;
        R_O[i][1] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};
    constexpr int kVecPerRowK = kHeadDim / kHalfPer128Bit; 
    constexpr int kItersK = (Bc * kHeadDim) / kHalfPer128Bit / NumThreads; 
    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;
    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }
      #pragma unroll
      for (int iter = 0; iter < kItersK; ++iter) {
        int vec_idx = iter * NumThreads + thread_id; 
        int row = vec_idx / kVecPerRowK; 
        int col = (vec_idx % kVecPerRowK) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_k[row][col]) = LDST128BITS(K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_k[row][col]) = zero;
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersK; ++iter) {
        int vec_idx = iter * NumThreads + thread_id; 
        int row = vec_idx / kVecPerRowK; 
        int col = (vec_idx % kVecPerRowK) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_v[row][col]) = LDST128BITS(V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_v[row][col]) = zero;
        }
      }
      __syncthreads();
      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomK; i_dim ++){
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (int)((lane_id) / kMmaAtomM) * 8 + i_dim * kMmaAtomK;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = (int)(((lane_id) / kMmaAtomN) % 2) * 8 + i_dim * kMmaAtomK;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
      }
      float2 f_res[kWarpTileSeqLenK][2];
      float scale = 1.0f / sqrtf((float)kHeadDim);
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0] = __half22float2(HALF2(R_S[k_tile][0]));
        f_res[k_tile][1] = __half22float2(HALF2(R_S[k_tile][1]));
        f_res[k_tile][0].x *= scale; f_res[k_tile][0].y *= scale;
        f_res[k_tile][1].x *= scale; f_res[k_tile][1].y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f_res[k_tile][0].x = -INFINITY; f_res[k_tile][1].x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f_res[k_tile][0].y = -INFINITY; f_res[k_tile][1].y = -INFINITY; }
      }
      float m_row_0 = -INFINITY;
      float m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        m_row_0 = fmaxf(m_row_0, fmaxf(f_res[k_tile][0].x, f_res[k_tile][0].y));
        m_row_1 = fmaxf(m_row_1, fmaxf(f_res[k_tile][1].x, f_res[k_tile][1].y));
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f;
      float l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0].x = __expf(f_res[k_tile][0].x - m_new_0);
        f_res[k_tile][0].y = __expf(f_res[k_tile][0].y - m_new_0);
        f_res[k_tile][1].x = __expf(f_res[k_tile][1].x - m_new_1);
        f_res[k_tile][1].y = __expf(f_res[k_tile][1].y - m_new_1);
        l_row_sum_0 += f_res[k_tile][0].x + f_res[k_tile][0].y;
        l_row_sum_1 += f_res[k_tile][1].x + f_res[k_tile][1].y;
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      int p_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int p_col = (lane_id % 4) * 2;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        HALF2(R_S[k_tile][0]) = __float22half2_rn(f_res[k_tile][0]);
        HALF2(R_S[k_tile][1]) = __float22half2_rn(f_res[k_tile][1]);
        LDST32BITS(s_p[p_row][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][0]);
        LDST32BITS(s_p[p_row + 8][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][1]);
      }
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        float2 f_o_0 = __half22float2(HALF2(R_O[i][0]));
        float2 f_o_1 = __half22float2(HALF2(R_O[i][1]));
        f_o_0.x *= exp_m_old_minus_m_new_0;
        f_o_0.y *= exp_m_old_minus_m_new_0;
        f_o_1.x *= exp_m_old_minus_m_new_1;
        f_o_1.y *= exp_m_old_minus_m_new_1;
        HALF2(R_O[i][0]) = __float22half2_rn(f_o_0);
        HALF2(R_O[i][1]) = __float22half2_rn(f_o_1);
      }
      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim ++){
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int p_row2 = lane_id % kMmaAtomM + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
          int p_col2 = (int)((lane_id) / kMmaAtomM) * 8 + p_step * kMmaAtomK; 
          uint32_t p_addr2 = __cvta_generic_to_shared(&s_p[p_row2][p_col2]);
          LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], p_addr2);
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8 + i_dim * kMmaAtomN;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          HMMA16816(R_O[i_dim][0], R_O[i_dim][1], 
                    R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
                    R_K[0], R_K[1], 
                    R_O[i_dim][0], R_O[i_dim][1]);
        }
      }
      __syncthreads();
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float2 f_o_0 = __half22float2(HALF2(R_O[i_dim][0]));
      float2 f_o_1 = __half22float2(HALF2(R_O[i_dim][1]));
      f_o_0.x *= inv_l_0;
      f_o_0.y *= inv_l_0;
      f_o_1.x *= inv_l_1;
      f_o_1.y *= inv_l_1;
      int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int o_col = (lane_id % 4) * 2 + i_dim * kMmaAtomN;
      int g_row_o_0 = Tr * Br + o_row + 0;
      int g_row_o_8 = Tr * Br + o_row + 8;
      if (g_row_o_0 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }
  }


// ============================================================================
// Tiled variant: reduced shared memory via Q/K tiling
//   s_q[Br][kMmaAtomK], s_k[Bc][kMmaAtomK] instead of full kHeadDim
//   Q/K loaded per i_dim iteration inside the loop
//   + __launch_bounds__(128, 2) + __expf inherited from opt
//   expected 28KB shared → 2x occupancy @ hd=128
// ============================================================================
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 4,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 8
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 2)
    flash_attn_mma_41warp_tiled_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[Br][kMmaAtomK], s_k[Bc][kMmaAtomK], 
                    s_p[Br][Bc], s_v[Bc][kHeadDim];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowK = kHeadDim / kHalfPer128Bit;
    constexpr int kItersK = (Bc * kHeadDim) / kHalfPer128Bit / NumThreads;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_O[kHeadDim / kMmaAtomN][2];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_O[i][0] = 0;
        R_O[i][1] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;
    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }
      #pragma unroll
      for (int iter = 0; iter < kItersK; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowK;
        int col = (vec_idx % kVecPerRowK) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_v[row][col]) = LDST128BITS(V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_v[row][col]) = zero;
        }
      }
      __syncthreads();
      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomK; i_dim ++){
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            LDST128BITS(s_q[row][col]) = LDST128BITS(Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col]);
          } else {
            float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
            LDST128BITS(s_q[row][col]) = zero;
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            LDST128BITS(s_k[row][col]) = LDST128BITS(K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col]);
          } else {
            float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
            LDST128BITS(s_k[row][col]) = zero;
          }
        }
        __syncthreads();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (int)((lane_id) / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = (int)(((lane_id) / kMmaAtomN) % 2) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      } 
      float2 f_res[kWarpTileSeqLenK][2];
      float scale = 1.0f / sqrtf((float)kHeadDim);
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0] = __half22float2(HALF2(R_S[k_tile][0]));
        f_res[k_tile][1] = __half22float2(HALF2(R_S[k_tile][1]));
        f_res[k_tile][0].x *= scale; f_res[k_tile][0].y *= scale;
        f_res[k_tile][1].x *= scale; f_res[k_tile][1].y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f_res[k_tile][0].x = -INFINITY; f_res[k_tile][1].x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f_res[k_tile][0].y = -INFINITY; f_res[k_tile][1].y = -INFINITY; }
      }
      float m_row_0 = -INFINITY;
      float m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        m_row_0 = fmaxf(m_row_0, fmaxf(f_res[k_tile][0].x, f_res[k_tile][0].y));
        m_row_1 = fmaxf(m_row_1, fmaxf(f_res[k_tile][1].x, f_res[k_tile][1].y));
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f;
      float l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        f_res[k_tile][0].x = __expf(f_res[k_tile][0].x - m_new_0);
        f_res[k_tile][0].y = __expf(f_res[k_tile][0].y - m_new_0);
        f_res[k_tile][1].x = __expf(f_res[k_tile][1].x - m_new_1);
        f_res[k_tile][1].y = __expf(f_res[k_tile][1].y - m_new_1);
        l_row_sum_0 += f_res[k_tile][0].x + f_res[k_tile][0].y;
        l_row_sum_1 += f_res[k_tile][1].x + f_res[k_tile][1].y;
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      int p_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int p_col = (lane_id % 4) * 2;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        HALF2(R_S[k_tile][0]) = __float22half2_rn(f_res[k_tile][0]);
        HALF2(R_S[k_tile][1]) = __float22half2_rn(f_res[k_tile][1]);
        LDST32BITS(s_p[p_row][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][0]);
        LDST32BITS(s_p[p_row + 8][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][1]);
      }
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        float2 f_o_0 = __half22float2(HALF2(R_O[i][0]));
        float2 f_o_1 = __half22float2(HALF2(R_O[i][1]));
        f_o_0.x *= exp_m_old_minus_m_new_0;
        f_o_0.y *= exp_m_old_minus_m_new_0;
        f_o_1.x *= exp_m_old_minus_m_new_1;
        f_o_1.y *= exp_m_old_minus_m_new_1;
        HALF2(R_O[i][0]) = __float22half2_rn(f_o_0);
        HALF2(R_O[i][1]) = __float22half2_rn(f_o_1);
      }
      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim ++){
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int p_row2 = lane_id % kMmaAtomM + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
          int p_col2 = (int)((lane_id) / kMmaAtomM) * 8 + p_step * kMmaAtomK; 
          uint32_t p_addr2 = __cvta_generic_to_shared(&s_p[p_row2][p_col2]);
          LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], p_addr2);
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8 + i_dim * kMmaAtomN;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          HMMA16816(R_O[i_dim][0], R_O[i_dim][1], 
                    R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
                    R_K[0], R_K[1], 
                    R_O[i_dim][0], R_O[i_dim][1]);
        }
      }
      __syncthreads();
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float2 f_o_0 = __half22float2(HALF2(R_O[i_dim][0]));
      float2 f_o_1 = __half22float2(HALF2(R_O[i_dim][1]));
      f_o_0.x *= inv_l_0;
      f_o_0.y *= inv_l_0;
      f_o_1.x *= inv_l_1;
      f_o_1.y *= inv_l_1;
      int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int o_col = (lane_id % 4) * 2 + i_dim * kMmaAtomN;
      int g_row_o_0 = Tr * Br + o_row + 0;
      int g_row_o_8 = Tr * Br + o_row + 8;
      if (g_row_o_0 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }
  }


// ============================================================================
// Tiled v2: same shared-memory tiling as v1 + 2-pass softmax (no f_res array)
//   softmax pass A: R_S -> float -> scale -> mask -> max -> m_new -> exp_scale
//   softmax pass B: R_S -> float -> scale -> mask -> exp_rn(x-m_new) -> sum + write s_p
//   eliminates f_res[kWarpTileSeqLenK][2] (32 float registers)
//   expected ~28 fewer registers vs tiled v1
// ============================================================================
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 4,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 8
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 2)
    flash_attn_mma_41warp_tiled_v2_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[Br][kMmaAtomK], s_k[Bc][kMmaAtomK], 
                    s_p[Br][Bc], s_v[Bc][kHeadDim];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowK = kHeadDim / kHalfPer128Bit;
    constexpr int kItersK = (Bc * kHeadDim) / kHalfPer128Bit / NumThreads;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_O[kHeadDim / kMmaAtomN][2];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_O[i][0] = 0;
        R_O[i][1] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;
    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }
      #pragma unroll
      for (int iter = 0; iter < kItersK; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowK;
        int col = (vec_idx % kVecPerRowK) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          LDST128BITS(s_v[row][col]) = LDST128BITS(V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + col]);
        } else {
          float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
          LDST128BITS(s_v[row][col]) = zero;
        }
      }
      __syncthreads();
      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomK; i_dim ++){
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            LDST128BITS(s_q[row][col]) = LDST128BITS(Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col]);
          } else {
            float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
            LDST128BITS(s_q[row][col]) = zero;
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            LDST128BITS(s_k[row][col]) = LDST128BITS(K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col]);
          } else {
            float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
            LDST128BITS(s_k[row][col]) = zero;
          }
        }
        __syncthreads();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (int)((lane_id) / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = (int)(((lane_id) / kMmaAtomN) % 2) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }
      float scale = 1.0f / sqrtf((float)kHeadDim);
      // PASS A: row max (no f_res array)
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        float2 f0 = __half22float2(HALF2(R_S[k_tile][0]));
        float2 f1 = __half22float2(HALF2(R_S[k_tile][1]));
        f0.x *= scale; f0.y *= scale; f1.x *= scale; f1.y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f0.x = -INFINITY; f1.x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f0.y = -INFINITY; f1.y = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, fmaxf(f0.x, f0.y));
        m_row_1 = fmaxf(m_row_1, fmaxf(f1.x, f1.y));
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      // PASS B: exp + sum + write s_p (no f_res array)
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      int p_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int p_col = (lane_id % 4) * 2;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        float2 f0 = __half22float2(HALF2(R_S[k_tile][0]));
        float2 f1 = __half22float2(HALF2(R_S[k_tile][1]));
        f0.x *= scale; f0.y *= scale; f1.x *= scale; f1.y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f0.x = -INFINITY; f1.x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f0.y = -INFINITY; f1.y = -INFINITY; }
        f0.x = __expf(f0.x - m_new_0);
        f0.y = __expf(f0.y - m_new_0);
        f1.x = __expf(f1.x - m_new_1);
        f1.y = __expf(f1.y - m_new_1);
        l_row_sum_0 += f0.x + f0.y;
        l_row_sum_1 += f1.x + f1.y;
        HALF2(R_S[k_tile][0]) = __float22half2_rn(f0);
        HALF2(R_S[k_tile][1]) = __float22half2_rn(f1);
        LDST32BITS(s_p[p_row][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][0]);
        LDST32BITS(s_p[p_row + 8][p_col + k_tile * 8]) = LDST32BITS(R_S[k_tile][1]);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        float2 f_o_0 = __half22float2(HALF2(R_O[i][0]));
        float2 f_o_1 = __half22float2(HALF2(R_O[i][1]));
        f_o_0.x *= exp_m_old_minus_m_new_0;
        f_o_0.y *= exp_m_old_minus_m_new_0;
        f_o_1.x *= exp_m_old_minus_m_new_1;
        f_o_1.y *= exp_m_old_minus_m_new_1;
        HALF2(R_O[i][0]) = __float22half2_rn(f_o_0);
        HALF2(R_O[i][1]) = __float22half2_rn(f_o_1);
      }
      #pragma unroll
      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim ++){
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int p_row2 = lane_id % kMmaAtomM + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
          int p_col2 = (int)((lane_id) / kMmaAtomM) * 8 + p_step * kMmaAtomK; 
          uint32_t p_addr2 = __cvta_generic_to_shared(&s_p[p_row2][p_col2]);
          LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], p_addr2);
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8 + i_dim * kMmaAtomN;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          HMMA16816(R_O[i_dim][0], R_O[i_dim][1], 
                    R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
                    R_K[0], R_K[1], 
                    R_O[i_dim][0], R_O[i_dim][1]);
        }
      }
      __syncthreads();
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float2 f_o_0 = __half22float2(HALF2(R_O[i_dim][0]));
      float2 f_o_1 = __half22float2(HALF2(R_O[i_dim][1]));
      f_o_0.x *= inv_l_0;
      f_o_0.y *= inv_l_0;
      f_o_1.x *= inv_l_1;
      f_o_1.y *= inv_l_1;
      int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int o_col = (lane_id % 4) * 2 + i_dim * kMmaAtomN;
      int g_row_o_0 = Tr * Br + o_row + 0;
      int g_row_o_8 = Tr * Br + o_row + 8;
      if (g_row_o_0 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }
  }


// ============================================================================


// ============================================================================
// pipeV: s_p eliminated, R_S as P@V A operand, V pipeline, QK pipeline
//   Br=64, 4 warps, 128 threads, smem ~10KB, ~149 regs
// ============================================================================
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 4,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 8,
    const int kStage = 2
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 2)
    flash_attn_mma_41warp_tiled_pipeV_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[kStage][Br][kMmaAtomK], s_k[kStage][Bc][kMmaAtomK], 
                    s_v[kStage][Bc][kMmaAtomN];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowVT = kMmaAtomN / kHalfPer128Bit;
    constexpr int kItersVT = (Bc * kMmaAtomN + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kQKTiles = kHeadDim / kMmaAtomK;
    constexpr int kPVTiles = kHeadDim / kMmaAtomN;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_O[kHeadDim / kMmaAtomN][2];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_O[i][0] = 0;
        R_O[i][1] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;

    // Pre-zero all pipeline stages for Q/K/V
    #pragma unroll
    for (int s = 0; s < kStage; s++) {
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        LDST128BITS(s_q[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        LDST128BITS(s_k[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc)
          LDST128BITS(s_v[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
    }
    __syncthreads();

    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }

      // === QK PIPELINE: Prologue (load Q_0/K_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        if (Tr * Br + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_q[0][row][col]);
          CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_k[0][row][col]);
          CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === QK PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kQKTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_q[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_k[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === QK PIPELINE: Epilogue (last tile) ===
      {
        int comp_s = (kQKTiles - 1) & 1;
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }

      // === SOFTMAX 2-pass ===
      float scale = 1.0f / sqrtf((float)kHeadDim);
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        float2 f0 = __half22float2(HALF2(R_S[k_tile][0]));
        float2 f1 = __half22float2(HALF2(R_S[k_tile][1]));
        f0.x *= scale; f0.y *= scale; f1.x *= scale; f1.y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f0.x = -INFINITY; f1.x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f0.y = -INFINITY; f1.y = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, fmaxf(f0.x, f0.y));
        m_row_1 = fmaxf(m_row_1, fmaxf(f1.x, f1.y));
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        float2 f0 = __half22float2(HALF2(R_S[k_tile][0]));
        float2 f1 = __half22float2(HALF2(R_S[k_tile][1]));
        f0.x *= scale; f0.y *= scale; f1.x *= scale; f1.y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f0.x = -INFINITY; f1.x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f0.y = -INFINITY; f1.y = -INFINITY; }
        f0.x = __expf(f0.x - m_new_0);
        f0.y = __expf(f0.y - m_new_0);
        f1.x = __expf(f1.x - m_new_1);
        f1.y = __expf(f1.y - m_new_1);
        l_row_sum_0 += f0.x + f0.y;
        l_row_sum_1 += f1.x + f1.y;
        HALF2(R_S[k_tile][0]) = __float22half2_rn(f0);
        HALF2(R_S[k_tile][1]) = __float22half2_rn(f1);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // O rescale
      #pragma unroll
      for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        float2 f_o_0 = __half22float2(HALF2(R_O[i][0]));
        float2 f_o_1 = __half22float2(HALF2(R_O[i][1]));
        f_o_0.x *= exp_m_old_minus_m_new_0;
        f_o_0.y *= exp_m_old_minus_m_new_0;
        f_o_1.x *= exp_m_old_minus_m_new_1;
        f_o_1.y *= exp_m_old_minus_m_new_1;
        HALF2(R_O[i][0]) = __float22half2_rn(f_o_0);
        HALF2(R_O[i][1]) = __float22half2_rn(f_o_1);
      }

      // === V PIPELINE: Prologue (load V_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc && j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_v[0][row][col]);
          CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomN + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === V PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kPVTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersVT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowVT;
          int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
          if (row < Bc && j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_v[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomN + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        // Compute P@V for i_dim-1 from stage[comp_s]
        int o_idx = i_dim - 1;
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          HMMA16816(R_O[o_idx][0], R_O[o_idx][1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    R_O[o_idx][0], R_O[o_idx][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === V PIPELINE: Epilogue (last P@V tile) ===
      {
        int comp_s = (kPVTiles - 1) & 1;
        int o_idx = kPVTiles - 1;
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          HMMA16816(R_O[o_idx][0], R_O[o_idx][1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    R_O[o_idx][0], R_O[o_idx][1]);
        }
        __syncthreads();
      }
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float2 f_o_0 = __half22float2(HALF2(R_O[i_dim][0]));
      float2 f_o_1 = __half22float2(HALF2(R_O[i_dim][1]));
      f_o_0.x *= inv_l_0;
      f_o_0.y *= inv_l_0;
      f_o_1.x *= inv_l_1;
      f_o_1.y *= inv_l_1;
      int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int o_col = (lane_id % 4) * 2 + i_dim * kMmaAtomN;
      int g_row_o_0 = Tr * Br + o_row + 0;
      int g_row_o_8 = Tr * Br + o_row + 8;
      if (g_row_o_0 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }
  }
// pipeV: s_p eliminated, R_S as P@V A operand, V pipeline, QK pipeline
//   Br=64, 4 warps, 128 threads, smem ~10KB, ~149 regs
// ============================================================================
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 4,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 8,
    const int kStage = 2
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 2)
    flash_attn_mma_41warp_tiled_pipeV_fp32_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[kStage][Br][kMmaAtomK], s_k[kStage][Bc][kMmaAtomK], 
                    s_v[kStage][Bc][kMmaAtomN];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowVT = kMmaAtomN / kHalfPer128Bit;
    constexpr int kItersVT = (Bc * kMmaAtomN + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kQKTiles = kHeadDim / kMmaAtomK;
    constexpr int kPVTiles = kHeadDim / kMmaAtomN;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_D[kHeadDim / kMmaAtomN][4];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_D[i][0] = 0; R_D[i][1] = 0; R_D[i][2] = 0; R_D[i][3] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;

    // Pre-zero all pipeline stages for Q/K/V
    #pragma unroll
    for (int s = 0; s < kStage; s++) {
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        LDST128BITS(s_q[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        LDST128BITS(s_k[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc)
          LDST128BITS(s_v[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
    }
    __syncthreads();

    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }

      // === QK PIPELINE: Prologue (load Q_0/K_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        if (Tr * Br + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_q[0][row][col]);
          CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_k[0][row][col]);
          CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === QK PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kQKTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_q[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_k[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === QK PIPELINE: Epilogue (last tile) ===
      {
        int comp_s = (kQKTiles - 1) & 1;
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }

      // === SOFTMAX 2-pass ===
      float scale = 1.0f / sqrtf((float)kHeadDim);
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        float2 f0 = __half22float2(HALF2(R_S[k_tile][0]));
        float2 f1 = __half22float2(HALF2(R_S[k_tile][1]));
        f0.x *= scale; f0.y *= scale; f1.x *= scale; f1.y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f0.x = -INFINITY; f1.x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f0.y = -INFINITY; f1.y = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, fmaxf(f0.x, f0.y));
        m_row_1 = fmaxf(m_row_1, fmaxf(f1.x, f1.y));
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        float2 f0 = __half22float2(HALF2(R_S[k_tile][0]));
        float2 f1 = __half22float2(HALF2(R_S[k_tile][1]));
        f0.x *= scale; f0.y *= scale; f1.x *= scale; f1.y *= scale;
        int k_col_x = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int k_col_y = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (k_col_x >= QKV_seqlen) { f0.x = -INFINITY; f1.x = -INFINITY; }
        if (k_col_y >= QKV_seqlen) { f0.y = -INFINITY; f1.y = -INFINITY; }
        f0.x = __expf(f0.x - m_new_0);
        f0.y = __expf(f0.y - m_new_0);
        f1.x = __expf(f1.x - m_new_1);
        f1.y = __expf(f1.y - m_new_1);
        l_row_sum_0 += f0.x + f0.y;
        l_row_sum_1 += f1.x + f1.y;
        HALF2(R_S[k_tile][0]) = __float22half2_rn(f0);
        HALF2(R_S[k_tile][1]) = __float22half2_rn(f1);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // FP32 rescale fused into V pipeline

      // === V PIPELINE: Prologue (load V_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc && j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_v[0][row][col]);
          CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomN + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === V PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kPVTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersVT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowVT;
          int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
          if (row < Bc && j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_v[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomN + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int o_idx = i_dim - 1;
        // Rescale R_D once for this Tc iteration
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === V PIPELINE: Epilogue (last P@V tile) ===
      {
        int comp_s = (kPVTiles - 1) & 1;
        int o_idx = kPVTiles - 1;
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        __syncthreads();
      }
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float* fd = reinterpret_cast<float*>(&R_D[i_dim][0]);
      float2 f_o_0 = {fd[0] * inv_l_0, fd[1] * inv_l_0};
      float2 f_o_1 = {fd[2] * inv_l_1, fd[3] * inv_l_1};
      int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
      int o_col = (lane_id % 4) * 2 + i_dim * kMmaAtomN;
      int g_row_o_0 = Tr * Br + o_row + 0;
      int g_row_o_8 = Tr * Br + o_row + 8;
      if (g_row_o_0 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < QKV_seqlen) {
        LDST32BITS(O[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }
  }
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 4,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 8,
    const int kStage = 2
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 2)
    flash_attn_mma_41warp_tiled_pipeV_fhs_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[kStage][Br][kMmaAtomK], s_k[kStage][Bc][kMmaAtomK], 
                    s_v[kStage][Bc][kMmaAtomN];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK) / kHalfPer128Bit / NumThreads;
    constexpr int kVecPerRowVT = kMmaAtomN / kHalfPer128Bit;
    constexpr int kItersVT = (Bc * kMmaAtomN + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kQKTiles = kHeadDim / kMmaAtomK;
    constexpr int kPVTiles = kHeadDim / kMmaAtomN;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_D[kHeadDim / kMmaAtomN][4];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_D[i][0] = 0; R_D[i][1] = 0; R_D[i][2] = 0; R_D[i][3] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;

    // Pre-zero all pipeline stages for Q/K/V
    #pragma unroll
    for (int s = 0; s < kStage; s++) {
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        LDST128BITS(s_q[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        LDST128BITS(s_k[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc)
          LDST128BITS(s_v[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
    }
    __syncthreads();

    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }

      // === QK PIPELINE: Prologue (load Q_0/K_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        if (Tr * Br + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_q[0][row][col]);
          CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_k[0][row][col]);
          CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === QK PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kQKTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_q[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_k[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === QK PIPELINE: Epilogue (last tile) ===
      {
        int comp_s = (kQKTiles - 1) & 1;
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }

      // === SOFTMAX 2-pass ===
      float scale = 1.0f / sqrtf((float)kHeadDim);
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s0 = __half2float(__hmax(hp[0], hp[1])) * scale;
        float s1 = __half2float(__hmax(hp[2], hp[3])) * scale;
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s0 = -INFINITY; }
        if (ky >= QKV_seqlen) { s1 = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, s0);
        m_row_1 = fmaxf(m_row_1, s1);
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s00 = __expf(__fmaf_rn(__half2float(hp[0]), scale, -m_new_0));
        float s01 = __expf(__fmaf_rn(__half2float(hp[1]), scale, -m_new_0));
        float s10 = __expf(__fmaf_rn(__half2float(hp[2]), scale, -m_new_1));
        float s11 = __expf(__fmaf_rn(__half2float(hp[3]), scale, -m_new_1));
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s00 = 0.0f; s10 = 0.0f; }
        if (ky >= QKV_seqlen) { s01 = 0.0f; s11 = 0.0f; }
        l_row_sum_0 += s00 + s01;
        l_row_sum_1 += s10 + s11;
        hp[0] = __float2half_rn(s00); hp[1] = __float2half_rn(s01);
        hp[2] = __float2half_rn(s10); hp[3] = __float2half_rn(s11);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // FP32 rescale fused into V pipeline

      // === V PIPELINE: Prologue (load V_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc && j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_v[0][row][col]);
          CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomN + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === V PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kPVTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersVT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowVT;
          int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
          if (row < Bc && j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_v[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomN + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int o_idx = i_dim - 1;
        // Rescale R_D once for this Tc iteration
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === V PIPELINE: Epilogue (last P@V tile) ===
      {
        int comp_s = (kPVTiles - 1) & 1;
        int o_idx = kPVTiles - 1;
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        __syncthreads();
      }
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float* fd = reinterpret_cast<float*>(&R_D[i_dim][0]);
      half2 h0 = __float22half2_rn({fd[0]*inv_l_0, fd[1]*inv_l_0});
      half2 h1 = __float22half2_rn({fd[2]*inv_l_1, fd[3]*inv_l_1});
      uint32_t my0 = *reinterpret_cast<uint32_t*>(&h0);
      uint32_t my1 = *reinterpret_cast<uint32_t*>(&h1);
      uint32_t b0[4], b1[4];
      b0[0]=my0; b0[1]=__shfl_sync(0xffffffff,my0,lane_id+1,4); b0[2]=__shfl_sync(0xffffffff,my0,lane_id+2,4); b0[3]=__shfl_sync(0xffffffff,my0,lane_id+3,4);
      b1[0]=my1; b1[1]=__shfl_sync(0xffffffff,my1,lane_id+1,4); b1[2]=__shfl_sync(0xffffffff,my1,lane_id+2,4); b1[3]=__shfl_sync(0xffffffff,my1,lane_id+3,4);
      if (lane_id % 4 == 0) {
        int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
        int o_col = 0 + i_dim * kMmaAtomN;
        int g0 = Tr * Br + o_row, g8 = Tr * Br + o_row + 8;
        if (g0 < QKV_seqlen) LDST128BITS(O[O_addr_offset + o_row * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b0[0]);
        if (g8 < QKV_seqlen) LDST128BITS(O[O_addr_offset + (o_row+8) * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b1[0]);
      }
    }
  }

// === [8warp-fhs] 8-warp + FP32 + __hmax + shuffle store ===
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 8,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 8,
    const int kStage = 2
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 1)
    flash_attn_mma_41warp_tiled_8warp_fhs_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[kStage][Br][kMmaAtomK], s_k[kStage][Bc][kMmaAtomK], 
                    s_v[kStage][Bc][kMmaAtomN];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowVT = kMmaAtomN / kHalfPer128Bit;
    constexpr int kItersVT = (Bc * kMmaAtomN + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kQKTiles = kHeadDim / kMmaAtomK;
    constexpr int kPVTiles = kHeadDim / kMmaAtomN;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_D[kHeadDim / kMmaAtomN][4];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_D[i][0] = 0; R_D[i][1] = 0; R_D[i][2] = 0; R_D[i][3] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;

    // Pre-zero all pipeline stages for Q/K/V
    #pragma unroll
    for (int s = 0; s < kStage; s++) {
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        LDST128BITS(s_q[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        LDST128BITS(s_k[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc)
          LDST128BITS(s_v[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
    }
    __syncthreads();

    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }

      // === QK PIPELINE: Prologue (load Q_0/K_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        if (Tr * Br + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_q[0][row][col]);
          CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_k[0][row][col]);
          CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === QK PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kQKTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_q[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_k[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === QK PIPELINE: Epilogue (last tile) ===
      {
        int comp_s = (kQKTiles - 1) & 1;
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }

      // === SOFTMAX 2-pass ===
      float scale = 1.0f / sqrtf((float)kHeadDim);
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s0 = __half2float(__hmax(hp[0], hp[1])) * scale;
        float s1 = __half2float(__hmax(hp[2], hp[3])) * scale;
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s0 = -INFINITY; }
        if (ky >= QKV_seqlen) { s1 = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, s0);
        m_row_1 = fmaxf(m_row_1, s1);
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s00 = __expf(__fmaf_rn(__half2float(hp[0]), scale, -m_new_0));
        float s01 = __expf(__fmaf_rn(__half2float(hp[1]), scale, -m_new_0));
        float s10 = __expf(__fmaf_rn(__half2float(hp[2]), scale, -m_new_1));
        float s11 = __expf(__fmaf_rn(__half2float(hp[3]), scale, -m_new_1));
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s00 = 0.0f; s10 = 0.0f; }
        if (ky >= QKV_seqlen) { s01 = 0.0f; s11 = 0.0f; }
        l_row_sum_0 += s00 + s01;
        l_row_sum_1 += s10 + s11;
        hp[0] = __float2half_rn(s00); hp[1] = __float2half_rn(s01);
        hp[2] = __float2half_rn(s10); hp[3] = __float2half_rn(s11);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // FP32 rescale fused into V pipeline

      // === V PIPELINE: Prologue (load V_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc && j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_v[0][row][col]);
          CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomN + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === V PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kPVTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersVT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowVT;
          int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
          if (row < Bc && j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_v[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomN + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int o_idx = i_dim - 1;
        // Rescale R_D once for this Tc iteration
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === V PIPELINE: Epilogue (last P@V tile) ===
      {
        int comp_s = (kPVTiles - 1) & 1;
        int o_idx = kPVTiles - 1;
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        __syncthreads();
      }
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float* fd = reinterpret_cast<float*>(&R_D[i_dim][0]);
      half2 h0 = __float22half2_rn({fd[0]*inv_l_0, fd[1]*inv_l_0});
      half2 h1 = __float22half2_rn({fd[2]*inv_l_1, fd[3]*inv_l_1});
      uint32_t my0 = *reinterpret_cast<uint32_t*>(&h0);
      uint32_t my1 = *reinterpret_cast<uint32_t*>(&h1);
      uint32_t b0[4], b1[4];
      b0[0]=my0; b0[1]=__shfl_sync(0xffffffff,my0,lane_id+1,4); b0[2]=__shfl_sync(0xffffffff,my0,lane_id+2,4); b0[3]=__shfl_sync(0xffffffff,my0,lane_id+3,4);
      b1[0]=my1; b1[1]=__shfl_sync(0xffffffff,my1,lane_id+1,4); b1[2]=__shfl_sync(0xffffffff,my1,lane_id+2,4); b1[3]=__shfl_sync(0xffffffff,my1,lane_id+3,4);
      if (lane_id % 4 == 0) {
        int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
        int o_col = 0 + i_dim * kMmaAtomN;
        int g0 = Tr * Br + o_row, g8 = Tr * Br + o_row + 8;
        if (g0 < QKV_seqlen) LDST128BITS(O[O_addr_offset + o_row * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b0[0]);
        if (g8 < QKV_seqlen) LDST128BITS(O[O_addr_offset + (o_row+8) * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b1[0]);
      }
    }
  }

// === [8warp-k16] kWarpTileSeqLenK=16, Bc=128, halved Tc ===
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 8,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 16,
    const int kStage = 2
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 1)
    flash_attn_mma_41warp_tiled_8warp_k16_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    __shared__ half s_q[kStage][Br][kMmaAtomK], s_k[kStage][Bc][kMmaAtomK], 
                    s_v[kStage][Bc][kMmaAtomN];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowVT = kMmaAtomN / kHalfPer128Bit;
    constexpr int kItersVT = (Bc * kMmaAtomN + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kQKTiles = kHeadDim / kMmaAtomK;
    constexpr int kPVTiles = kHeadDim / kMmaAtomN;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_D[kHeadDim / kMmaAtomN][4];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_D[i][0] = 0; R_D[i][1] = 0; R_D[i][2] = 0; R_D[i][3] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;

    // Pre-zero all pipeline stages for Q/K/V
    #pragma unroll
    for (int s = 0; s < kStage; s++) {
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        LDST128BITS(s_q[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        LDST128BITS(s_k[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc)
          LDST128BITS(s_v[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
    }
    __syncthreads();

    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }

      // === QK PIPELINE: Prologue (load Q_0/K_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        if (Tr * Br + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_q[0][row][col]);
          CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_k[0][row][col]);
          CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === QK PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kQKTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_q[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_k[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === QK PIPELINE: Epilogue (last tile) ===
      {
        int comp_s = (kQKTiles - 1) & 1;
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }

      // === SOFTMAX 2-pass ===
      float scale = 1.0f / sqrtf((float)kHeadDim);
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s0 = __half2float(__hmax(hp[0], hp[1])) * scale;
        float s1 = __half2float(__hmax(hp[2], hp[3])) * scale;
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s0 = -INFINITY; }
        if (ky >= QKV_seqlen) { s1 = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, s0);
        m_row_1 = fmaxf(m_row_1, s1);
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s00 = __expf(__fmaf_rn(__half2float(hp[0]), scale, -m_new_0));
        float s01 = __expf(__fmaf_rn(__half2float(hp[1]), scale, -m_new_0));
        float s10 = __expf(__fmaf_rn(__half2float(hp[2]), scale, -m_new_1));
        float s11 = __expf(__fmaf_rn(__half2float(hp[3]), scale, -m_new_1));
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s00 = 0.0f; s10 = 0.0f; }
        if (ky >= QKV_seqlen) { s01 = 0.0f; s11 = 0.0f; }
        l_row_sum_0 += s00 + s01;
        l_row_sum_1 += s10 + s11;
        hp[0] = __float2half_rn(s00); hp[1] = __float2half_rn(s01);
        hp[2] = __float2half_rn(s10); hp[3] = __float2half_rn(s11);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // FP32 rescale fused into V pipeline

      // === V PIPELINE: Prologue (load V_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc && j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_v[0][row][col]);
          CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomN + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === V PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kPVTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersVT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowVT;
          int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
          if (row < Bc && j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_v[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomN + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int o_idx = i_dim - 1;
        // Rescale R_D once for this Tc iteration
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === V PIPELINE: Epilogue (last P@V tile) ===
      {
        int comp_s = (kPVTiles - 1) & 1;
        int o_idx = kPVTiles - 1;
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        __syncthreads();
      }
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float* fd = reinterpret_cast<float*>(&R_D[i_dim][0]);
      half2 h0 = __float22half2_rn({fd[0]*inv_l_0, fd[1]*inv_l_0});
      half2 h1 = __float22half2_rn({fd[2]*inv_l_1, fd[3]*inv_l_1});
      uint32_t my0 = *reinterpret_cast<uint32_t*>(&h0);
      uint32_t my1 = *reinterpret_cast<uint32_t*>(&h1);
      uint32_t b0[4], b1[4];
      b0[0]=my0; b0[1]=__shfl_sync(0xffffffff,my0,lane_id+1,4); b0[2]=__shfl_sync(0xffffffff,my0,lane_id+2,4); b0[3]=__shfl_sync(0xffffffff,my0,lane_id+3,4);
      b1[0]=my1; b1[1]=__shfl_sync(0xffffffff,my1,lane_id+1,4); b1[2]=__shfl_sync(0xffffffff,my1,lane_id+2,4); b1[3]=__shfl_sync(0xffffffff,my1,lane_id+3,4);
      if (lane_id % 4 == 0) {
        int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
        int o_col = 0 + i_dim * kMmaAtomN;
        int g0 = Tr * Br + o_row, g8 = Tr * Br + o_row + 8;
        if (g0 < QKV_seqlen) LDST128BITS(O[O_addr_offset + o_row * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b0[0]);
        if (g8 < QKV_seqlen) LDST128BITS(O[O_addr_offset + (o_row+8) * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b1[0]);
      }
    }
  }

// === [8warp-k16-pad] +kPadQ=8 kPadK=8 bank conflict reduction ===
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 8,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 16,
    const int kStage = 2
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 1)
    flash_attn_mma_41warp_tiled_8warp_k16pad_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    constexpr int kPadQ = 8, kPadK = 8;
    __shared__ half s_q[kStage][Br][kMmaAtomK + kPadQ], s_k[kStage][Bc][kMmaAtomK + kPadK], 
                    s_v[kStage][Bc][kMmaAtomN];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowVT = kMmaAtomN / kHalfPer128Bit;
    constexpr int kItersVT = (Bc * kMmaAtomN + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kQKTiles = kHeadDim / kMmaAtomK;
    constexpr int kPVTiles = kHeadDim / kMmaAtomN;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_D[kHeadDim / kMmaAtomN][4];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_D[i][0] = 0; R_D[i][1] = 0; R_D[i][2] = 0; R_D[i][3] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;

    // Pre-zero all pipeline stages for Q/K/V
    #pragma unroll
    for (int s = 0; s < kStage; s++) {
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        LDST128BITS(s_q[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        LDST128BITS(s_k[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc)
          LDST128BITS(s_v[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
    }
    __syncthreads();

    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }

      // === QK PIPELINE: Prologue (load Q_0/K_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        if (Tr * Br + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_q[0][row][col]);
          CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_k[0][row][col]);
          CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === QK PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kQKTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_q[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_k[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === QK PIPELINE: Epilogue (last tile) ===
      {
        int comp_s = (kQKTiles - 1) & 1;
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }

      // === SOFTMAX 2-pass ===
      float scale = 1.0f / sqrtf((float)kHeadDim);
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s0 = __half2float(__hmax(hp[0], hp[1])) * scale;
        float s1 = __half2float(__hmax(hp[2], hp[3])) * scale;
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s0 = -INFINITY; }
        if (ky >= QKV_seqlen) { s1 = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, s0);
        m_row_1 = fmaxf(m_row_1, s1);
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s00 = __expf(__fmaf_rn(__half2float(hp[0]), scale, -m_new_0));
        float s01 = __expf(__fmaf_rn(__half2float(hp[1]), scale, -m_new_0));
        float s10 = __expf(__fmaf_rn(__half2float(hp[2]), scale, -m_new_1));
        float s11 = __expf(__fmaf_rn(__half2float(hp[3]), scale, -m_new_1));
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s00 = 0.0f; s10 = 0.0f; }
        if (ky >= QKV_seqlen) { s01 = 0.0f; s11 = 0.0f; }
        l_row_sum_0 += s00 + s01;
        l_row_sum_1 += s10 + s11;
        hp[0] = __float2half_rn(s00); hp[1] = __float2half_rn(s01);
        hp[2] = __float2half_rn(s10); hp[3] = __float2half_rn(s11);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // FP32 rescale fused into V pipeline

      // === V PIPELINE: Prologue (load V_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc && j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_v[0][row][col]);
          CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomN + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === V PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kPVTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersVT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowVT;
          int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
          if (row < Bc && j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_v[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomN + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int o_idx = i_dim - 1;
        // Rescale R_D once for this Tc iteration
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === V PIPELINE: Epilogue (last P@V tile) ===
      {
        int comp_s = (kPVTiles - 1) & 1;
        int o_idx = kPVTiles - 1;
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          uint32_t acc[2] = {0, 0};
          HMMA16816(acc[0], acc[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc[0], acc[1]);
          float* fd2 = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc[0]);
          fd2[0] += __half2float(ha[0]); fd2[1] += __half2float(ha[1]);
          fd2[2] += __half2float(ha[2]); fd2[3] += __half2float(ha[3]);
        }
        __syncthreads();
      }
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float* fd = reinterpret_cast<float*>(&R_D[i_dim][0]);
      half2 h0 = __float22half2_rn({fd[0]*inv_l_0, fd[1]*inv_l_0});
      half2 h1 = __float22half2_rn({fd[2]*inv_l_1, fd[3]*inv_l_1});
      uint32_t my0 = *reinterpret_cast<uint32_t*>(&h0);
      uint32_t my1 = *reinterpret_cast<uint32_t*>(&h1);
      uint32_t b0[4], b1[4];
      b0[0]=my0; b0[1]=__shfl_sync(0xffffffff,my0,lane_id+1,4); b0[2]=__shfl_sync(0xffffffff,my0,lane_id+2,4); b0[3]=__shfl_sync(0xffffffff,my0,lane_id+3,4);
      b1[0]=my1; b1[1]=__shfl_sync(0xffffffff,my1,lane_id+1,4); b1[2]=__shfl_sync(0xffffffff,my1,lane_id+2,4); b1[3]=__shfl_sync(0xffffffff,my1,lane_id+3,4);
      if (lane_id % 4 == 0) {
        int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
        int o_col = 0 + i_dim * kMmaAtomN;
        int g0 = Tr * Br + o_row, g8 = Tr * Br + o_row + 8;
        if (g0 < QKV_seqlen) LDST128BITS(O[O_addr_offset + o_row * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b0[0]);
        if (g8 < QKV_seqlen) LDST128BITS(O[O_addr_offset + (o_row+8) * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b1[0]);
      }
    }
  }

// === [8warp-k16reg] P@V FP16 accumulate first, R_D write once ===
template <
    const int kHeadDim,
    const int kMmaAtomM = 16,
    const int kMmaAtomN = 8,
    const int kMmaAtomK = 16,
    const int kMmaTileSeqLenQ = 8,
    const int kMmaTileSeqLenK = 1,
    const int kWarpTileSeqLenQ = 1,
    const int kWarpTileSeqLenK = 16,
    const int kStage = 2
    >
    
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK, 1)
    flash_attn_mma_41warp_tiled_8warp_k16reg_kernel(half *Q, half *K, half *V,
                                half *O, int QKV_seqlen) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ * kMmaTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK * kMmaTileSeqLenK;
    int Tc = div_ceil(QKV_seqlen, Bc);
    int Tr = blockIdx.y;
    int head_id = blockIdx.z;
    int Q_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int V_addr_offset = head_id * QKV_seqlen * kHeadDim;
    int O_addr_offset = head_id * QKV_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    constexpr int kPadQ = 8, kPadK = 8;
    __shared__ half s_q[kStage][Br][kMmaAtomK + kPadQ], s_k[kStage][Bc][kMmaAtomK + kPadK], 
                    s_v[kStage][Bc][kMmaAtomN];
    int thread_id = threadIdx.x;
    int lane_id = thread_id % WARP_SIZE;
    constexpr int NumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    constexpr int kHalfPer128Bit = 8;
    constexpr int kVecPerRowQT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersQT = (Br * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowKT = kMmaAtomK / kHalfPer128Bit;
    constexpr int kItersKT = (Bc * kMmaAtomK + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kVecPerRowVT = kMmaAtomN / kHalfPer128Bit;
    constexpr int kItersVT = (Bc * kMmaAtomN + kHalfPer128Bit * NumThreads - 1) / (kHalfPer128Bit * NumThreads);
    constexpr int kQKTiles = kHeadDim / kMmaAtomK;
    constexpr int kPVTiles = kHeadDim / kMmaAtomN;

    uint32_t R_Q[4];
    uint32_t R_K[2];
    uint32_t R_D[kHeadDim / kMmaAtomN][4];
    #pragma unroll
    for (int i = 0; i < kHeadDim / kMmaAtomN; i++) {
        R_D[i][0] = 0; R_D[i][1] = 0; R_D[i][2] = 0; R_D[i][3] = 0;
    }
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    int warp_id = thread_id / WARP_SIZE;
    int warp_r = warp_id / kMmaTileSeqLenK;
    int warp_c = warp_id % kMmaTileSeqLenK;

    // Pre-zero all pipeline stages for Q/K/V
    #pragma unroll
    for (int s = 0; s < kStage; s++) {
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        LDST128BITS(s_q[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        LDST128BITS(s_k[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc)
          LDST128BITS(s_v[s][row][col]) = float4{0.0f,0.0f,0.0f,0.0f};
      }
    }
    __syncthreads();

    #pragma unroll 1
    for(int j = 0; j < Tc; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2];
      #pragma unroll
      for (int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        R_S[k_tile][0] = 0;
        R_S[k_tile][1] = 0;
      }

      // === QK PIPELINE: Prologue (load Q_0/K_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersQT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowQT;
        int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
        if (Tr * Br + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_q[0][row][col]);
          CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      #pragma unroll
      for (int iter = 0; iter < kItersKT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowKT;
        int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
        if (j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_k[0][row][col]);
          CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomK + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === QK PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kQKTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersQT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowQT;
          int col = (vec_idx % kVecPerRowQT) * kHalfPer128Bit;
          if (Tr * Br + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_q[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &Q[Q_addr_offset + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        #pragma unroll
        for (int iter = 0; iter < kItersKT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowKT;
          int col = (vec_idx % kVecPerRowKT) * kHalfPer128Bit;
          if (j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_k[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &K[K_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomK + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === QK PIPELINE: Epilogue (last tile) ===
      {
        int comp_s = (kQKTiles - 1) & 1;
        int q_row = lane_id % kMmaAtomM + warp_r * kMmaAtomM;
        int q_col = (lane_id / kMmaAtomM) * 8;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[comp_s][q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN + warp_c * kWarpTileSeqLenK * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8;
          uint32_t k_addr = __cvta_generic_to_shared(&s_k[comp_s][k_row][k_col]);
          LDMATRIX_X2(R_K[0], R_K[1], k_addr);
          HMMA16816(R_S[k_tile][0], R_S[k_tile][1], 
            R_Q[0], R_Q[1], R_Q[2], R_Q[3], 
            R_K[0], R_K[1], 
            R_S[k_tile][0], R_S[k_tile][1]);
        }
        __syncthreads();
      }

      // === SOFTMAX 2-pass ===
      float scale = 1.0f / sqrtf((float)kHeadDim);
      float m_row_0 = -INFINITY, m_row_1 = -INFINITY;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s0 = __half2float(__hmax(hp[0], hp[1])) * scale;
        float s1 = __half2float(__hmax(hp[2], hp[3])) * scale;
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s0 = -INFINITY; }
        if (ky >= QKV_seqlen) { s1 = -INFINITY; }
        m_row_0 = fmaxf(m_row_0, s0);
        m_row_1 = fmaxf(m_row_1, s1);
      }
      WARP_REDUCE_MAX_4(m_row_0);
      WARP_REDUCE_MAX_4(m_row_1);
      float m_new_0 = fmaxf(row_max[0], m_row_0);
      float m_new_1 = fmaxf(row_max[1], m_row_1);
      float exp_m_old_minus_m_new_0 = __expf(row_max[0] - m_new_0);
      float exp_m_old_minus_m_new_1 = __expf(row_max[1] - m_new_1); 
      float l_row_sum_0 = 0.0f, l_row_sum_1 = 0.0f;
      #pragma unroll
      for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++) {
        half* hp = reinterpret_cast<half*>(&R_S[k_tile][0]);
        float s00 = __expf(__fmaf_rn(__half2float(hp[0]), scale, -m_new_0));
        float s01 = __expf(__fmaf_rn(__half2float(hp[1]), scale, -m_new_0));
        float s10 = __expf(__fmaf_rn(__half2float(hp[2]), scale, -m_new_1));
        float s11 = __expf(__fmaf_rn(__half2float(hp[3]), scale, -m_new_1));
        int kx = j * Bc + ((lane_id % 4) * 2 + 0) + k_tile * 8;
        int ky = j * Bc + ((lane_id % 4) * 2 + 1) + k_tile * 8;
        if (kx >= QKV_seqlen) { s00 = 0.0f; s10 = 0.0f; }
        if (ky >= QKV_seqlen) { s01 = 0.0f; s11 = 0.0f; }
        l_row_sum_0 += s00 + s01;
        l_row_sum_1 += s10 + s11;
        hp[0] = __float2half_rn(s00); hp[1] = __float2half_rn(s01);
        hp[2] = __float2half_rn(s10); hp[3] = __float2half_rn(s11);
      }
      WARP_REDUCE_SUM_4(l_row_sum_0);
      WARP_REDUCE_SUM_4(l_row_sum_1);
      row_l[0] = row_l[0] * exp_m_old_minus_m_new_0 + l_row_sum_0;
      row_l[1] = row_l[1] * exp_m_old_minus_m_new_1 + l_row_sum_1;
      row_max[0] = m_new_0;
      row_max[1] = m_new_1;
      __syncthreads();

      // FP32 rescale fused into V pipeline

      // === V PIPELINE: Prologue (load V_0 into stage[0]) ===
      #pragma unroll
      for (int iter = 0; iter < kItersVT; ++iter) {
        int vec_idx = iter * NumThreads + thread_id;
        int row = vec_idx / kVecPerRowVT;
        int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
        if (row < Bc && j * Bc + row < QKV_seqlen) {
          uint32_t s_ptr = __cvta_generic_to_shared(&s_v[0][row][col]);
          CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + 0 * kMmaAtomN + col], 16);
        }
      }
      CP_ASYNC_COMMIT_GROUP();
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      // === V PIPELINE: Main loop ===
      #pragma unroll
      for (int i_dim = 1; i_dim < kPVTiles; i_dim++) {
        int load_s = i_dim & 1;
        int comp_s = (i_dim - 1) & 1;
        #pragma unroll
        for (int iter = 0; iter < kItersVT; ++iter) {
          int vec_idx = iter * NumThreads + thread_id;
          int row = vec_idx / kVecPerRowVT;
          int col = (vec_idx % kVecPerRowVT) * kHalfPer128Bit;
          if (row < Bc && j * Bc + row < QKV_seqlen) {
            uint32_t s_ptr = __cvta_generic_to_shared(&s_v[load_s][row][col]);
            CP_ASYNC_CA(s_ptr, &V[V_addr_offset + j * Bc * kHeadDim + row * kHeadDim + i_dim * kMmaAtomN + col], 16);
          }
        }
        CP_ASYNC_COMMIT_GROUP();
        int o_idx = i_dim - 1;
        // Rescale R_D once
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        // Accumulate across p_steps in FP16 (saves regs)
        uint32_t acc_all[2] = {0, 0};
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          HMMA16816(acc_all[0], acc_all[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc_all[0], acc_all[1]);
        }
        // Write to R_D once after all p_steps
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc_all[0]);
          fd[0] += __half2float(ha[0]); fd[1] += __half2float(ha[1]);
          fd[2] += __half2float(ha[2]); fd[3] += __half2float(ha[3]); }
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
      }

      // === V PIPELINE: Epilogue (last P@V tile) ===
      {
        int comp_s = (kPVTiles - 1) & 1;
        int o_idx = kPVTiles - 1;
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]);
          fd[0] *= exp_m_old_minus_m_new_0; fd[1] *= exp_m_old_minus_m_new_0;
          fd[2] *= exp_m_old_minus_m_new_1; fd[3] *= exp_m_old_minus_m_new_1; }
        uint32_t acc_all[2] = {0, 0};
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          int w = p_step * 2;
          int v_row = lane_id % kMmaAtomM + p_step * kMmaAtomK; 
          int v_col = ((lane_id / kMmaAtomM) % 2 ) * 8;
          uint32_t v_addr = __cvta_generic_to_shared(&s_v[comp_s][v_row][v_col]);
          LDMATRIX_X2_T(R_K[0], R_K[1], v_addr);
          HMMA16816(acc_all[0], acc_all[1], 
                    R_S[w][0], R_S[w][1], R_S[w+1][0], R_S[w+1][1],
                    R_K[0], R_K[1], 
                    acc_all[0], acc_all[1]);
        }
        { float* fd = reinterpret_cast<float*>(&R_D[o_idx][0]); half* ha = reinterpret_cast<half*>(&acc_all[0]);
          fd[0] += __half2float(ha[0]); fd[1] += __half2float(ha[1]);
          fd[2] += __half2float(ha[2]); fd[3] += __half2float(ha[3]); }
        __syncthreads();
      }
    }
    float inv_l_0 = __frcp_rn(row_l[0]);
    float inv_l_1 = __frcp_rn(row_l[1]);
    #pragma unroll
    for (int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim++) {
      float* fd = reinterpret_cast<float*>(&R_D[i_dim][0]);
      half2 h0 = __float22half2_rn({fd[0]*inv_l_0, fd[1]*inv_l_0});
      half2 h1 = __float22half2_rn({fd[2]*inv_l_1, fd[3]*inv_l_1});
      uint32_t my0 = *reinterpret_cast<uint32_t*>(&h0);
      uint32_t my1 = *reinterpret_cast<uint32_t*>(&h1);
      uint32_t b0[4], b1[4];
      b0[0]=my0; b0[1]=__shfl_sync(0xffffffff,my0,lane_id+1,4); b0[2]=__shfl_sync(0xffffffff,my0,lane_id+2,4); b0[3]=__shfl_sync(0xffffffff,my0,lane_id+3,4);
      b1[0]=my1; b1[1]=__shfl_sync(0xffffffff,my1,lane_id+1,4); b1[2]=__shfl_sync(0xffffffff,my1,lane_id+2,4); b1[3]=__shfl_sync(0xffffffff,my1,lane_id+3,4);
      if (lane_id % 4 == 0) {
        int o_row = lane_id / 4 + warp_r * kWarpTileSeqLenQ * kMmaAtomM;
        int o_col = 0 + i_dim * kMmaAtomN;
        int g0 = Tr * Br + o_row, g8 = Tr * Br + o_row + 8;
        if (g0 < QKV_seqlen) LDST128BITS(O[O_addr_offset + o_row * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b0[0]);
        if (g8 < QKV_seqlen) LDST128BITS(O[O_addr_offset + (o_row+8) * kHeadDim + o_col]) = *reinterpret_cast<float4*>(&b1[0]);
      }
    }
  }
