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

// Warp 内完整 32 个线程求最大值 (折半归约方案)
// 归约后，Lane 0 会包含最大值
#define WARP_REDUCE_MAX(val)                                                   \
  do {                                                                         \
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 16));                   \
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 8));                    \
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 4));                    \
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 2));                    \
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 1));                    \
  } while (0)

// 随带附赠求和的宏，接下来算 lse_sum 肯定用得上
#define WARP_REDUCE_SUM(val)                                                   \
  do {                                                                         \
    val += __shfl_down_sync(0xffffffff, val, 16);                              \
    val += __shfl_down_sync(0xffffffff, val, 8);                               \
    val += __shfl_down_sync(0xffffffff, val, 4);                               \
    val += __shfl_down_sync(0xffffffff, val, 2);                               \
    val += __shfl_down_sync(0xffffffff, val, 1);                               \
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
    flash_decode_mma_naive_kernel_1(half *Q, half *K, half *V,
                int Q_seqlen, int KV_seqlen, int head_id, 
                                half *O_workspace, float *lse_workspace) {
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kWarpTileSeqLenK;
    int sub_KV_seqlen = KV_seqlen / gridDim.x;
    int Tc = div_ceil(sub_KV_seqlen, Bc);
    int Tc_offset = blockIdx.x * Tc;
    int Tr = blockIdx.y;
    //Q.shape = [num_heads][KV_seqlen][kHeadDim]
    //K.shape = [num_heads][KV_seqlen][kHeadDim]
    //V.shape = [num_heads][KV_seqlen][kHeadDim]
    //O.shape = [num_heads][KV_seqlen][kHeadDim]
    //Q[head_id][Tr * Br][0]
    //K[head_id][0][0]
    //V[head_id][0][0]
    //O[head_id][Tr * Br][0]
    int Q_addr_offset = head_id * Q_seqlen * kHeadDim +
                        Tr * Br * kHeadDim;
    int K_addr_offset = head_id * KV_seqlen * kHeadDim;
    int V_addr_offset = head_id * KV_seqlen * kHeadDim;
    int O_addr_offset = head_id * Q_seqlen * kHeadDim * gridDim.x +
                        blockIdx.x * Q_seqlen * kHeadDim + 
                        Tr * Br * kHeadDim;
    __shared__ half s_q[Br][kHeadDim], s_k[Bc][kHeadDim], 
                    s_p[Br][Bc], s_v[Bc][kHeadDim];
    int lane_id = threadIdx.x;
    // br = 16, kHeadDim?
    // g(Q) -> s(Q)
    for(int g_r_dim = 0; g_r_dim < (kHeadDim * Br) / (WARP_SIZE * 8); g_r_dim ++){
      int row = lane_id / 2;
      int col = (lane_id % 2) * 8 + g_r_dim * 16;
      if (Tr * Br + row < Q_seqlen) {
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
    for(int j = Tc_offset; j < Tc + Tc_offset; j ++){
      uint32_t R_S[kWarpTileSeqLenK][2] = {{0, 0},{0, 0}};
      // g(K) -> s(K)
      for(int g_r_dim = 0; g_r_dim < (kHeadDim * Bc) / (WARP_SIZE * 8); g_r_dim ++){
        int row = lane_id / 2;
        int col = (lane_id % 2) * 8 + g_r_dim * 16;
        if (j * Bc + row < KV_seqlen) {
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
        if (j * Bc + row < KV_seqlen) {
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
        int q_col = (lane_id / kMmaAtomM) * 8 + i_dim * kMmaAtomK;
        uint32_t q_addr = __cvta_generic_to_shared(&s_q[q_row][q_col]);
        LDMATRIX_X4(R_Q[0], R_Q[1], R_Q[2], R_Q[3], q_addr);
        //
        #pragma unroll
        for(int k_tile = 0; k_tile < kWarpTileSeqLenK; k_tile++){
          int k_row = lane_id % kMmaAtomN + k_tile * kMmaAtomN;
          int k_col = ((lane_id / kMmaAtomN) % 2 ) * 8 + i_dim * kMmaAtomK;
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
        
        if (k_col_x >= KV_seqlen) { f_res[k_tile][0].x = -INFINITY; f_res[k_tile][1].x = -INFINITY; }
        if (k_col_y >= KV_seqlen) { f_res[k_tile][0].y = -INFINITY; f_res[k_tile][1].y = -INFINITY; }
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
      int p_row = lane_id / 4;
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

      for(int i_dim = 0; i_dim < kHeadDim / kMmaAtomN; i_dim ++){
        #pragma unroll
        for (int p_step = 0; p_step < kWarpTileSeqLenK / 2; p_step++) {
          // P 的形状是 16x(kWarpTileSeqLenK*8)，即 16xBc。每次取 16x16
          int p_row = lane_id % kMmaAtomM;
          int p_col = (lane_id / kMmaAtomM) * 8 + p_step * kMmaAtomK; 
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
      //O -> [head_id, gridDim.x, Q_seqlen, kHeadDim]
      if (g_row_o_0 < Q_seqlen) {
        LDST32BITS(O_workspace[O_addr_offset + (o_row + 0) * kHeadDim + o_col]) = __float22half2_rn(f_o_0);
      }
      if (g_row_o_8 < Q_seqlen) {
        LDST32BITS(O_workspace[O_addr_offset + (o_row + 8) * kHeadDim + o_col]) = __float22half2_rn(f_o_1);
      }
    }

    // ----------------------------------------------------
    // 写出 LSE (LogSumExp)
    // lse_workspace 形状: [num_heads, gridDim.x, Q_seqlen]
    // ----------------------------------------------------
    if ((lane_id % 4) == 0) {
      // 算出最终的 LogSumExp
      float lse_0 = row_max[0] + logf(row_l[0]);
      float lse_1 = row_max[1] + logf(row_l[1]);
      
      int o_row = lane_id / 4;
      int g_row_0 = Tr * Br + o_row + 0;
      int g_row_8 = Tr * Br + o_row + 8;
      
      // 确保存入 lse_workspace 时也带上 blockIdx.x 和 head_id 区分跨度
      int lse_base_offset = head_id * (gridDim.x * Q_seqlen) + 
                            blockIdx.x * Q_seqlen;

      if (g_row_0 < Q_seqlen) {
        lse_workspace[lse_base_offset + g_row_0] = lse_0;
      }
      if (g_row_8 < Q_seqlen) {
        lse_workspace[lse_base_offset + g_row_8] = lse_1;
      }
    }
  }


template<const int kHeadDim>
__global__ void flash_decode_mma_naive_kernel_2(half *O_workspace, float *lse_workspace, 
                                    int split_num){
    int head_id = blockIdx.x;
    int Bc = blockDim.x / kHeadDim;
    int O_w_addr_offset = head_id * split_num * 1 * kHeadDim;
    int lse_addr_offset = head_id * split_num * 1;
    int tid = threadIdx.x;
    //假设thread的数量是kHeadDim的整数倍
    //求出lse中的最大值
    float lse_max = -INFINITY;
    for(int i = 0; i < split_num; i+= blockDim.x){
        if(i + tid < split_num){
            lse_max = fmaxf(lse_max, lse_workspace[lse_addr_offset + i + tid]);
        }
    }

    // --- 1. Warp 级归约 (Max) ---
    WARP_REDUCE_MAX(lse_max);

    // 申请一块共享内存用于跨 Warp 交换数据（最多支持 32 个 Warp）
    // 为了后续能算出 sum 时复用，更名为 s_val
    __shared__ float s_val[32];
    
    int lane_id = tid % 32;
    int warp_id = tid / 32;

    // --- 2. 将每个 Warp 的最大值写入 Shared Memory ---
    if (lane_id == 0) {
        s_val[warp_id] = lse_max;
    }
    __syncthreads(); // 等待所有 Warp 写入完毕

    // --- 3. 第 0 号 Warp 负责读取并归约出 Block 的全局最大值 ---
    if (warp_id == 0) {
        // Warp 0 的线程复用 lse_max 去把 Shared Memory 里的值读出来
        lse_max = (lane_id < (blockDim.x / 32)) ? s_val[lane_id] : -INFINITY;
        
        WARP_REDUCE_MAX(lse_max); // 再次归约
        
        // 0 号线程把最终决出的 Block 级最大值写回 s_val[0]
        if (lane_id == 0) {
            s_val[0] = lse_max;
        }
    }
    __syncthreads(); // 等待 0 号 Warp 写回完毕
    // 所有线程直接把 s_val[0] 读进自己的 lse_max 里，成为整个 Block 的全局最大值
    lse_max = s_val[0];

    // ==========================================
    // 第二步：计算 LSE Sum 
    // ==========================================
    float lse_sum = 0.0f;
    for(int i = 0; i < split_num; i += blockDim.x){
        if(i + tid < split_num){
            lse_sum += expf(lse_workspace[lse_addr_offset + i + tid] - lse_max);
        }
    }

    WARP_REDUCE_SUM(lse_sum); // Warp 内部加和
    
    if (lane_id == 0) {
        s_val[warp_id] = lse_sum;
    }
    __syncthreads();
    
    if (warp_id == 0) {
        lse_sum = (lane_id < (blockDim.x / 32)) ? s_val[lane_id] : 0.0f;
        WARP_REDUCE_SUM(lse_sum);
        if (lane_id == 0) {
            s_val[0] = lse_sum;
        }
    }
    __syncthreads();
    lse_sum = s_val[0]; // 广播全 Block 的 sum

    // ==========================================
    // 第三步：对 O 矩阵进行缩减融合
    // ==========================================
    // 为了将各个 block 的线程对应到 kHeadDim 的特征列维度上：
    int col_id = tid % kHeadDim;
    int step = tid / kHeadDim;
    
    // 利用一块 kHeadDim 大小的 Shared Memory，接收最终行的结果
    __shared__ float s_O[kHeadDim];
    if (tid < kHeadDim) {
        s_O[tid] = 0.0f;
    }
    __syncthreads();

    float o_val_f = 0.0f;
    // 由于我们定义了 Bc = blockDim.x / kHeadDim，
    // 每个线程以自己所属的 step 偏移开始，每步增加 Bc
    // 这里做一道严谨的保护，防止不需要承担计算的线程(tid 太大的线程)进入或执行无用逻辑
    if (step < split_num) {
        for (int i = step; i < split_num; i += Bc) {
            float lse_i = lse_workspace[lse_addr_offset + i];
            float weight = expf(lse_i - lse_max) / lse_sum;
            
            // 读取 O_workspace 的对应格子数据
            int o_idx = O_w_addr_offset + i * kHeadDim + col_id;
            o_val_f += __half2float(O_workspace[o_idx]) * weight;
        }
        
        // 利用原子加法将各自步长的加权结果怼进 s_O
        atomicAdd(&s_O[col_id], o_val_f);
    }
    __syncthreads();

    // 最终由前 kHeadDim 个线程合并写出到全局显存！
    // 假设直接复写在 O_workspace 的开头处，你可以额外加指针参数(half* O_final)改写这里。
    if (tid < kHeadDim) {
        O_workspace[head_id * kHeadDim + tid] = __float2half(s_O[tid]);
    }

}