#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#define WARP_SIZE 32
#define DEVICE_INLINE __device__ inline
#define HOST_DEVICE_INLINE __device__ __host__ inline
#define INT4(value) (reinterpret_cast<int4 *>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])
#define HALF4(value) (reinterpret_cast<float2 *>(&(value))[0])
#define LDST32BITS(value) (reinterpret_cast<half2 *>(&(value))[0])
#define LDST64BITS(value) (reinterpret_cast<float2 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])
#define div_up(a, b) (((a) + (b)-1) / (b))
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
// Support A and B matrix with row-major inorder to compare with the kernels
// using CUDA Cores in hgemm.cu and hgemm_async.cu.
#define HOST_DEVICE_INLINE __device__ __host__ inline

HOST_DEVICE_INLINE
int div_ceil(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8, int OFFSET = 0>
__global__ void hgemm_cuda_core_V8(half *a, half *b, half *c,int M, int N, int K){
   
    int m_global_start = blockIdx.y * BM;
    int n_global_start = blockIdx.x * BN;
    int tid = blockDim.x * threadIdx.y + threadIdx.x;

    __shared__ half mema[2][BK][BM + OFFSET], memb[2][BK][BN + OFFSET];

    half reg_load_a[4]; // 临时存放从 Global 取出的 A
    half reg_load_b[4]; // 临时存放从 Global 取出的 B
    half reg_comp_a[TM];
    half reg_comp_b[TN];
    int load_a_m = tid / 2;
    int load_a_k = tid % 2 * 4;
    int load_b_k = tid / 32;
    int load_b_n = tid % 32 * 4;
    half sum[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            sum[i][j] = __float2half(0.0f);
        }
    }

    //===================================
    HALF4(reg_load_a[0]) = HALF4(a[(blockIdx.y * BM + load_a_m) * K + 0 + load_a_k]);
    HALF4(reg_load_b[0]) = HALF4(b[(0 + load_b_k) * N + blockIdx.x * BN + load_b_n]);
    mema[0][load_a_k + 0][load_a_m] = reg_load_a[0];
    mema[0][load_a_k + 1][load_a_m] = reg_load_a[1];
    mema[0][load_a_k + 2][load_a_m] = reg_load_a[2];
    mema[0][load_a_k + 3][load_a_m] = reg_load_a[3];
    HALF4(memb[0][load_b_k][load_b_n]) = HALF4(reg_load_b[0]);
    __syncthreads();
    //===================================

    for(int i = BK; i < K; i+= BK){
        // 向量化载入A的四个元素
        int next_mem = (i / BK) % 2;
        int cur_mem = ((i + BK) / BK ) % 2;
        HALF4(reg_load_a[0]) = HALF4(a[(blockIdx.y * BM + load_a_m) * K + i + load_a_k]);
        HALF4(reg_load_b[0]) = HALF4(b[(i + load_b_k) * N + blockIdx.x * BN + load_b_n]);
        
        
        //__syncthreads();
        #pragma unroll
        for(int bk = 0; bk < BK; bk ++){
            HALF4(reg_comp_a[0]) = HALF4(mema[cur_mem][bk][threadIdx.y * (TM / 2)]);
            HALF4(reg_comp_a[4]) = HALF4(mema[cur_mem][bk][threadIdx.y * (TM / 2) + BM / 2]);
            HALF4(reg_comp_b[0]) = HALF4(memb[cur_mem][bk][threadIdx.x * (TN / 2)]);
            HALF4(reg_comp_b[4]) = HALF4(memb[cur_mem][bk][threadIdx.x * (TN / 2) + BN / 2]);
            #pragma unroll
            for(int tm = 0; tm < TM; tm ++){
                #pragma unroll
                for(int tn = 0; tn < TN; tn ++){
                    sum[tm][tn] = __hfma(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
                }
            }
        }

        mema[next_mem][load_a_k + 0][load_a_m] = reg_load_a[0];
        mema[next_mem][load_a_k + 1][load_a_m] = reg_load_a[1];
        mema[next_mem][load_a_k + 2][load_a_m] = reg_load_a[2];
        mema[next_mem][load_a_k + 3][load_a_m] = reg_load_a[3];
        HALF4(memb[next_mem][load_b_k][load_b_n]) = HALF4(reg_load_b[0]);
        
        __syncthreads();
    }
    //================================
    int cur_mem = (K / BK - 1) % 2;
    #pragma unroll
    for(int bk = 0; bk < BK; bk ++){
        HALF4(reg_comp_a[0]) = HALF4(mema[cur_mem][bk][threadIdx.y * (TM / 2)]);
        HALF4(reg_comp_a[4]) = HALF4(mema[cur_mem][bk][threadIdx.y * (TM / 2) + BM / 2]);
        HALF4(reg_comp_b[0]) = HALF4(memb[cur_mem][bk][threadIdx.x * (TN / 2)]);
        HALF4(reg_comp_b[4]) = HALF4(memb[cur_mem][bk][threadIdx.x * (TN / 2) + BN / 2]);
        #pragma unroll
        for(int tm = 0; tm < TM; tm ++){
            #pragma unroll
            for(int tn = 0; tn < TN; tn ++){
                sum[tm][tn] = __hfma(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
            }
        }
    }
    __syncthreads();
    //================================
    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            HALF4(c[load_c_m * N + load_c_n]) = HALF4(sum[tm][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            HALF4(c[load_c_m * N + load_c_n]) = HALF4(sum[tm][tn + TN / 2]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            HALF4(c[load_c_m * N + load_c_n]) = HALF4(sum[tm + TM / 2][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            HALF4(c[load_c_m * N + load_c_n]) = HALF4(sum[tm + TM / 2][tn + TN / 2]);
        }
    }

}


// 设定：1个 Block 只包含 1个 Warp (32个线程)
// 宏块大小：M=16, N=16, K=16
template <const int WMMA_M = 16, const int WMMA_N = 16, const int WMMA_K = 16>
__global__ void hgemm_wmma_m16n16k16_V1(half *A, half *B, half *C,
                                                  int M, int N, int K) {
    int global_m = blockIdx.y * WMMA_M;
    int global_n = blockIdx.x * WMMA_N;

    int num_k = div_ceil(K, WMMA_K);
    
    if(global_m >= M || global_n >= N) {return;}
                                                    
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, __float2half(0.0f));
    
    for(int k = 0; k < num_k; k ++){
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag;
        nvcuda::wmma::load_matrix_sync(a_frag, A + global_m * K + k * WMMA_K, K);
        nvcuda::wmma::load_matrix_sync(b_frag, B + (k * WMMA_K) * N + global_n, N);

        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    nvcuda::wmma::store_matrix_sync(C + global_m * N + global_n, c_frag, N, nvcuda::wmma::mem_row_major);
    __syncthreads();
}

// m16n16k16 wmma  + tile MMA with smem,  A, B, C: all row_major.
template <const int WMMA_M = 16, const int WMMA_N = 16, const int WMMA_K = 16,
          const int WMMA_TILE_M = 4, const int WMMA_TILE_N = 2>
__global__ void hgemm_wmma_m16n16k16_V3(half *A, half *B, half *C,
                                                   int M, int N, int K) {
    constexpr int BM = WMMA_M * WMMA_TILE_M;
    constexpr int BN = WMMA_N * WMMA_TILE_N;
    constexpr int BK = WMMA_K;
    int global_m = blockIdx.y * (WMMA_M * WMMA_TILE_M);
    int global_n = blockIdx.x * (WMMA_N * WMMA_TILE_N);
    int num_k = div_ceil(K, WMMA_K);
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, __float2half(0.0f));
    
    if(global_m >= M || global_n >= N) {return;}

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ half s_a[BM][BK], s_b[BK][BN];
    int load_a_m = tid / (BK / 4);
    int load_a_k = (tid % (BK / 4)) * 4;
    int load_b_k = tid / (BN / 2);
    int load_b_n = (tid % (BN / 2)) * 2;
    int warp_id = tid / WARP_SIZE;
    int warp_m = warp_id / WMMA_TILE_N * WMMA_M;
    int warp_n = warp_id % WMMA_TILE_N * WMMA_N;
    for(int k = 0; k < num_k; k ++){
        LDST64BITS(s_a[load_a_m][load_a_k])
                = LDST64BITS(A[(global_m + load_a_m) * K + load_a_k + k * BK]);
        LDST32BITS(s_b[load_b_k][load_b_n])
                = LDST32BITS(B[(load_b_k + k * BK) * N + global_n + load_b_n]);
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag;
        nvcuda::wmma::load_matrix_sync(a_frag, &s_a[warp_m][0], BK);
        nvcuda::wmma::load_matrix_sync(b_frag, &s_b[0][warp_n], BN);
        
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }

    nvcuda::wmma::store_matrix_sync(C + (global_m + warp_m) * N 
                            + global_n + warp_n,
                            c_frag, N, nvcuda::wmma::mem_row_major);

}

// m16n16k16 wmma  + tile MMA with smem,  A, B, C: all row_major.
template <const int WMMA_M = 16, const int WMMA_N = 16, const int WMMA_K = 16,
          const int WMMA_TILE_M = 4, const int WMMA_TILE_N = 2>
__global__ void hgemm_wmma_m16n16k16_V4(half *A, half *B, half *C,
                                                   int M, int N, int K) {
    constexpr int BM = WMMA_M * WMMA_TILE_M;
    constexpr int BN = WMMA_N * WMMA_TILE_N;
    constexpr int BK = WMMA_K;
    int global_m = blockIdx.y * (WMMA_M * WMMA_TILE_M);
    int global_n = blockIdx.x * (WMMA_N * WMMA_TILE_N);
    int num_k = div_ceil(K, WMMA_K);
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, __float2half(0.0f));
    
    if(global_m >= M || global_n >= N) {return;}

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ half s_a[BM][BK], s_b[BK][BN];
    int load_a_m = tid / (BK / 4);
    int load_a_k = (tid % (BK / 4)) * 4;
    int load_b_k = tid / (BN / 2);
    int load_b_n = (tid % (BN / 2)) * 2;
    int warp_id = tid / WARP_SIZE;
    int warp_m = warp_id / WMMA_TILE_N * WMMA_M;
    int warp_n = warp_id % WMMA_TILE_N * WMMA_N;
    #pragma unroll
    for(int k = 0; k < num_k; k ++){
        LDST64BITS(s_a[load_a_m][load_a_k])
                = LDST64BITS(A[(global_m + load_a_m) * K + load_a_k + k * BK]);
        LDST32BITS(s_b[load_b_k][load_b_n])
                = LDST32BITS(B[(load_b_k + k * BK) * N + global_n + load_b_n]);
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag;
        nvcuda::wmma::load_matrix_sync(a_frag, &s_a[warp_m][0], BK);
        nvcuda::wmma::load_matrix_sync(b_frag, &s_b[0][warp_n], BN);
        
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }

    nvcuda::wmma::store_matrix_sync(C + (global_m + warp_m) * N 
                            + global_n + warp_n,
                            c_frag, N, nvcuda::wmma::mem_row_major);

}

// m16n16k16 wmma  + tile MMA with smem,  A, B, C: all row_major.
template <const int WMMA_M = 16, const int WMMA_N = 16, const int WMMA_K = 16,
          const int WMMA_TILE_M = 4, const int WMMA_TILE_N = 2,
          const int WARP_TILE_M = 2, const int WARP_TILE_N = 4>
__global__ void hgemm_wmma_m16n16k16_V5_kernel(half *A, half *B,
                                                           half *C, int M,
                                                           int N, int K) {
    constexpr int BM = WMMA_M * WMMA_TILE_M * WARP_TILE_M;
    constexpr int BN = WMMA_N * WMMA_TILE_N * WARP_TILE_N;
    constexpr int BK = WMMA_K;
    int global_m = blockIdx.y * BM;
    int global_n = blockIdx.x * BN;
    int num_k = div_ceil(K, WMMA_K);
    if(global_m >= M || global_n >= N) {return;}

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> 
                c_frag[WARP_TILE_M][WARP_TILE_N];
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::fill_fragment(c_frag[i][j], __float2half(0.0f));
        }
    }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ half s_a[BM][BK], s_b[BK][BN];
    int load_m_a = tid / (BK / 8);
    int load_k_a = ( tid % (BK / 8) ) * 8;
    int load_k_b = tid / (BN / 8);
    int load_n_b = ( tid % (BN / 8) ) * 8;
    int warp_id = tid / WARP_SIZE;
    int warp_m = warp_id / WMMA_TILE_N;
    int warp_n = warp_id % WMMA_TILE_N;
    #pragma unroll
    for(int k = 0; k < num_k; k ++){
        LDST128BITS(s_a[load_m_a][load_k_a]) = 
            LDST128BITS(A[(global_m + load_m_a) * K + k * BK + load_k_a]);
        LDST128BITS(s_b[load_k_b][load_n_b]) = 
            LDST128BITS(B[(k * BK + load_k_b) * N + global_n + load_n_b]);
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag[WARP_TILE_M];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag[WARP_TILE_N];
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            nvcuda::wmma::load_matrix_sync(a_frag[i], 
                &s_a[warp_m * WMMA_M * WARP_TILE_M + i * WMMA_M][0], BK);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::load_matrix_sync(b_frag[j],
                &s_b[0][warp_n * WMMA_N * WARP_TILE_N + j * WMMA_N], BN);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        }  
        __syncthreads();
    }
    int m_index = global_m + warp_m * (WARP_TILE_M * WMMA_M);
    int n_index = global_n + warp_n * (WARP_TILE_N * WMMA_N);
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::store_matrix_sync(C + (m_index + i * WMMA_M) * N
                                    + n_index + j * WMMA_N, c_frag[i][j],
                                    N, nvcuda::wmma::mem_row_major );
        }
    }  
    
}

// m16n16k16 wmma  + tile MMA with smem,  A, B, C: all row_major.
template <const int WMMA_M = 16, const int WMMA_N = 16, const int WMMA_K = 16,
          const int WMMA_TILE_M = 4, const int WMMA_TILE_N = 2,
          const int WARP_TILE_M = 2, const int WARP_TILE_N = 4,
          int OFFSET = 4>
__global__ void hgemm_wmma_m16n16k16_V6_kernel(half *A, half *B,
                                                           half *C, int M,
                                                           int N, int K) {
    constexpr int BM = WMMA_M * WMMA_TILE_M * WARP_TILE_M;
    constexpr int BN = WMMA_N * WMMA_TILE_N * WARP_TILE_N;
    constexpr int BK = WMMA_K;
    int global_m = blockIdx.y * BM;
    int global_n = blockIdx.x * BN;
    int num_k = div_ceil(K, WMMA_K);
    if(global_m >= M || global_n >= N) {return;}

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> 
                c_frag[WARP_TILE_M][WARP_TILE_N];
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::fill_fragment(c_frag[i][j], __float2half(0.0f));
        }
    }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ half s_a[2][BM][BK + OFFSET], s_b[2][BK][BN + OFFSET];
    int load_m_a = tid / (BK / 8);
    int load_k_a = ( tid % (BK / 8) ) * 8;
    int load_k_b = tid / (BN / 8);
    int load_n_b = ( tid % (BN / 8) ) * 8;
    int warp_id = tid / WARP_SIZE;
    int warp_m = warp_id / WMMA_TILE_N;
    int warp_n = warp_id % WMMA_TILE_N;
    //第一块
    {
        u_int32_t load_s_a_ptr = __cvta_generic_to_shared(&s_a[0][load_m_a][load_k_a]);
        CP_ASYNC_CG(load_s_a_ptr, &A[(global_m + load_m_a) * K + load_k_a], 16);
        u_int32_t load_s_b_ptr = __cvta_generic_to_shared(&s_b[0][load_k_b][load_n_b]);
        CP_ASYNC_CG(load_s_b_ptr, &B[load_k_b * N + global_n + load_n_b], 16);
        CP_ASYNC_COMMIT_GROUP();
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
    }
    #pragma unroll
    for(int k = 1; k < num_k; k ++){
        int next_idx = k % 2;
        int cur_idx = (k - 1) % 2;
        u_int32_t load_s_a_ptr = __cvta_generic_to_shared(&s_a[next_idx][load_m_a][load_k_a]);
        CP_ASYNC_CG(load_s_a_ptr, &A[(global_m + load_m_a) * K + k * BK + load_k_a], 16);
        u_int32_t load_s_b_ptr = __cvta_generic_to_shared(&s_b[next_idx][load_k_b][load_n_b]);
        CP_ASYNC_CG(load_s_b_ptr, &B[(load_k_b + k * BK) * N + global_n + load_n_b], 16);
        CP_ASYNC_COMMIT_GROUP();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag[WARP_TILE_M];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag[WARP_TILE_N];
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            nvcuda::wmma::load_matrix_sync(a_frag[i], 
                &s_a[cur_idx][warp_m * WMMA_M * WARP_TILE_M + i * WMMA_M][0], BK + OFFSET);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::load_matrix_sync(b_frag[j],
                &s_b[cur_idx][0][warp_n * WMMA_N * WARP_TILE_N + j * WMMA_N], BN + OFFSET);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        }  
        
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
    }
    {
        int cur_idx = (num_k - 1) % 2;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag[WARP_TILE_M];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag[WARP_TILE_N];
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            nvcuda::wmma::load_matrix_sync(a_frag[i], 
                &s_a[cur_idx][warp_m * WMMA_M * WARP_TILE_M + i * WMMA_M][0], BK + OFFSET);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::load_matrix_sync(b_frag[j],
                &s_b[cur_idx][0][warp_n * WMMA_N * WARP_TILE_N + j * WMMA_N], BN + OFFSET);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        } 
    }

    int m_index = global_m + warp_m * (WARP_TILE_M * WMMA_M);
    int n_index = global_n + warp_n * (WARP_TILE_N * WMMA_N);
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::store_matrix_sync(C + (m_index + i * WMMA_M) * N
                                    + n_index + j * WMMA_N, c_frag[i][j],
                                    N, nvcuda::wmma::mem_row_major );
        }
    }  
    
}

// m16n16k16 wmma  + tile MMA with smem,  A, B, C: all row_major.
template <const int WMMA_M = 16, const int WMMA_N = 16, const int WMMA_K = 16,
          const int WMMA_TILE_M = 4, const int WMMA_TILE_N = 2,
          const int WARP_TILE_M = 2, const int WARP_TILE_N = 4,
          int OFFSET = 4>
__global__ void hgemm_wmma_m16n16k16_V7_kernel(half *A, half *B,
                                                           half *C, int M,
                                                           int N, int K) {
    constexpr int BM = WMMA_M * WMMA_TILE_M * WARP_TILE_M;
    constexpr int BN = WMMA_N * WMMA_TILE_N * WARP_TILE_N;
    constexpr int BK = WMMA_K;
    int global_m = blockIdx.y * BM;
    int global_n = blockIdx.x * BN;
    int num_k = div_ceil(K, WMMA_K);
    if(global_m >= M || global_n >= N) {return;}

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> 
                c_frag[WARP_TILE_M][WARP_TILE_N];
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::fill_fragment(c_frag[i][j], __float2half(0.0f));
        }
    }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ half s_a[2][BM][BK + OFFSET], s_b[2][BK][BN + OFFSET];
    int load_m_a = tid / (BK / 8);
    int load_k_a = ( tid % (BK / 8) ) * 8;
    int load_k_b = tid / (BN / 8);
    int load_n_b = ( tid % (BN / 8) ) * 8;
    int warp_id = tid / WARP_SIZE;
    int warp_m = warp_id / WMMA_TILE_N;
    int warp_n = warp_id % WMMA_TILE_N;
    //第一块
    {
        u_int32_t load_s_a_ptr = __cvta_generic_to_shared(&s_a[0][load_m_a][load_k_a]);
        CP_ASYNC_CG(load_s_a_ptr, &A[(global_m + load_m_a) * K + load_k_a], 16);
        u_int32_t load_s_b_ptr = __cvta_generic_to_shared(&s_b[0][load_k_b][load_n_b]);
        CP_ASYNC_CG(load_s_b_ptr, &B[load_k_b * N + global_n + load_n_b], 16);
        CP_ASYNC_COMMIT_GROUP();
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
    }
    #pragma unroll
    for(int k = 1; k < num_k; k ++){
        int next_idx = k % 2;
        int cur_idx = (k - 1) % 2;
        u_int32_t load_s_a_ptr = __cvta_generic_to_shared(&s_a[next_idx][load_m_a][load_k_a]);
        CP_ASYNC_CG(load_s_a_ptr, &A[(global_m + load_m_a) * K + k * BK + load_k_a], 16);
        u_int32_t load_s_b_ptr = __cvta_generic_to_shared(&s_b[next_idx][load_k_b][load_n_b]);
        CP_ASYNC_CG(load_s_b_ptr, &B[(load_k_b + k * BK) * N + global_n + load_n_b], 16);
        CP_ASYNC_COMMIT_GROUP();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag[WARP_TILE_M];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag[WARP_TILE_N];
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            nvcuda::wmma::load_matrix_sync(a_frag[i], 
                &s_a[cur_idx][warp_m * WMMA_M * WARP_TILE_M + i * WMMA_M][0], BK + OFFSET);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::load_matrix_sync(b_frag[j],
                &s_b[cur_idx][0][warp_n * WMMA_N * WARP_TILE_N + j * WMMA_N], BN + OFFSET);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        }  
        
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
    }
    {
        int cur_idx = (num_k - 1) % 2;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> a_frag[WARP_TILE_M];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                        nvcuda::wmma::row_major> b_frag[WARP_TILE_N];
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            nvcuda::wmma::load_matrix_sync(a_frag[i], 
                &s_a[cur_idx][warp_m * WMMA_M * WARP_TILE_M + i * WMMA_M][0], BK + OFFSET);
        }
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::load_matrix_sync(b_frag[j],
                &s_b[cur_idx][0][warp_n * WMMA_N * WARP_TILE_N + j * WMMA_N], BN + OFFSET);
        }
        #pragma unroll
        for(int i = 0; i < WARP_TILE_M; i ++){
            for(int j = 0; j < WARP_TILE_N; j ++){
                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        } 
    }

    int m_index = global_m + warp_m * (WARP_TILE_M * WMMA_M);
    int n_index = global_n + warp_n * (WARP_TILE_N * WMMA_N);
    #pragma unroll
    for(int i = 0; i < WARP_TILE_M; i ++){
        #pragma unroll
        for(int j = 0; j < WARP_TILE_N; j ++){
            nvcuda::wmma::store_matrix_sync(C + (m_index + i * WMMA_M) * N
                                    + n_index + j * WMMA_N, c_frag[i][j],
                                    N, nvcuda::wmma::mem_row_major );
        }
    }  
    
}
