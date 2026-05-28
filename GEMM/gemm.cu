#include "cuda_runtime.h"
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])

template <int BLOCK>
__global__ void sgemm_v1(int m, int n, int k, float *a, int lda, float *b, int ldb,
                      float *c, int ldc) {
    int _m = blockIdx.y * BLOCK + threadIdx.y;
    int _n = blockIdx.x * BLOCK + threadIdx.x;
    //C.shape = [m, n]
    //A.shape = [m, k]
    //B.shape = [k, n]
    if( _m < m && _n < n ) {
        for(int i = 0; i < k; ++i) {
            c[_m * n + _n] += a[_m * k + i] * b[i * n + _n];
        }
    }
}

//一个线程搬一个元素 32*32的block处理32*32的C矩阵区域
template <const int tile_M = 32, const int tile_N = 32, const int tile_K = 32>
__global__ void sgemm_v2(float *a, float *b, float *c, int M,
                                          int N, int K) {
    //当前线程处理的是C的哪一个元素？
    //C.shape = [M,N]
    //position = [blockDim.y * blockIdx.y + threadIdx.y, blockDim.x * blockIdx.x + threadIdx.x]
    int m_index = blockDim.y * blockIdx.y + threadIdx.y;
    int n_index = blockDim.x * blockIdx.x + threadIdx.x;
    float sum = 0.0f;
    // A.shape = [M,K]
    // B.shape = [K,N]
    __shared__ float mema[tile_M][tile_K], memb[tile_K][tile_N];
    for(int i = 0; i < K; i+=tile_K){
        //从A的哪里装如mema的哪里？
        int load_a_row = m_index;
        int load_a_col = threadIdx.x + i;
        mema[threadIdx.y][threadIdx.x] = a[load_a_col  + load_a_row * K];
        int load_b_row = threadIdx.y + i;
        int load_b_col = n_index;
        memb[threadIdx.y][threadIdx.x] = b[load_b_col + load_b_row * N];
        __syncthreads();
        #pragma unroll 
        for(int j = 0; j < tile_K; j ++){
            sum += mema[threadIdx.y][j] * memb[j][threadIdx.x];
        }
        __syncthreads();
    }
    //C.shape = [M,N]
    c[m_index * N + n_index] = sum;
    }

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8>
__global__ void sgemm_V3(float *a, float *b, float *c,int M, int N, int K){
    // [1]  Block Tile: 一个16x16的block处理C上大小为128X128的一个目标块
    // [2] Thread Tile: 每个thread负责计算TM*TN(8*8)个元素，增加计算密度
    // [3]      K Tile: 将K分块，每块BK大小，迭代(K+BK-1/BK)次，
    //                  每次计算TM*TN个元素各自的部分乘累加
    // [4]   Vectorize: 减少load和store指令，使用float4
    // 每个线程在矩阵C中的起始地址
    int m_global = blockIdx.y * BM + threadIdx.y * TM;
    int n_global = blockIdx.x * BN + threadIdx.x * TN;
    int tid = blockDim.x * threadIdx.y + threadIdx.x;

    __shared__ float mema[BM][BK], memb[BK][BN];

    float sum[TM][TN] = {0.0f};
    for(int i = 0; i < K; i+= BK){
        // 向量化载入A的四个元素
        int load_a_m = tid / 2;
        int load_a_k = tid % 2 * 4;
        FLOAT4(mema[load_a_m][load_a_k]) 
                = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + i + load_a_k]);
        int load_b_k = tid / 32;
        int load_b_n = tid % 32 * 4;
        FLOAT4(memb[load_b_k][load_b_n])
                = FLOAT4(b[(i + load_b_k) * N + blockIdx.x * BN + load_b_n]);
        __syncthreads();
        for(int bk = 0; bk < BK; bk ++){
            for(int tm = 0; tm < TM; tm ++){
                for(int tn = 0; tn < TN; tn ++){
                    sum[tm][tn] += mema[tm + threadIdx.y * TM][bk] * memb[bk][tn + threadIdx.x * TN];
                }
            }
        }
        __syncthreads();
    }

    for(int tm = 0; tm < TM; tm ++){
        for(int tn = 0; tn < TN; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global + tm;
            int load_c_n = n_global + tn;
            //float4 val = {sum[tm][tn], sum[tm][tn+1], sum[tm][tn+2], sum[tm][tn+3]};
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn]);
        }
    }

}

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8>
__global__ void sgemm_V4(float *a, float *b, float *c,int M, int N, int K){
    // [1]  Block Tile: 一个16x16的block处理C上大小为128X128的一个目标块
    // [2] Thread Tile: 每个thread负责计算TM*TN(8*8)个元素，增加计算密度
    // [3]      K Tile: 将K分块，每块BK大小，迭代(K+BK-1/BK)次，
    //                  每次计算TM*TN个元素各自的部分乘累加
    // [4]   Vectorize: 减少load和store指令，使用float4
    // 每个线程在矩阵C中的起始地址
    int m_global = blockIdx.y * BM + threadIdx.y * TM;
    int n_global = blockIdx.x * BN + threadIdx.x * TN;
    int tid = blockDim.x * threadIdx.y + threadIdx.x;

    __shared__ float mema[BM][BK], memb[BK][BN];

    float sum[TM][TN] = {0.0f};
    for(int i = 0; i < K; i+= BK){
        // 向量化载入A的四个元素
        int load_a_m = tid / 2;
        int load_a_k = tid % 2 * 4;
        FLOAT4(mema[load_a_m][load_a_k]) 
                = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + i + load_a_k]);
        int load_b_k = tid / 32;
        int load_b_n = tid % 32 * 4;
        FLOAT4(memb[load_b_k][load_b_n])
                = FLOAT4(b[(i + load_b_k) * N + blockIdx.x * BN + load_b_n]);
        __syncthreads();
        #pragma unroll
        for(int bk = 0; bk < BK; bk ++){
            #pragma unroll
            for(int tm = 0; tm < TM; tm ++){
                #pragma unroll
                for(int tn = 0; tn < TN; tn ++){
                    sum[tm][tn] += mema[tm + threadIdx.y * TM][bk] * memb[bk][tn + threadIdx.x * TN];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int tm = 0; tm < TM; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global + tm;
            int load_c_n = n_global + tn;
            //float4 val = {sum[tm][tn], sum[tm][tn+1], sum[tm][tn+2], sum[tm][tn+3]};
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn]);
        }
    }

}

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8, const int OFFSET = 0>
__global__ void sgemm_V5(float *a, float *b, float *c,int M, int N, int K){
    // [1]  Block Tile: 一个16x16的block处理C上大小为128X128的一个目标块
    // [2] Thread Tile: 每个thread负责计算TM*TN(8*8)个元素，增加计算密度
    // [3]      K Tile: 将K分块，每块BK大小，迭代(K+BK-1/BK)次，
    //                  每次计算TM*TN个元素各自的部分乘累加
    // [4]   Vectorize: 减少load和store指令，使用float4
    // 每个线程在矩阵C中的起始地址
    int m_global_start = blockIdx.y * BM;
    int n_global_start = blockIdx.x * BN;
    int tid = blockDim.x * threadIdx.y + threadIdx.x;

    __shared__ float mema[BK][BM + OFFSET], memb[BK][BN + OFFSET];

    float reg_load_a[4]; // 临时存放从 Global 取出的 A
    float reg_load_b[4]; // 临时存放从 Global 取出的 B
    float reg_comp_a[TM];
    float reg_comp_b[TN];
    int load_a_m = tid / 2;
    int load_a_k = tid % 2 * 4;
    int load_b_k = tid / 32;
    int load_b_n = tid % 32 * 4;
    float sum[TM][TN] = {0.0f};
    for(int i = 0; i < K; i+= BK){
        // 向量化载入A的四个元素
        FLOAT4(reg_load_a[0]) = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + i + load_a_k]);
        FLOAT4(reg_load_b[0]) = FLOAT4(b[(i + load_b_k) * N + blockIdx.x * BN + load_b_n]);
        mema[load_a_k + 0][load_a_m] = reg_load_a[0];
        mema[load_a_k + 1][load_a_m] = reg_load_a[1];
        mema[load_a_k + 2][load_a_m] = reg_load_a[2];
        mema[load_a_k + 3][load_a_m] = reg_load_a[3];
        FLOAT4(memb[load_b_k][load_b_n]) = FLOAT4(reg_load_b[0]);
        
        __syncthreads();
        #pragma unroll
        for(int bk = 0; bk < BK; bk ++){
            FLOAT4(reg_comp_a[0]) = FLOAT4(mema[bk][threadIdx.y * (TM / 2)]);
            FLOAT4(reg_comp_a[4]) = FLOAT4(mema[bk][threadIdx.y * (TM / 2) + BM / 2]);
            FLOAT4(reg_comp_b[0]) = FLOAT4(memb[bk][threadIdx.x * (TN / 2)]);
            FLOAT4(reg_comp_b[4]) = FLOAT4(memb[bk][threadIdx.x * (TN / 2) + BN / 2]);
            #pragma unroll
            for(int tm = 0; tm < TM; tm ++){
                #pragma unroll
                for(int tn = 0; tn < TN; tn ++){
                    sum[tm][tn] = __fmaf_rn(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn + TN / 2]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn + TN / 2]);
        }
    }

}


template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8, int OFFSET = 0>
__global__ void sgemm_V6(float *a, float *b, float *c,int M, int N, int K){
   
    int m_global_start = blockIdx.y * BM;
    int n_global_start = blockIdx.x * BN;
    int tid = blockDim.x * threadIdx.y + threadIdx.x;

    __shared__ float mema[BK][BM + OFFSET], memb[BK][BN + OFFSET];

    float reg_load_a[4]; // 临时存放从 Global 取出的 A
    float reg_load_b[4]; // 临时存放从 Global 取出的 B
    float reg_comp_a[TM];
    float reg_comp_b[TN];
    int load_a_m = tid / 2;
    int load_a_k = tid % 2 * 4;
    int load_b_k = tid / 32;
    int load_b_n = tid % 32 * 4;
    float sum[TM][TN] = {0.0f};
    for(int i = 0; i < K; i+= BK){
        // 向量化载入A的四个元素
        FLOAT4(reg_load_a[0]) = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + i + load_a_k]);
        FLOAT4(reg_load_b[0]) = FLOAT4(b[(i + load_b_k) * N + blockIdx.x * BN + load_b_n]);
        mema[load_a_k + 0][load_a_m] = reg_load_a[0];
        mema[load_a_k + 1][load_a_m] = reg_load_a[1];
        mema[load_a_k + 2][load_a_m] = reg_load_a[2];
        mema[load_a_k + 3][load_a_m] = reg_load_a[3];
        FLOAT4(memb[load_b_k][load_b_n]) = FLOAT4(reg_load_b[0]);
        
        __syncthreads();
        #pragma unroll
        for(int bk = 0; bk < BK; bk ++){
            FLOAT4(reg_comp_a[0]) = FLOAT4(mema[bk][threadIdx.y * (TM / 2)]);
            FLOAT4(reg_comp_a[4]) = FLOAT4(mema[bk][threadIdx.y * (TM / 2) + BM / 2]);
            FLOAT4(reg_comp_b[0]) = FLOAT4(memb[bk][threadIdx.x * (TN / 2)]);
            FLOAT4(reg_comp_b[4]) = FLOAT4(memb[bk][threadIdx.x * (TN / 2) + BN / 2]);
            #pragma unroll
            for(int tm = 0; tm < TM; tm ++){
                #pragma unroll
                for(int tn = 0; tn < TN; tn ++){
                    sum[tm][tn] = __fmaf_rn(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn + TN / 2]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn + TN / 2]);
        }
    }

}

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8, int OFFSET = 0>
__global__ void sgemm_V7(float *a, float *b, float *c,int M, int N, int K){
   
    int m_global_start = blockIdx.y * BM;
    int n_global_start = blockIdx.x * BN;
    int tid = blockDim.x * threadIdx.y + threadIdx.x;

    __shared__ float mema[2][BK][BM + OFFSET], memb[2][BK][BN + OFFSET];

    float reg_load_a[4]; // 临时存放从 Global 取出的 A
    float reg_load_b[4]; // 临时存放从 Global 取出的 B
    float reg_comp_a[TM];
    float reg_comp_b[TN];
    int load_a_m = tid / 2;
    int load_a_k = tid % 2 * 4;
    int load_b_k = tid / 32;
    int load_b_n = tid % 32 * 4;
    float sum[TM][TN] = {0.0f};

    //===================================
    FLOAT4(reg_load_a[0]) = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + 0 + load_a_k]);
    FLOAT4(reg_load_b[0]) = FLOAT4(b[(0 + load_b_k) * N + blockIdx.x * BN + load_b_n]);
    mema[0][load_a_k + 0][load_a_m] = reg_load_a[0];
    mema[0][load_a_k + 1][load_a_m] = reg_load_a[1];
    mema[0][load_a_k + 2][load_a_m] = reg_load_a[2];
    mema[0][load_a_k + 3][load_a_m] = reg_load_a[3];
    FLOAT4(memb[0][load_b_k][load_b_n]) = FLOAT4(reg_load_b[0]);
    __syncthreads();
    //===================================

    for(int i = BK; i < K; i+= BK){
        // 向量化载入A的四个元素
        int next_mem = (i / BK) % 2;
        int cur_mem = ((i + BK) / BK ) % 2;
        FLOAT4(reg_load_a[0]) = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + i + load_a_k]);
        FLOAT4(reg_load_b[0]) = FLOAT4(b[(i + load_b_k) * N + blockIdx.x * BN + load_b_n]);
        mema[next_mem][load_a_k + 0][load_a_m] = reg_load_a[0];
        mema[next_mem][load_a_k + 1][load_a_m] = reg_load_a[1];
        mema[next_mem][load_a_k + 2][load_a_m] = reg_load_a[2];
        mema[next_mem][load_a_k + 3][load_a_m] = reg_load_a[3];
        FLOAT4(memb[next_mem][load_b_k][load_b_n]) = FLOAT4(reg_load_b[0]);
        
        //__syncthreads();
        #pragma unroll
        for(int bk = 0; bk < BK; bk ++){
            FLOAT4(reg_comp_a[0]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2)]);
            FLOAT4(reg_comp_a[4]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2) + BM / 2]);
            FLOAT4(reg_comp_b[0]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2)]);
            FLOAT4(reg_comp_b[4]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2) + BN / 2]);
            #pragma unroll
            for(int tm = 0; tm < TM; tm ++){
                #pragma unroll
                for(int tn = 0; tn < TN; tn ++){
                    sum[tm][tn] = __fmaf_rn(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
                }
            }
        }
        __syncthreads();
    }
    //================================
    #pragma unroll
    int cur_mem = (K / BK - 1) % 2;
    for(int bk = 0; bk < BK; bk ++){
        FLOAT4(reg_comp_a[0]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2)]);
        FLOAT4(reg_comp_a[4]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2) + BM / 2]);
        FLOAT4(reg_comp_b[0]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2)]);
        FLOAT4(reg_comp_b[4]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2) + BN / 2]);
        #pragma unroll
        for(int tm = 0; tm < TM; tm ++){
            #pragma unroll
            for(int tn = 0; tn < TN; tn ++){
                sum[tm][tn] = __fmaf_rn(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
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
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn + TN / 2]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn + TN / 2]);
        }
    }

}

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8, int OFFSET = 0>
__global__ void sgemm_V8(float *a, float *b, float *c,int M, int N, int K){
   
    int m_global_start = blockIdx.y * BM;
    int n_global_start = blockIdx.x * BN;
    int tid = blockDim.x * threadIdx.y + threadIdx.x;

    __shared__ float mema[2][BK][BM + OFFSET], memb[2][BK][BN + OFFSET];

    float reg_load_a[4]; // 临时存放从 Global 取出的 A
    float reg_load_b[4]; // 临时存放从 Global 取出的 B
    float reg_comp_a[TM];
    float reg_comp_b[TN];
    int load_a_m = tid / 2;
    int load_a_k = tid % 2 * 4;
    int load_b_k = tid / 32;
    int load_b_n = tid % 32 * 4;
    float sum[TM][TN] = {0.0f};

    //===================================
    FLOAT4(reg_load_a[0]) = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + 0 + load_a_k]);
    FLOAT4(reg_load_b[0]) = FLOAT4(b[(0 + load_b_k) * N + blockIdx.x * BN + load_b_n]);
    mema[0][load_a_k + 0][load_a_m] = reg_load_a[0];
    mema[0][load_a_k + 1][load_a_m] = reg_load_a[1];
    mema[0][load_a_k + 2][load_a_m] = reg_load_a[2];
    mema[0][load_a_k + 3][load_a_m] = reg_load_a[3];
    FLOAT4(memb[0][load_b_k][load_b_n]) = FLOAT4(reg_load_b[0]);
    __syncthreads();
    //===================================

    for(int i = BK; i < K; i+= BK){
        // 向量化载入A的四个元素
        int next_mem = (i / BK) % 2;
        int cur_mem = ((i + BK) / BK ) % 2;
        FLOAT4(reg_load_a[0]) = FLOAT4(a[(blockIdx.y * BM + load_a_m) * K + i + load_a_k]);
        FLOAT4(reg_load_b[0]) = FLOAT4(b[(i + load_b_k) * N + blockIdx.x * BN + load_b_n]);
        
        
        //__syncthreads();
        #pragma unroll
        for(int bk = 0; bk < BK; bk ++){
            FLOAT4(reg_comp_a[0]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2)]);
            FLOAT4(reg_comp_a[4]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2) + BM / 2]);
            FLOAT4(reg_comp_b[0]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2)]);
            FLOAT4(reg_comp_b[4]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2) + BN / 2]);
            #pragma unroll
            for(int tm = 0; tm < TM; tm ++){
                #pragma unroll
                for(int tn = 0; tn < TN; tn ++){
                    sum[tm][tn] = __fmaf_rn(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
                }
            }
        }

        mema[next_mem][load_a_k + 0][load_a_m] = reg_load_a[0];
        mema[next_mem][load_a_k + 1][load_a_m] = reg_load_a[1];
        mema[next_mem][load_a_k + 2][load_a_m] = reg_load_a[2];
        mema[next_mem][load_a_k + 3][load_a_m] = reg_load_a[3];
        FLOAT4(memb[next_mem][load_b_k][load_b_n]) = FLOAT4(reg_load_b[0]);
        
        __syncthreads();
    }
    //================================
    #pragma unroll
    int cur_mem = (K / BK - 1) % 2;
    for(int bk = 0; bk < BK; bk ++){
        FLOAT4(reg_comp_a[0]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2)]);
        FLOAT4(reg_comp_a[4]) = FLOAT4(mema[cur_mem][bk][threadIdx.y * (TM / 2) + BM / 2]);
        FLOAT4(reg_comp_b[0]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2)]);
        FLOAT4(reg_comp_b[4]) = FLOAT4(memb[cur_mem][bk][threadIdx.x * (TN / 2) + BN / 2]);
        #pragma unroll
        for(int tm = 0; tm < TM; tm ++){
            #pragma unroll
            for(int tn = 0; tn < TN; tn ++){
                sum[tm][tn] = __fmaf_rn(reg_comp_a[tm], reg_comp_b[tn], sum[tm][tn]);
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
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm][tn + TN / 2]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn]);
        }
    }

    #pragma unroll
    for(int tm = 0; tm < TM / 2; tm ++){
        #pragma unroll
        for(int tn = 0; tn < TN / 2; tn += 4){
            //pos -> [global_m+tm][global_n+tn]
            int load_c_m = m_global_start + threadIdx.y * TM / 2 + BM / 2 + tm;
            int load_c_n = n_global_start + threadIdx.x * TN / 2 + BN / 2 + tn;
            FLOAT4(c[load_c_m * N + load_c_n]) = FLOAT4(sum[tm + TM / 2][tn + TN / 2]);
        }
    }

}