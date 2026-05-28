#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])

namespace py = pybind11;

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

// 一个线程搬一个元素 32*32的block处理32*32的C矩阵区域
template <const int tile_M = 32, const int tile_N = 32, const int tile_K = 32>
__global__ void sgemm_v2(float *a, float *b, float *c, int M,
                                          int N, int K) {
    // 当前线程处理的是C的哪一个元素？
    // C.shape = [M,N]
    // position = [blockDim.y * blockIdx.y + threadIdx.y, blockDim.x * blockIdx.x + threadIdx.x]
    int m_index = blockDim.y * blockIdx.y + threadIdx.y;
    int n_index = blockDim.x * blockIdx.x + threadIdx.x;
    float sum = 0.0f;
    // A.shape = [M,K]
    // B.shape = [K,N]
    __shared__ float mema[tile_M][tile_K], memb[tile_K][tile_N];
    for(int i = 0; i < K; i+=tile_K){
        // 从A的哪里装如mema的哪里？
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
    // C.shape = [M,N]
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
            float4 val = {sum[tm][tn], sum[tm][tn+1], sum[tm][tn+2], sum[tm][tn+3]};
            FLOAT4(c[load_c_m * N + load_c_n]) = val;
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
    // [5]   Loop Unroll: 使用#pragma unroll进行循环展开优化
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
            float4 val = {sum[tm][tn], sum[tm][tn+1], sum[tm][tn+2], sum[tm][tn+3]};
            FLOAT4(c[load_c_m * N + load_c_n]) = val;
        }
    }

}

float test_sgemm_v1(int m, int n, int k, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(32, 32);
        dim3 grid((n + 31) / 32, (m + 31) / 32);
        sgemm_v1<32><<<grid, block>>>(m, n, k, d_a, k, d_b, n, d_c, n);
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(32, 32);
        dim3 grid((n + 31) / 32, (m + 31) / 32);
        sgemm_v1<32><<<grid, block>>>(m, n, k, d_a, k, d_b, n, d_c, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

float test_sgemm_v2(int m, int n, int k, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(32, 32);
        dim3 grid(n / 32, m / 32);
        sgemm_v2<32, 32, 32><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(32, 32);
        dim3 grid(n / 32, m / 32);
        sgemm_v2<32, 32, 32><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

bool verify_sgemm_v1(int m, int n, int k) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(32, 32);
    dim3 grid((n + 31) / 32, (m + 31) / 32);
    sgemm_v1<32><<<grid, block>>>(m, n, k, d_a, k, d_b, n, d_c, n);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

bool verify_sgemm_v2(int m, int n, int k) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(32, 32);
    dim3 grid(n / 32, m / 32);
    sgemm_v2<32, 32, 32><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

float test_sgemm_v3(int m, int n, int k, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V3<128, 128, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V3<128, 128, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

bool verify_sgemm_v3(int m, int n, int k) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    sgemm_V3<128, 128, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

float test_sgemm_v4(int m, int n, int k, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V4<128, 128, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V4<128, 128, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

bool verify_sgemm_v4(int m, int n, int k) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    sgemm_V4<128, 128, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8, const int OFFSET = 0>
__global__ void sgemm_V5(float *a, float *b, float *c,int M, int N, int K){
    // [1]  Block Tile: 一个16x16的block处理C上大小为128X128的一个目标块
    // [2] Thread Tile: 每个thread负责计算TM*TN(8*8)个元素，增加计算密度
    // [3]      K Tile: 将K分块，每块BK大小，迭代(K+BK-1/BK)次，
    //                  每次计算TM*TN个元素各自的部分乘累加
    // [4]   Vectorize: 减少load和store指令，使用float4
    // [5]   Register Optimization: 使用寄存器临时存储，减少共享内存访问
    // [6]   FMA Optimization: 使用__fmaf_rn指令提高计算效率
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
__global__ void sgemm_V6(float *a, float *b, float *c, int M, int N, int K){
   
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

float test_sgemm_v5(int m, int n, int k, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V5<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V5<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

bool verify_sgemm_v5(int m, int n, int k) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    sgemm_V5<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

template <const int BM = 128, const int BN = 128, const int BK = 8,
          const int TM = 8, const int TN = 8, int OFFSET = 0>
__global__ void sgemm_V7(float *a, float *b, float *c, int M, int N, int K){
   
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
__global__ void sgemm_V8(float *a, float *b, float *c, int M, int N, int K){
   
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

float test_sgemm_v6(int m, int n, int k, int offset, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        if(offset == 0) {
            sgemm_V6<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 1) {
            sgemm_V6<128, 128, 8, 8, 8, 1><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 2) {
            sgemm_V6<128, 128, 8, 8, 8, 2><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 4) {
            sgemm_V6<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 8) {
            sgemm_V6<128, 128, 8, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else {
            sgemm_V6<128, 128, 8, 8, 8, 16><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        }
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        if(offset == 0) {
            sgemm_V6<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 1) {
            sgemm_V6<128, 128, 8, 8, 8, 1><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 2) {
            sgemm_V6<128, 128, 8, 8, 8, 2><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 4) {
            sgemm_V6<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 8) {
            sgemm_V6<128, 128, 8, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else {
            sgemm_V6<128, 128, 8, 8, 8, 16><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        }
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

bool verify_sgemm_v6(int m, int n, int k, int offset) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    if(offset == 0) {
        sgemm_V6<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else if(offset == 1) {
        sgemm_V6<128, 128, 8, 8, 8, 1><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else if(offset == 2) {
        sgemm_V6<128, 128, 8, 8, 8, 2><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else if(offset == 4) {
        sgemm_V6<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else if(offset == 8) {
        sgemm_V6<128, 128, 8, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else {
        sgemm_V6<128, 128, 8, 8, 8, 16><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

float test_sgemm_v7(int m, int n, int k, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V7<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        sgemm_V7<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

bool verify_sgemm_v7(int m, int n, int k) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    sgemm_V7<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

float test_sgemm_v8(int m, int n, int k, int offset, int warmup, int iterations) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    // Warmup
    for(int i = 0; i < warmup; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        if(offset == 0) {
            sgemm_V8<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 4) {
            sgemm_V8<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 8) {
            sgemm_V8<128, 128, 8, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 12) {
            sgemm_V8<128, 128, 8, 8, 8, 12><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else {
            sgemm_V8<128, 128, 8, 8, 8, 16><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        }
        cudaDeviceSynchronize();
    }

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i = 0; i < iterations; i++) {
        dim3 block(16, 16);
        dim3 grid(n / 128, m / 128);
        if(offset == 0) {
            sgemm_V8<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 4) {
            sgemm_V8<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 8) {
            sgemm_V8<128, 128, 8, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else if(offset == 12) {
            sgemm_V8<128, 128, 8, 8, 8, 12><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        } else {
            sgemm_V8<128, 128, 8, 8, 8, 16><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        }
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iterations;
}

bool verify_sgemm_v8(int m, int n, int k, int offset) {
    size_t a_size = m * k * sizeof(float);
    size_t b_size = k * n * sizeof(float);
    size_t c_size = m * n * sizeof(float);

    float *h_a = new float[m * k];
    float *h_b = new float[k * n];
    float *h_c = new float[m * n];
    float *h_c_ref = new float[m * n];

    // Initialize with random values
    for(int i = 0; i < m * k; i++) h_a[i] = (float)(rand() % 100) / 10.0f;
    for(int i = 0; i < k * n; i++) h_b[i] = (float)(rand() % 100) / 10.0f;

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    // Run kernel
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    if(offset == 0) {
        sgemm_V8<128, 128, 8, 8, 8, 0><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else if(offset == 4) {
        sgemm_V8<128, 128, 8, 8, 8, 4><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else if(offset == 8) {
        sgemm_V8<128, 128, 8, 8, 8, 8><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else if(offset == 12) {
        sgemm_V8<128, 128, 8, 8, 8, 12><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    } else {
        sgemm_V8<128, 128, 8, 8, 8, 16><<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    // Compute reference on CPU
    for(int i = 0; i < m; i++) {
        for(int j = 0; j < n; j++) {
            h_c_ref[i * n + j] = 0.0f;
            for(int l = 0; l < k; l++) {
                h_c_ref[i * n + j] += h_a[i * k + l] * h_b[l * n + j];
            }
        }
    }

    // Verify
    bool correct = true;
    float max_error = 0.0f;
    for(int i = 0; i < m * n; i++) {
        float error = fabs(h_c[i] - h_c_ref[i]);
        if(error > max_error) max_error = error;
        // 使用相对误差+绝对误差的混合容差
        float abs_error = fabs(h_c[i] - h_c_ref[i]);
        float ref_val = fabs(h_c_ref[i]);
        if(ref_val > 1e-3f) {
            // 对于较大的值，使用相对误差
            if(abs_error / ref_val > 1e-5f) {
                correct = false;
                break;
            }
        } else {
            // 对于较小的值，使用绝对误差
            if(abs_error > 1e-3f) {
                correct = false;
                break;
            }
        }
    }

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return correct;
}

PYBIND11_MODULE(sgemm, m) {
    m.doc() = "SGEMM performance testing";
    m.def("test_sgemm_v1", &test_sgemm_v1, "Test SGEMM v1 kernel performance",
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("test_sgemm_v2", &test_sgemm_v2, "Test SGEMM v2 kernel performance (requires M,N,K divisible by 32)",
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("test_sgemm_v3", &test_sgemm_v3, "Test SGEMM v3 kernel performance (requires M,N divisible by 128, K divisible by 8)",
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("test_sgemm_v4", &test_sgemm_v4, "Test SGEMM v4 kernel performance (requires M,N divisible by 128, K divisible by 8, with loop unroll)",
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("test_sgemm_v5", &test_sgemm_v5, "Test SGEMM v5 kernel performance (requires M,N divisible by 128, K divisible by 8, with FMA and register optimization)",
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_sgemm_v1", &verify_sgemm_v1, "Verify SGEMM v1 kernel correctness",
          py::arg("m"), py::arg("n"), py::arg("k"));
    m.def("verify_sgemm_v2", &verify_sgemm_v2, "Verify SGEMM v2 kernel correctness",
          py::arg("m"), py::arg("n"), py::arg("k"));
    m.def("verify_sgemm_v3", &verify_sgemm_v3, "Verify SGEMM v3 kernel correctness",
          py::arg("m"), py::arg("n"), py::arg("k"));
    m.def("verify_sgemm_v4", &verify_sgemm_v4, "Verify SGEMM v4 kernel correctness",
          py::arg("m"), py::arg("n"), py::arg("k"));
    m.def("verify_sgemm_v5", &verify_sgemm_v5, "Verify SGEMM v5 kernel correctness",
          py::arg("m"), py::arg("n"), py::arg("k"));
    m.def("test_sgemm_v6", &test_sgemm_v6, "Test SGEMM v6 kernel performance with variable offset (requires M,N divisible by 128, K divisible by 8)",
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_sgemm_v6", &verify_sgemm_v6, "Verify SGEMM v6 kernel correctness with variable offset",
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"));
    m.def("test_sgemm_v7", &test_sgemm_v7, "Test SGEMM v7 kernel performance with double buffering (requires M,N divisible by 128, K divisible by 8)",
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_sgemm_v7", &verify_sgemm_v7, "Verify SGEMM v7 kernel correctness with double buffering",
          py::arg("m"), py::arg("n"), py::arg("k"));
    m.def("test_sgemm_v8", &test_sgemm_v8, "Test SGEMM v8 kernel performance with compute-first optimization (requires M,N divisible by 128, K divisible by 8)",
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_sgemm_v8", &verify_sgemm_v8, "Verify SGEMM v8 kernel correctness with compute-first optimization",
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"));
}