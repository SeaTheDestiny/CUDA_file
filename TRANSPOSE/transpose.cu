#include "cuda_runtime.h"
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])

template <int BLOCK>
__global__ void mat_trans_V1(int *dev_A, int M, int N,
                                            int *dev_B) {
    int m_globle = blockDim.y * blockIdx.y + threadIdx.y;
    int n_globle = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__  int mema [BLOCK][BLOCK];

    if(m_globle < M && n_globle < N){
        mema[threadIdx.y][threadIdx.x] = dev_A[m_globle * N + n_globle];
    }
    
    if(m_globle < M && n_globle < N){
        dev_B[n_globle * M + m_globle] = mema[threadIdx.y][threadIdx.x];
    }
}

template <int BLOCK>
__global__ void mat_trans_V2(int *dev_A, int M, int N,
                                            int *dev_B) {
    int m_globle = blockDim.y * blockIdx.y + threadIdx.y;
    int n_globle = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__  int mema [BLOCK][BLOCK];

    if(m_globle < M && n_globle < N){
        mema[threadIdx.y][threadIdx.x] = dev_A[m_globle * N + n_globle];
    }
    __syncthreads();
    int new_m_globle = blockDim.y * blockIdx.y + threadIdx.x;
    int new_n_globle = blockDim.x * blockIdx.x + threadIdx.y;
    if(new_m_globle < M && new_n_globle < N){ 
        dev_B[new_n_globle * M + new_m_globle] = mema[threadIdx.x][threadIdx.y];
    }
}

template <int BLOCK>
__global__ void mat_trans_V3(int *dev_A, int M, int N,
                                            int *dev_B) {
    int m_globle = blockDim.y * blockIdx.y + threadIdx.y;
    int n_globle = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__  int mema [BLOCK][BLOCK+1];

    if(m_globle < M && n_globle < N){
        mema[threadIdx.y][threadIdx.x] = dev_A[m_globle * N + n_globle];
    }
    __syncthreads();
    int new_m_globle = blockDim.y * blockIdx.y + threadIdx.x;
    int new_n_globle = blockDim.x * blockIdx.x + threadIdx.y;
    if(new_m_globle < M && new_n_globle < N){ 
        dev_B[new_n_globle * M + new_m_globle] = mema[threadIdx.x][threadIdx.y];
    }
}

template <int BLOCK>
__global__ void mat_trans_V4(int *dev_A, int M, int N,
                                            int *dev_B) {
    int m_globle = blockDim.y * blockIdx.y + threadIdx.y;
    int n_globle = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__  int mema [BLOCK][BLOCK];

    if(m_globle < M && n_globle < N){
        mema[threadIdx.y][threadIdx.x ^ threadIdx.y] = dev_A[m_globle * N + n_globle];
    }
    __syncthreads();
    int new_m_globle = blockDim.y * blockIdx.y + threadIdx.x;
    int new_n_globle = blockDim.x * blockIdx.x + threadIdx.y;
    if(new_m_globle < M && new_n_globle < N){ 
        dev_B[new_n_globle * M + new_m_globle] = mema[threadIdx.x][threadIdx.y ^ threadIdx.x];
    }
}