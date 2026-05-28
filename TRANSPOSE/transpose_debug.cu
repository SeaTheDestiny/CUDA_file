#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>
#include <stdio.h>

namespace py = pybind11;

// 调试版本的转置kernel，输出详细信息
template <int BLOCK>
__global__ void mat_trans_debug(int *dev_A, int M, int N, int *dev_B, int debug) {
    int m_globle = blockDim.y * blockIdx.y + threadIdx.y;
    int n_globle = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__  int mema [BLOCK][BLOCK];

    // 初始化shared memory为-1
    mema[threadIdx.y][threadIdx.x] = -1;

    if(m_globle < M && n_globle < N){
        int value = dev_A[m_globle * N + n_globle];
        mema[threadIdx.y][threadIdx.x] = value;
        if(debug && threadIdx.x < 2 && threadIdx.y < 2) {
            printf("Load: m_globle=%d, n_globle=%d, value=%d, smem[%d][%d]=%d\n",
                   m_globle, n_globle, value, threadIdx.y, threadIdx.x, mema[threadIdx.y][threadIdx.x]);
        }
    }

    __syncthreads();

    if(m_globle < M && n_globle < N){
        int smem_value = mema[threadIdx.x][threadIdx.y];
        dev_B[n_globle * M + m_globle] = smem_value;
        if(debug && threadIdx.x < 2 && threadIdx.y < 2) {
            printf("Store: m_globle=%d, n_globle=%d, smem[%d][%d]=%d, B[%d]=%d\n",
                   m_globle, n_globle, threadIdx.x, threadIdx.y, smem_value,
                   n_globle * M + m_globle, smem_value);
        }
    }
}

py::array_t<int> transpose_matrix_debug(py::array_t<int> input, bool debug=false) {
    py::buffer_info buf = input.request();
    int M = buf.shape[0];
    int N = buf.shape[1];
    int *data = static_cast<int *>(buf.ptr);

    // 分配设备内存
    int *dev_A, *dev_B;
    cudaMalloc(&dev_A, M * N * sizeof(int));
    cudaMalloc(&dev_B, M * N * sizeof(int));

    // 复制数据到设备
    cudaMemcpy(dev_A, data, M * N * sizeof(int), cudaMemcpyHostToDevice);

    // 设置block和grid
    int BLOCK = 32;
    dim3 dimBlock(BLOCK, BLOCK);
    dim3 dimGrid((N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);

    // 执行kernel
    mat_trans_debug<32><<<dimGrid, dimBlock>>>(dev_A, M, N, dev_B, debug ? 1 : 0);
    cudaDeviceSynchronize();

    // 复制结果回主机
    py::array_t<int> result = py::array_t<int>({N, M});
    py::buffer_info result_buf = result.request();
    cudaMemcpy(result_buf.ptr, dev_B, M * N * sizeof(int), cudaMemcpyDeviceToHost);

    // 释放设备内存
    cudaFree(dev_A);
    cudaFree(dev_B);

    return result;
}

PYBIND11_MODULE(transpose_debug_pybind, m) {
    m.doc() = "CUDA Matrix Transpose with Debug Output";
    m.def("transpose", &transpose_matrix_debug, "Transpose a matrix using CUDA with debug",
          py::arg("input"), py::arg("debug")=false);
}