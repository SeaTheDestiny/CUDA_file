#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>

// 包含原始的transpose kernel
#include "transpose.cu"

namespace py = pybind11;

// 显式实例化模板
template __global__ void mat_trans_V1<32>(int *dev_A, int M, int N, int *dev_B);
template __global__ void mat_trans_V2<32>(int *dev_A, int M, int N, int *dev_B);
template __global__ void mat_trans_V3<32>(int *dev_A, int M, int N, int *dev_B);
template __global__ void mat_trans_V4<32>(int *dev_A, int M, int N, int *dev_B);

py::array_t<int> transpose_v1(py::array_t<int> input) {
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
    mat_trans_V1<32><<<dimGrid, dimBlock>>>(dev_A, M, N, dev_B);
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

py::array_t<int> transpose_v2(py::array_t<int> input) {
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
    mat_trans_V2<32><<<dimGrid, dimBlock>>>(dev_A, M, N, dev_B);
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

py::array_t<int> transpose_v3(py::array_t<int> input) {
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
    mat_trans_V3<32><<<dimGrid, dimBlock>>>(dev_A, M, N, dev_B);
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

py::array_t<int> transpose_v4(py::array_t<int> input) {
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
    mat_trans_V4<32><<<dimGrid, dimBlock>>>(dev_A, M, N, dev_B);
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

PYBIND11_MODULE(transpose_pybind, m) {
    m.doc() = "CUDA Matrix Transpose with Pybind11";
    m.def("transpose_v1", &transpose_v1, "Transpose a matrix using CUDA V1");
    m.def("transpose_v2", &transpose_v2, "Transpose a matrix using CUDA V2");
    m.def("transpose_v3", &transpose_v3, "Transpose a matrix using CUDA V3 (bank conflict optimized)");
    m.def("transpose_v4", &transpose_v4, "Transpose a matrix using CUDA V4 (XOR scrambling)");
    // 保持向后兼容
    m.def("transpose", &transpose_v1, "Transpose a matrix using CUDA (default V1)");
}