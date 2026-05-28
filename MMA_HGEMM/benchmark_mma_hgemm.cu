#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdint.h>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace nvcuda {}

// Reuse the kernel implementation without modifying it.
#include "HGEMM.cu"

namespace {

inline void check_cuda(cudaError_t err, const char* call, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", file, line, call, cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

#define CHECK_CUDA(call) check_cuda((call), #call, __FILE__, __LINE__)

double calc_tflops(int m, int n, int k, float time_ms) {
    const double ops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double sec = static_cast<double>(time_ms) / 1000.0;
    return ops / sec / 1e12;
}

int pick_iterations(int n) {
    if (n <= 1024) return 200;
    if (n <= 2048) return 120;
    if (n <= 4096) return 60;
    if (n <= 8192) return 20;
    if (n <= 12288) return 8;
    return 4;
}

int pick_warmup(int n) {
    if (n <= 4096) return 20;
    if (n <= 8192) return 10;
    return 4;
}

void launch_v1(half* d_a, half* d_b, half* d_c, int m, int n, int k) {
    dim3 block(32, 1, 1);
    dim3 grid(div_ceil(n, 8), div_ceil(m, 16), 1);
    hgemm_mma_m16n8k16_V1_kernel<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
}

void launch_v2(half* d_a, half* d_b, half* d_c, int m, int n, int k) {
    dim3 block(32, 8, 1);
    dim3 grid(div_ceil(n, 128), div_ceil(m, 128), 1);
    hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
}

void launch_v3(half* d_a, half* d_b, half* d_c, int m, int n, int k) {
    dim3 block(32, 8, 1);
    dim3 grid(div_ceil(n, 128), div_ceil(m, 128), 1);
    constexpr size_t kSmemBytes =
        2 * 128 * 32 * sizeof(half) +
        2 * 32 * 128 * sizeof(half);
    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel
        <<<grid, block, kSmemBytes>>>(d_a, d_b, d_c, m, n, k);
}

void launch_v4(half* d_a, half* d_b, half* d_c, int m, int n, int k) {
    dim3 block(32, 8, 1);
    int gridX = div_ceil(n, 128);
    int gridY = div_ceil(m, 128);
    int swizzle = 8;
    int swizzle_x = gridX < swizzle ? gridX : swizzle;
    int swizzle_z = div_ceil(gridX, swizzle_x);
    dim3 grid(swizzle_x, gridY, swizzle_z);

    constexpr int K_STAGE = 3;
    constexpr size_t kSmemBytes =
        K_STAGE * 128 * 32 * sizeof(half) +
        K_STAGE * 32 * 128 * sizeof(half);

    cudaFuncSetAttribute(
        hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_v4_kernel<16, 8, 16, 2, 4, 4, 4, 2, 0, 0, K_STAGE, true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSmemBytes);

    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_v4_kernel<16, 8, 16, 2, 4, 4, 4, 2, 0, 0, K_STAGE, true, true>
        <<<grid, block, kSmemBytes>>>(d_a, d_b, d_c, m, n, k);
}

struct KernelConfig {
    std::string name;
    void (*launch)(half*, half*, half*, int, int, int);
};

}  // namespace

int main() {
    const std::vector<int> sizes = {512, 1024, 2048, 4096, 8192, 12288};
    const std::vector<KernelConfig> kernels = {
        {"V1_m16n8k16", launch_v1},
        {"V2_mma2x4_warp4x4_stages", launch_v2},
        {"V3_mma2x4_warp4x4x2_stages_dsmem_swizzle", launch_v3},
        {"V4_new_kernel_provided_by_user", launch_v4},
    };

    std::ofstream csv("mma_hgemm_performance.csv");
    if (!csv.is_open()) {
        std::fprintf(stderr, "Failed to open output file: mma_hgemm_performance.csv\n");
        return EXIT_FAILURE;
    }
    csv << "kernel,size,time_ms,tflops,warmup,iterations\n";

    std::printf("===============================================================\n");
    std::printf("MMA HGEMM Performance (square matrices)\n");
    std::printf("===============================================================\n");
    std::printf("%-28s %-8s %-12s %-12s %-10s\n", "Kernel", "Size", "Time(ms)", "TFLOPS", "Iters");
    std::printf("---------------------------------------------------------------\n");

    for (const auto& kernel : kernels) {
        for (int n : sizes) {
            const int m = n;
            const int k = n;
            const int warmup = pick_warmup(n);
            const int iterations = pick_iterations(n);

            const size_t a_bytes = static_cast<size_t>(m) * k * sizeof(half);
            const size_t b_bytes = static_cast<size_t>(k) * n * sizeof(half);
            const size_t c_bytes = static_cast<size_t>(m) * n * sizeof(half);

            half* d_a = nullptr;
            half* d_b = nullptr;
            half* d_c = nullptr;

            CHECK_CUDA(cudaMalloc(&d_a, a_bytes));
            CHECK_CUDA(cudaMalloc(&d_b, b_bytes));
            CHECK_CUDA(cudaMalloc(&d_c, c_bytes));
            CHECK_CUDA(cudaMemset(d_a, 0, a_bytes));
            CHECK_CUDA(cudaMemset(d_b, 0, b_bytes));
            CHECK_CUDA(cudaMemset(d_c, 0, c_bytes));

            for (int i = 0; i < warmup; ++i) {
                kernel.launch(d_a, d_b, d_c, m, n, k);
            }
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());

            cudaEvent_t start;
            cudaEvent_t stop;
            CHECK_CUDA(cudaEventCreate(&start));
            CHECK_CUDA(cudaEventCreate(&stop));

            CHECK_CUDA(cudaEventRecord(start));
            for (int i = 0; i < iterations; ++i) {
                kernel.launch(d_a, d_b, d_c, m, n, k);
            }
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));
            CHECK_CUDA(cudaGetLastError());

            float total_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));
            const float avg_ms = total_ms / static_cast<float>(iterations);
            const double tflops = calc_tflops(m, n, k, avg_ms);

            std::printf("%-28s %-8d %-12.4f %-12.2f %-10d\n",
                        kernel.name.c_str(), n, avg_ms, tflops, iterations);
            csv << kernel.name << "," << n << "," << avg_ms << "," << tflops
                << "," << warmup << "," << iterations << "\n";

            CHECK_CUDA(cudaEventDestroy(start));
            CHECK_CUDA(cudaEventDestroy(stop));
            CHECK_CUDA(cudaFree(d_a));
            CHECK_CUDA(cudaFree(d_b));
            CHECK_CUDA(cudaFree(d_c));
        }
    }

    std::printf("===============================================================\n");
    std::printf("Saved: mma_hgemm_performance.csv\n");
    std::printf("===============================================================\n");

    return EXIT_SUCCESS;
}
