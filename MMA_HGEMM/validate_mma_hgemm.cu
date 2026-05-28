#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdint.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace nvcuda {}

#include "HGEMM.cu"

namespace {

inline void check_cuda(cudaError_t err, const char* call, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", file, line, call, cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

#define CHECK_CUDA(call) check_cuda((call), #call, __FILE__, __LINE__)

void launch_v1(half* d_a, half* d_b, half* d_c, int n) {
    dim3 block(32, 1, 1);
    dim3 grid(div_ceil(n, 8), div_ceil(n, 16), 1);
    hgemm_mma_m16n8k16_V1_kernel<<<grid, block>>>(d_a, d_b, d_c, n, n, n);
}

void launch_v2(half* d_a, half* d_b, half* d_c, int n) {
    dim3 block(32, 8, 1);
    dim3 grid(div_ceil(n, 128), div_ceil(n, 128), 1);
    hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel<<<grid, block>>>(d_a, d_b, d_c, n, n, n);
}

void launch_v3(half* d_a, half* d_b, half* d_c, int n) {
    dim3 block(32, 8, 1);
    dim3 grid(div_ceil(n, 128), div_ceil(n, 128), 1);
    constexpr size_t kSmemBytes =
        2 * 128 * 32 * sizeof(half) +
        2 * 32 * 128 * sizeof(half);
    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel
        <<<grid, block, kSmemBytes>>>(d_a, d_b, d_c, n, n, n);
}

void launch_v4(half* d_a, half* d_b, half* d_c, int n) {
    dim3 block(32, 8, 1);
    dim3 grid(div_ceil(n, 128), div_ceil(n, 128), 1);
    constexpr size_t kSmemBytes =
        2 * 128 * 32 * sizeof(half) +
        2 * 32 * 128 * sizeof(half);
    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_v4_kernel
        <<<grid, block, kSmemBytes>>>(d_a, d_b, d_c, n, n, n);
}

bool check_tensor_against_ref(const std::vector<half>& h_c,
                              const std::vector<float>& h_ref,
                              int n,
                              float atol,
                              float rtol,
                              float* max_abs_out,
                              float* max_rel_out,
                              size_t* bad_idx_out) {
    const size_t elems = static_cast<size_t>(n) * n;
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    size_t bad_idx = elems;

    for (size_t i = 0; i < elems; ++i) {
        const float gpu = __half2float(h_c[i]);
        const float ref = h_ref[i];
        const float abs_err = std::fabs(gpu - ref);
        const float rel_err = abs_err / (std::fabs(ref) + 1e-6f);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        if (abs_err > (atol + rtol * std::fabs(ref)) && bad_idx == elems) {
            bad_idx = i;
        }
    }

    *max_abs_out = max_abs_err;
    *max_rel_out = max_rel_err;
    *bad_idx_out = bad_idx;
    return bad_idx == elems;
}

void cpu_hgemm_ref(const std::vector<half>& a,
                   const std::vector<half>& b,
                   std::vector<float>& c_ref,
                   int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                const float av = __half2float(a[i * n + k]);
                const float bv = __half2float(b[k * n + j]);
                sum += av * bv;
            }
            c_ref[i * n + j] = sum;
        }
    }
}

bool validate_size(int n, float atol, float rtol) {
    const size_t elems = static_cast<size_t>(n) * n;
    const size_t bytes = elems * sizeof(half);

    std::vector<half> h_a(elems);
    std::vector<half> h_b(elems);
    std::vector<half> h_c_v1(elems);
    std::vector<half> h_c_v2(elems);
    std::vector<half> h_c_v3(elems);
    std::vector<half> h_c_v4(elems);
    std::vector<float> h_ref(elems);

    std::mt19937 rng(2026 + n);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < elems; ++i) {
        h_a[i] = __float2half_rn(dist(rng));
        h_b[i] = __float2half_rn(dist(rng));
    }

    half* d_a = nullptr;
    half* d_b = nullptr;
    half* d_c = nullptr;

    CHECK_CUDA(cudaMalloc(&d_a, bytes));
    CHECK_CUDA(cudaMalloc(&d_b, bytes));
    CHECK_CUDA(cudaMalloc(&d_c, bytes));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_c, 0, bytes));

    launch_v1(d_a, d_b, d_c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_c_v1.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaMemset(d_c, 0, bytes));
    launch_v2(d_a, d_b, d_c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_c_v2.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaMemset(d_c, 0, bytes));
    launch_v3(d_a, d_b, d_c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_c_v3.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaMemset(d_c, 0, bytes));
    launch_v4(d_a, d_b, d_c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_c_v4.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    cpu_hgemm_ref(h_a, h_b, h_ref, n);

    float v1_max_abs = 0.0f;
    float v1_max_rel = 0.0f;
    size_t v1_bad_idx = elems;
    const bool v1_pass = check_tensor_against_ref(
        h_c_v1, h_ref, n, atol, rtol, &v1_max_abs, &v1_max_rel, &v1_bad_idx);

    float v2_max_abs = 0.0f;
    float v2_max_rel = 0.0f;
    size_t v2_bad_idx = elems;
    const bool v2_pass = check_tensor_against_ref(
        h_c_v2, h_ref, n, atol, rtol, &v2_max_abs, &v2_max_rel, &v2_bad_idx);

    float v3_max_abs = 0.0f;
    float v3_max_rel = 0.0f;
    size_t v3_bad_idx = elems;
    const bool v3_pass = check_tensor_against_ref(
        h_c_v3, h_ref, n, atol, rtol, &v3_max_abs, &v3_max_rel, &v3_bad_idx);

    float v4_max_abs = 0.0f;
    float v4_max_rel = 0.0f;
    size_t v4_bad_idx = elems;
    const bool v4_pass = check_tensor_against_ref(
        h_c_v4, h_ref, n, atol, rtol, &v4_max_abs, &v4_max_rel, &v4_bad_idx);

    float v1_v2_max_abs = 0.0f;
    float v1_v2_max_rel = 0.0f;
    size_t v1_v2_bad_idx = elems;
    for (size_t i = 0; i < elems; ++i) {
        const float v1 = __half2float(h_c_v1[i]);
        const float v2 = __half2float(h_c_v2[i]);
        const float ref = h_ref[i];
        const float abs_err = std::fabs(v1 - v2);
        const float rel_err = abs_err / (std::fabs(ref) + 1e-6f);
        if (abs_err > v1_v2_max_abs) v1_v2_max_abs = abs_err;
        if (rel_err > v1_v2_max_rel) v1_v2_max_rel = rel_err;
        if (abs_err > (atol + rtol * std::fabs(ref)) && v1_v2_bad_idx == elems) {
            v1_v2_bad_idx = i;
        }
    }
    const bool v1_v2_pass = (v1_v2_bad_idx == elems);

    float v2_v3_max_abs = 0.0f;
    float v2_v3_max_rel = 0.0f;
    size_t v2_v3_bad_idx = elems;
    for (size_t i = 0; i < elems; ++i) {
        const float v2 = __half2float(h_c_v2[i]);
        const float v3 = __half2float(h_c_v3[i]);
        const float ref = h_ref[i];
        const float abs_err = std::fabs(v2 - v3);
        const float rel_err = abs_err / (std::fabs(ref) + 1e-6f);
        if (abs_err > v2_v3_max_abs) v2_v3_max_abs = abs_err;
        if (rel_err > v2_v3_max_rel) v2_v3_max_rel = rel_err;
        if (abs_err > (atol + rtol * std::fabs(ref)) && v2_v3_bad_idx == elems) {
            v2_v3_bad_idx = i;
        }
    }
    const bool v2_v3_pass = (v2_v3_bad_idx == elems);

    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_c));

    const bool pass = v1_pass && v2_pass && v3_pass && v4_pass && v1_v2_pass && v2_v3_pass;
    std::printf("N=%d\n", n);
    std::printf("  V1 vs REF  | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v1_pass ? "YES" : "NO", v1_max_abs, v1_max_rel);
    if (!v1_pass) {
        const size_t row = v1_bad_idx / static_cast<size_t>(n);
        const size_t col = v1_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\n");

    std::printf("  V2 vs REF  | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v2_pass ? "YES" : "NO", v2_max_abs, v2_max_rel);
    if (!v2_pass) {
        const size_t row = v2_bad_idx / static_cast<size_t>(n);
        const size_t col = v2_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\n");

    std::printf("  V3 vs REF  | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v3_pass ? "YES" : "NO", v3_max_abs, v3_max_rel);
    if (!v3_pass) {
        const size_t row = v3_bad_idx / static_cast<size_t>(n);
        const size_t col = v3_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\n");

    std::printf("  V4 vs REF  | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v4_pass ? "YES" : "NO", v4_max_abs, v4_max_rel);
    if (!v4_pass) {
        const size_t row = v4_bad_idx / static_cast<size_t>(n);
        const size_t col = v4_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\n");

    std::printf("  V1 vs V2   | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v1_v2_pass ? "YES" : "NO", v1_v2_max_abs, v1_v2_max_rel);
    if (!v1_v2_pass) {
        const size_t row = v1_v2_bad_idx / static_cast<size_t>(n);
        const size_t col = v1_v2_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\n");

    std::printf("  V2 vs V3   | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v2_v3_pass ? "YES" : "NO", v2_v3_max_abs, v2_v3_max_rel);
    if (!v2_v3_pass) {
        const size_t row = v2_v3_bad_idx / static_cast<size_t>(n);
        const size_t col = v2_v3_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\n");

    return pass;
}

}  // namespace

int main() {
    const std::vector<int> test_sizes = {128, 256, 512};
    const float atol = 2e-1f;
    const float rtol = 2e-1f;

    std::printf("===============================================================\n");
    std::printf("MMA HGEMM Correctness Validation\n");
    std::printf("Tolerance: abs <= %.3f + %.3f * |ref|\n", atol, rtol);
    std::printf("===============================================================\n");

    bool all_pass = true;
    for (int n : test_sizes) {
        all_pass = validate_size(n, atol, rtol) && all_pass;
    }

    std::printf("===============================================================\n");
    std::printf("Overall: %s\n", all_pass ? "PASS" : "FAIL");
    std::printf("===============================================================\n");

    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
