#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "HGEMM.cu"

#include <pybind11/pybind11.h>

namespace py = pybind11;

template <typename KernelFunc>
float benchmark_kernel(KernelFunc launch_kernel, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) {
        launch_kernel();
        cudaDeviceSynchronize();
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iterations; ++i) {
        launch_kernel();
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / iterations;
}

template <typename KernelFunc>
bool verify_kernel(int m, int n, int k, KernelFunc launch_kernel) {
    size_t a_size = static_cast<size_t>(m) * k * sizeof(half);
    size_t b_size = static_cast<size_t>(k) * n * sizeof(half);
    size_t c_size = static_cast<size_t>(m) * n * sizeof(half);

    half *h_a = new half[m * k];
    half *h_b = new half[k * n];
    half *h_c = new half[m * n];
    half *h_c_ref = new half[m * n];

    for (int i = 0; i < m * k; ++i) {
        float value = static_cast<float>((rand() % 21) - 10) / 8.0f;
        h_a[i] = __float2half(value);
    }
    for (int i = 0; i < k * n; ++i) {
        float value = static_cast<float>((rand() % 21) - 10) / 8.0f;
        h_b[i] = __float2half(value);
    }

    half *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);

    cudaMemcpy(d_a, h_a, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, b_size, cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, c_size);

    launch_kernel(d_a, d_b, d_c);
    cudaDeviceSynchronize();
    cudaMemcpy(h_c, d_c, c_size, cudaMemcpyDeviceToHost);

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            half acc = __float2half(0.0f);
            for (int inner = 0; inner < k; ++inner) {
                acc = __hadd(acc, __hmul(h_a[row * k + inner], h_b[inner * n + col]));
            }
            h_c_ref[row * n + col] = acc;
        }
    }

    bool correct = true;
    for (int i = 0; i < m * n; ++i) {
        float actual = __half2float(h_c[i]);
        float expected = __half2float(h_c_ref[i]);
        float abs_error = fabsf(actual - expected);
        float rel_error =
            fabsf(expected) > 1e-3f ? abs_error / fabsf(expected) : abs_error;
        if (abs_error > 5e-2f && rel_error > 5e-2f) {
            correct = false;
            break;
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

template <typename KernelFunc>
float run_benchmark_with_buffers(int m, int n, int k, int warmup, int iterations,
                                 KernelFunc launch_kernel) {
    size_t a_size = static_cast<size_t>(m) * k * sizeof(half);
    size_t b_size = static_cast<size_t>(k) * n * sizeof(half);
    size_t c_size = static_cast<size_t>(m) * n * sizeof(half);

    half *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, a_size);
    cudaMalloc(&d_b, b_size);
    cudaMalloc(&d_c, c_size);
    cudaMemset(d_c, 0, c_size);

    float ms =
        benchmark_kernel([&]() { launch_kernel(d_a, d_b, d_c); }, warmup, iterations);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return ms;
}

float test_hgemm_v1(int m, int n, int k, int warmup, int iterations) {
    dim3 block(32, 1);
    dim3 grid(n / 16, m / 16);
    return run_benchmark_with_buffers(
        m, n, k, warmup, iterations, [&](half *d_a, half *d_b, half *d_c) {
            hgemm_wmma_m16n16k16_V1<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        });
}

bool verify_hgemm_v1(int m, int n, int k) {
    dim3 block(32, 1);
    dim3 grid(n / 16, m / 16);
    return verify_kernel(m, n, k, [&](half *d_a, half *d_b, half *d_c) {
        hgemm_wmma_m16n16k16_V1<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    });
}

float test_hgemm_v3(int m, int n, int k, int warmup, int iterations) {
    dim3 block(32, 8);
    dim3 grid(n / 32, m / 64);
    return run_benchmark_with_buffers(
        m, n, k, warmup, iterations, [&](half *d_a, half *d_b, half *d_c) {
            hgemm_wmma_m16n16k16_V3<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        });
}

bool verify_hgemm_v3(int m, int n, int k) {
    dim3 block(32, 8);
    dim3 grid(n / 32, m / 64);
    return verify_kernel(m, n, k, [&](half *d_a, half *d_b, half *d_c) {
        hgemm_wmma_m16n16k16_V3<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    });
}

float test_hgemm_v4(int m, int n, int k, int warmup, int iterations) {
    dim3 block(32, 8);
    dim3 grid(n / 32, m / 64);
    return run_benchmark_with_buffers(
        m, n, k, warmup, iterations, [&](half *d_a, half *d_b, half *d_c) {
            hgemm_wmma_m16n16k16_V4<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        });
}

bool verify_hgemm_v4(int m, int n, int k) {
    dim3 block(32, 8);
    dim3 grid(n / 32, m / 64);
    return verify_kernel(m, n, k, [&](half *d_a, half *d_b, half *d_c) {
        hgemm_wmma_m16n16k16_V4<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    });
}

float test_hgemm_v5(int m, int n, int k, int warmup, int iterations) {
    dim3 block(32, 8);
    dim3 grid(n / 128, m / 128);
    return run_benchmark_with_buffers(
        m, n, k, warmup, iterations, [&](half *d_a, half *d_b, half *d_c) {
            hgemm_wmma_m16n16k16_V5_kernel<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        });
}

bool verify_hgemm_v5(int m, int n, int k) {
    dim3 block(32, 8);
    dim3 grid(n / 128, m / 128);
    return verify_kernel(m, n, k, [&](half *d_a, half *d_b, half *d_c) {
        hgemm_wmma_m16n16k16_V5_kernel<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    });
}

template <int OFFSET>
float test_hgemm_v6_offset_impl(int m, int n, int k, int warmup, int iterations) {
    dim3 block(32, 8);
    dim3 grid(n / 128, m / 128);
    return run_benchmark_with_buffers(
        m, n, k, warmup, iterations, [&](half *d_a, half *d_b, half *d_c) {
            hgemm_wmma_m16n16k16_V6_kernel<16, 16, 16, 4, 2, 2, 4, OFFSET>
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        });
}

template <int OFFSET>
bool verify_hgemm_v6_offset_impl(int m, int n, int k) {
    dim3 block(32, 8);
    dim3 grid(n / 128, m / 128);
    return verify_kernel(m, n, k, [&](half *d_a, half *d_b, half *d_c) {
        hgemm_wmma_m16n16k16_V6_kernel<16, 16, 16, 4, 2, 2, 4, OFFSET>
            <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    });
}

float test_hgemm_v6(int m, int n, int k, int offset, int warmup, int iterations) {
    switch (offset) {
    case 0: return test_hgemm_v6_offset_impl<0>(m, n, k, warmup, iterations);
    case 4: return test_hgemm_v6_offset_impl<4>(m, n, k, warmup, iterations);
    case 8: return test_hgemm_v6_offset_impl<8>(m, n, k, warmup, iterations);
    case 12: return test_hgemm_v6_offset_impl<12>(m, n, k, warmup, iterations);
    case 16: return test_hgemm_v6_offset_impl<16>(m, n, k, warmup, iterations);
    default: throw std::runtime_error("Unsupported offset for hgemm v6");
    }
}

bool verify_hgemm_v6(int m, int n, int k, int offset) {
    switch (offset) {
    case 0: return verify_hgemm_v6_offset_impl<0>(m, n, k);
    case 4: return verify_hgemm_v6_offset_impl<4>(m, n, k);
    case 8: return verify_hgemm_v6_offset_impl<8>(m, n, k);
    case 12: return verify_hgemm_v6_offset_impl<12>(m, n, k);
    case 16: return verify_hgemm_v6_offset_impl<16>(m, n, k);
    default: throw std::runtime_error("Unsupported offset for hgemm v6");
    }
}

template <int OFFSET>
float test_hgemm_v7_offset_impl(int m, int n, int k, int warmup, int iterations) {
    dim3 block(32, 8);
    dim3 grid(n / 128, m / 128);
    return run_benchmark_with_buffers(
        m, n, k, warmup, iterations, [&](half *d_a, half *d_b, half *d_c) {
            hgemm_wmma_m16n16k16_V7_kernel<16, 16, 16, 4, 2, 2, 4, OFFSET>
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        });
}

template <int OFFSET>
bool verify_hgemm_v7_offset_impl(int m, int n, int k) {
    dim3 block(32, 8);
    dim3 grid(n / 128, m / 128);
    return verify_kernel(m, n, k, [&](half *d_a, half *d_b, half *d_c) {
        hgemm_wmma_m16n16k16_V7_kernel<16, 16, 16, 4, 2, 2, 4, OFFSET>
            <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    });
}

float test_hgemm_v7(int m, int n, int k, int offset, int warmup, int iterations) {
    switch (offset) {
    case 0: return test_hgemm_v7_offset_impl<0>(m, n, k, warmup, iterations);
    case 4: return test_hgemm_v7_offset_impl<4>(m, n, k, warmup, iterations);
    case 8: return test_hgemm_v7_offset_impl<8>(m, n, k, warmup, iterations);
    case 12: return test_hgemm_v7_offset_impl<12>(m, n, k, warmup, iterations);
    case 16: return test_hgemm_v7_offset_impl<16>(m, n, k, warmup, iterations);
    default: throw std::runtime_error("Unsupported offset for hgemm v7");
    }
}

bool verify_hgemm_v7(int m, int n, int k, int offset) {
    switch (offset) {
    case 0: return verify_hgemm_v7_offset_impl<0>(m, n, k);
    case 4: return verify_hgemm_v7_offset_impl<4>(m, n, k);
    case 8: return verify_hgemm_v7_offset_impl<8>(m, n, k);
    case 12: return verify_hgemm_v7_offset_impl<12>(m, n, k);
    case 16: return verify_hgemm_v7_offset_impl<16>(m, n, k);
    default: throw std::runtime_error("Unsupported offset for hgemm v7");
    }
}

template <int OFFSET>
float test_hgemm_v8_offset_impl(int m, int n, int k, int warmup, int iterations) {
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    return run_benchmark_with_buffers(
        m, n, k, warmup, iterations, [&](half *d_a, half *d_b, half *d_c) {
            hgemm_cuda_core_V8<128, 128, 8, 8, 8, OFFSET>
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        });
}

template <int OFFSET>
bool verify_hgemm_v8_offset_impl(int m, int n, int k) {
    dim3 block(16, 16);
    dim3 grid(n / 128, m / 128);
    return verify_kernel(m, n, k, [&](half *d_a, half *d_b, half *d_c) {
        hgemm_cuda_core_V8<128, 128, 8, 8, 8, OFFSET>
            <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    });
}

float test_hgemm_v8(int m, int n, int k, int offset, int warmup, int iterations) {
    switch (offset) {
    case 0: return test_hgemm_v8_offset_impl<0>(m, n, k, warmup, iterations);
    case 4: return test_hgemm_v8_offset_impl<4>(m, n, k, warmup, iterations);
    case 8: return test_hgemm_v8_offset_impl<8>(m, n, k, warmup, iterations);
    case 12: return test_hgemm_v8_offset_impl<12>(m, n, k, warmup, iterations);
    case 16: return test_hgemm_v8_offset_impl<16>(m, n, k, warmup, iterations);
    default: throw std::runtime_error("Unsupported offset for hgemm v8");
    }
}

bool verify_hgemm_v8(int m, int n, int k, int offset) {
    switch (offset) {
    case 0: return verify_hgemm_v8_offset_impl<0>(m, n, k);
    case 4: return verify_hgemm_v8_offset_impl<4>(m, n, k);
    case 8: return verify_hgemm_v8_offset_impl<8>(m, n, k);
    case 12: return verify_hgemm_v8_offset_impl<12>(m, n, k);
    case 16: return verify_hgemm_v8_offset_impl<16>(m, n, k);
    default: throw std::runtime_error("Unsupported offset for hgemm v8");
    }
}

PYBIND11_MODULE(hgemm, m) {
    m.doc() = "HGEMM performance testing";

    m.def("test_hgemm_v1", &test_hgemm_v1,
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_hgemm_v1", &verify_hgemm_v1,
          py::arg("m"), py::arg("n"), py::arg("k"));

    m.def("test_hgemm_v3", &test_hgemm_v3,
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_hgemm_v3", &verify_hgemm_v3,
          py::arg("m"), py::arg("n"), py::arg("k"));

    m.def("test_hgemm_v4", &test_hgemm_v4,
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_hgemm_v4", &verify_hgemm_v4,
          py::arg("m"), py::arg("n"), py::arg("k"));

    m.def("test_hgemm_v5", &test_hgemm_v5,
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_hgemm_v5", &verify_hgemm_v5,
          py::arg("m"), py::arg("n"), py::arg("k"));

    m.def("test_hgemm_v6", &test_hgemm_v6,
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_hgemm_v6", &verify_hgemm_v6,
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"));

    m.def("test_hgemm_v7", &test_hgemm_v7,
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_hgemm_v7", &verify_hgemm_v7,
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"));

    m.def("test_hgemm_v8", &test_hgemm_v8,
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"),
          py::arg("warmup") = 10, py::arg("iterations") = 100);
    m.def("verify_hgemm_v8", &verify_hgemm_v8,
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("offset"));
}
