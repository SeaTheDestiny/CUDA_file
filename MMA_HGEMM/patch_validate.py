import sys

with open("validate_mma_hgemm.cu", "r") as f:
    code = f.read()

# Add launch_v4
launch_v3_code = """void launch_v3(half* d_a, half* d_b, half* d_c, int n) {
    dim3 block(32, 8, 1);
    dim3 grid(div_ceil(n, 128), div_ceil(n, 128), 1);
    constexpr size_t kSmemBytes =
        2 * 128 * 32 * sizeof(half) +
        2 * 32 * 128 * sizeof(half);
    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel
        <<<grid, block, kSmemBytes>>>(d_a, d_b, d_c, n, n, n);
}"""

launch_v4_code = """void launch_v4(half* d_a, half* d_b, half* d_c, int n) {
    dim3 block(32, 8, 1);
    dim3 grid(div_ceil(n, 128), div_ceil(n, 128), 1);
    constexpr size_t kSmemBytes =
        2 * 128 * 32 * sizeof(half) +
        2 * 32 * 128 * sizeof(half);
    hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_v4_kernel
        <<<grid, block, kSmemBytes>>>(d_a, d_b, d_c, n, n, n);
}"""

code = code.replace(launch_v3_code, launch_v3_code + "\n\n" + launch_v4_code)

# Add h_c_v4 vector
code = code.replace("std::vector<half> h_c_v3(elems, __float2half(0.0f));", "std::vector<half> h_c_v3(elems, __float2half(0.0f));\n    std::vector<half> h_c_v4(elems, __float2half(0.0f));")

# Launch and copy back for v4
launch_copy_v3 = """    CHECK_CUDA(cudaMemset(d_c, 0, bytes));
    launch_v3(d_a, d_b, d_c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_c_v3.data(), d_c, bytes, cudaMemcpyDeviceToHost));"""

launch_copy_v4 = """    CHECK_CUDA(cudaMemset(d_c, 0, bytes));
    launch_v4(d_a, d_b, d_c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_c_v4.data(), d_c, bytes, cudaMemcpyDeviceToHost));"""

code = code.replace(launch_copy_v3, launch_copy_v3 + "\n\n" + launch_copy_v4)

# Validation v4_pass
v3_pass_code = """    float v3_max_abs = 0.0f;
    float v3_max_rel = 0.0f;
    size_t v3_bad_idx = elems;
    const bool v3_pass = check_tensor_against_ref(
        h_c_v3, h_ref, n, atol, rtol, &v3_max_abs, &v3_max_rel, &v3_bad_idx);"""

v4_pass_code = """    float v4_max_abs = 0.0f;
    float v4_max_rel = 0.0f;
    size_t v4_bad_idx = elems;
    const bool v4_pass = check_tensor_against_ref(
        h_c_v4, h_ref, n, atol, rtol, &v4_max_abs, &v4_max_rel, &v4_bad_idx);"""

code = code.replace(v3_pass_code, v3_pass_code + "\n\n" + v4_pass_code)

# update pass
code = code.replace("const bool pass = v1_pass && v2_pass && v3_pass && v1_v2_pass && v2_v3_pass;", "const bool pass = v1_pass && v2_pass && v3_pass && v4_pass && v1_v2_pass && v2_v3_pass;")

v3_print_code = """    std::printf("  V3 vs REF  | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v3_pass ? "YES" : "NO", v3_max_abs, v3_max_rel);
    if (!v3_pass) {
        const size_t row = v3_bad_idx / static_cast<size_t>(n);
        const size_t col = v3_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\\n");"""

v4_print_code = """    std::printf("  V4 vs REF  | pass=%s | max_abs=%.6f | max_rel=%.6f",
                v4_pass ? "YES" : "NO", v4_max_abs, v4_max_rel);
    if (!v4_pass) {
        const size_t row = v4_bad_idx / static_cast<size_t>(n);
        const size_t col = v4_bad_idx % static_cast<size_t>(n);
        std::printf(" | first_bad=(%zu,%zu)", row, col);
    }
    std::printf("\\n");"""

code = code.replace(v3_print_code, v3_print_code + "\n\n" + v4_print_code)

with open("validate_mma_hgemm.cu", "w") as f:
    f.write(code)

