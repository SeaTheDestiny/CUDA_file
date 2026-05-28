#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "flash_decode.cu"

static const char* csv_path = "results_decode.csv";

static void check_cuda(cudaError_t e, const char* m) {
    if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", m, cudaGetErrorString(e)); exit(1); }
}

static void init_random(half* d, unsigned s, size_t n) {
    unsigned x = s;
    for (size_t i = 0; i < n; i++) {
        x = x * 1103515245 + 12345;
        d[i] = __float2half_rn(((float)((x>>16)&0x7FFF)/32768.0f) * 2.0f - 1.0f);
    }
}

static void cpu_decode_attention_fp32(
    const float* Q, const float* K, const float* V,
    float* O, int num_heads, int Q_seqlen, int KV_seqlen, int kHeadDim)
{
    float scale = 1.0f / sqrtf((float)kHeadDim);
    for (int h = 0; h < num_heads; h++) {
        const float* qh = Q + (size_t)h * Q_seqlen * kHeadDim;
        const float* kh = K + (size_t)h * KV_seqlen * kHeadDim;
        const float* vh = V + (size_t)h * KV_seqlen * kHeadDim;
        float* oh = O + (size_t)h * Q_seqlen * kHeadDim;
        for (int qi = 0; qi < Q_seqlen; qi++) {
            std::vector<float> scores(KV_seqlen);
            float max_val = -INFINITY;
            for (int kj = 0; kj < KV_seqlen; kj++) {
                float s = 0.0f;
                for (int d = 0; d < kHeadDim; d++)
                    s += qh[(size_t)qi * kHeadDim + d] * kh[(size_t)kj * kHeadDim + d];
                s *= scale;
                scores[kj] = s;
                if (s > max_val) max_val = s;
            }
            float sum_exp = 0.0f;
            for (int kj = 0; kj < KV_seqlen; kj++) {
                float v = expf(scores[kj] - max_val);
                scores[kj] = v;
                sum_exp += v;
            }
            for (int kj = 0; kj < KV_seqlen; kj++) scores[kj] /= sum_exp;
            for (int d = 0; d < kHeadDim; d++) {
                float o_val = 0.0f;
                for (int kj = 0; kj < KV_seqlen; kj++)
                    o_val += scores[kj] * vh[(size_t)kj * kHeadDim + d];
                oh[(size_t)qi * kHeadDim + d] = o_val;
            }
        }
    }
}

static void compute_error(const half* g, const float* c, size_t n, float* me, float* rmse) {
    double ss = 0;
    float mx = 0;
    for (size_t i = 0; i < n; i++) {
        float gv = __half2float(g[i]);
        float cv = c[i];
        float d = fabsf(gv - cv);
        ss += (double)d * d;
        float r = d / fmaxf(fabsf(cv), 1e-8f);
        if (r > mx) mx = r;
    }
    *me = mx;
    *rmse = (float)sqrt(ss / (double)n);
}

// ---- Launch helpers ----
template<int kHeadDim, int kMmaAtomM, int kMmaAtomN, int kMmaAtomK,
         int kWarpTileSeqLenQ, int kWarpTileSeqLenK>
void l_kernel1(half* Q, half* K, half* V, int Q_seqlen, int KV_seqlen, int head_id,
               int split_num, half* O_workspace, float* lse_workspace)
{
    constexpr int Br = kMmaAtomM * kWarpTileSeqLenQ;
    int ntr = div_ceil(Q_seqlen, Br);
    dim3 grid(split_num, ntr, 1);
    dim3 block(32);
    flash_decode_mma_naive_kernel_1<
        kHeadDim, kMmaAtomM, kMmaAtomN, kMmaAtomK,
        kWarpTileSeqLenQ, kWarpTileSeqLenK>
    <<<grid, block>>>(Q, K, V, Q_seqlen, KV_seqlen, head_id,
                      O_workspace, lse_workspace);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "Kernel_1 launch failed: %s\n", cudaGetErrorString(e));
    }
}

template<int kHeadDim>
void l_kernel2(half* O_workspace, float* lse_workspace, int split_num, int num_heads)
{
    constexpr int block_threads = kHeadDim * 4;
    dim3 grid(num_heads, 1, 1);
    dim3 block(block_threads);
    flash_decode_mma_naive_kernel_2<kHeadDim>
    <<<grid, block>>>(O_workspace, lse_workspace, split_num);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "Kernel_2 launch failed: %s\n", cudaGetErrorString(e));
    }
}

// =============================================
// Host wrapper 1: kernel_1 only  (split_num=1, no kernel_2 needed)
// Output layout matches standard [head*Q_seqlen*hd]
// =============================================
template<int kHeadDim>
void run_decode_kernel1_only(half* Q, half* K, half* V,
    int Q_seqlen, int KV_seqlen, int num_heads,
    half* O_workspace, float* lse_workspace)
{
    constexpr int kMmaAtomM = 16, kMmaAtomN = 8, kMmaAtomK = 16;
    constexpr int kWarpTileSeqLenQ = 1, kWarpTileSeqLenK = 2;
    for (int h = 0; h < num_heads; h++) {
        l_kernel1<kHeadDim, kMmaAtomM, kMmaAtomN, kMmaAtomK,
                  kWarpTileSeqLenQ, kWarpTileSeqLenK>(
            Q, K, V, Q_seqlen, KV_seqlen, h, 1, O_workspace, lse_workspace);
    }
}

// =============================================
// Host wrapper 2: full pipeline (kernel_1 + kernel_2)
// Requires Q_seqlen=1 because kernel_2 hardcodes that stride
// O_workspace used as scratch; final result at O_workspace[head_id * kHeadDim:...]
// =============================================
template<int kHeadDim>
void run_decode_pipeline(half* Q, half* K, half* V,
    int Q_seqlen, int KV_seqlen, int num_heads, int split_num,
    half* O_workspace, float* lse_workspace)
{
    constexpr int kMmaAtomM = 16, kMmaAtomN = 8, kMmaAtomK = 16;
    constexpr int kWarpTileSeqLenQ = 1, kWarpTileSeqLenK = 2;
    for (int h = 0; h < num_heads; h++) {
        l_kernel1<kHeadDim, kMmaAtomM, kMmaAtomN, kMmaAtomK,
                  kWarpTileSeqLenQ, kWarpTileSeqLenK>(
            Q, K, V, Q_seqlen, KV_seqlen, h, split_num,
            O_workspace, lse_workspace);
    }
    cudaDeviceSynchronize();
    l_kernel2<kHeadDim>(O_workspace, lse_workspace, split_num, num_heads);
}

// =============================================
// Macro helpers for timing
// =============================================
#define TIME_KERNEL1_ONLY(name, hd_exp) \
static double t_##name(int hd, half* Q, half* K, half* V, \
    int Q_seqlen, int KV_seqlen, int num_heads, \
    half* O_workspace, float* lse_workspace) \
{ \
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e); \
    auto w=[&](int h){if(h==32)run_decode_kernel1_only<32>(Q,K,V,Q_seqlen,KV_seqlen,num_heads,O_workspace,lse_workspace); \
                      else if(h==64)run_decode_kernel1_only<64>(Q,K,V,Q_seqlen,KV_seqlen,num_heads,O_workspace,lse_workspace); \
                      else run_decode_kernel1_only<128>(Q,K,V,Q_seqlen,KV_seqlen,num_heads,O_workspace,lse_workspace);}; \
    for(int i=0;i<5;i++)w(hd);cudaDeviceSynchronize();cudaEventRecord(s); \
    for(int i=0;i<10;i++)w(hd);cudaEventRecord(e);cudaEventSynchronize(e); \
    float ms;cudaEventElapsedTime(&ms,s,e);cudaEventDestroy(s);cudaEventDestroy(e);return ms/10.0; \
}

TIME_KERNEL1_ONLY(kernel1_only, 0)

#define TIME_PIPELINE(name, hd_exp) \
static double t_##name(int hd, half* Q, half* K, half* V, \
    int Q_seqlen, int KV_seqlen, int num_heads, int split_num, \
    half* O_workspace, float* lse_workspace) \
{ \
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e); \
    auto w=[&](int h){if(h==32)run_decode_pipeline<32>(Q,K,V,Q_seqlen,KV_seqlen,num_heads,split_num,O_workspace,lse_workspace); \
                      else if(h==64)run_decode_pipeline<64>(Q,K,V,Q_seqlen,KV_seqlen,num_heads,split_num,O_workspace,lse_workspace); \
                      else run_decode_pipeline<128>(Q,K,V,Q_seqlen,KV_seqlen,num_heads,split_num,O_workspace,lse_workspace);}; \
    for(int i=0;i<5;i++)w(hd);cudaDeviceSynchronize();cudaEventRecord(s); \
    for(int i=0;i<10;i++)w(hd);cudaEventRecord(e);cudaEventSynchronize(e); \
    float ms;cudaEventElapsedTime(&ms,s,e);cudaEventDestroy(s);cudaEventDestroy(e);return ms/10.0; \
}

TIME_PIPELINE(pipeline, 0)

#undef TIME_KERNEL1_ONLY
#undef TIME_PIPELINE

// =============================================
// main
// =============================================
int main() {
    int dev;
    cudaError_t cerr = cudaGetDevice(&dev);
    if (cerr != cudaSuccess) {
        fprintf(stderr, "ERROR: No CUDA device available: %s\n", cudaGetErrorString(cerr));
        fprintf(stderr, "Test requires a GPU with compute capability >= sm_80\n");
        return 1;
    }
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    printf("GPU: %s (SM %d.%d)  smem=%zuKB  opt=%zuKB\n",
           p.name, p.major, p.minor,
           p.sharedMemPerBlock / 1024, p.sharedMemPerBlockOptin / 1024);
    if (p.major < 8) {
        fprintf(stderr, "ERROR: GPU SM %d.%d < sm_80 required by kernels using mma.sync\n", p.major, p.minor);
        return 2;
    }

    const int hds[] = {32, 64, 128};
    const int kv_sls[] = {128, 256, 512, 1024, 2048, 4096, 8192};
    const int num_heads = 4;

    FILE* csv = fopen(csv_path, "w");
    fprintf(csv, "head_dim,q_seqlen,kv_seqlen,kernel,time_ms,tflops,max_rel_error,rmse\n");

    // ---------------------------------------------------------------
    // Test A: kernel_1 only (split_num = 1)
    // No kernel_2 needed, O_workspace = final output
    // Q_seqlen can be > 1
    // ---------------------------------------------------------------
    printf("\n========== TEST A: kernel_1 only (split_num=1) ==========\n");
    const int Q_seqlen_multi = 4;
    for (int hi = 0; hi < 3; hi++) {
        int hd = hds[hi];
        for (int si = 0; si < 7; si++) {
            int kv_sl = kv_sls[si];
            int q_sl = Q_seqlen_multi;

            size_t q_n = (size_t)num_heads * q_sl * hd;
            size_t kv_n = (size_t)num_heads * kv_sl * hd;
            size_t kv_bytes = kv_n * sizeof(half);
            size_t q_bytes = q_n * sizeof(half);

            // For kernel_1 with split_num=1, O_workspace needs:
            //   [num_heads][1(gridDim.x)][q_sl][hd] = num_heads * q_sl * hd
            size_t o_bytes = q_bytes;
            size_t lse_bytes = (size_t)num_heads * 1 * q_sl * sizeof(float);

            printf("\n>>> [kernel1_only] hd=%d  q_sl=%d  kv_sl=%d\n", hd, q_sl, kv_sl);

            std::vector<half> hQ(q_n), hK(kv_n), hV(kv_n);
            std::vector<float> fQ(q_n), fK(kv_n), fV(kv_n);
            init_random(hQ.data(), 100, q_n);
            init_random(hK.data(), 200, kv_n);
            init_random(hV.data(), 300, kv_n);
            for (size_t i = 0; i < q_n; i++) fQ[i] = __half2float(hQ[i]);
            for (size_t i = 0; i < kv_n; i++) { fK[i] = __half2float(hK[i]); fV[i] = __half2float(hV[i]); }

            half *dQ, *dK, *dV, *dO_workspace;
            float *dLse_workspace;
            check_cuda(cudaMalloc(&dQ, q_bytes), "dQ");
            check_cuda(cudaMalloc(&dK, kv_bytes), "dK");
            check_cuda(cudaMalloc(&dV, kv_bytes), "dV");
            check_cuda(cudaMalloc(&dO_workspace, o_bytes), "dO_workspace");
            check_cuda(cudaMalloc(&dLse_workspace, lse_bytes), "dLse_workspace");
            check_cuda(cudaMemcpy(dQ, hQ.data(), q_bytes, cudaMemcpyHostToDevice), "");
            check_cuda(cudaMemcpy(dK, hK.data(), kv_bytes, cudaMemcpyHostToDevice), "");
            check_cuda(cudaMemcpy(dV, hV.data(), kv_bytes, cudaMemcpyHostToDevice), "");

            // CPU reference
            std::vector<float> cpuO(q_n);
            cpu_decode_attention_fp32(fQ.data(), fK.data(), fV.data(), cpuO.data(),
                                      num_heads, q_sl, kv_sl, hd);

            // Run GPU kernel1_only
            double ms = t_kernel1_only(hd, dQ, dK, dV, q_sl, kv_sl, num_heads,
                                       dO_workspace, dLse_workspace);

            std::vector<half> gO(q_n);
            check_cuda(cudaMemcpy(gO.data(), dO_workspace, o_bytes, cudaMemcpyDeviceToHost), "");
            float me, rmse;
            compute_error(gO.data(), cpuO.data(), q_n, &me, &rmse);
            double flops = 4.0 * num_heads * q_sl * kv_sl * hd;
            double tflops = flops / (ms * 1e-3) / 1e12;
            printf("  [kernel1_only] %.3f ms  %.3f TFLOPS  max_rel_err=%.2e  rmse=%.2e\n",
                   ms, tflops, me, rmse);
            fprintf(csv, "%d,%d,%d,%s,%.6f,%.6f,%.6e,%.6e\n",
                    hd, q_sl, kv_sl, "kernel1_only", ms, tflops, me, rmse);
            fflush(csv);

            check_cuda(cudaFree(dQ), ""); check_cuda(cudaFree(dK), "");
            check_cuda(cudaFree(dV), ""); check_cuda(cudaFree(dO_workspace), "");
            check_cuda(cudaFree(dLse_workspace), "");
        }
    }

    // ---------------------------------------------------------------
    // Test B: Full pipeline (kernel_1 + kernel_2) with Q_seqlen = 1
    // This tests the split-KV reduce path
    // split_num = 4
    // ---------------------------------------------------------------
    printf("\n========== TEST B: Full pipeline (kernel_1 + kernel_2), Q_seqlen=1 ==========\n");
    const int Q_seqlen_decode = 1;
    const int split_num = 4;

    for (int hi = 0; hi < 3; hi++) {
        int hd = hds[hi];
        for (int si = 0; si < 7; si++) {
            int kv_sl = kv_sls[si];
            int q_sl = Q_seqlen_decode;

            // Only test kv_sl that divides evenly by split_num (kernel_1 uses integer division)
            if (kv_sl % split_num != 0) continue;

            size_t q_n = (size_t)num_heads * q_sl * hd;
            size_t kv_n = (size_t)num_heads * kv_sl * hd;
            size_t kv_bytes = kv_n * sizeof(half);
            size_t q_bytes = q_n * sizeof(half);

            // O_workspace: [num_heads][split_num][q_sl][hd]
            size_t o_ws_bytes = (size_t)num_heads * split_num * q_sl * hd * sizeof(half);
            // lse_workspace: [num_heads][split_num][q_sl]
            size_t lse_ws_bytes = (size_t)num_heads * split_num * q_sl * sizeof(float);

            printf("\n>>> [pipeline] hd=%d  q_sl=%d  kv_sl=%d  split_num=%d\n",
                   hd, q_sl, kv_sl, split_num);

            std::vector<half> hQ(q_n), hK(kv_n), hV(kv_n);
            std::vector<float> fQ(q_n), fK(kv_n), fV(kv_n);
            init_random(hQ.data(), 100, q_n);
            init_random(hK.data(), 200, kv_n);
            init_random(hV.data(), 300, kv_n);
            for (size_t i = 0; i < q_n; i++) fQ[i] = __half2float(hQ[i]);
            for (size_t i = 0; i < kv_n; i++) { fK[i] = __half2float(hK[i]); fV[i] = __half2float(hV[i]); }

            half *dQ, *dK, *dV, *dO_workspace;
            float *dLse_workspace;
            check_cuda(cudaMalloc(&dQ, q_bytes), "dQ");
            check_cuda(cudaMalloc(&dK, kv_bytes), "dK");
            check_cuda(cudaMalloc(&dV, kv_bytes), "dV");
            check_cuda(cudaMalloc(&dO_workspace, o_ws_bytes), "dO_workspace");
            check_cuda(cudaMalloc(&dLse_workspace, lse_ws_bytes), "dLse_workspace");
            check_cuda(cudaMemcpy(dQ, hQ.data(), q_bytes, cudaMemcpyHostToDevice), "");
            check_cuda(cudaMemcpy(dK, hK.data(), kv_bytes, cudaMemcpyHostToDevice), "");
            check_cuda(cudaMemcpy(dV, hV.data(), kv_bytes, cudaMemcpyHostToDevice), "");

            // CPU reference
            std::vector<float> cpuO(q_n);
            cpu_decode_attention_fp32(fQ.data(), fK.data(), fV.data(), cpuO.data(),
                                      num_heads, q_sl, kv_sl, hd);

            // Run GPU pipeline
            double ms = t_pipeline(hd, dQ, dK, dV, q_sl, kv_sl, num_heads, split_num,
                                   dO_workspace, dLse_workspace);

            // Final output: O_workspace[head_id * hd + tid] from kernel_2
            // Layout: num_heads * hd half values at O_workspace[0]
            size_t final_o_bytes = (size_t)num_heads * hd * sizeof(half);
            std::vector<half> gO_final(num_heads * hd);
            check_cuda(cudaMemcpy(gO_final.data(), dO_workspace, final_o_bytes, cudaMemcpyDeviceToHost), "");

            // Compare against CPU (stored as [head * Q_seqlen * hd + qi * hd + d])
            // Reshape: CPU is [num_heads * q_sl * hd], GPU final is [num_heads * hd]
            // Map: for each head, copy q_sl rows
            std::vector<half> gO_reshaped(q_n);
            for (int h = 0; h < num_heads; h++) {
                for (int qi = 0; qi < q_sl; qi++) {
                    for (int d = 0; d < hd; d++) {
                        gO_reshaped[(size_t)h * q_sl * hd + (size_t)qi * hd + d] =
                            gO_final[(size_t)h * hd + d];
                    }
                }
            }

            float me, rmse;
            compute_error(gO_reshaped.data(), cpuO.data(), q_n, &me, &rmse);
            double flops = 4.0 * num_heads * q_sl * kv_sl * hd;
            double tflops = flops / (ms * 1e-3) / 1e12;
            printf("  [pipeline   ] %.3f ms  %.3f TFLOPS  max_rel_err=%.2e  rmse=%.2e\n",
                   ms, tflops, me, rmse);
            fprintf(csv, "%d,%d,%d,%s,%.6f,%.6f,%.6e,%.6e\n",
                    hd, q_sl, kv_sl, "pipeline", ms, tflops, me, rmse);
            fflush(csv);

            check_cuda(cudaFree(dQ), ""); check_cuda(cudaFree(dK), "");
            check_cuda(cudaFree(dV), ""); check_cuda(cudaFree(dO_workspace), "");
            check_cuda(cudaFree(dLse_workspace), "");
        }
    }

    fclose(csv);
    printf("\nDone -> %s\n", csv_path);
    return 0;
}
