#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "flashatten.cu"
#include "flash_attn_mma_tiling_qkv.cu"

static void check_cuda(cudaError_t e, const char* m) {
    if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", m, cudaGetErrorString(e)); exit(1); }
}

static void rand_init(half* d, size_t n, unsigned s) {
    for (size_t i = 0; i < n; i++) {
        s = s * 1103515245 + 12345;
        d[i] = __float2half_rn(((float)((s>>16)&0x7FFF)/32768.0f)*2.0f-1.0f);
    }
}

int div_ceil_host(int a, int b) { return (a+b-1)/b; }

template<int kHD>
void run_naive(half *Q, half *K, half *V, half *O, int sl, int nh) {
    dim3 grid(1, div_ceil_host(sl, 16), nh);
    flash_attn_mma_naive_kernel<kHD,16,8,16,1,2><<<grid,32>>>(Q,K,V,O,sl);
}

template<int kHD>
void run_41warp(half *Q, half *K, half *V, half *O, int sl, int nh) {
    dim3 grid(1, div_ceil_host(sl, 64), nh);
    flash_attn_mma_41warp_18mma_kernel<kHD><<<grid,128>>>(Q,K,V,O,sl);
}

template<int kHD>
void run_opt(half *Q, half *K, half *V, half *O, int sl, int nh) {
    dim3 grid(1, div_ceil_host(sl, 64), nh);
    flash_attn_mma_41warp_opt_kernel<kHD><<<grid,128>>>(Q,K,V,O,sl);
}

template<int kHD>
void run_tiled(half *Q, half *K, half *V, half *O, int sl, int nh) {
    dim3 grid(1, div_ceil_host(sl, 64), nh);
    flash_attn_mma_41warp_tiled_kernel<kHD><<<grid,128>>>(Q,K,V,O,sl);
}

template<int kHD>
void run_tiled_v2(half *Q, half *K, half *V, half *O, int sl, int nh) {
    dim3 grid(1, div_ceil_host(sl, 64), nh);
    flash_attn_mma_41warp_tiled_v2_kernel<kHD><<<grid,128>>>(Q,K,V,O,sl);
}

template<int kHD>
void run_pipeV(half *Q, half *K, half *V, half *O, int sl, int nh) {
    dim3 grid(1, div_ceil_host(sl, 64), nh);
    flash_attn_mma_41warp_tiled_pipeV_kernel<kHD,16,8,16,4,1,1,8,2><<<grid,128>>>(Q,K,V,O,sl);
}

template<int kHD>
void run_splitkv(half *Q, half *K, half *V, half *O, int sl, int nh) {
    constexpr bool big = (kHD >= 128); constexpr int Q_tiles = big ? 8 : 4;
    constexpr int kWarpTileSeqLenK = big ? 16 : 8;
    constexpr int kWarpTileHeadDimV = kHD / 8; constexpr int kMmaTileSeqLenP = big ? 8 : 4;
    constexpr int smem_sz = (big ? 24576 : 12288);
    dim3 grid(div_ceil_host(sl, 16 * Q_tiles), nh);
    dim3 block(32 * Q_tiles);
    flash_attn_mma_stages_split_q_tiling_qkv_kernel<kHD,16,8,16,Q_tiles,1,kMmaTileSeqLenP,1,1,kWarpTileSeqLenK,1,kWarpTileHeadDimV,1,2,8,8,8>
        <<<grid, block, smem_sz>>>(Q,K,V,O,sl,nh);
}

void dispatch(int hd, half* Q, half* K, half* V, half* O, int sl, int nh, int kt) {
    if (hd==64) {
        if (kt==0) run_naive<64>(Q,K,V,O,sl,nh);
        else if (kt==1) run_41warp<64>(Q,K,V,O,sl,nh);
        else if (kt==2) run_opt<64>(Q,K,V,O,sl,nh);
        else if (kt==3) run_tiled<64>(Q,K,V,O,sl,nh);
        else if (kt==4) run_tiled_v2<64>(Q,K,V,O,sl,nh);
        else if (kt==5) run_pipeV<64>(Q,K,V,O,sl,nh);
        else run_splitkv<64>(Q,K,V,O,sl,nh);
    } else {
        if (kt==0) run_naive<128>(Q,K,V,O,sl,nh);
        else if (kt==1) run_41warp<128>(Q,K,V,O,sl,nh);
        else if (kt==2) run_opt<128>(Q,K,V,O,sl,nh);
        else if (kt==3) run_tiled<128>(Q,K,V,O,sl,nh);
        else if (kt==4) run_tiled_v2<128>(Q,K,V,O,sl,nh);
        else if (kt==5) run_pipeV<128>(Q,K,V,O,sl,nh);
        else run_splitkv<128>(Q,K,V,O,sl,nh);
    }
}

int main() {
    int dev; cudaGetDevice(&dev);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);

    cudaFuncSetAttribute(flash_attn_mma_41warp_18mma_kernel<128>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, p.sharedMemPerBlockOptin);
    cudaFuncSetAttribute(flash_attn_mma_41warp_opt_kernel<128>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, p.sharedMemPerBlockOptin);
    cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_pipeV_kernel<128,16,8,16,4,1,1,8,2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, p.sharedMemPerBlockOptin);
    cudaFuncSetAttribute(flash_attn_mma_stages_split_q_tiling_qkv_kernel<128,16,8,16,8,1,8,1,1,16,1,16,1,2,8,8,8>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, p.sharedMemPerBlockOptin);

    const int NH = 4;
    struct { int hd, sl; } configs[] = {{64,4096},{128,8192}};

    printf("GPU: %s  SM%d.%d  shared=%zuKB opt_in=%zuKB\n",
           p.name, p.major, p.minor, p.sharedMemPerBlock/1024, p.sharedMemPerBlockOptin/1024);

    for (int ci=0; ci<2; ci++) {
        int hd=configs[ci].hd, sl=configs[ci].sl;
        size_t n = (size_t)NH*sl*hd, bytes=n*sizeof(half);
        printf("\n>>> hd=%d sl=%d (elements=%zu)\n", hd, sl, n);

        std::vector<half> hQ(n),hK(n),hV(n),hO(n);
        rand_init(hQ.data(),n,100); rand_init(hK.data(),n,200); rand_init(hV.data(),n,300);

        half *dQ,*dK,*dV,*dO;
        check_cuda(cudaMalloc(&dQ,bytes),"Q"); check_cuda(cudaMalloc(&dK,bytes),"K");
        check_cuda(cudaMalloc(&dV,bytes),"V"); check_cuda(cudaMalloc(&dO,bytes),"O");
        check_cuda(cudaMemcpy(dQ,hQ.data(),bytes,cudaMemcpyHostToDevice),"");
        check_cuda(cudaMemcpy(dK,hK.data(),bytes,cudaMemcpyHostToDevice),"");
        check_cuda(cudaMemcpy(dV,hV.data(),bytes,cudaMemcpyHostToDevice),"");

        const char* knames[] = {"naive","41warp","opt","tiled","v2","pipeV","splitkv"};

        for (int kt=0; kt<7; kt++) {
            dispatch(hd,dQ,dK,dV,dO,sl,NH,kt);
            cudaDeviceSynchronize();
            for (int w=0; w<3; w++) dispatch(hd,dQ,dK,dV,dO,sl,NH,kt);
            cudaDeviceSynchronize();

            cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
            cudaEventRecord(s);
            for (int it=0; it<10; it++) dispatch(hd,dQ,dK,dV,dO,sl,NH,kt);
            cudaEventRecord(e); cudaEventSynchronize(e);
            float ms; cudaEventElapsedTime(&ms,s,e);
            double flops=4.0*NH*sl*sl*hd;
            printf("  %-8s  %.3f ms  %.3f TFLOPS\n", knames[kt], ms/10.0, flops/(ms/10.0*1e-3)/1e12);
            cudaEventDestroy(s); cudaEventDestroy(e);
        }

        check_cuda(cudaFree(dQ),""); check_cuda(cudaFree(dK),"");
        check_cuda(cudaFree(dV),""); check_cuda(cudaFree(dO),"");
    }
    return 0;
}
