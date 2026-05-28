#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "flashatten.cu"
#include "flash_attn_mma_tiling_qkv.cu"

static const char* csv_path = "results.csv";

static void check_cuda(cudaError_t e, const char* m) { if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",m,cudaGetErrorString(e));exit(1);} }
static void init_random(half* d, unsigned s, size_t n) { unsigned x=s; for(size_t i=0;i<n;i++){x=x*1103515245+12345;d[i]=__float2half_rn(((float)((x>>16)&0x7FFF)/32768.0f)*2.0f-1.0f);} }
static void cpu_attention_fp32(const float* Q,const float* K,const float* V,float* O,int heads,int sl,int hd) {
    float scale=1.0f/sqrtf((float)hd); std::vector<float> S((size_t)sl*sl),P((size_t)sl*sl);
    for(int h=0;h<heads;h++){const float *qh=Q+(size_t)h*sl*hd,*kh=K+(size_t)h*sl*hd,*vh=V+(size_t)h*sl*hd;float*oh=O+(size_t)h*sl*hd;
        for(int i=0;i<sl;i++)for(int j=0;j<sl;j++){float s=0;for(int d=0;d<hd;d++)s+=qh[(size_t)i*hd+d]*kh[(size_t)j*hd+d];S[(size_t)i*sl+j]=s*scale;}
        for(int i=0;i<sl;i++){float rm=-INFINITY,rs=0;for(int j=0;j<sl;j++){float v=S[(size_t)i*sl+j];if(v>rm)rm=v;}
            for(int j=0;j<sl;j++){float v=expf(S[(size_t)i*sl+j]-rm);P[(size_t)i*sl+j]=v;rs+=v;}for(int j=0;j<sl;j++)P[(size_t)i*sl+j]/=rs;}
        for(int i=0;i<sl;i++)for(int d=0;d<hd;d++){float v=0;for(int j=0;j<sl;j++)v+=P[(size_t)i*sl+j]*vh[(size_t)j*hd+d];oh[(size_t)i*hd+d]=v;}
    }
}
static void compute_error(const half* g,const float* c,size_t n,float* me,float* rmse){double ss=0;float mx=0;
    for(size_t i=0;i<n;i++){float gv=__half2float(g[i]),cv=c[i],d=fabsf(gv-cv);ss+=(double)d*d;float r=d/fmaxf(fabsf(cv),1e-8f);if(r>mx)mx=r;}*me=mx;*rmse=(float)sqrt(ss/(double)n);}

// launch helpers
template<int kHD> void l_naive(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,16);dim3 g(1,ntr,nh);flash_attn_mma_naive_kernel<kHD,16,8,16,1,2><<<g,32>>>(Q,K,V,O,sl);}
template<int kHD> void l_41warp(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,64);dim3 g(1,ntr,nh);flash_attn_mma_41warp_18mma_kernel<kHD><<<g,128>>>(Q,K,V,O,sl);}
template<int kHD> void l_opt(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,64);dim3 g(1,ntr,nh);flash_attn_mma_41warp_opt_kernel<kHD><<<g,128>>>(Q,K,V,O,sl);}
template<int kHD> void l_tiled(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,64);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_kernel<kHD><<<g,128>>>(Q,K,V,O,sl);}
template<int kHD> void l_tiled_v2(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,64);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_v2_kernel<kHD><<<g,128>>>(Q,K,V,O,sl);}
template<int kHD> void l_pipeV(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,64);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_pipeV_kernel<kHD,16,8,16,4,1,1,8,2><<<g,128>>>(Q,K,V,O,sl);}
template<int kHD> void l_8w_k16reg(half* Q,half* K,half* V,half* O,int sl,int nh){constexpr int Br=16*1*8;int ntr=div_ceil(sl,Br);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_8warp_k16reg_kernel<kHD,16,8,16,8,1,1,16,2><<<g,WARP_SIZE*8>>>(Q,K,V,O,sl);}
template<int kHD> void l_8w_k16pad(half* Q,half* K,half* V,half* O,int sl,int nh){constexpr int Br=16*1*8;int ntr=div_ceil(sl,Br);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_8warp_k16pad_kernel<kHD,16,8,16,8,1,1,16,2><<<g,WARP_SIZE*8>>>(Q,K,V,O,sl);}
template<int kHD> void l_8w_k16(half* Q,half* K,half* V,half* O,int sl,int nh){constexpr int Br=16*1*8;int ntr=div_ceil(sl,Br);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_8warp_k16_kernel<kHD,16,8,16,8,1,1,16,2><<<g,WARP_SIZE*8>>>(Q,K,V,O,sl);}
template<int kHD> void l_8w_fhs(half* Q,half* K,half* V,half* O,int sl,int nh){constexpr int Br=16*1*8;int ntr=div_ceil(sl,Br);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_8warp_fhs_kernel<kHD,16,8,16,8,1,1,8,2><<<g,WARP_SIZE*8>>>(Q,K,V,O,sl);}
template<int kHD> void l_pipeV_fhs(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,64);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_pipeV_fhs_kernel<kHD,16,8,16,4,1,1,8,2><<<g,128>>>(Q,K,V,O,sl);}
template<int kHD> void l_pipeV_fp32(half* Q,half* K,half* V,half* O,int sl,int nh){int ntr=div_ceil(sl,64);dim3 g(1,ntr,nh);flash_attn_mma_41warp_tiled_pipeV_fp32_kernel<kHD,16,8,16,4,1,1,8,2><<<g,128>>>(Q,K,V,O,sl);}
template<int kHD> void l_splitkv(half* Q,half* K,half* V,half* O,int sl,int nh){
    constexpr bool big=(kHD>=128);constexpr int Qt=big?8:4;constexpr int Br=16*Qt;constexpr int wK=big?16:8;
    constexpr int wHV=kHD/8;constexpr int mP=big?8:4;constexpr int sm=(big?24576:12288);
    dim3 g(div_ceil(sl,Br),nh);dim3 b(32*Qt);
    flash_attn_mma_stages_split_q_tiling_qkv_kernel<kHD,16,8,16,Qt,1,mP,1,1,wK,1,wHV,1,2,8,8,8><<<g,b,sm>>>(Q,K,V,O,sl,nh);}

#define TIME(name) \
static double t_##name(int hd, half* Q, half* K, half* V, half* O, int sl, int nh) { \
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); \
    auto w=[&](int h){if(h==32)l_##name<32>(Q,K,V,O,sl,nh);else if(h==64)l_##name<64>(Q,K,V,O,sl,nh);else l_##name<128>(Q,K,V,O,sl,nh);}; \
    for(int i=0;i<5;i++)w(hd);cudaDeviceSynchronize();cudaEventRecord(s);for(int i=0;i<10;i++)w(hd);cudaEventRecord(e);cudaEventSynchronize(e); \
    float ms;cudaEventElapsedTime(&ms,s,e);cudaEventDestroy(s);cudaEventDestroy(e);return ms/10.0; \
}
TIME(naive) TIME(41warp) TIME(opt) TIME(tiled) TIME(tiled_v2) TIME(pipeV) TIME(pipeV_fp32) TIME(pipeV_fhs) TIME(8w_fhs) TIME(8w_k16) TIME(8w_k16pad) TIME(8w_k16reg) TIME(splitkv)
#undef TIME

#define BENCH(name,label) \
    { double ms=t_##name(hd,dQ,dK,dV,dO,sl,nh); std::vector<half> gO(n);check_cuda(cudaMemcpy(gO.data(),dO,bytes,cudaMemcpyDeviceToHost),""); \
      float me,rmse;compute_error(gO.data(),cpuO.data(),n,&me,&rmse);double flops=4.0*nh*sl*sl*hd,tflops=flops/(ms*1e-3)/1e12; \
      printf("  [%-7s] %.3f ms  %.3f TFLOPS  err=%.2e  rmse=%.2e\n",label,ms,tflops,me,rmse); \
      fprintf(csv,"%d,%d,%s,%.6f,%.6f,%.6e,%.6e\n",hd,sl,label,ms,tflops,me,rmse);fflush(csv); }

int main(){
    int dev;cudaGetDevice(&dev);cudaDeviceProp p;cudaGetDeviceProperties(&p,dev);
    cudaFuncSetAttribute(flash_attn_mma_41warp_18mma_kernel<128>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
    cudaFuncSetAttribute(flash_attn_mma_41warp_opt_kernel<128>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
    cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_pipeV_kernel<128,16,8,16,4,1,1,8,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
    cudaFuncSetAttribute(flash_attn_mma_stages_split_q_tiling_qkv_kernel<128,16,8,16,8,1,8,1,1,16,1,16,1,2,8,8,8>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_pipeV_fp32_kernel<128,16,8,16,4,1,1,8,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_pipeV_fhs_kernel<128,16,8,16,4,1,1,8,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_8warp_fhs_kernel<128,16,8,16,8,1,1,8,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_8warp_k16_kernel<128,16,8,16,8,1,1,16,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_8warp_k16pad_kernel<128,16,8,16,8,1,1,16,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
cudaFuncSetAttribute(flash_attn_mma_41warp_tiled_8warp_k16reg_kernel<128,16,8,16,8,1,1,16,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,p.sharedMemPerBlockOptin);
    printf("GPU: %s (SM %d.%d)  smem=%zuKB opt=%zuKB\n\n",p.name,p.major,p.minor,p.sharedMemPerBlock/1024,p.sharedMemPerBlockOptin/1024);

    const int hds[]={32,64,128},sls[]={128,256,512,1024,2048,4096,8192}; const int nh=4;
    FILE* csv=fopen(csv_path,"w");fprintf(csv,"head_dim,seqlen,kernel,time_ms,tflops,max_rel_error,rmse\n");
    for(int hi=0;hi<3;hi++){int hd=hds[hi];
        for(int si=0;si<7;si++){int sl=sls[si];size_t n=(size_t)nh*sl*hd,bytes=n*sizeof(half);
            printf(">>> hd=%d  sl=%d\n",hd,sl);
            std::vector<half> hQ(n),hK(n),hV(n);std::vector<float> fQ(n),fK(n),fV(n);
            init_random(hQ.data(),100,n);init_random(hK.data(),200,n);init_random(hV.data(),300,n);
            for(size_t i=0;i<n;i++){fQ[i]=__half2float(hQ[i]);fK[i]=__half2float(hK[i]);fV[i]=__half2float(hV[i]);}
            half *dQ,*dK,*dV,*dO;check_cuda(cudaMalloc(&dQ,bytes),"Q");check_cuda(cudaMalloc(&dK,bytes),"K");check_cuda(cudaMalloc(&dV,bytes),"V");check_cuda(cudaMalloc(&dO,bytes),"O");
            check_cuda(cudaMemcpy(dQ,hQ.data(),bytes,cudaMemcpyHostToDevice),"");check_cuda(cudaMemcpy(dK,hK.data(),bytes,cudaMemcpyHostToDevice),"");check_cuda(cudaMemcpy(dV,hV.data(),bytes,cudaMemcpyHostToDevice),"");
            std::vector<float> cpuO(n);cpu_attention_fp32(fQ.data(),fK.data(),fV.data(),cpuO.data(),nh,sl,hd);
            BENCH(naive,"naive") BENCH(41warp,"41warp") BENCH(opt,"opt") BENCH(tiled,"tiled") BENCH(tiled_v2,"tiled_v2") BENCH(pipeV,"pipeV") BENCH(pipeV_fp32,"fp32") BENCH(pipeV_fhs,"fhs") BENCH(8w_fhs,"8w_fhs") BENCH(8w_k16,"8w_k16") BENCH(8w_k16pad,"k16pad") BENCH(8w_k16reg,"k16reg") BENCH(splitkv,"splitkv")
            check_cuda(cudaFree(dQ),"");check_cuda(cudaFree(dK),"");check_cuda(cudaFree(dV),"");check_cuda(cudaFree(dO),"");
        }
    }
    fclose(csv);printf("\nDone -> %s\n",csv_path);return 0;
}
