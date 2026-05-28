#pragma once

// fill_1D_regs
template <typename T, int Dim0>
__device__ __forceinline__ void fill_1D_regs(T (&reg)[Dim0], T val) {
  #pragma unroll
  for (int i = 0; i < Dim0; i++) reg[i] = val;
}

// fill_2D_regs
template <typename T, int Dim0, int Dim1>
__device__ __forceinline__ void fill_2D_regs(T (&reg)[Dim0][Dim1], T val) {
  #pragma unroll
  for (int i = 0; i < Dim0; i++)
    #pragma unroll
    for (int j = 0; j < Dim1; j++) reg[i][j] = val;
}

// fill_3D_regs
template <typename T, int Dim0, int Dim1, int Dim2>
__device__ __forceinline__ void fill_3D_regs(T (&reg)[Dim0][Dim1][Dim2], T val) {
  #pragma unroll
  for (int i = 0; i < Dim0; i++)
    #pragma unroll
    for (int j = 0; j < Dim1; j++)
      #pragma unroll
      for (int k = 0; k < Dim2; k++) reg[i][j][k] = val;
}

// warp_reduce_max<T, WARP_SIZE_VALUE>
template <typename T, int WARP_REDUCE_SIZE>
__device__ __forceinline__ T warp_reduce_max(T val) {
  #pragma unroll
  for (int mask = WARP_REDUCE_SIZE / 2; mask > 0; mask >>= 1)
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
  return val;
}

// warp_reduce_sum<T, WARP_SIZE_VALUE>
template <typename T, int WARP_REDUCE_SIZE>
__device__ __forceinline__ T warp_reduce_sum(T val) {
  #pragma unroll
  for (int mask = WARP_REDUCE_SIZE / 2; mask > 0; mask >>= 1)
    val += __shfl_xor_sync(0xffffffff, val, mask);
  return val;
}
