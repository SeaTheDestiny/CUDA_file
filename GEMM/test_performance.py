import numpy as np
from sgemm import test_sgemm_v1, test_sgemm_v2, test_sgemm_v3, test_sgemm_v4, test_sgemm_v5, test_sgemm_v6, test_sgemm_v7, test_sgemm_v8

def calculate_flops(m, n, k, ms):
    """计算FLOPS"""
    total_ops = 2 * m * n * k
    seconds = ms / 1000.0
    flops = total_ops / seconds
    return flops

def main():
    # 各版本支持不同shape
    shapes_v1 = [10, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    shapes_v2 = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    shapes_v3 = [128, 256, 512, 1024, 2048, 4096, 8192]
    shapes_v4 = [128, 256, 512, 1024, 2048, 4096, 8192]
    shapes_v5 = [128, 256, 512, 1024, 2048, 4096, 8192]
    shapes_v6 = [128, 256, 512, 1024, 2048, 4096, 8192]
    shapes_v7 = [128, 256, 512, 1024, 2048, 4096, 8192]
    shapes_v8 = [128, 256, 512, 1024, 2048, 4096, 8192]
    
    print("=" * 170)
    print("SGEMM Performance Comparison (V1 vs V2 vs V3 vs V4 vs V5 vs V6 vs V7 vs V8)")
    print("=" * 170)
    print(f"{'Shape':<10} {'V1(ms)':<12} {'V1(GF)':<12} {'V2(ms)':<12} {'V2(GF)':<12} {'V3(ms)':<12} {'V3(GF)':<12} {'V4(ms)':<12} {'V4(GF)':<12} {'V5(ms)':<12} {'V5(GF)':<12} {'V6(ms)':<12} {'V6(GF)':<12} {'V7(ms)':<12} {'V7(GF)':<12} {'V8(ms)':<12} {'V8(GF)':<12}")
    print("-" * 170)
    
    results = []
    
    for shape in shapes_v1:
        m = n = k = shape
        iterations = 100 if shape <= 2048 else (20 if shape <= 4096 else 5)
        ms_v1 = test_sgemm_v1(m, n, k, warmup=10, iterations=iterations)
        gflops_v1 = calculate_flops(m, n, k, ms_v1) / 1e9
        
        # 测试其他版本
        ms_v2, gflops_v2 = (None, None)
        if shape in shapes_v2:
            ms_v2 = test_sgemm_v2(m, n, k, warmup=10, iterations=iterations)
            gflops_v2 = calculate_flops(m, n, k, ms_v2) / 1e9
        
        ms_v3, gflops_v3 = (None, None)
        if shape in shapes_v3:
            ms_v3 = test_sgemm_v3(m, n, k, warmup=10, iterations=iterations)
            gflops_v3 = calculate_flops(m, n, k, ms_v3) / 1e9
        
        ms_v4, gflops_v4 = (None, None)
        if shape in shapes_v4:
            ms_v4 = test_sgemm_v4(m, n, k, warmup=10, iterations=iterations)
            gflops_v4 = calculate_flops(m, n, k, ms_v4) / 1e9
        
        ms_v5, gflops_v5 = (None, None)
        if shape in shapes_v5:
            ms_v5 = test_sgemm_v5(m, n, k, warmup=10, iterations=iterations)
            gflops_v5 = calculate_flops(m, n, k, ms_v5) / 1e9
        
        ms_v6, gflops_v6 = (None, None)
        if shape in shapes_v6:
            ms_v6 = test_sgemm_v6(m, n, k, offset=4, warmup=10, iterations=iterations)
            gflops_v6 = calculate_flops(m, n, k, ms_v6) / 1e9
        
        ms_v7, gflops_v7 = (None, None)
        if shape in shapes_v7:
            ms_v7 = test_sgemm_v7(m, n, k, warmup=10, iterations=iterations)
            gflops_v7 = calculate_flops(m, n, k, ms_v7) / 1e9
        
        ms_v8, gflops_v8 = (None, None)
        if shape in shapes_v8:
            ms_v8 = test_sgemm_v8(m, n, k, offset=4, warmup=10, iterations=iterations)
            gflops_v8 = calculate_flops(m, n, k, ms_v8) / 1e9
        
        # 格式化输出
        print(f"{shape:<10} {ms_v1:<12.4f} {gflops_v1:<12.2f} ", end="")
        if ms_v2 is not None:
            print(f"{ms_v2:<12.4f} {gflops_v2:<12.2f} ", end="")
        else:
            print(f"{'N/A':<12} {'N/A':<12} ", end="")
        
        if ms_v3 is not None:
            print(f"{ms_v3:<12.4f} {gflops_v3:<12.2f} ", end="")
        else:
            print(f"{'N/A':<12} {'N/A':<12} ", end="")
        
        if ms_v4 is not None:
            print(f"{ms_v4:<12.4f} {gflops_v4:<12.2f} ", end="")
        else:
            print(f"{'N/A':<12} {'N/A':<12} ", end="")
        
        if ms_v5 is not None:
            print(f"{ms_v5:<12.4f} {gflops_v5:<12.2f} ", end="")
        else:
            print(f"{'N/A':<12} {'N/A':<12} ", end="")
        
        if ms_v6 is not None:
            print(f"{ms_v6:<12.4f} {gflops_v6:<12.2f} ", end="")
        else:
            print(f"{'N/A':<12} {'N/A':<12} ", end="")
        
        if ms_v7 is not None:
            print(f"{ms_v7:<12.4f} {gflops_v7:<12.2f} ", end="")
        else:
            print(f"{'N/A':<12} {'N/A':<12} ", end="")
        
        if ms_v8 is not None:
            print(f"{ms_v8:<12.4f} {gflops_v8:<12.2f}")
        else:
            print(f"{'N/A':<12} {'N/A':<12}")
        
        results.append({
            'shape': shape,
            'v1_time_ms': ms_v1, 'v1_gflops': gflops_v1,
            'v2_time_ms': ms_v2, 'v2_gflops': gflops_v2,
            'v3_time_ms': ms_v3, 'v3_gflops': gflops_v3,
            'v4_time_ms': ms_v4, 'v4_gflops': gflops_v4,
            'v5_time_ms': ms_v5, 'v5_gflops': gflops_v5,
            'v6_time_ms': ms_v6, 'v6_gflops': gflops_v6,
            'v7_time_ms': ms_v7, 'v7_gflops': gflops_v7,
            'v8_time_ms': ms_v8, 'v8_gflops': gflops_v8
        })
    
    print("\n" + "=" * 170)
    print("Performance Analysis Complete!")
    np.save('sgemm_performance_results.npy', results)
    print("Results saved to sgemm_performance_results.npy")

if __name__ == "__main__":
    main()