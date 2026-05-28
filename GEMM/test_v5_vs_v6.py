import numpy as np
from sgemm import test_sgemm_v5, test_sgemm_v6

def calculate_flops(m, n, k, ms):
    """计算FLOPS"""
    total_ops = 2 * m * n * k
    seconds = ms / 1000.0
    flops = total_ops / seconds
    return flops

def test_v5_vs_v6():
    """公平比较V5和V6 (offset=0)的性能"""
    
    test_shapes = [1024, 2048]
    
    print("=" * 100)
    print("Fair Performance Comparison: V5 vs V6 (offset=0)")
    print("=" * 100)
    print("Both tested with same parameters: warmup=10, iterations=100")
    print("=" * 100)
    print(f"{'Shape':<10} {'V5(ms)':<12} {'V5(GFLOPS)':<15} {'V6(ms)':<12} {'V6(GFLOPS)':<15} {'Diff%':<10}")
    print("-" * 100)
    
    for shape in test_shapes:
        m = n = k = shape
        iterations = 100
        
        # 测试V5
        print(f"Testing V5 {shape}x{shape}...", end=" ")
        ms_v5 = test_sgemm_v5(m, n, k, warmup=10, iterations=iterations)
        gflops_v5 = calculate_flops(m, n, k, ms_v5) / 1e9
        print(f"Done: {ms_v5:.4f}ms, {gflops_v5:.2f} GFLOPS")
        
        # 测试V6 (offset=0)
        print(f"Testing V6 {shape}x{shape} (offset=0)...", end=" ")
        ms_v6 = test_sgemm_v6(m, n, k, offset=0, warmup=10, iterations=iterations)
        gflops_v6 = calculate_flops(m, n, k, ms_v6) / 1e9
        print(f"Done: {ms_v6:.4f}ms, {gflops_v6:.2f} GFLOPS")
        
        # 计算差异
        diff_pct = ((gflops_v6 - gflops_v5) / gflops_v5) * 100 if gflops_v5 > 0 else 0
        
        print(f"{shape:<10} {ms_v5:<12.4f} {gflops_v5:<15.2f} {ms_v6:<12.4f} {gflops_v6:<15.2f} {diff_pct:>+10.2f}%")
    
    print("\n" + "=" * 100)
    print("Conclusion: If V6 and V5 have similar performance with same parameters,")
    print("they are essentially the same kernel (as expected for offset=0)")
    print("=" * 100)

if __name__ == "__main__":
    test_v5_vs_v6()