import numpy as np
from sgemm import test_sgemm_v6, verify_sgemm_v6

def calculate_flops(m, n, k, ms):
    """计算FLOPS"""
    total_ops = 2 * m * n * k
    seconds = ms / 1000.0
    flops = total_ops / seconds
    return flops

def test_aligned_offsets():
    """测试16字节对齐的offset值（4的倍数）"""
    
    # 只测试4的倍数，保证float4（16字节）对齐
    offsets = [0, 4, 8, 12, 16]
    test_shapes = [1024]
    
    print("=" * 100)
    print("SGEMM V6 Offset Analysis - 16-byte Alignment Required")
    print("=" * 100)
    print("Float4 requires 16-byte alignment, so OFFSET must be multiple of 4")
    print("Testing only aligned offsets: 0, 4, 8, 12, 16")
    print("=" * 100)
    
    results = {}
    
    for shape in test_shapes:
        m = n = k = shape
        iterations = 100
        
        print(f"\nMatrix Size: {shape}x{shape}")
        print("-" * 100)
        print(f"{'Offset':<10} {'Aligned?':<10} {'Time(ms)':<12} {'GFLOPS':<15} {'Status':<10}")
        print("-" * 100)
        
        shape_results = []
        
        for offset in offsets:
            try:
                # 检查是否16字节对齐
                aligned = (offset % 4 == 0)
                aligned_str = "✓" if aligned else "✗"
                
                # 首先验证正确性
                print(f"Testing offset={offset} (aligned={aligned_str})...", end=" ")
                correct = verify_sgemm_v6(m, n, k, offset)
                status = "✓" if correct else "✗"
                
                if correct:
                    # 测试性能
                    ms = test_sgemm_v6(m, n, k, offset, warmup=10, iterations=iterations)
                    gflops = calculate_flops(m, n, k, ms) / 1e9
                    print(f"✓ {ms:.4f}ms, {gflops:.2f} GFLOPS")
                    shape_results.append({
                        'offset': offset,
                        'aligned': aligned,
                        'time_ms': ms,
                        'gflops': gflops,
                        'correct': True
                    })
                else:
                    print(f"✗ Verification failed")
                    shape_results.append({
                        'offset': offset,
                        'aligned': aligned,
                        'time_ms': None,
                        'gflops': None,
                        'correct': False
                    })
            except Exception as e:
                print(f"✗ Error: {e}")
                shape_results.append({
                    'offset': offset,
                    'aligned': aligned,
                    'time_ms': None,
                    'gflops': None,
                    'correct': False,
                    'error': str(e)
                })
        
        results[shape] = shape_results
    
    # 分析结果
    print("\n" + "=" * 100)
    print("Performance Analysis Summary")
    print("=" * 100)
    
    for shape in test_shapes:
        print(f"\nMatrix Size: {shape}x{shape}")
        print("-" * 100)
        
        valid_results = [r for r in results[shape] if r['correct']]
        if valid_results:
            best_result = max(valid_results, key=lambda x: x['gflops'])
            worst_result = min(valid_results, key=lambda x: x['gflops'])
            
            print(f"Best Offset:  {best_result['offset']} (GFLOPS: {best_result['gflops']:.2f})")
            print(f"Worst Offset: {worst_result['offset']} (GFLOPS: {worst_result['gflops']:.2f})")
            print(f"Performance Range: {best_result['gflops'] - worst_result['gflops']:.2f} GFLOPS")
            if worst_result['gflops'] > 0:
                print(f"Improvement: {((best_result['gflops'] - worst_result['gflops']) / worst_result['gflops'] * 100):.2f}%")
            
            sorted_results = sorted(valid_results, key=lambda x: x['gflops'], reverse=True)
            print("\nPerformance Ranking:")
            for i, result in enumerate(sorted_results):
                print(f"  {i+1}. Offset={result['offset']:<2} : {result['gflops']:.2f} GFLOPS")
            
            # 检查是否所有对齐的offset都工作
            all_aligned_work = all(r['correct'] for r in valid_results if r['aligned'])
            print(f"\nAll aligned offsets work: {all_aligned_work}")
        else:
            print("No valid results for this matrix size")
    
    np.save('sgemm_v6_offset_results.npy', results)
    print("\n" + "=" * 100)
    print("Results saved to sgemm_v6_offset_results.npy")

if __name__ == "__main__":
    test_aligned_offsets()