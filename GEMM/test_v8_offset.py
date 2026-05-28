import sgemm
import numpy as np

# 测试V8不同offset的性能
offsets = [0, 4, 8, 12, 16]
sizes = [128, 256, 512, 1024, 2048, 4096, 8192]

print("=" * 150)
print("V8 Performance Testing with Different Offsets")
print("=" * 150)
print(f"{'Shape':<10} ", end="")
for offset in offsets:
    print(f"Offset={offset}(ms)  ", end="")
print()
print("-" * 150)

results = {}
for offset in offsets:
    results[offset] = {}

for size in sizes:
    print(f"{size:<10} ", end="")
    for offset in offsets:
        m = n = k = size
        time_ms = sgemm.test_sgemm_v8(m, n, k, offset, warmup=10, iterations=100)
        flops = 2 * m * n * k  # FLOPS for SGEMM
        gflops = flops / (time_ms / 1000) / 1e9
        results[offset][size] = {'time_ms': time_ms, 'gflops': gflops}
        print(f"{time_ms:<15.4f} ", end="")
    print()

print("\n" + "=" * 150)
print("V8 GFLOPS Performance")
print("=" * 150)
print(f"{'Shape':<10} ", end="")
for offset in offsets:
    print(f"Offset={offset}(GF)  ", end="")
print()
print("-" * 150)

for size in sizes:
    print(f"{size:<10} ", end="")
    for offset in offsets:
        gflops = results[offset][size]['gflops']
        print(f"{gflops:<15.2f} ", end="")
    print()

# 找到每个size下的最佳offset
print("\n" + "=" * 150)
print("Best Offset for Each Size")
print("=" * 150)
print(f"{'Shape':<10} {'Best Offset':<15} {'GFLOPS':<15} {'Time (ms)':<15}")
print("-" * 150)

for size in sizes:
    best_offset = None
    best_gflops = 0
    best_time = float('inf')
    
    for offset in offsets:
        gflops = results[offset][size]['gflops']
        time_ms = results[offset][size]['time_ms']
        if gflops > best_gflops:
            best_gflops = gflops
            best_time = time_ms
            best_offset = offset
    
    print(f"{size:<10} {best_offset:<15} {best_gflops:<15.2f} {best_time:<15.4f}")

# 统计各个offset的最佳次数
print("\n" + "=" * 150)
print("Offset Performance Summary")
print("=" * 150)
offset_counts = {offset: 0 for offset in offsets}
offset_best_performance = {offset: [] for offset in offsets}

for size in sizes:
    best_offset = None
    best_gflops = 0
    
    for offset in offsets:
        gflops = results[offset][size]['gflops']
        if gflops > best_gflops:
            best_gflops = gflops
            best_offset = offset
    
    offset_counts[best_offset] += 1
    offset_best_performance[best_offset].append(best_gflops)

for offset in offsets:
    count = offset_counts[offset]
    if offset_best_performance[offset]:
        avg_gflops = sum(offset_best_performance[offset]) / len(offset_best_performance[offset])
        print(f"Offset {offset}: Best in {count}/{len(sizes)} sizes, Avg Performance: {avg_gflops:.2f} GFLOPS")
    else:
        print(f"Offset {offset}: Best in {count}/{len(sizes)} sizes, No best performance")

# 保存结果
np.save('sgemm_v8_offset_results.npy', results)
print("\n" + "=" * 150)
print("Results saved to sgemm_v8_offset_results.npy")
print("=" * 150)

# 首先验证正确性
print("\n" + "=" * 150)
print("V8 Correctness Verification")
print("=" * 150)
for offset in offsets:
    correct = sgemm.verify_sgemm_v8(128, 128, 128, offset)
    status = "✓ PASS" if correct else "✗ FAIL"
    print(f"Offset {offset}: {status}")