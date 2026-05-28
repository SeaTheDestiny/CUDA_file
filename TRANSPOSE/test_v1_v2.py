import numpy as np
import time
import sys
import matplotlib.pyplot as plt

# 导入pybind模块
try:
    import transpose_pybind
    print("✓ Successfully imported transpose_pybind module")
except ImportError as e:
    print(f"✗ Failed to import transpose_pybind: {e}")
    sys.exit(1)

def test_correctness():
    """测试V1和V2的正确性"""
    print("\n" + "="*60)
    print("测试 V1 和 V2 的正确性")
    print("="*60)

    test_cases = [
        (4, 5),
        (8, 8),
        (16, 32),
        (32, 16),
        (64, 64),
        (100, 200),
        (1024, 1024),
    ]

    all_passed = True
    for M, N in test_cases:
        print(f"\n测试矩阵大小: {M}×{N}")

        # 创建测试数据
        original = np.random.randint(0, 1000, (M, N), dtype=np.int32)

        # 期望结果
        expected = original.T

        # 测试V1
        v1_result = transpose_pybind.transpose_v1(original)
        v1_correct = np.array_equal(v1_result, expected)
        print(f"  V1: {'✓ 正确' if v1_correct else '✗ 错误'}")

        # 测试V2
        v2_result = transpose_pybind.transpose_v2(original)
        v2_correct = np.array_equal(v2_result, expected)
        print(f"  V2: {'✓ 正确' if v2_correct else '✗ 错误'}")

        # 检查V1和V2是否一致
        v1_v2_same = np.array_equal(v1_result, v2_result)
        print(f"  V1和V2一致: {'✓ 是' if v1_v2_same else '✗ 否'}")

        if not v1_correct:
            print(f"    V1结果:\n{v1_result[:4, :4] if min(M,N) >= 4 else v1_result}")
            print(f"    期望结果:\n{expected[:4, :4] if min(M,N) >= 4 else expected}")
            all_passed = False

        if not v2_correct:
            print(f"    V2结果:\n{v2_result[:4, :4] if min(M,N) >= 4 else v2_result}")
            print(f"    期望结果:\n{expected[:4, :4] if min(M,N) >= 4 else expected}")
            all_passed = False

    return all_passed

def test_performance():
    """测试V1和V2的性能"""
    print("\n" + "="*60)
    print("性能测试: V1 vs V2")
    print("="*60)

    sizes = [(64, 64), (256, 256), (512, 512), (1024, 1024), (2048, 2048)]
    num_iterations = 100

    print(f"\n使用 {num_iterations} 次迭代进行性能测试\n")

    v1_times = []
    v2_times = []
    size_labels = []

    for M, N in sizes:
        print(f"矩阵大小: {M}×{N}")
        original = np.random.randint(0, 1000, (M, N), dtype=np.int32)

        # 测试V1性能
        start = time.perf_counter()
        for _ in range(num_iterations):
            v1_result = transpose_pybind.transpose_v1(original)
        v1_time = ((time.perf_counter() - start) * 1000) / num_iterations
        v1_times.append(v1_time)

        # 测试V2性能
        start = time.perf_counter()
        for _ in range(num_iterations):
            v2_result = transpose_pybind.transpose_v2(original)
        v2_time = ((time.perf_counter() - start) * 1000) / num_iterations
        v2_times.append(v2_time)

        size_labels.append(f"{M}×{N}")

        print(f"  V1: {v1_time:.3f} ms")
        print(f"  V2: {v2_time:.3f} ms")

        if v1_time > 0 and v2_time > 0:
            speedup = v1_time / v2_time
            if speedup > 1:
                print(f"  V2比V1快 {speedup:.2f}x")
            else:
                print(f"  V1比V2快 {1/speedup:.2f}x")

        # 验证结果一致性
        is_same = np.array_equal(v1_result, v2_result)
        print(f"  {'✓' if is_same else '✗'} 结果一致")
        print()

    # 生成V1 vs V2性能对比图
    visualize_v1_v2_comparison(size_labels, v1_times, v2_times)
    visualize_v1_v2_speedup(size_labels, v1_times, v2_times)

def detailed_analysis():
    """详细分析V2的问题"""
    print("\n" + "="*60)
    print("详细分析 V2 的问题")
    print("="*60)

    # 使用小矩阵进行详细分析
    M, N = 4, 5
    original = np.arange(1, M*N+1, dtype=np.int32).reshape(M, N)

    print(f"原始矩阵 ({M}×{N}):")
    print(original)
    print()

    expected = original.T
    print(f"期望转置 ({N}×{M}):")
    print(expected)
    print()

    v1_result = transpose_pybind.transpose_v1(original)
    print(f"V1结果:")
    print(v1_result)
    print()

    v2_result = transpose_pybind.transpose_v2(original)
    print(f"V2结果:")
    print(v2_result)
    print()

    # 逐个元素比较
    print("V2逐个元素分析:")
    print("原始位置 -> 转置位置 (期望值 -> V2实际值)")
    for i in range(M):
        for j in range(N):
            orig_val = original[i, j]
            expected_val = expected[j, i]
            v2_val = v2_result[j, i]
            status = "✓" if v2_val == expected_val else "✗"
            if v2_val != expected_val:
                print(f"  [{i},{j}]={orig_val} -> [{j},{i}]: 期望{expected_val}, 实际{v2_val} {status}")

    print()

    # 分析V1和V2的差异
    print("V1和V2的差异:")
    diff = v1_result != v2_result
    if np.any(diff):
        diff_positions = np.argwhere(diff)
        print(f"  发现 {len(diff_positions)} 个不同的位置")
        print(f"  前5个差异位置: {diff_positions[:5]}")
        for pos in diff_positions[:5]:
            i, j = pos
            print(f"    位置[{i},{j}]: V1={v1_result[i,j]}, V2={v2_result[i,j]}")
    else:
        print("  ✓ V1和V2结果完全一致")

def visualize_v1_v2_comparison(size_labels, v1_times, v2_times):
    """可视化V1和V2的性能对比"""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(size_labels))
    width = 0.35

    bars1 = ax.bar(x - width/2, v1_times, width, label='CUDA V1', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar(x + width/2, v2_times, width, label='CUDA V2', color='#9b59b6', alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Execution Time (ms)', fontsize=12)
    ax.set_title('CUDA V1 vs V2 Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, rotation=45)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    # 在柱状图上添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('v1_v2_performance_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ V1 vs V2 performance comparison saved to v1_v2_performance_comparison.png")
    plt.show()

def visualize_v1_v2_speedup(size_labels, v1_times, v2_times):
    """可视化V1 vs V2的加速比"""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(size_labels))
    speedups = [v1_times[i] / v2_times[i] if v2_times[i] > 0 else 0 for i in range(len(v1_times))]

    colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(speedups)))

    bars = ax.bar(x, speedups, color=colors, alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Speedup (V1 / V2)', fontsize=12)
    ax.set_title('V1 vs V2 Speedup', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, rotation=45)
    ax.grid(axis='y', alpha=0.3)

    # 在柱状图上添加数值标签
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        if speedup > 1:
            label = f'{speedup:.2f}x\n(V2 faster)'
            color = 'green'
        else:
            label = f'{speedup:.2f}x\n(V1 faster)'
            color = 'red'

        ax.annotate(label,
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=9, color=color, fontweight='bold')

    # 添加参考线
    ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, linewidth=2, label='Equal performance')
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig('v1_v2_speedup.png', dpi=300, bbox_inches='tight')
    print(f"✓ V1 vs V2 speedup chart saved to v1_v2_speedup.png")
    plt.show()

if __name__ == "__main__":
    print("="*60)
    print("V1 和 V2 转置内核对比测试")
    print("="*60)

    test1_passed = test_correctness()
    test_performance()
    detailed_analysis()

    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    if test1_passed:
        print("✓ 所有功能测试通过")
    else:
        print("✗ 存在功能测试失败")
