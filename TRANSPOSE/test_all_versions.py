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

def test_correctness_all():
    """测试V1、V2、V3的正确性"""
    print("\n" + "="*60)
    print("测试 V1、V2、V3 的正确性")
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

        # 测试V2
        v2_result = transpose_pybind.transpose_v2(original)
        v2_correct = np.array_equal(v2_result, expected)

        # 测试V3
        v3_result = transpose_pybind.transpose_v3(original)
        v3_correct = np.array_equal(v3_result, expected)

        # 测试V4
        v4_result = transpose_pybind.transpose_v4(original)
        v4_correct = np.array_equal(v4_result, expected)

        # 检查四者是否一致
        v1_v2_same = np.array_equal(v1_result, v2_result)
        v1_v3_same = np.array_equal(v1_result, v3_result)
        v1_v4_same = np.array_equal(v1_result, v4_result)
        v2_v3_same = np.array_equal(v2_result, v3_result)
        v2_v4_same = np.array_equal(v2_result, v4_result)
        v3_v4_same = np.array_equal(v3_result, v4_result)

        print(f"  V1: {'✓ 正确' if v1_correct else '✗ 错误'}")
        print(f"  V2: {'✓ 正确' if v2_correct else '✗ 错误'}")
        print(f"  V3: {'✓ 正确' if v3_correct else '✗ 错误'}")
        print(f"  V4: {'✓ 正确' if v4_correct else '✗ 错误'}")
        print(f"  所有版本一致: {'✓ 是' if v1_v2_same and v1_v3_same and v1_v4_same else '✗ 否'}")

        if not v1_correct or not v2_correct or not v3_correct or not v4_correct:
            all_passed = False

    return all_passed

def test_performance_all():
    """测试V1、V2、V3、V4的性能"""
    print("\n" + "="*60)
    print("性能测试: V1 vs V2 vs V3 vs V4")
    print("="*60)

    sizes = [(64, 64), (256, 256), (512, 512), (1024, 1024), (2048, 2048)]
    num_iterations = 100

    print(f"\n使用 {num_iterations} 次迭代进行性能测试\n")

    v1_times = []
    v2_times = []
    v3_times = []
    v4_times = []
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

        # 测试V3性能
        start = time.perf_counter()
        for _ in range(num_iterations):
            v3_result = transpose_pybind.transpose_v3(original)
        v3_time = ((time.perf_counter() - start) * 1000) / num_iterations
        v3_times.append(v3_time)

        # 测试V4性能
        start = time.perf_counter()
        for _ in range(num_iterations):
            v4_result = transpose_pybind.transpose_v4(original)
        v4_time = ((time.perf_counter() - start) * 1000) / num_iterations
        v4_times.append(v4_time)

        size_labels.append(f"{M}×{N}")

        print(f"  V1: {v1_time:.3f} ms")
        print(f"  V2: {v2_time:.3f} ms")
        print(f"  V3: {v3_time:.3f} ms")
        print(f"  V4: {v4_time:.3f} ms")

        # 找到最快版本
        times = [v1_time, v2_time, v3_time, v4_time]
        min_time = min(times)
        fastest = ["V1", "V2", "V3", "V4"][times.index(min_time)]

        # 计算相对于最快版本的加速比
        if min_time > 0:
            print(f"  最快版本: {fastest}")
            print(f"  V2 vs V1: {v1_time/v2_time:.2f}x")
            print(f"  V3 vs V1: {v1_time/v3_time:.2f}x")
            print(f"  V4 vs V1: {v1_time/v4_time:.2f}x")

        # 验证结果一致性
        is_same = (np.array_equal(v1_result, v2_result) and
                  np.array_equal(v2_result, v3_result) and
                  np.array_equal(v3_result, v4_result))
        print(f"  {'✓' if is_same else '✗'} 所有版本结果一致")
        print()

    # 生成V1-V4性能对比图
    visualize_all_versions_comparison(size_labels, v1_times, v2_times, v3_times, v4_times)
    visualize_all_versions_speedup(size_labels, v1_times, v2_times, v3_times, v4_times)

def visualize_v1_v2_v3_comparison(size_labels, v1_times, v2_times, v3_times):
    """可视化V1、V2、V3的性能对比"""
    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(size_labels))
    width = 0.25

    bars1 = ax.bar(x - width, v1_times, width, label='CUDA V1', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar(x, v2_times, width, label='CUDA V2', color='#9b59b6', alpha=0.8)
    bars3 = ax.bar(x + width, v3_times, width, label='CUDA V3 (Bank Conflict Opt)', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Execution Time (ms)', fontsize=12)
    ax.set_title('CUDA V1 vs V2 vs V3 Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, rotation=45)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    # 在柱状图上添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('v1_v2_v3_performance_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ V1 vs V2 vs V3 performance comparison saved to v1_v2_v3_performance_comparison.png")
    plt.show()

def visualize_v1_v2_v3_speedup(size_labels, v1_times, v2_times, v3_times):
    """可视化V1、V2、V3的加速比"""
    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(size_labels))
    width = 0.25

    # 相对于V1的加速比
    speedup_v2 = [v1_times[i] / v2_times[i] if v2_times[i] > 0 else 0 for i in range(len(v1_times))]
    speedup_v3 = [v1_times[i] / v3_times[i] if v3_times[i] > 0 else 0 for i in range(len(v1_times))]

    bars1 = ax.bar(x - width/2, speedup_v2, width, label='V2 vs V1', color='#9b59b6', alpha=0.8)
    bars2 = ax.bar(x + width/2, speedup_v3, width, label='V3 vs V1', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Speedup (Relative to V1)', fontsize=12)
    ax.set_title('Speedup: V2 and V3 vs V1', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, rotation=45)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    # 添加参考线
    ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, linewidth=2, label='Equal to V1')

    # 在柱状图上添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}x',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('v1_v2_v3_speedup.png', dpi=300, bbox_inches='tight')
    print(f"✓ V1 vs V2 vs V3 speedup chart saved to v1_v2_v3_speedup.png")
    plt.show()

def visualize_all_versions_comparison(size_labels, v1_times, v2_times, v3_times, v4_times):
    """可视化V1-V4性能对比"""
    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(size_labels))
    width = 0.2

    bars1 = ax.bar(x - 1.5*width, v1_times, width, label='CUDA V1', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar(x - 0.5*width, v2_times, width, label='CUDA V2', color='#9b59b6', alpha=0.8)
    bars3 = ax.bar(x + 0.5*width, v3_times, width, label='CUDA V3 (Bank Conflict Opt)', color='#e74c3c', alpha=0.8)
    bars4 = ax.bar(x + 1.5*width, v4_times, width, label='CUDA V4 (XOR Scrambling)', color='#f39c12', alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Execution Time (ms)', fontsize=12)
    ax.set_title('CUDA V1 vs V2 vs V3 vs V4 Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, rotation=45)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 在柱状图上添加数值标签
    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig('v1_v2_v3_v4_performance_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ V1 vs V2 vs V3 vs V4 performance comparison saved to v1_v2_v3_v4_performance_comparison.png")
    plt.show()

def visualize_all_versions_speedup(size_labels, v1_times, v2_times, v3_times, v4_times):
    """可视化V2、V3、V4相对于V1的加速比"""
    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(size_labels))
    width = 0.25

    # 计算相对于V1的加速比
    speedup_v2 = [v1/v2 if v2 > 0 else 0 for v1, v2 in zip(v1_times, v2_times)]
    speedup_v3 = [v1/v3 if v3 > 0 else 0 for v1, v3 in zip(v1_times, v3_times)]
    speedup_v4 = [v1/v4 if v4 > 0 else 0 for v1, v4 in zip(v1_times, v4_times)]

    bars1 = ax.bar(x - width, speedup_v2, width, label='V2 vs V1', color='#9b59b6', alpha=0.8)
    bars2 = ax.bar(x, speedup_v3, width, label='V3 vs V1', color='#e74c3c', alpha=0.8)
    bars3 = ax.bar(x + width, speedup_v4, width, label='V4 vs V1', color='#f39c12', alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Speedup (V1 / Vx)', fontsize=12)
    ax.set_title('CUDA V2, V3, V4 Speedup vs V1', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, rotation=45)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 添加参考线
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='No speedup')

    # 在柱状图上添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}x',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('v1_v2_v3_v4_speedup.png', dpi=300, bbox_inches='tight')
    print("✓ V1 vs V2 vs V3 vs V4 speedup chart saved to v1_v2_v3_v4_speedup.png")
    plt.show()

if __name__ == "__main__":
    print("="*60)
    print("V1、V2、V3、V4 转置内核对比测试")
    print("="*60)

    test1_passed = test_correctness_all()
    test_performance_all()

    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    if test1_passed:
        print("✓ 所有功能测试通过")
    else:
        print("✗ 存在功能测试失败")
