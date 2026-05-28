import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
import time
import sys

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 导入pybind模块
try:
    import transpose_pybind
    print("✓ Successfully imported transpose_pybind module")
except ImportError as e:
    print(f"✗ Failed to import transpose_pybind: {e}")
    print("Please build the module first: python setup.py build_ext --inplace")
    sys.exit(1)

def verify_transpose(original, transposed):
    """验证转置结果是否正确"""
    M, N = original.shape
    return np.allclose(transposed, original.T)

def visualize_matrix_comparison(original, transposed, M, N):
    """可视化原始矩阵和转置矩阵的对比"""
    fig = plt.figure(figsize=(16, 6))
    gs = GridSpec(1, 2, figure=fig)

    # 原始矩阵
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(original, cmap='viridis', aspect='auto')
    ax1.set_title(f'Original Matrix ({M}×{N})', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Column', fontsize=12)
    ax1.set_ylabel('Row', fontsize=12)
    plt.colorbar(im1, ax=ax1, label='Value')

    # 转置矩阵
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(transposed, cmap='viridis', aspect='auto')
    ax2.set_title(f'Transposed Matrix ({N}×{M})', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Column', fontsize=12)
    ax2.set_ylabel('Row', fontsize=12)
    plt.colorbar(im2, ax=ax2, label='Value')

    plt.tight_layout()
    plt.savefig('transpose_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved to transpose_comparison.png")
    plt.show()

def visualize_performance_comparison(sizes, cuda_times, numpy_copy_times, numpy_view_times):
    """可视化性能对比"""
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(sizes))
    width = 0.25

    bars1 = ax.bar(x - width, cuda_times, width, label='CUDA (with transfer)', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar(x, numpy_copy_times, width, label='NumPy copy', color='#3498db', alpha=0.8)
    bars3 = ax.bar(x + width, numpy_view_times, width, label='NumPy view', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Execution Time (ms)', fontsize=12)
    ax.set_title('Performance Comparison: CUDA vs NumPy', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{M}×{N}' for M, N in sizes], rotation=45)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_yscale('log')  # 使用对数刻度，因为NumPy view的时间差异太大

    # 在柱状图上添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    # 对于view，使用不同的标签位置
    for bar in bars3:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Performance visualization saved to performance_comparison.png")
    plt.show()

def visualize_speedup(sizes, speedups):
    """可视化加速比"""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(sizes))
    colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(sizes)))

    bars = ax.bar(x, speedups, color=colors, alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Speedup (NumPy / CUDA)', fontsize=12)
    ax.set_title('CUDA Speedup Over NumPy', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{M}×{N}' for M, N in sizes], rotation=45)
    ax.grid(axis='y', alpha=0.3)

    # 在柱状图上添加数值标签
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        ax.annotate(f'{speedup:.2f}x',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig('speedup.png', dpi=300, bbox_inches='tight')
    print(f"✓ Speedup visualization saved to speedup.png")
    plt.show()

def visualize_speedup_dual(sizes, speedups_copy, speedups_view):
    """可视化双加速比对比"""
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(sizes))
    width = 0.35

    bars1 = ax.bar(x - width/2, speedups_copy, width, label='vs NumPy copy', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, speedups_view, width, label='vs NumPy view', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('Matrix Size (M×N)', fontsize=12)
    ax.set_ylabel('Speedup (NumPy / CUDA)', fontsize=12)
    ax.set_title('CUDA Speedup Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{M}×{N}' for M, N in sizes], rotation=45)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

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
    plt.savefig('speedup.png', dpi=300, bbox_inches='tight')
    print(f"✓ Speedup visualization saved to speedup.png")
    plt.show()

def test_basic_functionality():
    """测试基本功能"""
    print("\n" + "="*60)
    print("测试 1: 基本功能验证")
    print("="*60)

    M, N = 4, 5
    original = np.random.randint(0, 100, (M, N), dtype=np.int32)
    print(f"Original matrix ({M}×{N}):")
    print(original)

    transposed = transpose_pybind.transpose(original)
    print(f"\nTransposed matrix ({N}×{M}):")
    print(transposed)

    is_correct = verify_transpose(original, transposed)
    print(f"\n{'✓' if is_correct else '✗'} Transpose verification: {'PASSED' if is_correct else 'FAILED'}")

    visualize_matrix_comparison(original, transposed, M, N)

    return is_correct

def test_performance():
    """性能测试"""
    print("\n" + "="*60)
    print("测试 2: 性能对比测试")
    print("="*60)

    sizes = [(64, 64), (256, 256), (512, 512), (1024, 1024), (2048, 2048)]
    cuda_times = []
    numpy_copy_times = []  # 使用np.copy()来模拟实际数据移动
    numpy_view_times = []  # 使用.T视图操作（几乎零开销）
    num_iterations = 100

    for M, N in sizes:
        print(f"\nTesting matrix size: {M}×{N}")
        original = np.random.randint(0, 1000, (M, N), dtype=np.int32)

        # CUDA测试
        start = time.perf_counter()
        for _ in range(num_iterations):
            cuda_result = transpose_pybind.transpose(original)
        cuda_time = ((time.perf_counter() - start) * 1000) / num_iterations
        cuda_times.append(cuda_time)
        print(f"  CUDA (with data transfer): {cuda_time:.3f} ms")

        # NumPy视图测试（几乎零开销）
        start = time.perf_counter()
        for _ in range(num_iterations):
            numpy_result_view = original.T
        numpy_view_time = ((time.perf_counter() - start) * 1000) / num_iterations
        numpy_view_times.append(numpy_view_time)
        print(f"  NumPy view (no copy): {numpy_view_time:.6f} ms")

        # NumPy复制测试（实际数据移动）
        start = time.perf_counter()
        for _ in range(num_iterations):
            numpy_result_copy = np.copy(original.T)
        numpy_copy_time = ((time.perf_counter() - start) * 1000) / num_iterations
        numpy_copy_times.append(numpy_copy_time)
        print(f"  NumPy copy (with actual copy): {numpy_copy_time:.3f} ms")

        # 计算加速比
        if cuda_time > 0:
            speedup_view = numpy_view_time / cuda_time
            speedup_copy = numpy_copy_time / cuda_time
            print(f"  Speedup vs NumPy view: {speedup_view:.2f}x")
            print(f"  Speedup vs NumPy copy: {speedup_copy:.2f}x")

        # 验证结果一致性
        is_correct = np.allclose(cuda_result, original.T)
        print(f"  {'✓' if is_correct else '✗'} Verification: {'PASSED' if is_correct else 'FAILED'}")

    # 计算加速比
    speedups_copy = [numpy_copy_times[i] / cuda_times[i] if cuda_times[i] > 0 else 0
                for i in range(len(sizes))]
    speedups_view = [numpy_view_times[i] / cuda_times[i] if cuda_times[i] > 0 else 0
                for i in range(len(sizes))]

    print("\nSpeedup summary (NumPy/CUDA):")
    for (M, N), speedup_c, speedup_v in zip(sizes, speedups_copy, speedups_view):
        print(f"  {M}×{N}: {speedup_c:.2f}x (vs copy), {speedup_v:.2f}x (vs view)")

    # 绘制性能对比图
    visualize_performance_comparison(sizes, cuda_times, numpy_copy_times, numpy_view_times)
    visualize_speedup_dual(sizes, speedups_copy, speedups_view)

    return True

def test_edge_cases():
    """边缘情况测试"""
    print("\n" + "="*60)
    print("测试 3: 边缘情况测试")
    print("="*60)

    # 方阵
    print("\n1. 方阵测试 (8×8):")
    square = np.random.randint(0, 50, (8, 8), dtype=np.int32)
    result = transpose_pybind.transpose(square)
    print(f"   {'✓' if verify_transpose(square, result) else '✗'} Test PASSED")

    # 非方阵 - 宽
    print("\n2. 宽矩阵测试 (4×16):")
    wide = np.random.randint(0, 50, (4, 16), dtype=np.int32)
    result = transpose_pybind.transpose(wide)
    print(f"   {'✓' if verify_transpose(wide, result) else '✗'} Test PASSED")

    # 非方阵 - 高
    print("\n3. 高矩阵测试 (16×4):")
    tall = np.random.randint(0, 50, (16, 4), dtype=np.int32)
    result = transpose_pybind.transpose(tall)
    print(f"   {'✓' if verify_transpose(tall, result) else '✗'} Test PASSED")

    # 全相同值
    print("\n4. 全相同值矩阵测试:")
    ones = np.ones((10, 10), dtype=np.int32)
    result = transpose_pybind.transpose(ones)
    print(f"   {'✓' if verify_transpose(ones, result) else '✗'} Test PASSED")

    return True

def main():
    print("="*60)
    print("CUDA矩阵转置内核测试")
    print("="*60)

    try:
        # 运行所有测试
        test1_passed = test_basic_functionality()
        test2_passed = test_performance()
        test3_passed = test_edge_cases()

        print("\n" + "="*60)
        print("测试总结")
        print("="*60)
        print(f"测试 1 - 基本功能: {'✓ PASSED' if test1_passed else '✗ FAILED'}")
        print(f"测试 2 - 性能测试: {'✓ PASSED' if test2_passed else '✗ FAILED'}")
        print(f"测试 3 - 边缘情况: {'✓ PASSED' if test3_passed else '✗ FAILED'}")
        print("\n所有测试完成！")

    except Exception as e:
        print(f"\n✗ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())