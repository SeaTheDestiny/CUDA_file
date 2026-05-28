import numpy as np
import sys

# 导入pybind模块
try:
    import transpose_pybind
    print("✓ Successfully imported transpose_pybind module")
except ImportError as e:
    print(f"✗ Failed to import transpose_pybind: {e}")
    sys.exit(1)

def stress_test():
    """压力测试 - 运行多次以检测潜在的竞争条件"""
    print("\n" + "="*60)
    print("压力测试 - 检测竞争条件")
    print("="*60)

    test_count = 100
    failures = 0

    for i in range(test_count):
        # 随机大小
        M = np.random.randint(4, 512)
        N = np.random.randint(4, 512)

        # 随机数据
        original = np.random.randint(0, 1000, (M, N), dtype=np.int32)

        # CUDA转置
        cuda_result = transpose_pybind.transpose(original)

        # NumPy转置
        numpy_result = original.T

        # 验证
        if not np.array_equal(cuda_result, numpy_result):
            print(f"✗ 测试 {i+1} 失败: 矩阵大小 {M}×{N}")
            print(f"原始矩阵:\n{original}")
            print(f"CUDA结果:\n{cuda_result}")
            print(f"期望结果:\n{numpy_result}")
            failures += 1
        elif (i + 1) % 20 == 0:
            print(f"✓ 测试 {i+1}/{test_count} 通过")

    print(f"\n压力测试结果: {test_count - failures}/{test_count} 通过")

    if failures == 0:
        print("✓ 所有测试通过！没有检测到竞争条件")
        return True
    else:
        print(f"✗ 发现 {failures} 个失败的测试！可能存在竞争条件")
        return False

def boundary_test():
    """边界测试 - 测试特殊的边界情况"""
    print("\n" + "="*60)
    print("边界测试")
    print("="*60)

    test_cases = [
        (1, 1),        # 最小矩阵
        (1, 1024),     # 单行
        (1024, 1),     # 单列
        (32, 33),      # 接近block大小
        (33, 32),      # 接近block大小
        (63, 65),      # 刚好需要2个block
        (65, 63),      # 刚好需要2个block
        (1023, 1025),  # 奇数边界
        (1025, 1023),  # 奇数边界
    ]

    all_passed = True
    for M, N in test_cases:
        original = np.random.randint(0, 1000, (M, N), dtype=np.int32)
        cuda_result = transpose_pybind.transpose(original)
        numpy_result = original.T

        if np.array_equal(cuda_result, numpy_result):
            print(f"✓ {M}×{N}: 通过")
        else:
            print(f"✗ {M}×{N}: 失败")
            all_passed = False

    return all_passed

def pattern_test():
    """模式测试 - 使用特定模式检测竞争条件"""
    print("\n" + "="*60)
    print("模式测试")
    print("="*60)

    # 创建一个有特定模式的矩阵
    M, N = 64, 64
    original = np.arange(M * N, dtype=np.int32).reshape(M, N)

    print(f"原始矩阵模式（前4行4列）:")
    print(original[:4, :4])

    cuda_result = transpose_pybind.transpose(original)
    numpy_result = original.T

    print(f"\nNumPy转置（前4行4列）:")
    print(numpy_result[:4, :4])

    print(f"\nCUDA转置（前4行4列）:")
    print(cuda_result[:4, :4])

    # 检查特定位置
    if np.array_equal(cuda_result, numpy_result):
        print("\n✓ 模式测试通过")
        return True
    else:
        print("\n✗ 模式测试失败")
        # 找出不同的位置
        diff = cuda_result != numpy_result
        if np.any(diff):
            diff_positions = np.argwhere(diff)
            print(f"不同的位置示例: {diff_positions[:5]}")
        return False

if __name__ == "__main__":
    print("="*60)
    print("竞争条件检测测试")
    print("="*60)

    test1_passed = stress_test()
    test2_passed = boundary_test()
    test3_passed = pattern_test()

    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    print(f"压力测试: {'✓ PASSED' if test1_passed else '✗ FAILED'}")
    print(f"边界测试: {'✓ PASSED' if test2_passed else '✗ FAILED'}")
    print(f"模式测试: {'✓ PASSED' if test3_passed else '✗ FAILED'}")

    if test1_passed and test2_passed and test3_passed:
        print("\n✓ 所有测试通过！kernel在没有__syncthreads__的情况下工作正常")
        print("  这可能是因为当前的block配置和数据访问模式恰好避免了竞争条件")
        print("  但删除__syncthreads__仍然是不安全的做法！")
    else:
        print("\n✗ 某些测试失败！删除__syncthreads__导致了问题")