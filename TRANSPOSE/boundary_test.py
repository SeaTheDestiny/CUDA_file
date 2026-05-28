import numpy as np
import sys

try:
    import transpose_pybind
    print("✓ Successfully imported transpose_pybind module")
except ImportError as e:
    print(f"✗ Failed to import transpose_pybind: {e}")
    sys.exit(1)

def test_near_boundaries():
    """测试接近32边界的矩阵"""
    print("\n" + "="*60)
    print("边界测试 - 接近32的倍数")
    print("="*60)

    test_cases = [
        (30, 30),
        (31, 31),
        (32, 32),
        (33, 33),
        (63, 63),
        (64, 64),
        (65, 65),
        (128, 128),
        (255, 255),
        (256, 256),
        (257, 257),
        (511, 511),
        (512, 512),
        (513, 513),
        (1023, 1023),
        (1024, 1024),
    ]

    failures = []
    for M, N in test_cases:
        print(f"\n测试 {M}×{N}:")

        # 创建模式化矩阵便于调试
        original = np.arange(M * N, dtype=np.int32).reshape(M, N)
        expected = original.T

        v1_result = transpose_pybind.transpose_v1(original)
        v2_result = transpose_pybind.transpose_v2(original)

        v1_correct = np.array_equal(v1_result, expected)
        v2_correct = np.array_equal(v2_result, expected)

        print(f"  V1: {'✓' if v1_correct else '✗'}")
        print(f"  V2: {'✓' if v2_correct else '✗'}")

        if not v1_correct:
            print(f"    V1错误！")
            failures.append(f"{M}×{N} V1")
        if not v2_correct:
            print(f"    V2错误！")
            failures.append(f"{M}×{N} V2")

        # 检查V2具体哪里错了
        if not v2_correct:
            diff = v2_result != expected
            diff_count = np.sum(diff)
            print(f"    V2有 {diff_count} 个错误位置")
            if diff_count <= 10:
                positions = np.argwhere(diff)
                for pos in positions:
                    i, j = pos
                    print(f"      位置[{i},{j}]: 期望{expected[i,j]}, 实际{v2_result[i,j]}")

    return len(failures) == 0

def test_specific_sizes():
    """测试特定的矩阵大小"""
    print("\n" + "="*60)
    print("特定大小测试")
    print("="*60)

    # 测试正好是32的倍数的情况
    sizes = [
        (32, 32),   # 1个block
        (64, 32),   # 2×1个block
        (32, 64),   # 1×2个block
        (64, 64),   # 2×2个block
        (96, 96),   # 3×3个block
        (128, 128), # 4×4个block
        (512, 512), # 16×16个block
        (1024, 1024), # 32×32个block
    ]

    for M, N in sizes:
        print(f"\n测试 {M}×{N}:")

        original = np.random.randint(0, 1000, (M, N), dtype=np.int32)
        expected = original.T

        v1_result = transpose_pybind.transpose_v1(original)
        v2_result = transpose_pybind.transpose_v2(original)

        v1_correct = np.array_equal(v1_result, expected)
        v2_correct = np.array_equal(v2_result, expected)

        grid_m = (M + 31) // 32
        grid_n = (N + 31) // 32

        print(f"  网格大小: {grid_m}×{grid_n} 个block")
        print(f"  V1: {'✓' if v1_correct else '✗'}")
        print(f"  V2: {'✓' if v2_correct else '✗'}")

        if not v2_correct:
            print(f"    V2错误!")
            # 分析哪个block有问题
            for block_y in range(grid_m):
                for block_x in range(grid_n):
                    # 这个block处理的范围
                    y_start = block_y * 32
                    y_end = min((block_y + 1) * 32, M)
                    x_start = block_x * 32
                    x_end = min((block_x + 1) * 32, N)

                    # 检查转置后对应的位置
                    block_v2_ok = True
                    for i in range(y_start, y_end):
                        for j in range(x_start, x_end):
                            trans_i = j
                            trans_j = i
                            if trans_i < N and trans_j < M:
                                if v2_result[trans_i, trans_j] != expected[trans_i, trans_j]:
                                    block_v2_ok = False
                                    break
                        if not block_v2_ok:
                            break

                    if not block_v2_ok:
                        print(f"      Block ({block_y},{block_x}) 范围 [{y_start}:{y_end}, {x_start}:{x_end}] 有问题")

if __name__ == "__main__":
    print("="*60)
    print("V2边界问题诊断测试")
    print("="*60)

    test1_passed = test_near_boundaries()
    test_specific_sizes()

    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    if test1_passed:
        print("✓ 所有边界测试通过")
    else:
        print("✗ 存在边界测试失败")