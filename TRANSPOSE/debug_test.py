import numpy as np
import sys

# 导入pybind模块
try:
    import transpose_pybind
    print("✓ Successfully imported transpose_pybind module")
except ImportError as e:
    print(f"✗ Failed to import transpose_pybind: {e}")
    sys.exit(1)

# 测试小矩阵
print("\n" + "="*60)
print("调试测试 - 小矩阵")
print("="*60)

M, N = 4, 5
original = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20]
], dtype=np.int32)

print(f"原始矩阵 ({M}×{N}):")
print(original)
print()

expected = original.T
print(f"期望的转置 ({N}×{M}):")
print(expected)
print()

result = transpose_pybind.transpose(original)
print(f"CUDA实际转置 ({N}×{M}):")
print(result)
print()

# 逐个元素比较
print("逐个元素比较:")
correct = True
for i in range(M):
    for j in range(N):
        orig_val = original[i, j]
        trans_val = result[j, i]
        expected_val = expected[j, i]
        status = "✓" if trans_val == expected_val else "✗"
        if trans_val != expected_val:
            correct = False
            print(f"  original[{i},{j}]={orig_val} -> transpose[{j},{i}]={trans_val} (expected {expected_val})")

if correct:
    print("  ✓ 所有元素都正确！")
else:
    print("  ✗ 存在错误的元素！")

print()
print("结果验证:", "✓ PASSED" if np.allclose(result, expected) else "✗ FAILED")