import numpy as np
import sys

# 直接使用ctypes测试kernel（绕过pybind的潜在问题）
try:
    from ctypes import cdll, c_int, POINTER, byref
    import numpy.ctypeslib as npct

    # 尝试加载编译好的库
    lib_path = './transpose_pybind.cpython-311-x86_64-linux-gnu.so'
    print(f"尝试加载库: {lib_path}")
    lib = cdll.LoadLibrary(lib_path)
    print("✓ 库加载成功")

except Exception as e:
    print(f"✗ 加载库失败: {e}")
    print("\n让我们重新编译kernel来排查问题")
    sys.exit(1)

# 创建简单测试数据
M, N = 4, 5
test_data = np.arange(1, M*N+1, dtype=np.int32).reshape(M, N)

print(f"测试数据 ({M}×{N}):")
print(test_data)
print()

print("使用numpy转置:")
numpy_result = test_data.T
print(numpy_result)
print()

print("\n让我们直接调用pybind函数:")
import transpose_pybind
cuda_result = transpose_pybind.transpose(test_data)
print(f"CUDA结果:")
print(cuda_result)
print()

# 分析模式
print("\n模式分析:")
print(f"原始矩阵第一行: {test_data[0, :]}")
print(f"CUDA结果第一行: {cuda_result[0, :]}")
print(f"CUDA结果最后一行: {cuda_result[-1, :]}")

# 检查是否只是复制了矩阵的一部分
if np.array_equal(cuda_result[:M, :N], test_data[:M, :N]):
    print("\n✗ 问题诊断: CUDA似乎只是复制了矩阵的一部分，没有转置！")
elif np.array_equal(cuda_result, test_data.T):
    print("\n✓ 转置正确")
else:
    print("\n? 转置结果不匹配")

# 测试方阵
print("\n" + "="*60)
print("测试方阵 (5x5)")
print("="*60)
square_data = np.arange(1, 26, dtype=np.int32).reshape(5, 5)
print("原始:")
print(square_data)

square_result = transpose_pybind.transpose(square_data)
print("\n转置:")
print(square_result)

if np.array_equal(square_result, square_data.T):
    print("✓ 方阵转置正确")
else:
    print("✗ 方阵转置错误")
    print(f"期望:\n{square_data.T}")