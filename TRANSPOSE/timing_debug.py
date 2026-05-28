import numpy as np
import time
import sys

# 导入pybind模块
try:
    import transpose_pybind
    print("✓ Successfully imported transpose_pybind module")
except ImportError as e:
    print(f"✗ Failed to import transpose_pybind: {e}")
    sys.exit(1)

def measure_time(func, *args, num_runs=1000, warmup_runs=10):
    """测量函数执行时间"""
    # Warmup
    for _ in range(warmup_runs):
        func(*args)

    # 实际测量
    start = time.perf_counter()
    for _ in range(num_runs):
        result = func(*args)
    total_time = time.perf_counter() - start

    avg_time_ms = (total_time / num_runs) * 1000
    return avg_time_ms, result

# 测试不同大小的矩阵
sizes = [(64, 64), (256, 256), (512, 512), (1024, 1024), (2048, 2048)]

print("\n" + "="*70)
print("精确计时测试 - NumPy vs CUDA")
print("="*70)

for M, N in sizes:
    print(f"\n矩阵大小: {M}×{N}")
    original = np.random.randint(0, 1000, (M, N), dtype=np.int32)

    # 测试CUDA
    cuda_time, cuda_result = measure_time(transpose_pybind.transpose, original)
    print(f"  CUDA:  {cuda_time:.6f} ms")

    # 测试NumPy
    numpy_time, numpy_result = measure_time(lambda x: x.T, original)
    print(f"  NumPy: {numpy_time:.6f} ms")

    # 计算加速比
    if cuda_time > 0:
        speedup = numpy_time / cuda_time
        print(f"  Speedup (NumPy/CUDA): {speedup:.2f}x")
    else:
        print(f"  Speedup: N/A (CUDA time is 0)")

    # 验证结果
    is_correct = np.allclose(cuda_result, numpy_result)
    print(f"  {'✓' if is_correct else '✗'} 结果验证: {'通过' if is_correct else '失败'}")

# 额外测试：增加NumPy的迭代次数以获得可测量的时间
print("\n" + "="*70)
print("额外测试 - 增加NumPy迭代次数")
print("="*70)

M, N = 1024, 1024
original = np.random.randint(0, 1000, (M, N), dtype=np.int32)

# 测试CUDA
num_runs = 100
start = time.perf_counter()
for _ in range(num_runs):
    cuda_result = transpose_pybind.transpose(original)
cuda_time = ((time.perf_counter() - start) / num_runs) * 1000
print(f"CUDA ({num_runs} runs): {cuda_time:.6f} ms")

# 测试NumPy - 增加到10000次
num_runs_numpy = 10000
start = time.perf_counter()
for _ in range(num_runs_numpy):
    numpy_result = original.T
numpy_time = ((time.perf_counter() - start) / num_runs_numpy) * 1000
print(f"NumPy ({num_runs_numpy} runs): {numpy_time:.6f} ms")

# 计算加速比
if cuda_time > 0:
    speedup = numpy_time / cuda_time
    print(f"加速比: {speedup:.2f}x")

# 测试单个转置操作的实际时间
print("\n" + "="*70)
print("单个转置操作的详细计时")
print("="*70)

M, N = 1024, 1024
original = np.random.randint(0, 1000, (M, N), dtype=np.int32)

# 使用time.perf_counter_ns获得纳秒精度
import time

# 测试NumPy单个操作
min_time = float('inf')
for _ in range(10000):
    start = time.perf_counter_ns()
    result = original.T
    elapsed = time.perf_counter_ns() - start
    min_time = min(min_time, elapsed)

print(f"NumPy单个转置操作最小时间: {min_time} ns = {min_time/1000:.3f} µs = {min_time/1000000:.6f} ms")

# 测试CUDA单个操作
min_time_cuda = float('inf')
for _ in range(100):
    start = time.perf_counter_ns()
    result = transpose_pybind.transpose(original)
    elapsed = time.perf_counter_ns() - start
    min_time_cuda = min(min_time_cuda, elapsed)

print(f"CUDA单个转置操作最小时间: {min_time_cuda} ns = {min_time_cuda/1000:.3f} µs = {min_time_cuda/1000000:.6f} ms")

# 计算加速比
if min_time_cuda > 0:
    speedup = min_time_cuda / min_time
    print(f"加速比 (最小时间): {speedup:.2f}x")