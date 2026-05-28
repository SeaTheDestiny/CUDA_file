import numpy as np
import matplotlib.pyplot as plt


results = np.load("hgemm_performance_results.npy", allow_pickle=True)
shapes = [item["shape"] for item in results]


def series(key):
    return np.array([np.nan if item[key] is None else item[key] for item in results], dtype=float)

v1_time = series("v1_time_ms")
v3_time = series("v3_time_ms")
v4_time = series("v4_time_ms")
v5_time = series("v5_time_ms")
v6_time = series("v6_time_ms")
v7_time = series("v7_time_ms")
v8_time = series("v8_time_ms")

v1_perf = series("v1_tflops")
v3_perf = series("v3_tflops")
v4_perf = series("v4_tflops")
v5_perf = series("v5_tflops")
v6_perf = series("v6_tflops")
v7_perf = series("v7_tflops")
v8_perf = series("v8_tflops")

offset_v6 = results[0]["offset_v6"]
offset_v7 = results[0]["offset_v7"]
offset_v8 = results[0]["offset_v8"]

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle("HGEMM Kernel Performance Comparison", fontsize=18, fontweight="bold")

ax = axes[0, 0]
ax.plot(shapes, v1_time, "o-", label="V1 WMMA Baseline", linewidth=2)
ax.plot(shapes, v3_time, "s-", label="V3 Shared Tile", linewidth=2)
ax.plot(shapes, v4_time, "^-", label="V4 Unroll", linewidth=2)
ax.plot(shapes, v5_time, "d-", label="V5 Warp Tile", linewidth=2)
ax.plot(shapes, v6_time, "x-", label=f"V6 cp.async off={offset_v6}", linewidth=2)
ax.plot(shapes, v7_time, "+-", label=f"V7 cp.async off={offset_v7}", linewidth=2)
ax.plot(shapes, v8_time, "v-", label=f"V8 CUDA Core off={offset_v8}", linewidth=2)
ax.set_title("Execution Time")
ax.set_xlabel("Matrix Size")
ax.set_ylabel("Time (ms)")
ax.set_yscale("log")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(shapes, v1_perf, "o-", label="V1 WMMA Baseline", linewidth=2)
ax.plot(shapes, v3_perf, "s-", label="V3 Shared Tile", linewidth=2)
ax.plot(shapes, v4_perf, "^-", label="V4 Unroll", linewidth=2)
ax.plot(shapes, v5_perf, "d-", label="V5 Warp Tile", linewidth=2)
ax.plot(shapes, v6_perf, "x-", label=f"V6 cp.async off={offset_v6}", linewidth=2)
ax.plot(shapes, v7_perf, "+-", label=f"V7 cp.async off={offset_v7}", linewidth=2)
ax.plot(shapes, v8_perf, "v-", label=f"V8 CUDA Core off={offset_v8}", linewidth=2)
ax.set_title("Throughput")
ax.set_xlabel("Matrix Size")
ax.set_ylabel("TFLOPS")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

ax = axes[1, 0]
large_indices = [idx for idx, shape in enumerate(shapes) if shape >= 512]
large_shapes = [shapes[idx] for idx in large_indices]
x = np.arange(len(large_shapes))
width = 0.1
ax.bar(x - 3 * width, np.nan_to_num(v1_perf[large_indices], nan=0.0), width, label="V1")
ax.bar(x - 2 * width, np.nan_to_num(v3_perf[large_indices], nan=0.0), width, label="V3")
ax.bar(x - 1 * width, np.nan_to_num(v4_perf[large_indices], nan=0.0), width, label="V4")
ax.bar(x + 0 * width, np.nan_to_num(v5_perf[large_indices], nan=0.0), width, label="V5")
ax.bar(x + 1 * width, np.nan_to_num(v6_perf[large_indices], nan=0.0), width, label="V6")
ax.bar(x + 2 * width, np.nan_to_num(v7_perf[large_indices], nan=0.0), width, label="V7")
ax.bar(x + 3 * width, np.nan_to_num(v8_perf[large_indices], nan=0.0), width, label="V8")
ax.set_title("Large Matrix TFLOPS")
ax.set_xlabel("Matrix Size")
ax.set_ylabel("TFLOPS")
ax.set_xticks(x)
ax.set_xticklabels([str(shape) for shape in large_shapes])
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot(shapes, v6_perf, "x-", label=f"V6 off={offset_v6}", linewidth=2)
ax.plot(shapes, v7_perf, "+-", label=f"V7 off={offset_v7}", linewidth=2)
ax.plot(shapes, v8_perf, "v-", label=f"V8 off={offset_v8}", linewidth=2)
ax.fill_between(shapes, v7_perf, v8_perf, where=~np.isnan(v7_perf) & ~np.isnan(v8_perf), alpha=0.2, label="V8 - V7")
ax.set_title("Offset-Sensitive Kernels")
ax.set_xlabel("Matrix Size")
ax.set_ylabel("TFLOPS")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("hgemm_performance_comparison.png", dpi=300, bbox_inches="tight")
print("Saved figure to hgemm_performance_comparison.png")
