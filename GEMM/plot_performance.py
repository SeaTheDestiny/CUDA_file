import numpy as np
import matplotlib.pyplot as plt

# 读取结果
results = np.load('sgemm_performance_results.npy', allow_pickle=True)

# 提取数据
shapes = [r['shape'] for r in results]
v1_times = [r['v1_time_ms'] for r in results]
v1_gflops = [r['v1_gflops'] for r in results]
v2_times = [r['v2_time_ms'] for r in results if r['v2_time_ms'] is not None]
v2_gflops = [r['v2_gflops'] for r in results if r['v2_gflops'] is not None]
shapes_v2 = [r['shape'] for r in results if r['v2_time_ms'] is not None]
v3_times = [r['v3_time_ms'] for r in results if r['v3_time_ms'] is not None]
v3_gflops = [r['v3_gflops'] for r in results if r['v3_gflops'] is not None]
shapes_v3 = [r['shape'] for r in results if r['v3_time_ms'] is not None]
v4_times = [r['v4_time_ms'] for r in results if r['v4_time_ms'] is not None]
v4_gflops = [r['v4_gflops'] for r in results if r['v4_gflops'] is not None]
shapes_v4 = [r['shape'] for r in results if r['v4_time_ms'] is not None]
v5_times = [r['v5_time_ms'] for r in results if r['v5_time_ms'] is not None]
v5_gflops = [r['v5_gflops'] for r in results if r['v5_gflops'] is not None]
shapes_v5 = [r['shape'] for r in results if r['v5_time_ms'] is not None]
v6_times = [r['v6_time_ms'] for r in results if r['v6_time_ms'] is not None]
v6_gflops = [r['v6_gflops'] for r in results if r['v6_gflops'] is not None]
shapes_v6 = [r['shape'] for r in results if r['v6_time_ms'] is not None]
v7_times = [r['v7_time_ms'] for r in results if r['v7_time_ms'] is not None]
v7_gflops = [r['v7_gflops'] for r in results if r['v7_gflops'] is not None]
shapes_v7 = [r['shape'] for r in results if r['v7_time_ms'] is not None]
v8_times = [r['v8_time_ms'] for r in results if r['v8_time_ms'] is not None]
v8_gflops = [r['v8_gflops'] for r in results if r['v8_gflops'] is not None]
shapes_v8 = [r['shape'] for r in results if r['v8_time_ms'] is not None]

# 创建图表
fig, axes = plt.subplots(2, 2, figsize=(20, 14))
fig.suptitle('SGEMM V1-V8 Performance Comparison (V8: Compute-First Optimization)', fontsize=20, fontweight='bold')

# 1. 执行时间对比
ax1 = axes[0, 0]
ax1.plot(shapes, v1_times, 'b-o', label='V1 (Naive)', linewidth=2, markersize=8)
ax1.plot(shapes_v2, v2_times, 'r-s', label='V2 (Shared Memory)', linewidth=2, markersize=8)
ax1.plot(shapes_v3, v3_times, 'g-^', label='V3 (Vectorized)', linewidth=2, markersize=8)
ax1.plot(shapes_v4, v4_times, 'm-d', label='V4 (Unrolled)', linewidth=2, markersize=8)
ax1.plot(shapes_v5, v5_times, 'c-*', label='V5 (FMA+Register)', linewidth=2, markersize=10)
ax1.plot(shapes_v6, v6_times, 'y-x', label='V6 (Offset=4)', linewidth=2, markersize=10)
ax1.plot(shapes_v7, v7_times, 'k-+', label='V7 (Double Buffer)', linewidth=3, markersize=10)
ax1.plot(shapes_v8, v8_times, 'v-', label='V8 (Compute-First)', color='purple', linewidth=3, markersize=10)
ax1.set_xlabel('Matrix Size (M=N=K)', fontsize=14)
ax1.set_ylabel('Execution Time (ms)', fontsize=14)
ax1.set_title('Execution Time Comparison', fontsize=16, fontweight='bold')
ax1.legend(fontsize=7)
ax1.grid(True, alpha=0.3)
ax1.set_yscale('log')

# 2. GFLOPS对比
ax2 = axes[0, 1]
ax2.plot(shapes, v1_gflops, 'b-o', label='V1 (Naive)', linewidth=2, markersize=8)
ax2.plot(shapes_v2, v2_gflops, 'r-s', label='V2 (Shared Memory)', linewidth=2, markersize=8)
ax2.plot(shapes_v3, v3_gflops, 'g-^', label='V3 (Vectorized)', linewidth=2, markersize=8)
ax2.plot(shapes_v4, v4_gflops, 'm-d', label='V4 (Unrolled)', linewidth=2, markersize=8)
ax2.plot(shapes_v5, v5_gflops, 'c-*', label='V5 (FMA+Register)', linewidth=2, markersize=10)
ax2.plot(shapes_v6, v6_gflops, 'y-x', label='V6 (Offset=4)', linewidth=2, markersize=10)
ax2.plot(shapes_v7, v7_gflops, 'k-+', label='V7 (Double Buffer)', linewidth=3, markersize=10)
ax2.plot(shapes_v8, v8_gflops, 'v-', label='V8 (Compute-First)', color='purple', linewidth=3, markersize=10)
ax2.set_xlabel('Matrix Size (M=N=K)', fontsize=14)
ax2.set_ylabel('Performance (GFLOPS)', fontsize=14)
ax2.set_title('Computational Performance', fontsize=16, fontweight='bold')
ax2.legend(fontsize=7)
ax2.grid(True, alpha=0.3)

# 3. 大矩阵性能对比（>=512）
ax3 = axes[1, 0]
large_shapes = [s for s in shapes if s >= 512]
v1_large = [v1_gflops[i] for i, s in enumerate(shapes) if s >= 512]
v2_large = [v2_gflops[shapes_v2.index(s)] if s in shapes_v2 else None for s in large_shapes]
v3_large = [v3_gflops[shapes_v3.index(s)] if s in shapes_v3 else None for s in large_shapes]
v4_large = [v4_gflops[shapes_v4.index(s)] if s in shapes_v4 else None for s in large_shapes]
v5_large = [v5_gflops[shapes_v5.index(s)] if s in shapes_v5 else None for s in large_shapes]
v6_large = [v6_gflops[shapes_v6.index(s)] if s in shapes_v6 else None for s in large_shapes]
v7_large = [v7_gflops[shapes_v7.index(s)] if s in shapes_v7 else None for s in large_shapes]
v8_large = [v8_gflops[shapes_v8.index(s)] if s in shapes_v8 else None for s in large_shapes]

x_pos = np.arange(len(large_shapes))
width = 0.08

v1_bars = ax3.bar(x_pos - 3.5*width, [v if v is not None else 0 for v in v1_large], width, label='V1 (Naive)', color='blue', alpha=0.7)
v2_bars = ax3.bar(x_pos - 2.5*width, [v if v is not None else 0 for v in v2_large], width, label='V2 (Shared Memory)', color='red', alpha=0.7)
v3_bars = ax3.bar(x_pos - 1.5*width, [v if v is not None else 0 for v in v3_large], width, label='V3 (Vectorized)', color='green', alpha=0.7)
v4_bars = ax3.bar(x_pos - 0.5*width, [v if v is not None else 0 for v in v4_large], width, label='V4 (Unrolled)', color='magenta', alpha=0.7)
v5_bars = ax3.bar(x_pos + 0.5*width, [v if v is not None else 0 for v in v5_large], width, label='V5 (FMA+Register)', color='cyan', alpha=0.7)
v6_bars = ax3.bar(x_pos + 1.5*width, [v if v is not None else 0 for v in v6_large], width, label='V6 (Offset=4)', color='yellow', alpha=0.7)
v7_bars = ax3.bar(x_pos + 2.5*width, [v if v is not None else 0 for v in v7_large], width, label='V7 (Double Buffer)', color='black', alpha=0.7)
v8_bars = ax3.bar(x_pos + 3.5*width, [v if v is not None else 0 for v in v8_large], width, label='V8 (Compute-First)', color='purple', alpha=0.8, edgecolor='black', linewidth=2)

ax3.set_xlabel('Matrix Size', fontsize=14)
ax3.set_ylabel('Performance (GFLOPS)', fontsize=14)
ax3.set_title('Performance on Large Matrices (>=512)', fontsize=16, fontweight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels([str(s) for s in large_shapes])
ax3.legend(fontsize=6)
ax3.grid(True, alpha=0.3, axis='y')

# 4. V7 vs V8性能对比
ax4 = axes[1, 1]
ax4.plot(shapes_v7, v7_gflops, 'k-o', label='V7 (Double Buffer)', linewidth=3, markersize=10, alpha=0.8)
ax4.plot(shapes_v8, v8_gflops, 'v-', label='V8 (Compute-First)', color='purple', linewidth=3, markersize=10, alpha=0.9)
ax4.fill_between(shapes_v7, v7_gflops, v8_gflops, alpha=0.3, color='purple', label='V8 - V7 Gain')
ax4.set_xlabel('Matrix Size (M=N=K)', fontsize=14)
ax4.set_ylabel('Performance (GFLOPS)', fontsize=14)
ax4.set_title('V7 vs V8: Compute-First Optimization Effect', fontsize=16, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)

# 在V7和V8性能点上标注数值和提升百分比
for i, (shape, v7_val, v8_val) in enumerate(zip(shapes_v7, v7_gflops, v8_gflops)):
    improvement = ((v8_val - v7_val) / v7_val) * 100
    ax4.annotate(f'V7:{v7_val:.0f}', 
                (shape, v7_val), 
                textcoords="offset points", 
                xytext=(0,-20), 
                ha='center', fontsize=6, color='black', fontweight='bold')
    ax4.annotate(f'V8:{v8_val:.0f}\n(+{improvement:.1f}%)', 
                (shape, v8_val), 
                textcoords="offset points", 
                xytext=(0,15), 
                ha='center', fontsize=6, color='purple', fontweight='bold')

plt.tight_layout()
plt.savefig('sgemm_performance_comparison.png', dpi=300, bbox_inches='tight')
print("图表已保存到 sgemm_performance_comparison.png")

# 打印关键数据摘要
print("\n" + "="*180)
print("Performance Summary (V1 vs V2 vs V3 vs V4 vs V5 vs V6 vs V7 vs V8)")
print("="*180)
print(f"{'Shape':<10} {'V1(GFLOPS)':<12} {'V2(GFLOPS)':<12} {'V3(GFLOPS)':<12} {'V4(GFLOPS)':<12} {'V5(GFLOPS)':<12} {'V6(GFLOPS)':<12} {'V7(GFLOPS)':<12} {'V8(GFLOPS)':<12} {'V8 Gain':<10}")
print("-" * 180)
for shape in shapes:
    v1_g = v1_gflops[shapes.index(shape)]
    v2_g = v2_gflops[shapes_v2.index(shape)] if shape in shapes_v2 else None
    v3_g = v3_gflops[shapes_v3.index(shape)] if shape in shapes_v3 else None
    v4_g = v4_gflops[shapes_v4.index(shape)] if shape in shapes_v4 else None
    v5_g = v5_gflops[shapes_v5.index(shape)] if shape in shapes_v5 else None
    v6_g = v6_gflops[shapes_v6.index(shape)] if shape in shapes_v6 else None
    v7_g = v7_gflops[shapes_v7.index(shape)] if shape in shapes_v7 else None
    v8_g = v8_gflops[shapes_v8.index(shape)] if shape in shapes_v8 else None
    
    print(f"{shape:<10} {v1_g:<12.2f} ", end="")
    if v2_g is not None:
        print(f"{v2_g:<12.2f} ", end="")
    else:
        print(f"{'N/A':<12} ", end="")
    
    if v3_g is not None:
        print(f"{v3_g:<12.2f} ", end="")
    else:
        print(f"{'N/A':<12} ", end="")
    
    if v4_g is not None:
        print(f"{v4_g:<12.2f} ", end="")
    else:
        print(f"{'N/A':<12} ", end="")
    
    if v5_g is not None:
        print(f"{v5_g:<12.2f} ", end="")
    else:
        print(f"{'N/A':<12} ", end="")
    
    if v6_g is not None:
        print(f"{v6_g:<12.2f} ", end="")
    else:
        print(f"{'N/A':<12} ", end="")
    
    if v7_g is not None:
        print(f"{v7_g:<12.2f} ", end="")
    else:
        print(f"{'N/A':<12} ", end="")
    
    if v8_g is not None:
        gain = ((v8_g - v7_g) / v7_g) * 100 if v7_g is not None else 0.0
        print(f"{v8_g:<12.2f} +{gain:<6.1f}%")
    else:
        print(f"{'N/A':<12} {'N/A':<10}")

print("\n" + "="*180)
print("V8 Performance Highlights")
print("="*180)
print("V8 uses compute-first optimization (computing before storing to shared memory)")
print("This improves instruction-level parallelism and better hides memory latency")
print("="*180)