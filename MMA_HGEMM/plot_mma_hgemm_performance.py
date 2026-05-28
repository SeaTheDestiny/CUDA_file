import csv
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def load_results(csv_path: Path):
    rows = []

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "kernel": row["kernel"],
                    "size": int(row["size"]),
                    "time_ms": float(row["time_ms"]),
                    "tflops": float(row["tflops"]),
                }
            )

    return rows


def main():
    csv_path = Path("mma_hgemm_performance.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            "mma_hgemm_performance.csv not found. Run benchmark_mma_hgemm first."
        )

    rows = load_results(csv_path)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["kernel"]].append(row)

    for kernel in grouped:
        grouped[kernel] = sorted(grouped[kernel], key=lambda x: x["size"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("MMA HGEMM Kernel Performance Comparison", fontsize=14)

    markers = ["o", "s", "^", "D", "v", "P"]

    ax0 = axes[0]
    ax0.set_title("Latency")
    ax0.set_xlabel("Matrix Size (M=N=K)")
    ax0.set_ylabel("Time (ms)")
    ax0.set_xscale("log", base=2)
    ax0.set_yscale("log")
    ax0.grid(True, alpha=0.3)

    ax1 = axes[1]
    ax1.set_title("Throughput")
    ax1.set_xlabel("Matrix Size (M=N=K)")
    ax1.set_ylabel("TFLOPS")
    ax1.set_xscale("log", base=2)
    ax1.grid(True, alpha=0.3)

    best_kernel = None
    best_size = None
    best_tflops = -1.0

    for idx, (kernel, items) in enumerate(sorted(grouped.items())):
        sizes = np.array([x["size"] for x in items])
        times = np.array([x["time_ms"] for x in items])
        tflops = np.array([x["tflops"] for x in items])
        marker = markers[idx % len(markers)]

        ax0.plot(sizes, times, marker=marker, linewidth=2, label=kernel)
        ax1.plot(sizes, tflops, marker=marker, linewidth=2, label=kernel)

        local_best_idx = int(np.argmax(tflops))
        if tflops[local_best_idx] > best_tflops:
            best_tflops = float(tflops[local_best_idx])
            best_kernel = kernel
            best_size = int(sizes[local_best_idx])

    ax0.legend()
    ax1.legend()

    ax1.annotate(
        f"best={best_tflops:.2f} TFLOPS ({best_kernel}) @ {best_size}",
        xy=(best_size, best_tflops),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=9,
    )

    plt.tight_layout()
    output_path = Path("mma_hgemm_performance_compare.png")
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved figure to {output_path}")

    print("\nSummary:")
    print("kernel,size,time_ms,tflops")
    for kernel, items in sorted(grouped.items()):
        for x in items:
            print(f"{kernel},{x['size']},{x['time_ms']:.4f},{x['tflops']:.2f}")


if __name__ == "__main__":
    main()
