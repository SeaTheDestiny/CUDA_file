import numpy as np
import hgemm


SHAPES = [128, 256, 512, 1024, 2048, 4096, 8192]
OFFSET_CANDIDATES = [0, 4, 8, 12, 16]


def calculate_tflops(m: int, n: int, k: int, ms: float) -> float:
    flops = 2 * m * n * k
    return flops / (ms / 1000.0) / 1e12


def pick_best_offsets():
    default_offsets = {"v6": None, "v7": None, "v8": None}
    try:
        offset_results = np.load("hgemm_offset_results.npy", allow_pickle=True).item()
    except FileNotFoundError:
        return default_offsets

    selected = {}
    for kernel_name in default_offsets:
        kernel_results = offset_results.get(kernel_name, {})
        best_offset = default_offsets[kernel_name]
        best_score = -1.0
        for offset in OFFSET_CANDIDATES:
            scores = []
            for size_results in kernel_results.values():
                result = size_results.get(offset)
                if result and result.get("correct") and result.get("tflops") is not None:
                    scores.append(result["tflops"])
            if scores:
                avg_score = float(np.mean(scores))
                if avg_score > best_score:
                    best_score = avg_score
                    best_offset = offset
        selected[kernel_name] = best_offset
    return selected


def run_optional_offset_kernel(test_fn, offset, m, n, k, iterations):
    if offset is None:
        return None, None
    ms = test_fn(m, n, k, offset, warmup=10, iterations=iterations)
    return ms, calculate_tflops(m, n, k, ms)


def format_metric(value):
    return f"{value:<12.4f}" if value is not None else f"{'N/A':<12}"


def format_perf(value):
    return f"{value:<12.2f}" if value is not None else f"{'N/A':<12}"


def main():
    tuned_offsets = pick_best_offsets()
    print("Using tuned offsets:", tuned_offsets)
    print("=" * 180)
    print("HGEMM Performance Comparison")
    print("=" * 180)
    print(
        f"{'Shape':<10} {'V1(ms)':<12} {'V1(TF)':<12} {'V3(ms)':<12} {'V3(TF)':<12} "
        f"{'V4(ms)':<12} {'V4(TF)':<12} {'V5(ms)':<12} {'V5(TF)':<12} "
        f"{'V6(ms)':<12} {'V6(TF)':<12} {'V7(ms)':<12} {'V7(TF)':<12} {'V8(ms)':<12} {'V8(TF)':<12}"
    )
    print("-" * 180)

    results = []
    for shape in SHAPES:
        m = n = k = shape
        iterations = 100 if shape <= 2048 else (20 if shape <= 4096 else 5)

        ms_v1 = hgemm.test_hgemm_v1(m, n, k, warmup=10, iterations=iterations)
        tf_v1 = calculate_tflops(m, n, k, ms_v1)

        ms_v3 = hgemm.test_hgemm_v3(m, n, k, warmup=10, iterations=iterations)
        tf_v3 = calculate_tflops(m, n, k, ms_v3)

        ms_v4 = hgemm.test_hgemm_v4(m, n, k, warmup=10, iterations=iterations)
        tf_v4 = calculate_tflops(m, n, k, ms_v4)

        ms_v5 = hgemm.test_hgemm_v5(m, n, k, warmup=10, iterations=iterations)
        tf_v5 = calculate_tflops(m, n, k, ms_v5)

        ms_v6, tf_v6 = run_optional_offset_kernel(hgemm.test_hgemm_v6, tuned_offsets["v6"], m, n, k, iterations)
        ms_v7, tf_v7 = run_optional_offset_kernel(hgemm.test_hgemm_v7, tuned_offsets["v7"], m, n, k, iterations)
        ms_v8, tf_v8 = run_optional_offset_kernel(hgemm.test_hgemm_v8, tuned_offsets["v8"], m, n, k, iterations)

        print(
            f"{shape:<10} {ms_v1:<12.4f} {tf_v1:<12.2f} {ms_v3:<12.4f} {tf_v3:<12.2f} "
            f"{ms_v4:<12.4f} {tf_v4:<12.2f} {ms_v5:<12.4f} {tf_v5:<12.2f} "
            f"{format_metric(ms_v6)} {format_perf(tf_v6)} {format_metric(ms_v7)} {format_perf(tf_v7)} "
            f"{format_metric(ms_v8)} {format_perf(tf_v8)}"
        )

        results.append({
            "shape": shape,
            "offset_v6": tuned_offsets["v6"],
            "offset_v7": tuned_offsets["v7"],
            "offset_v8": tuned_offsets["v8"],
            "v1_time_ms": ms_v1, "v1_tflops": tf_v1,
            "v3_time_ms": ms_v3, "v3_tflops": tf_v3,
            "v4_time_ms": ms_v4, "v4_tflops": tf_v4,
            "v5_time_ms": ms_v5, "v5_tflops": tf_v5,
            "v6_time_ms": ms_v6, "v6_tflops": tf_v6,
            "v7_time_ms": ms_v7, "v7_tflops": tf_v7,
            "v8_time_ms": ms_v8, "v8_tflops": tf_v8,
        })

    np.save("hgemm_performance_results.npy", results)
    print("\nSaved overall performance results to hgemm_performance_results.npy")


if __name__ == "__main__":
    main()
