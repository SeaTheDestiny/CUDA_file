import numpy as np
import hgemm


OFFSETS = [0, 4, 8, 12, 16]
SIZES = [128, 256, 512, 1024, 2048, 4096]
KERNELS = {
    "v6": (hgemm.test_hgemm_v6, hgemm.verify_hgemm_v6),
    "v7": (hgemm.test_hgemm_v7, hgemm.verify_hgemm_v7),
    "v8": (hgemm.test_hgemm_v8, hgemm.verify_hgemm_v8),
}


def calculate_tflops(m: int, n: int, k: int, ms: float) -> float:
    flops = 2 * m * n * k
    return flops / (ms / 1000.0) / 1e12


def main():
    all_results = {}
    verification_size = 128

    for kernel_name, (test_fn, verify_fn) in KERNELS.items():
        print("=" * 150)
        print(f"HGEMM {kernel_name.upper()} Offset Tuning")
        print("=" * 150)
        print(f"{'Shape':<10} {'Offset':<10} {'Correct':<10} {'Time(ms)':<14} {'TFLOPS':<14}")
        print("-" * 150)

        kernel_results = {}
        for size in SIZES:
            kernel_results[size] = {}
            warmup = 10
            iterations = 100 if size <= 2048 else 20
            for offset in OFFSETS:
                correct = verify_fn(verification_size, verification_size, verification_size, offset)
                time_ms = None
                tflops = None
                if correct:
                    time_ms = test_fn(size, size, size, offset, warmup=warmup, iterations=iterations)
                    tflops = calculate_tflops(size, size, size, time_ms)
                kernel_results[size][offset] = {
                    "correct": correct,
                    "time_ms": time_ms,
                    "tflops": tflops,
                }
                time_str = f"{time_ms:.4f}" if time_ms is not None else "N/A"
                perf_str = f"{tflops:.2f}" if tflops is not None else "N/A"
                status = "PASS" if correct else "FAIL"
                print(f"{size:<10} {offset:<10} {status:<10} {time_str:<14} {perf_str:<14}")

        all_results[kernel_name] = kernel_results

        print("\nBest offset by size:")
        for size in SIZES:
            valid_items = [
                (offset, result["tflops"])
                for offset, result in kernel_results[size].items()
                if result["correct"] and result["tflops"] is not None
            ]
            if not valid_items:
                print(f"  {size}: no valid result")
                continue
            best_offset, best_tflops = max(valid_items, key=lambda item: item[1])
            print(f"  {size}: offset={best_offset}, {best_tflops:.2f} TFLOPS")
        print(f"\nCorrectness was checked on {verification_size}^3 before benchmarking each offset.")
        print()

    np.save("hgemm_offset_results.npy", all_results)
    print("Saved offset tuning results to hgemm_offset_results.npy")


if __name__ == "__main__":
    main()
