#!/bin/bash
set -e

echo "=== Cleaning ==="
make clean 2>/dev/null || true

echo ""
echo "=== Compiling ==="
make

echo ""
echo "=== Running benchmark ==="
./test_flashatten

echo ""
echo "=== Plotting results ==="
python3 plot_results.py

echo ""
echo "=== Done ==="
echo "Results: results.csv"
echo "Plots:   bench_time.png  speedup.png  throughput.png"
