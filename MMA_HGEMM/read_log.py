with open('/tmp/mma_bench_check.log', 'r') as f:
    lines = f.readlines()
    print("".join(lines[-120:]))
