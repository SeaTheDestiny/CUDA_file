from sgemm import verify_sgemm_v1, verify_sgemm_v2, verify_sgemm_v3, verify_sgemm_v4, verify_sgemm_v5, verify_sgemm_v6, verify_sgemm_v7

print("=" * 140)
print("SGEMM Correctness Verification (V1 vs V2 vs V3 vs V4 vs V5 vs V6 vs V7)")
print("=" * 140)

test_cases = [
    (32, 32, 32),
    (64, 64, 64),
    (128, 128, 128),
    (256, 256, 256),
    (32, 64, 128),
    (128, 32, 64),
]

print(f"{'M':<6} {'N':<6} {'K':<6} {'V1':<8} {'V2':<8} {'V3':<8} {'V4':<8} {'V5':<8} {'V6':<8} {'V7':<8}")
print("-" * 140)

v1_results = []
v2_results = []
v3_results = []
v4_results = []
v5_results = []
v6_results = []
v7_results = []

for m, n, k in test_cases:
    v1_ok = verify_sgemm_v1(m, n, k)
    v1_status = "✓" if v1_ok else "✗"
    v1_results.append(v1_ok)
    
    v2_ok = verify_sgemm_v2(m, n, k) if m % 32 == 0 and n % 32 == 0 and k % 32 == 0 else None
    v2_status = "✓" if v2_ok else ("✗" if v2_ok is False else "-")
    if v2_ok is not None:
        v2_results.append(v2_ok)
    
    v3_ok = verify_sgemm_v3(m, n, k) if m % 128 == 0 and n % 128 == 0 and k % 8 == 0 else None
    v3_status = "✓" if v3_ok else ("✗" if v3_ok is False else "-")
    if v3_ok is not None:
        v3_results.append(v3_ok)
    
    v4_ok = verify_sgemm_v4(m, n, k) if m % 128 == 0 and n % 128 == 0 and k % 8 == 0 else None
    v4_status = "✓" if v4_ok else ("✗" if v4_ok is False else "-")
    if v4_ok is not None:
        v4_results.append(v4_ok)
    
    v5_ok = verify_sgemm_v5(m, n, k) if m % 128 == 0 and n % 128 == 0 and k % 8 == 0 else None
    v5_status = "✓" if v5_ok else ("✗" if v5_ok is False else "-")
    if v5_ok is not None:
        v5_results.append(v5_ok)
    
    v6_ok = verify_sgemm_v6(m, n, k, offset=4) if m % 128 == 0 and n % 128 == 0 and k % 8 == 0 else None
    v6_status = "✓" if v6_ok else ("✗" if v6_ok is False else "-")
    if v6_ok is not None:
        v6_results.append(v6_ok)
    
    v7_ok = verify_sgemm_v7(m, n, k) if m % 128 == 0 and n % 128 == 0 and k % 8 == 0 else None
    v7_status = "✓" if v7_ok else ("✗" if v7_ok is False else "-")
    if v7_ok is not None:
        v7_results.append(v7_ok)
    
    print(f"{m:<6} {n:<6} {k:<6} {v1_status:<8} {v2_status:<8} {v3_status:<8} {v4_status:<8} {v5_status:<8} {v6_status:<8} {v7_status:<8}")

print("\n" + "=" * 140)

v1_pass = sum(1 for result in v1_results if result)
v2_pass = sum(1 for result in v2_results if result) if v2_results else 0
v3_pass = sum(1 for result in v3_results if result) if v3_results else 0
v4_pass = sum(1 for result in v4_results if result) if v4_results else 0
v5_pass = sum(1 for result in v5_results if result) if v5_results else 0
v6_pass = sum(1 for result in v6_results if result) if v6_results else 0
v7_pass = sum(1 for result in v7_results if result) if v7_results else 0

print(f"V1: {v1_pass}/{len(test_cases)} tests passed")
print(f"V2: {v2_pass}/{len(v2_results)} tests passed")
print(f"V3: {v3_pass}/{len(v3_results)} tests passed")
print(f"V4: {v4_pass}/{len(v4_results)} tests passed")
print(f"V5: {v5_pass}/{len(v5_results)} tests passed")
print(f"V6: {v6_pass}/{len(v6_results)} tests passed")
print(f"V7: {v7_pass}/{len(v7_results)} tests passed")

all_passed = (v1_pass == len(test_cases) and 
              (len(v2_results) == 0 or v2_pass == len(v2_results)) and
              (len(v3_results) == 0 or v3_pass == len(v3_results)) and
              (len(v4_results) == 0 or v4_pass == len(v4_results)) and
              (len(v5_results) == 0 or v5_pass == len(v5_results)) and
              (len(v6_results) == 0 or v6_pass == len(v6_results)) and
              (len(v7_results) == 0 or v7_pass == len(v7_results)))

if all_passed:
    print("\n✓ All tests passed!")
else:
    print("\n✗ Some tests failed, please check kernel implementation")