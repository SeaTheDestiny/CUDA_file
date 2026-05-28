import re

with open("HGEMM.cu", "r") as f:
    text = f.read()

text = re.sub(
    r'\+ swizzle_permuted_A_j<MMA_K>\((load_a_m), (load_a_k)\)\)',
    r'+ (load_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>\1, \2 % 16)',
    text,
    flags=re.MULTILINE
)

text = re.sub(
    r'\+ swizzle_permuted_A_j<MMA_K>\((load_a_m), (load_a_k \+ 8)\)\)',
    r'+ ((load_a_k + 8) / 16) * 16 + swizzle_permuted_A_j<MMA_K>\1, (\2) % 16)',
    text,
    flags=re.MULTILINE
)

text = re.sub(
    r'\+ swizzle_permuted_A_j<MMA_K>\((s_r_a_m), (s_r_a_k)\)\)',
    r'+ (s_r_a_k / 16) * 16 + swizzle_permuted_A_j<MMA_K>\1, \2 % 16)',
    text,
    flags=re.MULTILINE
)

with open("HGEMM.cu", "w") as f:
    f.write(text)
