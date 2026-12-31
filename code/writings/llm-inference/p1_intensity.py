"""Part 1: work per byte when the notes (KV cache) are counted too, the two factors behind the 190x gap, and the time of a whole answer.
Arithmetic only, from the model shapes and the published step times. Output: results/p1_intensity_stdout.txt"""
W, KV, D, L = 988_065_536, 12_288, 896, 24                  # Qwen2.5-0.5B: weight bytes, note bytes per token, query width, layers
LAYERS, HEAD = 357_898_112, 136_134_656                     # weights in the layers, and in the output layer


def case(name, weights, kv, ctx, d, layers, batches):
    f, k = weights + 4 * ctx * d * layers, kv * ctx          # FLOPs per sequence: 2 per weight (= its bytes) + attention over ctx notes
    print(f'{name}, {ctx:,} tokens each: weights {weights/1e9:.2f} GB, notes read per sequence {k/1e6:,.1f} MB, {f/1e9:.2f} GFLOP per sequence')
    for b in batches:
        print(f'  batch {b:4d}: {b*f/(weights+b*k):6.1f} FLOP/byte with the notes, {b} without')
    print(f'  endless batch: {f/k:.0f} FLOP/byte')


case('Qwen2.5-0.5B', W, KV, 512, D, L, (1, 8, 64, 128, 295))
llama = 2 * (8_030_261_248 - 128_256 * 4096)                # Llama 3.1 8B without the input table: a step reads one row of it
print(f'Llama 3.1 8B: input table {128_256*4096*2/1e9:.2f} GB, read in every step {llama/1e9:.2f} GB')
case('Llama 3.1 8B', llama, 131_072, 4096, 4096, 32, (1, 8, 64, 104))
pre, dec = 2 * (512 * LAYERS + HEAD), 512 * 2 * (LAYERS + HEAD)
print(f'read 512: {pre/1e9:.0f} GFLOP in 27.4 ms = {pre/27.4e-3/1e12:.1f} TFLOP/s; write 512: {dec/1e9:.0f} GFLOP in 5,158 ms = {dec/5.158/1e12:.3f} TFLOP/s')
print(f'  work x{dec/pre:.2f}, rate x{(pre/27.4e-3)/(dec/5.158):.0f}, together x{5158/27.4:.0f}')
for n in (512, 8192):
    a, l = 2 * L * D * n * (n + 1), n * 2 * LAYERS
    print(f'prefill {n}: attention {a/1e9:,.0f} GFLOP, layers {l/1e9:,.0f} GFLOP, attention is {a/(a+l):.0%} of both')
print(f'answer of 512 tokens: 27.4 + 511 x 10.0 = {27.4+5110:,.0f} ms')
print(f'weight read of 0.988 GB: {W/262e9*1e3:.2f} ms at 262 GB/s measured, {W/307e9*1e3:.2f} ms at 307 GB/s (Apple, M5 Pro)')
print('one square matrix with d rows, n tokens, inputs and outputs counted too: n / (1 + 2n/d) FLOP/byte')
for n, d in ((1, 3), (4, 3), (1, 896), (512, 896), (512, 4096)):
    print(f'  n {n:3d}, d {d:4d}: {n / (1 + 2 * n / d):.2f}')
print(f'arithmetic of one decode step at the speed of our prefill: {W/1e9:.3f} GFLOP / {pre/27.4e-3/1e12:.1f} TFLOP/s = {W/(pre/27.4e-3)*1e3:.2f} ms')
free = 80e9 - 2 * 8_030_261_248
print(f'Llama 3.1 8B on 80 GB: {free // (131_072 * 4096):.0f} conversations of 4,096 tokens, {free // (131_072 * 8192):.0f} of 8,192')
