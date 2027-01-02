// Part 7: three ways to do the shortcut step between two blocks, for T tokens, n = 4 streams and d numbers in each. Same inputs, 32-bit numbers, one core.
// many:   X = B X + C Y | read X, predict the coefficients | read X, mix the input | read and write the input once more (the norm)
// two:    the first two steps share one walk over X, the last two share a second one
// single: everything in one walk, with the mixing coefficients of the block before
// cc -O3 -ffast-math -mcpu=native -shared -o kernels.so v41_part7_kernels.c
#include <math.h>
#define N 4
#define OUT (N + N * N + N)
#define TILE 64
typedef const float *restrict in; typedef float *restrict io;

static void predict(in x, in w, float *acc, float *sq, int d, int a, int b) {      // adds the products of one tile, and its squares
  for (int s = 0; s < N; s++) for (int o = 0; o < OUT; o++) { float t = 0; in p = x + s * d, q = w + (o * N + s) * d; for (int j = a; j < b; j++) t += p[j] * q[j]; acc[o] += t; }
  for (int s = 0; s < N; s++) { float t = 0; in p = x + s * d; for (int j = a; j < b; j++) t += p[j] * p[j]; *sq += t; }
}
static void finish(const float *acc, float sq, int d, io c) { float r = 1.f / sqrtf(sq / (N * d) + 1e-6f); for (int o = 0; o < OUT; o++) c[o] = tanhf(acc[o] * r) * .25f; }
static void update(io x, in y, in c, int d, int a, int b) {                         // X = B X + C Y, in place, one tile
  in B = c + N, C = c + N + N * N; float *restrict p0 = x, *restrict p1 = x + d, *restrict p2 = x + 2 * d, *restrict p3 = x + 3 * d;
  for (int j = a; j < b; j++) { float u = p0[j], v = p1[j], s = p2[j], t = p3[j];
    p0[j] = B[0] * u + B[1] * v + B[2] * s + B[3] * t + C[0] * y[j]; p1[j] = B[4] * u + B[5] * v + B[6] * s + B[7] * t + C[1] * y[j];
    p2[j] = B[8] * u + B[9] * v + B[10] * s + B[11] * t + C[2] * y[j]; p3[j] = B[12] * u + B[13] * v + B[14] * s + B[15] * t + C[3] * y[j]; }
}
static float mix(in x, in A, io h, int d, int a, int b) { float q = 0; for (int j = a; j < b; j++) { h[j] = A[0] * x[j] + A[1] * x[j + d] + A[2] * x[j + 2 * d] + A[3] * x[j + 3 * d]; q += h[j] * h[j]; } return q; }
static void scale(io h, float q, int d) { float r = 1.f / sqrtf(q / d + 1e-6f); for (int j = 0; j < d; j++) h[j] *= r; }

void many(io X, in Y, in W, in cin, io cout, io H, int T, int d) {
  for (int t = 0; t < T; t++) update(X + (long)t * N * d, Y + (long)t * d, cin + t * OUT, d, 0, d);
  for (int t = 0; t < T; t++) { float acc[OUT] = {0}, sq = 0; predict(X + (long)t * N * d, W, acc, &sq, d, 0, d); finish(acc, sq, d, cout + t * OUT); }
  for (int t = 0; t < T; t++) mix(X + (long)t * N * d, cout + t * OUT, H + (long)t * d, d, 0, d);
  for (int t = 0; t < T; t++) { float q = 0; io h = H + (long)t * d; for (int j = 0; j < d; j++) q += h[j] * h[j]; scale(h, q, d); }
}
void two(io X, in Y, in W, in cin, io cout, io H, int T, int d) {
  for (int t = 0; t < T; t++) { io x = X + (long)t * N * d; float acc[OUT] = {0}, sq = 0;
    for (int a = 0; a < d; a += TILE) { update(x, Y + (long)t * d, cin + t * OUT, d, a, a + TILE); predict(x, W, acc, &sq, d, a, a + TILE); } finish(acc, sq, d, cout + t * OUT); }
  for (int t = 0; t < T; t++) { io h = H + (long)t * d; scale(h, mix(X + (long)t * N * d, cout + t * OUT, h, d, 0, d), d); }
}
void single(io X, in Y, in W, in cin, io cout, io H, int T, int d) {                // the input uses cin, not cout
  for (int t = 0; t < T; t++) { io x = X + (long)t * N * d, h = H + (long)t * d; float acc[OUT] = {0}, sq = 0, q = 0;
    for (int a = 0; a < d; a += TILE) { update(x, Y + (long)t * d, cin + t * OUT, d, a, a + TILE); predict(x, W, acc, &sq, d, a, a + TILE); q += mix(x, cin + t * OUT, h, d, a, a + TILE); }
    finish(acc, sq, d, cout + t * OUT); scale(h, q, d); }
}
