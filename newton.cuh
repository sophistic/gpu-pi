// Shifts, reciprocal, inverse square root and the final assembly of pi.
//
// Both Newton iterations below approach their limit from below and every rounding is downwards,
// so the running approximation is always a slight underestimate. That keeps the correction term
// non-negative and lets everything run on unsigned numbers.
#pragma once
#include "series.cuh"

__device__ __forceinline__ uint32_t limb_at(const uint32_t* p, size_t len, long long q) {
  return (q >= 0 && (size_t)q < len) ? p[q] : 0;
}
// 32 bits of a number starting at bit position `bit`, which may lie below or above the number
__device__ __forceinline__ uint32_t bits_at(const uint32_t* p, size_t len, long long bit) {
  long long q = bit >> 5;
  unsigned r = (unsigned)(bit & 31);
  uint32_t lo = limb_at(p, len, q);
  if (!r) return lo;
  return (lo >> r) | (limb_at(p, len, q + 1) << (32 - r));
}

__global__ void k_window(const uint32_t* src, size_t srclen, long long bit0, uint32_t* dst, size_t dstlen) {
  size_t j = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (j >= dstlen) return;
  dst[j] = bits_at(src, srclen, bit0 + 32 * (long long)j);
}

__global__ void k_mul_small(const uint32_t* src, size_t n, uint32_t f, long long* u, size_t ulen) {
  size_t j = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (j >= ulen) return;
  unsigned long long lo = j < n ? (unsigned long long)src[j] * f : 0;
  unsigned long long hi = (j > 0 && j - 1 < n) ? (unsigned long long)src[j - 1] * f : 0;
  u[j] = (long long)(lo & 0xFFFFFFFFull) + (long long)(hi >> 32);
}

// u = a * 2^(32 sh) + floor(b / 2^bit0) + bias, as pre-limbs
__global__ void k_shift_add(const uint32_t* a, size_t alen, size_t sh, const uint32_t* b, size_t blen, long long bit0,
                            long long bias, long long* u, size_t ulen) {
  size_t j = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (j >= ulen) return;
  long long x = (j >= sh && j - sh < alen) ? (long long)a[j - sh] : 0;
  x += (long long)bits_at(b, blen, bit0 + 32 * (long long)j);
  if (j == 0) x += bias;
  u[j] = x;
}

// dst = floor(src / 2^bit0) modulo 2^(32 dstlen); a negative bit0 shifts left. src and dst must not overlap.
static void bn_window(const uint32_t* src, size_t srclen, long long bit0, uint32_t* dst, size_t dstlen) {
  k_window<<<nblk(dstlen), TPB>>>(src, srclen, bit0, dst, dstlen);
}

// dst = src * f modulo 2^(32 dstlen)
static void bn_mul_small(Engine& e, const uint32_t* src, size_t n, uint32_t f, uint32_t* dst, size_t dstlen) {
  long long* u = e.pre.get(dstlen);
  k_mul_small<<<nblk(dstlen), TPB>>>(src, n, f, u, dstlen);
  e.normalize(u, 1, dstlen, View{dst, dstlen, dstlen});
}

// number of significant bits of an n-limb number on the GPU (0 for zero)
static size_t bn_bits(const uint32_t* d, size_t n) {
  const size_t chunk = 1024;
  std::vector<uint32_t> h(chunk);
  for (size_t hi = n; hi > 0;) {
    size_t lo = hi > chunk ? hi - chunk : 0;
    CK(cudaMemcpy(h.data(), d + lo, (hi - lo) * 4, cudaMemcpyDeviceToHost));
    for (size_t j = hi; j-- > lo;)
      if (h[j - lo]) return 32 * j + (32 - __builtin_clz(h[j - lo]));
    hi = lo;
  }
  return 0;
}

// precisions for a Newton iteration, largest first: each step goes from p limbs to at most 2p-1,
// the spare limb absorbing the rounding of the step before
static std::vector<size_t> newton_schedule(size_t target) {
  std::vector<size_t> ps = {target};
  while (ps.back() > 2) ps.push_back(ps.back() / 2 + 1);
  return ps;
}

// D has n >= 2 limbs with its top bit set. X gets n+1 limbs:  2^(64 n) / D - 16 < X <= 2^(64 n) / D.
//
// One step, from p to q limbs, with Dq the top q limbs of D:
//   Dq * X = 2^(32 (p+q)) - N    with N small and positive
//   X'     = X * 2^(32 (q-p)) + X * N / 2^(64 p)
static void bn_reciprocal(Engine& e, const uint32_t* D, size_t n, uint32_t* X) {
  if (n < 2) CK(-4);
  std::vector<size_t> ps = newton_schedule(n);
  uint32_t *cur = limb_alloc(n + 1), *nxt = limb_alloc(n + 1), *N = limb_alloc(n + 1), *C = limb_alloc(n + 3);

  uint32_t top[2];
  CK(cudaMemcpy(top, D + n - 2, 8, cudaMemcpyDeviceToHost));
  uint64_t d2 = ((uint64_t)top[1] << 32) | top[0];
  unsigned __int128 x0 = ~(unsigned __int128)0 / d2 - 4;
  uint32_t x0l[3] = {(uint32_t)x0, (uint32_t)(x0 >> 32), (uint32_t)(x0 >> 64)};
  CK(cudaMemcpy(cur, x0l, 12, cudaMemcpyHostToDevice));

  for (size_t i = ps.size() - 1; i-- > 0;) {
    size_t p = ps[i + 1], q = ps[i];
    View Dq{(uint32_t*)D + (n - q), q, q}, Xp{cur, p + 1, p + 1}, Nv{N, q + 1, q + 1};
    e.conv(1, {Dq, Xp}, {Out{Nv, {{0, 1}}}});  // low limbs of Dq * X
    e.sub(1, View{N, 0, 0}, Nv, Nv);           // N = -(Dq * X) modulo 2^(32 (q+1))
    View Nh{N + (p - 1), q - p + 2, q - p + 2};
    e.conv(1, {Xp, Nh}, {Out{View{C, q + 3, q + 3}, {{0, 1}}}});
    long long* u = e.pre.get(q + 1);
    k_shift_add<<<nblk(q + 1), TPB>>>(cur, p + 1, q - p, C + (p + 1), q - p + 2, 0, -4, u, q + 1);
    e.normalize(u, 1, q + 1, View{nxt, q + 1, q + 1});
    std::swap(cur, nxt);
  }
  CK(cudaMemcpy(X, cur, (n + 1) * 4, cudaMemcpyDeviceToDevice));
  cudaFree(cur);
  cudaFree(nxt);
  cudaFree(N);
  cudaFree(C);
}

// S gets m >= 2 limbs:  2^(32 m) / sqrt(a) - 16 < S <= 2^(32 m) / sqrt(a),  for 2 <= a < 2^32.
//
// One step, from p to q limbs:
//   a * S^2 = 2^(64 p) - N    with N small and positive
//   S'      = S * 2^(32 (q-p)) + S * N / 2^(64 p + 1)
static void bn_inv_sqrt(Engine& e, uint32_t a, size_t m, uint32_t* S) {
  if (m < 2 || a < 2) CK(-5);
  std::vector<size_t> ps = newton_schedule(m);
  uint32_t *cur = limb_alloc(m), *nxt = limb_alloc(m), *W = limb_alloc(m + 1), *N = limb_alloc(m + 1),
           *C = limb_alloc(m + 2);

  uint64_t s0 = (uint64_t)(ldexpl(1.0L, 64) / sqrtl((long double)a)) - 2;
  uint32_t s0l[2] = {(uint32_t)s0, (uint32_t)(s0 >> 32)};
  CK(cudaMemcpy(cur, s0l, 8, cudaMemcpyHostToDevice));

  for (size_t i = ps.size() - 1; i-- > 0;) {
    size_t p = ps[i + 1], q = ps[i], t = 2 * p - q - 1;
    View Sp{cur, p, p}, Nv{N, p + 1, p + 1};
    e.conv(1, {Sp}, {Out{View{W, p + 1, p + 1}, {{0, 0}}}});  // low limbs of S^2
    bn_mul_small(e, W, p + 1, a, N, p + 1);
    e.sub(1, View{N, 0, 0}, Nv, Nv);  // N = -(a * S^2) modulo 2^(32 (p+1))
    View Nh{N + t, p + 1 - t, p + 1 - t};
    e.conv(1, {Sp, Nh}, {Out{View{C, q + 2, q + 2}, {{0, 1}}}});
    long long* u = e.pre.get(q);
    k_shift_add<<<nblk(q), TPB>>>(cur, p, q - p, C, q + 2, 32 * (long long)p + 33, 0, u, q);
    e.normalize(u, 1, q, View{nxt, q, q});
    std::swap(cur, nxt);
  }
  CK(cudaMemcpy(S, cur, m * 4, cudaMemcpyDeviceToDevice));
  cudaFree(cur);
  cudaFree(nxt);
  cudaFree(W);
  cudaFree(N);
  cudaFree(C);
}

// F gets m limbs: the fractional part of  426880 * sqrt(10005) * Q / T  times 2^(32 m),
// taken from the root of the series tree. Good to a few units in the last limb.
static void pi_assemble(Engine& e, const Nodes& root, size_t m, uint32_t* F) {
  size_t w = m + 2;  // working precision
  long long bq = (long long)bn_bits(root.Q, root.sq), bt = (long long)bn_bits(root.T, root.st);
  if (!bq || !bt) CK(-6);
  // leading w limbs of T and Q, shifted so the top bit is set
  uint32_t *Tn = limb_alloc(w), *Qn = limb_alloc(w), *R = limb_alloc(w + 1);
  bn_window(root.T, root.st, bt - 32 * (long long)w, Tn, w);
  bn_window(root.Q, root.sq, bq - 32 * (long long)w, Qn, w);
  bn_reciprocal(e, Tn, w, R);
  cudaFree(Tn);
  uint32_t* A = limb_alloc(2 * w + 1);  // Q / T
  e.conv(1, {View{Qn, w, w}, View{R, w + 1, w + 1}}, {Out{View{A, 2 * w + 1, 2 * w + 1}, {{0, 1}}}});
  cudaFree(Qn);
  cudaFree(R);
  uint32_t* S = limb_alloc(w);
  bn_inv_sqrt(e, 10005, w, S);
  uint32_t* B = limb_alloc(2 * w + 1);  // Q / T / sqrt(10005)
  e.conv(1, {View{A + w, w + 1, w + 1}, View{S, w, w}}, {Out{View{B, 2 * w + 1, 2 * w + 1}, {{0, 1}}}});
  cudaFree(S);
  // times 426880 * 10005, which turns 1/sqrt(10005) into 426880 * sqrt(10005)
  bn_mul_small(e, B + w, w + 1, 4270934400u, A, w + 2);
  bn_window(A, w + 2, 32 * (long long)(w - m) + (bt - bq), F, m);
  cudaFree(A);
  cudaFree(B);
}
