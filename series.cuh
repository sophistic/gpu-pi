// Chudnovsky series by binary splitting on the GPU.
//
//   pi = 426880 * sqrt(10005) * Q(0,N) / T(0,N)
//
// with, for one term k >= 1,  P = -(6k-5)(2k-1)(6k-1),  Q = k^3 * 640320^3 / 24,  T = P * (A + B k)
// and for two neighbouring ranges  P = P1 P2,  Q = Q1 Q2,  T = Q2 T1 + P1 T2.
//
// Every node here covers an even number of terms. That makes the signs line up so that the
// magnitudes obey the same merge rule with a plus sign, and no subtraction is ever needed above
// the leaves.
#pragma once
#include "bn.cuh"

static const uint64_t PI_A = 13591409ull, PI_B = 545140134ull, PI_C3 = 10939058860032000ull;
static const int LEAF_MAX = 112;  // 64-bit limbs available to one leaf number

// One level of the splitting tree: `count` nodes, each covering `terms` consecutive terms.
// P, Q and T hold the magnitudes |P(a,b)|, Q(a,b), |T(a,b)| with sp/sq/st limbs per node.
struct Nodes {
  uint32_t *P = nullptr, *Q = nullptr, *T = nullptr;
  size_t count = 0, terms = 0, sp = 0, sq = 0, st = 0;
};

static void series_free(Nodes& n) {
  if (n.P) cudaFree(n.P);
  if (n.Q) cudaFree(n.Q);
  if (n.T) cudaFree(n.T);
  n = Nodes();
}

// ---- sizes: upper bounds on the bit lengths, from the integral of log2

static long double ilog2(long double a, long double b) {  // integral of log2(x) over [a, b], a >= 1
  auto F = [](long double x) { return x * log2l(x) - x / logl(2.0L); };
  return F(b) - F(a);
}
static size_t limbs_for_bits(long double bits) {
  size_t l = (size_t)ceill(bits / 32.0L) + 1;
  return (l + 1) & ~(size_t)1;  // even, so a leaf can write whole 64-bit limbs
}
// limbs needed by a node covering terms [first, first + terms)
static void series_strides(size_t first, size_t terms, size_t& sp, size_t& sq, size_t& st) {
  long double a = first < 1 ? 1.0L : (long double)first, b = (long double)(first + terms);
  long double I = 3.0L * ilog2(a, b);
  long double qbits = (long double)terms * log2l((long double)PI_C3) + I;
  sp = limbs_for_bits((long double)terms * log2l(72.0L) + I);
  sq = limbs_for_bits(qbits);
  st = limbs_for_bits(qbits + 64.0L);
}

// ---- leaves: a few terms each, computed directly with 64-bit limbs, one GPU thread per leaf

__device__ __forceinline__ void mul1(uint64_t* x, int& n, uint64_t f) {
  uint64_t carry = 0;
  for (int i = 0; i < n; ++i) {
    uint64_t lo = x[i] * f, hi = __umul64hi(x[i], f);
    lo += carry;
    hi += lo < carry;
    x[i] = lo;
    carry = hi;
  }
  if (carry) x[n++] = carry;
}

// dst[off...] += x[0..n) * f.  Limbs of dst above its length are zero.
__device__ __forceinline__ void addmul1(uint64_t* dst, int& nd, int off, const uint64_t* x, int n, uint64_t f) {
  uint64_t carry = 0;
  for (int i = 0; i < n; ++i) {
    uint64_t lo = x[i] * f, hi = __umul64hi(x[i], f);
    lo += carry;
    hi += lo < carry;
    uint64_t s = dst[off + i] + lo;
    hi += s < lo;
    dst[off + i] = s;
    carry = hi;
  }
  int j = off + n;
  while (carry) {
    uint64_t s = dst[j] + carry;
    carry = s < carry;
    dst[j++] = s;
  }
  if (j > nd) nd = j;
  while (nd > 0 && dst[nd - 1] == 0) --nd;
}

__device__ __forceinline__ void store64(uint32_t* out, size_t stride, const uint64_t* x, int n) {
  for (size_t z = 0; z < stride / 2; ++z) {
    uint64_t v = z < (size_t)n ? x[z] : 0;
    out[2 * z] = (uint32_t)v;
    out[2 * z + 1] = (uint32_t)(v >> 32);
  }
}

// Leaf i covers terms [i*g, (i+1)*g), g even. Terms are taken two at a time:
//   U <- U * q_k q_{k+1} + |P(a, k+1)| * ( q_{k+1} (A + B k) - p_{k+1} (A + B (k+1)) )
// where the bracket is positive because q is far larger than p.
__global__ void k_leaves(uint32_t* P, uint32_t* Q, uint32_t* T, size_t sp, size_t sq, size_t st, size_t g,
                         size_t count) {
  size_t i = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (i >= count) return;
  uint64_t p[LEAF_MAX], q[LEAF_MAX], u[LEAF_MAX];
  for (int z = 0; z < LEAF_MAX; ++z) p[z] = q[z] = u[z] = 0;
  int np = 1, nq = 1, nu = 0;
  p[0] = 1;
  q[0] = 1;
  uint64_t a = i * g;
  for (uint64_t k = a; k < a + g; k += 2) {
    uint64_t k1 = k + 1;
    if (k) {
      mul1(p, np, (6 * k - 5) * (2 * k - 1));
      mul1(p, np, 6 * k - 1);
    }
    uint64_t X[5] = {k1, 0, 0, 0, 0}, Y[5] = {6 * k1 - 5, 0, 0, 0, 0};
    int nx = 1, ny = 1;
    mul1(X, nx, k1);
    mul1(X, nx, k1);
    mul1(X, nx, PI_C3);
    mul1(X, nx, PI_A + PI_B * k);
    mul1(Y, ny, 2 * k1 - 1);
    mul1(Y, ny, 6 * k1 - 1);
    mul1(Y, ny, PI_A + PI_B * k1);
    uint64_t borrow = 0;
    for (int z = 0; z < 5; ++z) {
      uint64_t d = X[z] - Y[z], b1 = X[z] < Y[z];
      uint64_t d2 = d - borrow, b2 = d < borrow;
      X[z] = d2;
      borrow = b1 | b2;
    }
    if (k) {
      uint64_t kk = k * k1;
      mul1(u, nu, kk);
      mul1(u, nu, kk);
      mul1(u, nu, kk);
      mul1(u, nu, PI_C3);
      mul1(u, nu, PI_C3);
      mul1(q, nq, kk);
      mul1(q, nq, kk);
      mul1(q, nq, kk);
      mul1(q, nq, PI_C3);
      mul1(q, nq, PI_C3);
    } else {
      mul1(u, nu, PI_C3);  // q_0 * q_1 = 640320^3 / 24
      mul1(q, nq, PI_C3);
    }
    for (int z = 0; z < 5; ++z)
      if (X[z]) addmul1(u, nu, z, p, np, X[z]);
    mul1(p, np, (6 * k1 - 5) * (2 * k1 - 1));
    mul1(p, np, 6 * k1 - 1);
  }
  store64(P + i * sp, sp, p, np);
  store64(Q + i * sq, sq, q, nq);
  store64(T + i * st, st, u, nu);
}

static uint32_t* limb_alloc(size_t limbs) {
  uint32_t* d;
  CK(cudaMalloc(&d, limbs * sizeof(uint32_t)));
  return d;
}

static Nodes series_leaves(size_t g, size_t count) {
  Nodes n;
  n.count = count;
  n.terms = g;
  series_strides((count - 1) * g, g, n.sp, n.sq, n.st);
  if (g % 2 || n.st > 2 * (size_t)LEAF_MAX - 8) CK(-3);
  n.P = limb_alloc(count * n.sp);
  n.Q = limb_alloc(count * n.sq);
  n.T = limb_alloc(count * n.st);
  k_leaves<<<nblk(count), TPB>>>(n.P, n.Q, n.T, n.sp, n.sq, n.st, g, count);
  return n;
}

// Merge neighbouring nodes pairwise. The children are freed.
static Nodes series_merge(Engine& e, Nodes& kids, bool need_p) {
  Nodes n;
  n.count = kids.count / 2;
  n.terms = kids.terms * 2;
  series_strides((n.count - 1) * n.terms, n.terms, n.sp, n.sq, n.st);
  n.Q = limb_alloc(n.count * n.sq);
  n.T = limb_alloc(n.count * n.st);
  if (need_p) n.P = limb_alloc(n.count * n.sp);
  std::vector<View> in = {
      View{kids.P, 2 * kids.sp, kids.sp}, View{kids.P + kids.sp, 2 * kids.sp, kids.sp},
      View{kids.Q, 2 * kids.sq, kids.sq}, View{kids.Q + kids.sq, 2 * kids.sq, kids.sq},
      View{kids.T, 2 * kids.st, kids.st}, View{kids.T + kids.st, 2 * kids.st, kids.st},
  };
  std::vector<Out> out;
  if (need_p) out.push_back(Out{View{n.P, n.sp, n.sp}, {{0, 1}}});
  out.push_back(Out{View{n.Q, n.sq, n.sq}, {{2, 3}}});
  out.push_back(Out{View{n.T, n.st, n.st}, {{3, 4}, {0, 5}}});
  e.conv(n.count, in, out);
  series_free(kids);
  return n;
}
