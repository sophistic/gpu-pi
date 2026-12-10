// Binary fraction to decimal digits on the GPU, by divide and conquer.
//
// A node is a fraction f in [0, 1) that owes n digits. Its left child is f itself, cut down to
// the precision that n/2 digits need. Its right child is the fractional part of f * 10^(n/2).
// All nodes of a level have the same size and share the same power of ten, so a level is one
// batched multiplication. At the bottom, a node of about a hundred digits is finished by
// repeated multiplication by 10^9, one GPU thread per node.
//
// Every cut rounds down and each node carries 64 spare bits, so a digit can only come out wrong
// if the true value sits within about 2^-60 of a digit boundary.
#pragma once
#include "newton.cuh"

static const double LOG2_10 = 3.3219280948873623, LOG2_5 = 2.3219280948873623;
static const size_t RADIX_LEAF_MIN = 64;  // leaves hold between this many digits and twice as many
static const int RADIX_LEAF_LIMBS = 16;

static size_t radix_limbs(size_t digits) { return (size_t)ceil(((double)digits * LOG2_10 + 64.0) / 32.0); }

// digits per leaf and number of levels: the smallest c * 2^k that covers the digits
static void radix_plan(size_t digits, size_t& c, size_t& k) {
  k = 0;
  while (((digits - 1) >> k) + 1 >= 2 * RADIX_LEAF_MIN) ++k;
  c = ((digits - 1) >> k) + 1;
}

// the same window out of each of m numbers
__global__ void k_window_many(const uint32_t* src, size_t sdist, size_t slen, long long bit0, uint32_t* dst,
                              size_t ddist, size_t dlen, size_t m) {
  size_t idx = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (idx >= m * dlen) return;
  size_t t = idx / dlen, j = idx - t * dlen;
  dst[t * ddist + j] = bits_at(src + t * sdist, slen, bit0 + 32 * (long long)j);
}

__global__ void k_radix_leaf(const uint32_t* F, size_t p, size_t c, uint8_t* out, size_t count) {
  size_t i = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (i >= count) return;
  const uint32_t P10[10] = {1u, 10u, 100u, 1000u, 10000u, 100000u, 1000000u, 10000000u, 100000000u, 1000000000u};
  uint32_t f[RADIX_LEAF_LIMBS];
  for (size_t z = 0; z < p; ++z) f[z] = F[i * p + z];
  uint8_t* o = out + i * c;
  for (size_t done = 0; done < c;) {
    size_t r = c - done < 9 ? c - done : 9;
    uint32_t mult = P10[r];
    uint64_t carry = 0;
    for (size_t z = 0; z < p; ++z) {
      uint64_t t = (uint64_t)f[z] * mult + carry;
      f[z] = (uint32_t)t;
      carry = t >> 32;
    }
    uint32_t v = (uint32_t)carry;  // the next r digits
    for (size_t d = r; d-- > 0;) {
      o[done + d] = (uint8_t)('0' + v % 10);
      v /= 10;
    }
    done += r;
  }
}

// The first `digits` decimals of F / 2^(32 m), as characters in a new GPU buffer of *total >= digits bytes.
static uint8_t* radix_digits(Engine& e, const uint32_t* F, size_t m, size_t digits, size_t* total) {
  size_t c, k;
  radix_plan(digits, c, k);
  *total = c << k;

  // pw[j] = 5^(c 2^j)
  std::vector<uint32_t*> pw(k);
  std::vector<size_t> pwlen(k);
  for (size_t j = 0; j < k; ++j) {
    pwlen[j] = (size_t)ceil((double)(c << j) * LOG2_5 / 32.0) + 1;
    pw[j] = limb_alloc(pwlen[j]);
  }
  if (k) {
    std::vector<uint32_t> h(pwlen[0], 0);
    h[0] = 1;
    for (size_t i = 0; i < c; ++i) {
      uint64_t carry = 0;
      for (auto& x : h) {
        uint64_t t = (uint64_t)x * 5 + carry;
        x = (uint32_t)t;
        carry = t >> 32;
      }
    }
    CK(cudaMemcpy(pw[0], h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    for (size_t j = 1; j < k; ++j)
      e.conv(1, {View{pw[j - 1], pwlen[j - 1], pwlen[j - 1]}}, {Out{View{pw[j], pwlen[j], pwlen[j]}, {{0, 0}}}});
  }

  size_t n = c << k, p = radix_limbs(n);
  uint32_t* cur = limb_alloc(p);
  bn_window(F, m, 32 * ((long long)m - (long long)p), cur, p);
  for (size_t l = 0; l < k; ++l) {
    size_t count = (size_t)1 << l, h = n / 2, q = radix_limbs(h), j = k - l - 1;
    size_t glen = (32 * p - h + 31) / 32;  // limbs of f * 5^h below the decimal point of f * 10^h
    uint32_t *nxt = limb_alloc(2 * count * q), *G = limb_alloc(count * glen);
    e.conv(count, {View{cur, p, p}, View{pw[j], 0, pwlen[j]}}, {Out{View{G, glen, glen}, {{0, 1}}}});
    long long cut = 32 * (long long)(p - q);
    k_window_many<<<nblk(count * q), TPB>>>(cur, p, p, cut, nxt, 2 * q, q, count);
    k_window_many<<<nblk(count * q), TPB>>>(G, glen, glen, cut - (long long)h, nxt + q, 2 * q, q, count);
    cudaFree(G);
    cudaFree(cur);
    cudaFree(pw[j]);
    cur = nxt;
    n = h;
    p = q;
  }
  if (p > (size_t)RADIX_LEAF_LIMBS) CK(-7);
  uint8_t* out;
  CK(cudaMalloc(&out, c << k));
  k_radix_leaf<<<nblk((size_t)1 << k), TPB>>>(cur, p, c, out, (size_t)1 << k);
  cudaFree(cur);
  return out;
}
