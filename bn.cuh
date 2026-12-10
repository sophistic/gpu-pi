// GPU big-number building blocks: batched multiplication by FFT, carry handling, add, subtract.
//
// Numbers are arrays of 32-bit limbs, least significant first, living in GPU memory.
// A multiplication splits each number into b-bit balanced digits held as doubles,
// convolves them with cuFFT, rounds, and carries the result back into limbs.
//
// The convolution of length L = 2H is done with complex transforms of length H ("right-angle"
// convolution): digit j and digit j+H are packed as one complex number x_j + i x_(j+H) and
// multiplied by w^j with w = exp(i pi / L). That turns the product modulo x^H - i into a plain
// cyclic convolution, and the real and imaginary parts of the result are the low and high half
// of the answer. cuFFT runs these complex transforms about twice as fast per digit as real ones.
#pragma once
#include <cuda_runtime.h>
#include <cufft.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#define CK(x)                                                                \
  do {                                                                       \
    long _e = (long)(x);                                                     \
    if (_e) {                                                                \
      fprintf(stderr, "%s:%d: %s failed (%ld)\n", __FILE__, __LINE__, #x, _e); \
      exit(2);                                                               \
    }                                                                        \
  } while (0)

static const int TPB = 256;
static inline unsigned nblk(size_t n) { return (unsigned)((n + TPB - 1) / TPB); }
static inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// m numbers on the GPU: item t starts at p + t*dist and has len limbs.
// dist == 0 means one number shared by every item.
struct View {
  uint32_t* p;
  size_t dist;
  size_t len;
};
struct Term {
  int a, b;  // indices into the input list
};
struct Out {
  View v;
  std::vector<Term> terms;  // out = sum of in[a] * in[b], modulo 2^(32 len)
};

// ------------------------------------------------------------------ kernels

__device__ __forceinline__ uint32_t raw_word(const uint32_t* p, size_t len, size_t i, int b) {
  size_t bit = i * (size_t)b, limb = bit >> 5;
  if (limb >= len) return 0;
  unsigned sh = (unsigned)(bit & 31);
  uint64_t v = p[limb];
  if (sh + b > 32 && limb + 1 < len) v |= (uint64_t)p[limb + 1] << 32;
  return (uint32_t)((v >> sh) & ((1u << b) - 1));
}

// limbs -> balanced b-bit digits. A digit at or above half the base borrows from the next one;
// the decision ignores the digit's own incoming carry, so every digit is computed independently
// and lands in [-2^(b-1), 2^(b-1)].
__device__ __forceinline__ double digit_at(const uint32_t* p, size_t len, size_t i, int b) {
  uint32_t half = 1u << (b - 1);
  uint32_t r = raw_word(p, len, i, b);
  int d = (int)r - (r >= half ? (int)(1u << b) : 0);
  if (i > 0 && raw_word(p, len, i - 1, b) >= half) d += 1;
  return (double)d;
}

// The weights exp(i pi j / 2H), j < H, come from two small tables: one for the high bits of j
// and one for the low bits, multiplied together.
struct Weights {
  const double *hi, *lo;
  int shift;
};
__device__ __forceinline__ void weight(const Weights& w, size_t j, double& cs, double& sn) {
  const double* a = w.hi + 2 * (j >> w.shift);
  const double* c = w.lo + 2 * (j & (((size_t)1 << w.shift) - 1));
  cs = a[0] * c[0] - a[1] * c[1];
  sn = a[0] * c[1] + a[1] * c[0];
}
// tab[u] = exp(i pi u step / 2H)
__global__ void k_weights(double* tab, size_t n, size_t step, size_t H) {
  size_t u = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (u >= n) return;
  double sn, cs;
  sincospi((double)(u * step) / (double)(2 * H), &sn, &cs);
  tab[2 * u] = cs;
  tab[2 * u + 1] = sn;
}

// item t becomes H complex numbers: (digit j + i digit j+H) * exp(i pi j / 2H)
__global__ void k_unpack(const uint32_t* src, size_t dist, size_t len, double* dst, size_t H, int b, size_t m,
                         Weights w) {
  size_t idx = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (idx >= m * H) return;
  size_t t = idx / H, j = idx - t * H;
  size_t nw = (len * 32 + b - 1) / b + 1;  // digits that can be non-zero
  if (j >= nw) {
    dst[2 * idx] = 0.0;
    dst[2 * idx + 1] = 0.0;
    return;
  }
  const uint32_t* p = src + t * dist;
  double x0 = digit_at(p, len, j, b);
  double x1 = j + H < nw ? digit_at(p, len, j + H, b) : 0.0;
  double sn, cs;
  weight(w, j, cs, sn);
  dst[2 * idx] = x0 * cs - x1 * sn;
  dst[2 * idx + 1] = x0 * sn + x1 * cs;
}

// All the frequency-domain products of one multiplication batch in a single pass: every thread
// loads one complex value from each input spectrum, forms each output as a sum of products, and
// stores it over one of the inputs (the "target"), which is then transformed back in place.
// A shared input has only one spectrum of H entries.
static const int PW_IN = 8, PW_OUT = 4, PW_TERMS = 4;
struct Pointwise {
  int nin, nout;
  long long off[PW_IN];  // where each input spectrum starts, in doubles
  int shared[PW_IN];
  int nterms[PW_OUT], target[PW_OUT];
  int ta[PW_OUT][PW_TERMS], tb[PW_OUT][PW_TERMS];
};
__global__ void k_pointwise(double* base, Pointwise pw, size_t n, size_t H, int any_shared) {
  size_t c = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (c >= n) return;
  size_t cs = any_shared ? c % H : c;
  double xr[PW_IN], xi[PW_IN];
  for (int i = 0; i < pw.nin; ++i) {
    const double* p = base + pw.off[i] + 2 * (pw.shared[i] ? cs : c);
    xr[i] = p[0];
    xi[i] = p[1];
  }
  for (int o = 0; o < pw.nout; ++o) {
    double sr = 0.0, si = 0.0;
    for (int k = 0; k < pw.nterms[o]; ++k) {
      int a = pw.ta[o][k], b = pw.tb[o][k];
      sr += xr[a] * xr[b] - xi[a] * xi[b];
      si += xr[a] * xi[b] + xi[a] * xr[b];
    }
    double* q = base + pw.off[pw.target[o]] + 2 * c;
    q[0] = sr;
    q[1] = si;
  }
}

// The two shapes that carry nearly all the work get their own kernels, with nothing to interpret.
// One product: dst = a * b (dst may be a or b).
__global__ void k_pw_mul(const double* a, const double* b, double* dst, size_t n, size_t H, int a_shared,
                         int b_shared) {
  size_t c = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (c >= n) return;
  size_t ca = a_shared ? c % H : c, cb = b_shared ? c % H : c;
  double ar = a[2 * ca], ai = a[2 * ca + 1], br = b[2 * cb], bi = b[2 * cb + 1];
  dst[2 * c] = ar * br - ai * bi;
  dst[2 * c + 1] = ar * bi + ai * br;
}
// One step of the series tree: P = p0 p1 (optional), Q = q0 q1, T = q1 t0 + p0 t1.
__global__ void k_pw_merge(const double* p0, const double* p1, const double* q0, const double* q1, const double* t0,
                           const double* t1, double* dp, double* dq, double* dt, size_t n, int with_p) {
  size_t c = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (c >= n) return;
  double p0r = p0[2 * c], p0i = p0[2 * c + 1], q0r = q0[2 * c], q0i = q0[2 * c + 1];
  double q1r = q1[2 * c], q1i = q1[2 * c + 1], t0r = t0[2 * c], t0i = t0[2 * c + 1];
  double t1r = t1[2 * c], t1i = t1[2 * c + 1];
  if (with_p) {
    double p1r = p1[2 * c], p1i = p1[2 * c + 1];
    dp[2 * c] = p0r * p1r - p0i * p1i;
    dp[2 * c + 1] = p0r * p1i + p0i * p1r;
  }
  dq[2 * c] = q0r * q1r - q0i * q1i;
  dq[2 * c + 1] = q0r * q1i + q0i * q1r;
  dt[2 * c] = (q1r * t0r - q1i * t0i) + (p0r * t1r - p0i * t1i);
  dt[2 * c + 1] = (q1r * t0i + q1i * t0r) + (p0r * t1i + p0i * t1r);
}

// Round the convolution and collect, for every output limb, the pieces of the coefficients
// that overlap it. Coefficient k sits at bit b*k: its lowest 32 bits (from the limb boundary) go
// to limb q, everything above goes to limb q+1 as one signed 64-bit piece. So a limb only needs
// the coefficients that start in it or in the limb below.
// The result is a signed "pre-limb" per limb; k_norm_* turns pre-limbs into proper limbs.
__global__ void k_gather(const double* z, size_t H, int b, double scale, long long* u, size_t outlen, size_t m,
                         int* errbits, Weights w) {
  __shared__ float serr[TPB];
  size_t idx = (size_t)blockIdx.x * TPB + threadIdx.x;
  float emax = 0.f;
  if (idx < m * outlen) {
    size_t t = idx / outlen, j = idx - t * outlen;
    const double* zs = z + t * 2 * H;
    size_t klo = j >= 1 ? ((j - 1) * 32 + b - 1) / b : 0;
    size_t khi = ((j + 1) * 32 + b - 1) / b;
    if (khi > 2 * H) khi = 2 * H;
    long long acc = 0;
    for (size_t k = klo; k < khi; ++k) {
      // coefficient k: undo the weight, then the real part is coefficient jj and the imaginary part jj+H
      size_t jj = k < H ? k : k - H;
      double sn, cs;
      weight(w, jj, cs, sn);
      double zr = zs[2 * jj], zi = zs[2 * jj + 1];
      double v = (k < H ? zr * cs + zi * sn : zi * cs - zr * sn) * scale;
      double rv = rint(v);
      long long c = (long long)rv;
      size_t bit = k * (size_t)b, q = bit >> 5;
      unsigned r = (unsigned)(bit & 31);
      unsigned long long lo = (unsigned long long)c << r;  // c * 2^r as a 128-bit number: hi, lo
      long long hi = r ? (c >> (64 - r)) : (c >> 63);
      if (q == j) {
        acc += (long long)(lo & 0xFFFFFFFFull);
        emax = fmaxf(emax, (float)fabs(v - rv));
      } else {
        acc += (long long)((lo >> 32) | ((unsigned long long)hi << 32));
      }
    }
    u[idx] = acc;
  }
  serr[threadIdx.x] = emax;
  __syncthreads();
  for (int s = TPB / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) serr[threadIdx.x] = fmaxf(serr[threadIdx.x], serr[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0 && serr[0] > 0.f) atomicMax(errbits, __float_as_int(serr[0]));
}

// pre-limb j with the overflow of pre-limb j-1 folded in: lies in (-2^31, 2^32 + 2^31)
__device__ __forceinline__ long long folded(const long long* u, size_t j) {
  long long v = u[j] & 0xFFFFFFFFll;
  if (j > 0) v += u[j - 1] >> 32;
  return v;
}

// pre-limb j split around zero (low part in [-2^31, 2^31)) with the high part of pre-limb j-1
// folded in. Splitting around zero is what keeps a small negative pre-limb from turning into
// an all-ones limb plus a borrow, which would then chase the next carry up the number.
__device__ __forceinline__ long long centred(const long long* u, size_t j) {
  long long v = (long long)(int32_t)(uint32_t)u[j];
  if (j > 0) {
    long long w = u[j - 1];
    v += (w - (long long)(int32_t)(uint32_t)w) >> 32;
  }
  return v;
}

// Fast carry: every limb looks only at itself and its lower neighbour. That is exact unless a
// borrow arrives at a limb that is exactly zero; in that case the flag is set and the caller
// falls back to the robust path.
__global__ void k_norm_fast(const long long* u, size_t ulen, uint32_t* out, size_t odist, size_t m, int* flag) {
  size_t idx = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (idx >= m * ulen) return;
  size_t t = idx / ulen, j = idx - t * ulen;
  const long long* us = u + t * ulen;
  long long v = centred(us, j);
  long long borrow = (j > 0 && centred(us, j - 1) < 0) ? 1 : 0;
  if (v == 0 && borrow) *flag = 1;
  out[t * odist + j] = (uint32_t)(v - borrow);
}

// Robust carry, step 1: for each segment, what carry comes out for each possible carry in (-1, 0, +1).
__global__ void k_norm_seg_fn(const long long* u, size_t ulen, size_t m, size_t S, size_t nseg, uint8_t* fn) {
  size_t idx = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (idx >= m * nseg) return;
  size_t t = idx / nseg, s = idx - t * nseg;
  const long long* us = u + t * ulen;
  size_t j0 = s * S, j1 = j0 + S < ulen ? j0 + S : ulen;
  long long c0 = -1, c1 = 0, c2 = 1;
  for (size_t j = j0; j < j1; ++j) {
    long long v = folded(us, j);
    c0 = (v + c0) >> 32;
    c1 = (v + c1) >> 32;
    c2 = (v + c2) >> 32;
  }
  fn[idx] = (uint8_t)((c0 + 1) | ((c1 + 1) << 2) | ((c2 + 1) << 4));
}

// Robust carry, step 2: with the carry into each segment known, write the limbs.
__global__ void k_norm_seg_apply(const long long* u, size_t ulen, size_t m, size_t S, size_t nseg, const int8_t* cin,
                                 uint32_t* out, size_t odist) {
  size_t idx = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (idx >= m * nseg) return;
  size_t t = idx / nseg, s = idx - t * nseg;
  const long long* us = u + t * ulen;
  size_t j0 = s * S, j1 = j0 + S < ulen ? j0 + S : ulen;
  long long c = cin[idx];
  for (size_t j = j0; j < j1; ++j) {
    long long v = folded(us, j) + c;
    out[t * odist + j] = (uint32_t)(v & 0xFFFFFFFFll);
    c = v >> 32;
  }
}

__global__ void k_addsub(const uint32_t* a, size_t adist, size_t alen, const uint32_t* b, size_t bdist, size_t blen,
                         long long* u, size_t ulen, size_t m, int sign) {
  size_t idx = (size_t)blockIdx.x * TPB + threadIdx.x;
  if (idx >= m * ulen) return;
  size_t t = idx / ulen, j = idx - t * ulen;
  long long x = j < alen ? (long long)a[t * adist + j] : 0;
  long long y = j < blen ? (long long)b[t * bdist + j] : 0;
  u[idx] = x + sign * y;
}

// ------------------------------------------------------------------ host side

template <class T>
struct DevBuf {
  T* p = nullptr;
  size_t cap = 0;
  T* get(size_t n) {
    if (n > cap) {
      if (p) cudaFree(p);
      CK(cudaMalloc(&p, n * sizeof(T)));
      cap = n;
    }
    return p;
  }
};

// A length >= n that cuFFT transforms at full speed: 2^a * p^b with a >= 2 and at most one odd
// prime p out of 3, 5, 7. Measured on the A100, in real points per second: powers of two run at
// 30-45 G, one odd prime at 22-33 G, two odd primes about 25% below that, three about 40% below.
// So the result is the smallest single-prime length, unless a power of two is within 10% of it
// and the transform is large enough for the difference to show.
static size_t fast_length(size_t n) {
  static std::vector<size_t> odd;
  if (odd.empty()) {
    odd.push_back(1);
    for (size_t p : {3, 5, 7})
      for (size_t v = p; v < ((size_t)1 << 36); v *= p) odd.push_back(v);
  }
  size_t best = 0, pow2 = 4;
  for (size_t o : odd) {
    size_t v = 4 * o;
    while (v < n) v *= 2;
    if (!best || v < best) best = v;
  }
  while (pow2 < n) pow2 *= 2;
  if (pow2 >= ((size_t)1 << 17) && (double)pow2 <= 1.10 * (double)best) return pow2;
  return best;
}

struct Engine {
  int force_robust = 0;
  int profile = 0;  // 1: wait for the GPU after each stage so the stage timers mean something
  size_t budget = (size_t)1 << 27;  // doubles per FFT buffer when batching (measured: 2^26 to 2^27 is best)
  int bit_cap = 22;

  double t_unpack = 0, t_fft = 0, t_point = 0, t_gather = 0, t_norm = 0;
  float max_err = 0;
  long robust_runs = 0, retries = 0, convs = 0;
  int last_bits = 0;     // digit size, complex transform length and rounding error of the latest multiplication
  size_t last_len = 0;
  float last_err = 0;
  size_t peak_bytes = 0;  // most GPU memory seen in use (only tracked when profiling)

  DevBuf<double> buf;
  DevBuf<long long> pre;
  DevBuf<char> work;
  DevBuf<uint8_t> segfn;
  DevBuf<int8_t> segcin;
  int* dflags = nullptr;  // [0] worst rounding error (float bits), [1] carry flag
  std::map<std::pair<size_t, size_t>, cufftHandle> plans;
  std::map<size_t, Weights> weight_tables;

  Engine() {
    CK(cudaMalloc(&dflags, 2 * sizeof(int)));
    CK(cudaMemset(dflags, 0, 2 * sizeof(int)));
  }

  void tick(double& acc, double& t0) {
    if (!profile) return;
    CK(cudaDeviceSynchronize());
    double t = now_s();
    acc += t - t0;
    t0 = t;
  }

  Weights weights(size_t H) {
    auto it = weight_tables.find(H);
    if (it != weight_tables.end()) return it->second;
    int shift = 0;
    while (((size_t)1 << (2 * shift)) < H) ++shift;
    size_t nlo = (size_t)1 << shift, nhi = ((H - 1) >> shift) + 1;
    double* tab;
    CK(cudaMalloc(&tab, 2 * (nlo + nhi) * sizeof(double)));
    k_weights<<<nblk(nhi), TPB>>>(tab, nhi, nlo, H);
    k_weights<<<nblk(nlo), TPB>>>(tab + 2 * nhi, nlo, 1, H);
    Weights w{tab, tab + 2 * nhi, shift};
    weight_tables[H] = w;
    return w;
  }

  // `batch` complex transforms of length H, in place; one plan serves both directions
  cufftHandle plan(size_t H, size_t batch) {
    auto key = std::make_pair(H, batch);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second;
    cufftHandle h;
    CK(cufftCreate(&h));
    CK(cufftSetAutoAllocation(h, 0));
    long long n[1] = {(long long)H};
    size_t ws = 0;
    CK(cufftMakePlanMany64(h, 1, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_Z2Z, (long long)batch, &ws));
    work.get(ws);
    plans[key] = h;
    return h;
  }
  void transform(size_t H, size_t batch, double* x, int direction) {
    cufftHandle h = plan(H, batch);
    CK(cufftSetWorkArea(h, work.p));
    CK(cufftExecZ2Z(h, (cufftDoubleComplex*)x, (cufftDoubleComplex*)x, direction));
  }

  // Turn m*ulen signed pre-limbs (each below 2^62 in size) into limbs, modulo 2^(32 ulen) per item.
  void normalize(const long long* u, size_t m, size_t ulen, View out) {
    if (out.len != ulen) CK(-1);
    int flag = 1;
    if (!force_robust) {
      CK(cudaMemsetAsync(dflags + 1, 0, sizeof(int)));
      k_norm_fast<<<nblk(m * ulen), TPB>>>(u, ulen, out.p, out.dist, m, dflags + 1);
      CK(cudaMemcpy(&flag, dflags + 1, sizeof(int), cudaMemcpyDeviceToHost));
    }
    if (flag) normalize_robust(u, m, ulen, out);
  }
  void normalize_robust(const long long* u, size_t m, size_t ulen, View out) {
    ++robust_runs;
    const size_t S = 4096;
    size_t nseg = (ulen + S - 1) / S, total = m * nseg;
    uint8_t* fn = segfn.get(total);
    int8_t* cin = segcin.get(total);
    k_norm_seg_fn<<<nblk(total), TPB>>>(u, ulen, m, S, nseg, fn);
    std::vector<uint8_t> hfn(total);
    std::vector<int8_t> hcin(total);
    CK(cudaMemcpy(hfn.data(), fn, total, cudaMemcpyDeviceToHost));
    for (size_t t = 0; t < m; ++t) {
      int c = 0;
      for (size_t s = 0; s < nseg; ++s) {
        hcin[t * nseg + s] = (int8_t)c;
        c = ((hfn[t * nseg + s] >> (2 * (c + 1))) & 3) - 1;
      }
    }
    CK(cudaMemcpy(cin, hcin.data(), total, cudaMemcpyHostToDevice));
    k_norm_seg_apply<<<nblk(total), TPB>>>(u, ulen, m, S, nseg, cin, out.p, out.dist);
  }

  void add(size_t m, View a, View b, View out) { addsub(m, a, b, out, 1); }
  void sub(size_t m, View a, View b, View out) { addsub(m, a, b, out, -1); }
  void addsub(size_t m, View a, View b, View out, int sign) {
    long long* u = pre.get(m * out.len);
    k_addsub<<<nblk(m * out.len), TPB>>>(a.p, a.dist, a.len, b.p, b.dist, b.len, u, out.len, m, sign);
    normalize(u, m, out.len, out);
  }

  // largest digit size that keeps FFT rounding comfortably away from 0.5 for a transform of length L
  int bits_for(size_t L) const {
    int b = (int)floor((47.5 - 0.5 * log2((double)L)) / 2.0);
    return b > bit_cap ? bit_cap : b;
  }
  static size_t words_of(size_t limbs, int b) { return (limbs * 32 + b - 1) / b + 1; }
  size_t length_for(const std::vector<View>& in, const std::vector<Out>& out, int b) const {
    size_t need = 2;
    for (auto& o : out)
      for (auto& tm : o.terms) {
        size_t w = words_of(in[tm.a].len, b) + words_of(in[tm.b].len, b);
        if (w > need) need = w;
      }
    return 2 * fast_length((need + 1) / 2);
  }

  // out_k = sum of products of inputs, for m items at once.
  void conv(size_t m, const std::vector<View>& in, const std::vector<Out>& out) {
    ++convs;
    int b = bit_cap;
    size_t L = length_for(in, out, b);
    while (b > bits_for(L)) L = length_for(in, out, --b);
    while (!conv_try(m, in, out, b, L)) {
      ++retries;
      b -= 2;
      if (b < 6) CK(-2);
      L = length_for(in, out, b);
    }
  }

  bool conv_try(size_t m, const std::vector<View>& in, const std::vector<Out>& out, int b, size_t L) {
    size_t H = L / 2;  // complex points per item; an item takes L doubles
    last_bits = b;
    last_len = H;
    size_t ms = budget / L;
    if (ms < 1) ms = 1;
    if (ms > m) ms = m;
    size_t maxout = 0;
    for (auto& o : out) maxout = o.v.len > maxout ? o.v.len : maxout;

    // one buffer per input (a shared input needs only one spectrum); each output is formed in
    // place over one of the per-item inputs
    if (in.size() > (size_t)PW_IN || out.size() > (size_t)PW_OUT) CK(-8);
    Pointwise pw;
    pw.nin = (int)in.size();
    pw.nout = (int)out.size();
    size_t total = 0;
    int any_shared = 0;
    std::vector<int> taken(in.size(), 0), used(in.size(), 0);
    for (auto& o : out)
      for (auto& tm : o.terms) used[tm.a] = used[tm.b] = 1;
    for (size_t i = 0; i < in.size(); ++i) {
      pw.off[i] = (long long)total;
      pw.shared[i] = in[i].dist == 0;
      any_shared |= pw.shared[i];
      total += (in[i].dist == 0 ? 1 : ms) * L;
    }
    for (size_t o = 0; o < out.size(); ++o) {
      if (out[o].terms.size() > (size_t)PW_TERMS) CK(-9);
      pw.nterms[o] = (int)out[o].terms.size();
      for (size_t k = 0; k < out[o].terms.size(); ++k) {
        pw.ta[o][k] = out[o].terms[k].a;
        pw.tb[o][k] = out[o].terms[k].b;
      }
      int tgt = -1;
      for (size_t i = 0; i < in.size() && tgt < 0; ++i)
        if (!pw.shared[i] && !taken[i]) tgt = (int)i;
      if (tgt < 0) CK(-10);  // more outputs than per-item inputs: not needed so far
      taken[tgt] = 1;
      pw.target[o] = tgt;
    }
    double* base = buf.get(total);
    long long* u = pre.get(ms * maxout);

    Weights w = weights(H);
    plan(H, ms);
    if (profile) {
      size_t fr = 0, tot = 0;
      CK(cudaMemGetInfo(&fr, &tot));
      if (tot - fr > peak_bytes) peak_bytes = tot - fr;
    }
    double t0 = now_s();
    if (profile) CK(cudaDeviceSynchronize());
    // which product kernel fits: 1 = one product, 2 = series step with P, 3 = series step without P
    int shape = 0;
    auto one = [&](size_t o) { return out[o].terms.size() == 1; };
    if (out.size() == 1 && one(0)) {
      shape = 1;
    } else if (!any_shared && out.size() >= 2 && out.size() <= 3) {
      size_t qo = out.size() - 2, to = out.size() - 1;
      if (one(qo) && out[to].terms.size() == 2 && (out.size() == 2 || one(0)) &&
          out[to].terms[0].a == out[qo].terms[0].b && (out.size() == 2 || out[to].terms[1].a == out[0].terms[0].a))
        shape = out.size() == 3 ? 2 : 3;
    }
    for (size_t i = 0; i < in.size(); ++i)
      if (in[i].dist == 0 && used[i]) {
        k_unpack<<<nblk(H), TPB>>>(in[i].p, 0, in[i].len, base + pw.off[i], H, b, 1, w);
        tick(t_unpack, t0);
        transform(H, 1, base + pw.off[i], CUFFT_FORWARD);
        tick(t_fft, t0);
      }
    CK(cudaMemsetAsync(dflags, 0, sizeof(int)));
    for (size_t first = 0; first < m; first += ms) {
      size_t cur = m - first < ms ? m - first : ms;
      for (size_t i = 0; i < in.size(); ++i)
        if (in[i].dist != 0 && used[i]) {
          k_unpack<<<nblk(cur * H), TPB>>>(in[i].p + first * in[i].dist, in[i].dist, in[i].len, base + pw.off[i], H,
                                          b, cur, w);
          tick(t_unpack, t0);
          transform(H, ms, base + pw.off[i], CUFFT_FORWARD);
          tick(t_fft, t0);
        }
      auto spec_of = [&](int i) { return base + pw.off[i]; };
      if (shape == 1) {
        const Term& tm = out[0].terms[0];
        k_pw_mul<<<nblk(cur * H), TPB>>>(spec_of(tm.a), spec_of(tm.b), spec_of(pw.target[0]), cur * H, H,
                                         pw.shared[tm.a], pw.shared[tm.b]);
      } else if (shape == 2 || shape == 3) {
        size_t qo = out.size() - 2, to = out.size() - 1;
        const Term &q = out[qo].terms[0], &ta = out[to].terms[0], &tb = out[to].terms[1];
        int p1 = shape == 2 ? out[0].terms[0].b : tb.a;
        k_pw_merge<<<nblk(cur * H), TPB>>>(spec_of(tb.a), spec_of(p1), spec_of(q.a), spec_of(q.b), spec_of(ta.b),
                                           spec_of(tb.b), spec_of(pw.target[0]), spec_of(pw.target[qo]),
                                           spec_of(pw.target[to]), cur * H, shape == 2);
      } else {
        k_pointwise<<<nblk(cur * H), TPB>>>(base, pw, cur * H, H, any_shared);
      }
      tick(t_point, t0);
      for (size_t o = 0; o < out.size(); ++o) {
        double* spec = base + pw.off[pw.target[o]];
        const View& ov = out[o].v;
        transform(H, ms, spec, CUFFT_INVERSE);
        tick(t_fft, t0);
        k_gather<<<nblk(cur * ov.len), TPB>>>(spec, H, b, 1.0 / (double)H, u, ov.len, cur, dflags, w);
        tick(t_gather, t0);
        normalize(u, cur, ov.len, View{ov.p + first * ov.dist, ov.dist, ov.len});
        tick(t_norm, t0);
      }
      int bits = 0;
      CK(cudaMemcpy(&bits, dflags, sizeof(int), cudaMemcpyDeviceToHost));
      float err;
      memcpy(&err, &bits, sizeof(float));
      if (err > max_err) max_err = err;
      if (first == 0 || err > last_err) last_err = err;
      if (err > 0.25f) return false;
    }
    return true;
  }
};
