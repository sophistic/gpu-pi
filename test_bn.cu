// Tests for the GPU big-number building blocks. Every result is compared with GMP.
#include <gmp.h>

#include <functional>
#include <random>
#include <string>

#include "bn.cuh"

static std::mt19937_64 rng(12345);
static int failures = 0, passes = 0;

typedef std::vector<uint32_t> Limbs;

static Limbs rand_limbs(size_t n) {
  Limbs v(n);
  for (auto& x : v) x = (uint32_t)rng();
  return v;
}
static void to_mpz(mpz_t z, const uint32_t* p, size_t n) { mpz_import(z, n, -1, 4, 0, 0, p); }
static bool same(const uint32_t* got, const mpz_t want, size_t n) {
  mpz_t g;
  mpz_init(g);
  to_mpz(g, got, n);
  bool ok = mpz_cmp(g, want) == 0;
  mpz_clear(g);
  return ok;
}
static uint32_t* upload(const Limbs& v) {
  uint32_t* d;
  CK(cudaMalloc(&d, (v.size() + 1) * 4));
  CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  return d;
}
static Limbs download(const uint32_t* d, size_t n) {
  Limbs v(n);
  CK(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost));
  return v;
}
static uint32_t* dalloc(size_t n) {
  uint32_t* d;
  CK(cudaMalloc(&d, (n + 1) * 4));
  CK(cudaMemset(d, 0xAB, n * 4));  // poison, so untouched output is noticed
  return d;
}
static void check(const std::string& name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
  ok ? ++passes : ++failures;
}

// ---------------------------------------------------------------- normalize

// value of signed pre-limbs, reduced modulo 2^(32 n), computed by GMP in linear time
static void prelimbs_value(mpz_t out, const std::vector<long long>& u) {
  size_t n = u.size();
  Limbs lo(n), hp(n), hn(n);
  for (size_t j = 0; j < n; ++j) {
    lo[j] = (uint32_t)(u[j] & 0xFFFFFFFFll);
    long long h = u[j] >> 32;
    hp[j] = h > 0 ? (uint32_t)h : 0;
    hn[j] = h < 0 ? (uint32_t)(-h) : 0;
  }
  mpz_t a, b;
  mpz_inits(a, b, NULL);
  to_mpz(out, lo.data(), n);
  to_mpz(a, hp.data(), n);
  to_mpz(b, hn.data(), n);
  mpz_sub(a, a, b);
  mpz_mul_2exp(a, a, 32);
  mpz_add(out, out, a);
  mpz_fdiv_r_2exp(out, out, 32 * n);
  mpz_clears(a, b, NULL);
}

static bool run_normalize(Engine& e, const std::vector<long long>& u, size_t m, size_t len) {
  long long* du;
  CK(cudaMalloc(&du, u.size() * 8));
  CK(cudaMemcpy(du, u.data(), u.size() * 8, cudaMemcpyHostToDevice));
  uint32_t* out = dalloc(m * len);
  e.normalize(du, m, len, View{out, len, len});
  Limbs got = download(out, m * len);
  bool ok = true;
  mpz_t want;
  mpz_init(want);
  for (size_t t = 0; t < m && ok; ++t) {
    std::vector<long long> one(u.begin() + t * len, u.begin() + (t + 1) * len);
    prelimbs_value(want, one);
    ok = same(&got[t * len], want, len);
  }
  mpz_clear(want);
  cudaFree(du);
  cudaFree(out);
  return ok;
}

static void test_normalize(Engine& e) {
  for (int robust = 0; robust < 2; ++robust) {
    e.force_robust = robust;
    std::string tag = robust ? " (robust path)" : " (fast path)";
    {
      size_t m = 37, len = 1000;
      std::vector<long long> u(m * len);
      for (auto& x : u) x = (long long)(rng() % (1ull << 39)) - (1ll << 38);
      check("normalize: random signed pre-limbs, batch of 37" + tag, run_normalize(e, u, m, len));
    }
    {
      size_t len = 3000000;
      std::vector<long long> u(len, 0xFFFFFFFFll);
      u[0] = 0x100000000ll;  // a carry that has to ripple through 3 million limbs
      u[len - 1] = 5;
      check("normalize: carry ripples through 3,000,000 limbs" + tag, run_normalize(e, u, 1, len));
    }
    {
      size_t len = 3000000;
      std::vector<long long> u(len, 0);
      u[0] = -1;  // a borrow that has to ripple all the way up
      u[len - 1] = 7;
      check("normalize: borrow ripples through 3,000,000 limbs" + tag, run_normalize(e, u, 1, len));
    }
    {
      size_t m = 5, len = 70000;
      std::vector<long long> u(m * len);
      for (size_t i = 0; i < u.size(); ++i) {
        int r = (int)(rng() % 6);
        u[i] = r == 0 ? 0xFFFFFFFFll : r == 1 ? 0 : r == 2 ? 0x100000000ll : r == 3 ? -1 : r == 4 ? 0xFFFFFFFEll : 1;
      }
      check("normalize: mixed runs of all-ones, zeros, carries and borrows" + tag, run_normalize(e, u, m, len));
    }
  }
  e.force_robust = 0;
}

// ---------------------------------------------------------------- multiply

// out_t = sum over terms of in[a]_t * in[b]_t, for m items; inputs given as host limb arrays
struct HostIn {
  Limbs data;
  size_t dist, len;
};
static bool run_conv(Engine& e, size_t m, const std::vector<HostIn>& hin, const std::vector<Term>& terms, size_t outlen) {
  std::vector<View> in;
  std::vector<uint32_t*> ptrs;
  for (auto& h : hin) {
    uint32_t* d = upload(h.data);
    ptrs.push_back(d);
    in.push_back(View{d, h.dist, h.len});
  }
  uint32_t* out = dalloc(m * outlen);
  e.conv(m, in, {Out{View{out, outlen, outlen}, terms}});
  Limbs got = download(out, m * outlen);
  bool ok = true;
  mpz_t want, a, b;
  mpz_inits(want, a, b, NULL);
  for (size_t t = 0; t < m && ok; ++t) {
    mpz_set_ui(want, 0);
    for (auto& tm : terms) {
      to_mpz(a, &hin[tm.a].data[t * hin[tm.a].dist], hin[tm.a].len);
      to_mpz(b, &hin[tm.b].data[t * hin[tm.b].dist], hin[tm.b].len);
      mpz_addmul(want, a, b);
    }
    mpz_fdiv_r_2exp(want, want, 32 * outlen);
    ok = same(&got[t * outlen], want, outlen);
  }
  mpz_clears(want, a, b, NULL);
  for (auto p : ptrs) cudaFree(p);
  cudaFree(out);
  return ok;
}

static void test_multiply(Engine& e) {
  {
    bool ok = true;
    size_t sizes[][2] = {{1, 1}, {1, 2}, {3, 5}, {8, 8}, {33, 17}, {100, 1}, {257, 300}, {1000, 777}};
    for (auto& s : sizes)
      ok = ok && run_conv(e, 1, {{rand_limbs(s[0]), s[0], s[0]}, {rand_limbs(s[1]), s[1], s[1]}}, {{0, 1}}, s[0] + s[1]);
    check("multiply: single products from 1x1 up to 1000x777 limbs", ok);
  }
  {
    size_t la = 2000000, lb = 1500000;
    check("multiply: 2,000,000 x 1,500,000 limbs (64 and 48 million bits)",
          run_conv(e, 1, {{rand_limbs(la), la, la}, {rand_limbs(lb), lb, lb}}, {{0, 1}}, la + lb));
  }
  {
    size_t m = 3000, la = 40, lb = 37;
    check("multiply: batch of 3000 small products",
          run_conv(e, m, {{rand_limbs(m * la), la, la}, {rand_limbs(m * lb), lb, lb}}, {{0, 1}}, la + lb));
  }
  {
    // children laid out next to each other, the way the series tree stores them
    size_t m = 500, len = 200;
    Limbs kids = rand_limbs(2 * m * len);
    Limbs second(kids.begin() + len, kids.end());
    second.resize(2 * m * len);
    check("multiply: neighbouring pairs out of one array (strided views)",
          run_conv(e, m, {{kids, 2 * len, len}, {second, 2 * len, len}}, {{0, 1}}, 2 * len));
  }
  {
    size_t m = 64, la = 5000, lb = 4000, lc = 3000, ld = 6000;
    check("multiply: sum of two products per item (a*b + c*d)",
          run_conv(e, m,
                   {{rand_limbs(m * la), la, la}, {rand_limbs(m * lb), lb, lb}, {rand_limbs(m * lc), lc, lc},
                    {rand_limbs(m * ld), ld, ld}},
                   {{0, 1}, {2, 3}}, 9001));
  }
  {
    size_t m = 200, la = 900, lb = 350;
    check("multiply: every item times one shared number",
          run_conv(e, m, {{rand_limbs(m * la), la, la}, {rand_limbs(lb), 0, lb}}, {{0, 1}}, la + lb));
  }
  {
    // digits that all sit at the edge of the balanced range: the worst case for FFT rounding
    size_t n = 300000;
    Limbs a(n, 0x80008000u), b(n, 0x7FFF7FFFu);
    check("multiply: worst-case digit pattern still gives the exact product",
          run_conv(e, 1, {{a, n, n}, {b, n, n}}, {{0, 1}}, 2 * n));
  }
  {
    // the digit size rule must leave headroom: on random data the FFT rounding error stays far below 0.25
    float before = e.max_err;
    e.max_err = 0;
    bool ok = true;
    for (size_t n : {30, 400, 6000, 90000, 1300000, 20000000})
      ok = run_conv(e, 1, {{rand_limbs(n), n, n}, {rand_limbs(n), n, n}}, {{0, 1}}, 2 * n) && ok;
    printf("      worst rounding error on random products up to 20,000,000 limbs: %.4f\n", e.max_err);
    check("multiply: rounding error on random data stays below 0.125, half the retry limit", ok && e.max_err < 0.125f);
    if (before > e.max_err) e.max_err = before;
  }
  {
    // products whose limbs are long runs of zeros and ones: carries and borrows travel far
    bool ok = true;
    for (size_t n : {1, 2, 15, 16, 17, 33, 1000, 100003}) {
      Limbs ones(n, 0xFFFFFFFFu), one(n, 0), mixed = rand_limbs(n);
      one[0] = 1;
      ok = run_conv(e, 1, {{ones, n, n}, {ones, n, n}}, {{0, 1}}, 2 * n) && ok;
      ok = run_conv(e, 1, {{ones, n, n}, {one, n, n}}, {{0, 1}}, 2 * n + 3) && ok;
      ok = run_conv(e, 1, {{ones, n, n}, {mixed, n, n}}, {{0, 1}}, 2 * n) && ok;
    }
    check("multiply: all-ones operands, where carries run the whole length", ok);
  }
  {
    e.force_robust = 1;
    size_t m = 50, la = 333, lb = 222;
    bool ok = run_conv(e, m, {{rand_limbs(m * la), la, la}, {rand_limbs(m * lb), lb, lb}}, {{0, 1}}, la + lb) &&
              run_conv(e, 1, {{rand_limbs(70001), 70001, 70001}, {rand_limbs(50000), 50000, 50000}}, {{0, 1}}, 120001);
    e.force_robust = 0;
    check("multiply: same answers with the slow carry path forced", ok);
  }
  {
    // ordinary products must not need the slow carry path
    long before = e.robust_runs;
    size_t m = 3000, la = 40, lb = 37, big = 400000;
    bool ok = run_conv(e, m, {{rand_limbs(m * la), la, la}, {rand_limbs(m * lb), lb, lb}}, {{0, 1}}, la + lb + 6) &&
              run_conv(e, 1, {{rand_limbs(big), big, big}, {rand_limbs(big), big, big}}, {{0, 1}}, 2 * big + 10);
    check("multiply: random products are carried by the fast path alone", ok && e.robust_runs == before);
  }
  {
    size_t m = 10, la = 300, lb = 300;
    check("multiply: output shorter than the product keeps the low limbs",
          run_conv(e, m, {{rand_limbs(m * la), la, la}, {rand_limbs(m * lb), lb, lb}}, {{0, 1}}, 450));
  }
}

// ---------------------------------------------------------------- add / subtract

static void test_addsub(Engine& e) {
  size_t m = 9, la = 5000, lb = 3100, lo = 5001;
  Limbs a = rand_limbs(m * la), b = rand_limbs(m * lb);
  uint32_t *da = upload(a), *db = upload(b), *dsum = dalloc(m * lo), *ddiff = dalloc(m * lo);
  e.add(m, View{da, la, la}, View{db, lb, lb}, View{dsum, lo, lo});
  e.sub(m, View{da, la, la}, View{db, lb, lb}, View{ddiff, lo, lo});
  Limbs s = download(dsum, m * lo), d = download(ddiff, m * lo);
  bool ok_add = true, ok_sub = true;
  mpz_t x, y, w;
  mpz_inits(x, y, w, NULL);
  for (size_t t = 0; t < m; ++t) {
    to_mpz(x, &a[t * la], la);
    to_mpz(y, &b[t * lb], lb);
    mpz_add(w, x, y);
    ok_add = ok_add && same(&s[t * lo], w, lo);
    mpz_sub(w, x, y);
    mpz_fdiv_r_2exp(w, w, 32 * lo);
    ok_sub = ok_sub && same(&d[t * lo], w, lo);
  }
  mpz_clears(x, y, w, NULL);
  check("add: batch of 9, different lengths", ok_add);
  check("subtract: batch of 9, result taken modulo the output size", ok_sub);
  cudaFree(da);
  cudaFree(db);
  cudaFree(dsum);
  cudaFree(ddiff);
}

// transform lengths must be ones cuFFT runs at full speed: 2^a * p^b with one odd prime p and a >= 2
static void test_fast_length() {
  bool ok = true;
  std::vector<size_t> ns;
  for (size_t n = 1; n < 5000; ++n) ns.push_back(n);
  for (int i = 0; i < 2000; ++i) ns.push_back((size_t)(rng() % ((size_t)1 << 31)) + 1);
  for (size_t n : ns) {
    size_t v = fast_length(n), o = v;
    int twos = 0, primes = 0;
    while (o % 2 == 0) o /= 2, ++twos;
    for (size_t p : {3, 5, 7})
      if (o % p == 0) {
        ++primes;
        while (o % p == 0) o /= p;
      }
    bool one = v >= n && o == 1 && twos >= 2 && primes <= 1;
    if (n >= 16) one = one && (double)v <= 1.25 * (double)n;
    if (n >= ((size_t)1 << 20)) one = one && (double)v <= 1.18 * (double)n;
    if (!one && ok) printf("      fast_length(%zu) = %zu\n", n, v);
    ok = ok && one;
  }
  check("transform lengths: fast for cuFFT and never much longer than needed", ok);
}

int main() {
  setvbuf(stdout, NULL, _IOLBF, 0);
  Engine e;
  test_fast_length();
  test_normalize(e);
  test_multiply(e);
  test_addsub(e);
  printf("\n%d passed, %d failed\n", passes, failures);
  return failures ? 1 : 0;
}
