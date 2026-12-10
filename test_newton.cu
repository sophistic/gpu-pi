// Tests for shifting, reciprocal, inverse square root and the final assembly of pi, against GMP.
#include <gmp.h>

#include <random>
#include <string>

#include "newton.cuh"

static std::mt19937_64 rng(777);
static int failures = 0, passes = 0;
static void check(const std::string& name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
  ok ? ++passes : ++failures;
}
typedef std::vector<uint32_t> Limbs;
static Limbs rand_limbs(size_t n) {
  Limbs v(n);
  for (auto& x : v) x = (uint32_t)rng();
  return v;
}
static uint32_t* upload(const Limbs& v) {
  uint32_t* d;
  CK(cudaMalloc(&d, (v.size() + 1) * 4));
  CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  return d;
}
static uint32_t* dalloc(size_t n) {
  uint32_t* d;
  CK(cudaMalloc(&d, (n + 1) * 4));
  CK(cudaMemset(d, 0xAB, n * 4));
  return d;
}
static void get_mpz(mpz_t z, const uint32_t* d, size_t n) {
  Limbs h(n);
  CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
  mpz_import(z, n, -1, 4, 0, 0, h.data());
}
// |got - want| < 2^64
static bool close_enough(const mpz_t got, const mpz_t want) {
  mpz_t d;
  mpz_init(d);
  mpz_sub(d, got, want);
  bool ok = mpz_sizeinbase(d, 2) <= 64;
  mpz_clear(d);
  return ok;
}

static void test_window() {
  size_t n = 50, out = 60;
  Limbs a = rand_limbs(n);
  uint32_t *da = upload(a), *dd = dalloc(out);
  mpz_t A, want, got;
  mpz_inits(A, want, got, NULL);
  mpz_import(A, n, -1, 4, 0, 0, a.data());
  bool ok = true;
  for (long long bit0 : {-70ll, -32ll, -1ll, 0ll, 1ll, 31ll, 32ll, 33ll, 700ll, 1599ll, 1600ll, 2000ll}) {
    bn_window(da, n, bit0, dd, out);
    if (bit0 >= 0)
      mpz_fdiv_q_2exp(want, A, bit0);
    else
      mpz_mul_2exp(want, A, -bit0);
    mpz_fdiv_r_2exp(want, want, 32 * out);
    get_mpz(got, dd, out);
    ok = ok && mpz_cmp(got, want) == 0;
  }
  check("window: shifts by 12 different bit offsets, both directions", ok);
  mpz_clears(A, want, got, NULL);
  cudaFree(da);
  cudaFree(dd);
}

static void test_mul_small(Engine& e) {
  size_t n = 1000;
  Limbs a = rand_limbs(n);
  uint32_t *da = upload(a), *dd = dalloc(n + 1);
  bn_mul_small(e, da, n, 4270934400u, dd, n + 1);
  mpz_t A, got;
  mpz_inits(A, got, NULL);
  mpz_import(A, n, -1, 4, 0, 0, a.data());
  mpz_mul_ui(A, A, 4270934400ul);
  get_mpz(got, dd, n + 1);
  check("multiply by a one-limb constant", mpz_cmp(A, got) == 0);
  mpz_clears(A, got, NULL);
  cudaFree(da);
  cudaFree(dd);
}

static void test_reciprocal(Engine& e) {
  bool ok = true;
  for (size_t n : {2, 3, 4, 5, 17, 1000, 300001}) {
    Limbs d = rand_limbs(n);
    d[n - 1] |= 0x80000000u;
    uint32_t *dd = upload(d), *dx = dalloc(n + 1);
    bn_reciprocal(e, dd, n, dx);
    mpz_t D, want, got;
    mpz_inits(D, want, got, NULL);
    mpz_import(D, n, -1, 4, 0, 0, d.data());
    mpz_set_ui(want, 1);
    mpz_mul_2exp(want, want, 64 * n);
    mpz_fdiv_q(want, want, D);
    get_mpz(got, dx, n + 1);
    bool one = close_enough(got, want);
    if (!one) printf("      reciprocal of %zu limbs is off\n", n);
    ok = ok && one;
    mpz_clears(D, want, got, NULL);
    cudaFree(dd);
    cudaFree(dx);
  }
  check("reciprocal: 2 to 300,001 limbs, within 2^64 units in the last place", ok);
}

static void test_inv_sqrt(Engine& e) {
  bool ok = true;
  for (size_t m : {2, 3, 7, 64, 5000, 200000}) {
    uint32_t* ds = dalloc(m);
    bn_inv_sqrt(e, 10005, m, ds);
    mpz_t want, got;
    mpz_inits(want, got, NULL);
    mpz_set_ui(want, 1);
    mpz_mul_2exp(want, want, 64 * m);
    mpz_fdiv_q_ui(want, want, 10005);
    mpz_sqrt(want, want);
    get_mpz(got, ds, m);
    bool one = close_enough(got, want);
    if (!one) printf("      inverse square root at %zu limbs is off\n", m);
    ok = ok && one;
    mpz_clears(want, got, NULL);
    cudaFree(ds);
  }
  check("inverse square root of 10005: 2 to 200,000 limbs, within 2^64 units in the last place", ok);
}

static void test_assemble(Engine& e) {
  Nodes root = series_leaves(6, 4096);  // 24,576 terms, good for about 348,000 digits
  while (root.count > 1) root = series_merge(e, root, root.count > 2);
  Limbs hq(root.sq), ht(root.st);
  CK(cudaMemcpy(hq.data(), root.Q, root.sq * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ht.data(), root.T, root.st * 4, cudaMemcpyDeviceToHost));
  mpz_t Q, T, want, got;
  mpz_inits(Q, T, want, got, NULL);
  mpz_import(Q, root.sq, -1, 4, 0, 0, hq.data());
  mpz_import(T, root.st, -1, 4, 0, 0, ht.data());
  bool ok = true;
  for (size_t m : {40, 1000, 30000}) {
    mpf_set_default_prec(32 * (m + 16));
    mpf_t pi, q, t;
    mpf_inits(pi, q, t, NULL);
    mpf_set_ui(pi, 10005);
    mpf_sqrt(pi, pi);
    mpf_mul_ui(pi, pi, 426880);
    mpf_set_z(q, Q);
    mpf_set_z(t, T);
    mpf_mul(pi, pi, q);
    mpf_div(pi, pi, t);
    mpf_sub_ui(pi, pi, 3);
    mpf_mul_2exp(pi, pi, 32 * m);
    mpz_set_f(want, pi);  // floor(frac(pi) * 2^(32 m))
    uint32_t* df = dalloc(m);
    pi_assemble(e, root, m, df);
    get_mpz(got, df, m);
    bool one = close_enough(got, want);
    if (!one) printf("      pi fraction at %zu limbs is off\n", m);
    ok = ok && one;
    mpf_clears(pi, q, t, NULL);
    cudaFree(df);
  }
  check("assembly: fraction of pi from Q and T at 40, 1000 and 30000 limbs", ok);
  mpz_clears(Q, T, want, got, NULL);
  series_free(root);
}

int main() {
  setvbuf(stdout, NULL, _IOLBF, 0);
  Engine e;
  test_window();
  test_mul_small(e);
  test_reciprocal(e);
  test_inv_sqrt(e);
  test_assemble(e);
  printf("\n%d passed, %d failed\n", passes, failures);
  return failures ? 1 : 0;
}
