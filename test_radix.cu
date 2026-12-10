// Tests for the conversion of a binary fraction into decimal digits, against GMP.
#include <gmp.h>

#include <random>
#include <string>

#include "radix.cuh"

static std::mt19937_64 rng(4242);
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

// the first `digits` decimals of f / 2^(32 f.size()), by GMP
static std::string ref_digits(const Limbs& f, size_t digits) {
  mpz_t F, t;
  mpz_inits(F, t, NULL);
  mpz_import(F, f.size(), -1, 4, 0, 0, f.data());
  mpz_ui_pow_ui(t, 10, digits);
  mpz_mul(F, F, t);
  mpz_fdiv_q_2exp(F, F, 32 * f.size());
  char* s = mpz_get_str(NULL, 10, F);
  std::string r(s);
  free(s);
  mpz_clears(F, t, NULL);
  if (r.size() < digits) r = std::string(digits - r.size(), '0') + r;
  return r;
}

static std::string gpu_digits(Engine& e, const Limbs& f, size_t digits) {
  uint32_t* d;
  CK(cudaMalloc(&d, f.size() * 4));
  CK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
  size_t total = 0;
  uint8_t* out = radix_digits(e, d, f.size(), digits, &total);
  std::string r(digits, '?');
  if (out && total >= digits) CK(cudaMemcpy(&r[0], out, digits, cudaMemcpyDeviceToHost));
  if (out) cudaFree(out);
  cudaFree(d);
  return r;
}

static bool same(Engine& e, const Limbs& f, size_t digits) {
  std::string want = ref_digits(f, digits), got = gpu_digits(e, f, digits);
  if (want == got) return true;
  size_t i = 0;
  while (i < digits && want[i] == got[i]) ++i;
  printf("      %zu digits from %zu limbs: first difference at digit %zu, want '%.12s' got '%.12s'\n", digits,
         f.size(), i, want.c_str() + i, got.c_str() + i);
  return false;
}

int main() {
  setvbuf(stdout, NULL, _IOLBF, 0);
  Engine e;
  {
    bool ok = true;
    for (size_t digits : {1, 2, 8, 9, 10, 17, 18, 19, 20, 27, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 1000, 12345})
      ok = same(e, rand_limbs((size_t)(digits * 3.33 / 32) + 3), digits) && ok;
    check("random fractions, 1 to 12,345 digits", ok);
  }
  check("random fraction, 1,000,000 digits", same(e, rand_limbs(103900), 1000000));
  check("random fraction, 20,000,000 digits", same(e, rand_limbs(2076300), 20000000));
  {
    Limbs half(400, 0), zero(400, 0), ones(1000, 0xFFFFFFFFu), third(400, 0x55555555u);
    half[399] = 0x80000000u;
    bool ok = gpu_digits(e, half, 3000) == "5" + std::string(2999, '0');
    ok = (gpu_digits(e, zero, 3000) == std::string(3000, '0')) && ok;
    ok = (gpu_digits(e, ones, 5000) == std::string(5000, '9')) && ok;
    ok = (gpu_digits(e, third, 3000) == std::string(3000, '3')) && ok;
    check("exact cases: 0.5, 0, 0.999..., 0.333...", ok);
  }
  check("fraction much shorter than the digits asked for (expansion ends, zeros follow)",
        same(e, rand_limbs(2), 1000) && same(e, rand_limbs(1), 300));
  check("fraction much longer than the digits asked for", same(e, rand_limbs(5000), 100) && same(e, rand_limbs(70000), 4000));
  printf("\n%d passed, %d failed\n", passes, failures);
  return failures ? 1 : 0;
}
