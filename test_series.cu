// Tests for the Chudnovsky series on the GPU: leaves and tree merges against a plain GMP binary splitting.
#include <gmp.h>

#include <string>

#include "series.cuh"

static int failures = 0, passes = 0;
static void check(const std::string& name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
  ok ? ++passes : ++failures;
}

// textbook binary splitting, signed
static void ref_bs(mpz_t P, mpz_t Q, mpz_t T, unsigned long a, unsigned long b) {
  if (b - a == 1) {
    if (a == 0) {
      mpz_set_ui(P, 1);
      mpz_set_ui(Q, 1);
      mpz_set_ui(T, 13591409ul);
      return;
    }
    mpz_set_ui(P, 6 * a - 5);
    mpz_mul_ui(P, P, 2 * a - 1);
    mpz_mul_ui(P, P, 6 * a - 1);
    mpz_neg(P, P);
    mpz_set_ui(Q, a);
    mpz_mul_ui(Q, Q, a);
    mpz_mul_ui(Q, Q, a);
    mpz_mul_ui(Q, Q, 10939058860032000ul);
    mpz_set_ui(T, 545140134ul);
    mpz_mul_ui(T, T, a);
    mpz_add_ui(T, T, 13591409ul);
    mpz_mul(T, T, P);
    return;
  }
  unsigned long m = (a + b) / 2;
  mpz_t P2, Q2, T2;
  mpz_inits(P2, Q2, T2, NULL);
  ref_bs(P, Q, T, a, m);
  ref_bs(P2, Q2, T2, m, b);
  mpz_mul(T, T, Q2);
  mpz_addmul(T, P, T2);
  mpz_mul(P, P, P2);
  mpz_mul(Q, Q, Q2);
  mpz_clears(P2, Q2, T2, NULL);
}

static bool limbs_equal_abs(const uint32_t* d, size_t stride, const mpz_t want) {
  std::vector<uint32_t> h(stride);
  CK(cudaMemcpy(h.data(), d, stride * 4, cudaMemcpyDeviceToHost));
  mpz_t g;
  mpz_init(g);
  mpz_import(g, stride, -1, 4, 0, 0, h.data());
  bool ok = mpz_cmpabs(g, want) == 0;
  mpz_clear(g);
  return ok;
}

static bool nodes_match(const Nodes& n, bool with_p) {
  mpz_t P, Q, T;
  mpz_inits(P, Q, T, NULL);
  bool ok = true;
  for (size_t i = 0; i < n.count && ok; ++i) {
    ref_bs(P, Q, T, i * n.terms, (i + 1) * n.terms);
    ok = limbs_equal_abs(n.Q + i * n.sq, n.sq, Q) && limbs_equal_abs(n.T + i * n.st, n.st, T);
    if (with_p) ok = ok && limbs_equal_abs(n.P + i * n.sp, n.sp, P);
  }
  mpz_clears(P, Q, T, NULL);
  return ok;
}

int main() {
  setvbuf(stdout, NULL, _IOLBF, 0);
  Engine e;
  for (size_t g : {2, 4, 18, 34}) {
    Nodes leaves = series_leaves(g, 50);
    check("leaves: 50 groups of " + std::to_string(g) + " terms match GMP", nodes_match(leaves, true));
    series_free(leaves);
  }
  {
    Nodes n = series_leaves(18, 64);
    for (int i = 0; i < 3; ++i) n = series_merge(e, n, true);
    check("tree: three merge levels over 64 leaves, all 8 nodes match GMP (P, Q and T)", nodes_match(n, true));
    series_free(n);
  }
  {
    Nodes n = series_leaves(6, 4096);
    while (n.count > 1) n = series_merge(e, n, n.count > 2);
    check("tree: 24,576 terms merged down to the root, Q and T match GMP", nodes_match(n, false));

    // and the root really gives pi: pi = 426880 * sqrt(10005) * Q / T
    std::vector<uint32_t> hq(n.sq), ht(n.st);
    CK(cudaMemcpy(hq.data(), n.Q, n.sq * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ht.data(), n.T, n.st * 4, cudaMemcpyDeviceToHost));
    mpz_t Q, T;
    mpz_inits(Q, T, NULL);
    mpz_import(Q, n.sq, -1, 4, 0, 0, hq.data());
    mpz_import(T, n.st, -1, 4, 0, 0, ht.data());
    mpf_set_default_prec(4000);
    mpf_t pi, q, t;
    mpf_inits(pi, q, t, NULL);
    mpf_set_ui(pi, 10005);
    mpf_sqrt(pi, pi);
    mpf_mul_ui(pi, pi, 426880);
    mpf_set_z(q, Q);
    mpf_set_z(t, T);
    mpf_mul(pi, pi, q);
    if (mpz_sgn(T) != 0) mpf_div(pi, pi, t);
    mp_exp_t ex;
    char* s = mpf_get_str(NULL, &ex, 10, 60, pi);
    check("tree: root gives pi = 3.14159265358979323846264338327950288419716939937510...",
          std::string(s).substr(0, 51) == "314159265358979323846264338327950288419716939937510" && ex == 1);
    free(s);
    series_free(n);
  }
  printf("\n%d passed, %d failed\n", passes, failures);
  return failures ? 1 : 0;
}
