// pi on the GPU: Chudnovsky series by binary splitting, Newton division and square root,
// divide-and-conquer conversion to decimal. Everything after start-up runs on the graphics card.
//
// usage: ./pi <decimal digits> [-check reference.txt] [-out digits.txt] [-profile] [-g leafterms]
#include <cstring>
#include <ctime>
#include <string>

#include "radix.cuh"

// Progress for an outside monitor: if PI_STATUS_FILE is set, a one-line JSON status is written there.
static void live(const char* label, const char* value, const char* detail) {
  const char* path = getenv("PI_STATUS_FILE");
  if (!path) return;
  std::string tmp = std::string(path) + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if (!f) return;
  fprintf(f, "{\"label\":\"%s\",\"value\":\"%s\",\"detail\":\"%s\",\"ts\":%ld}\n", label, value, detail, (long)time(0));
  fclose(f);
  rename(tmp.c_str(), path);
}

// Pick an even leaf size g and a depth so that g * 2^depth covers the terms with little waste.
static void pick_shape(size_t terms, size_t gmin, size_t gmax, size_t& g, size_t& depth) {
  size_t best = 0;
  for (size_t d = 0; d < 40; ++d)
    for (size_t c = gmin; c <= gmax; c += 2) {
      size_t total = c << d;
      if (total >= terms && (!best || total < best)) {
        best = total;
        g = c;
        depth = d;
      }
    }
}

int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  if (argc < 2) {
    printf("usage: %s <decimal digits> [-check reference.txt] [-out digits.txt] [-profile] [-g leafterms]\n", argv[0]);
    return 2;
  }
  size_t digits = (size_t)atof(argv[1]), gfix = 0;
  const char *check = nullptr, *outpath = nullptr;
  int profile = 0;
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "-check") && i + 1 < argc) check = argv[++i];
    else if (!strcmp(argv[i], "-out") && i + 1 < argc) outpath = argv[++i];
    else if (!strcmp(argv[i], "-profile")) profile = 1;
    else if (!strcmp(argv[i], "-g") && i + 1 < argc) gfix = strtoull(argv[++i], 0, 10);
  }

  double t_start = now_s();
  Engine e;
  e.profile = profile;
  CK(cudaDeviceSynchronize());
  double t0 = now_s();

  // 1. the series
  size_t terms = (size_t)ceil((double)digits / 14.181647462725477) + 2, g = 0, depth = 0;
  pick_shape(terms, gfix ? gfix : 16, gfix ? gfix : 34, g, depth);
  printf("%zu digits: %zu terms, as %zu leaves of %zu terms and %zu merge levels\n", digits, terms,
         (size_t)1 << depth, g, depth);
  char msg[160];
  snprintf(msg, sizeof msg, "%zu digits", digits);
  live("pi: summing the series", msg, "");
  Nodes n = series_leaves(g, (size_t)1 << depth);
  for (size_t lvl = 1; n.count > 1; ++lvl) {
    double ta = now_s(), fa = e.t_fft;
    n = series_merge(e, n, n.count > 2);
    if (profile) {
      CK(cudaDeviceSynchronize());
      printf("    level %2zu: %8zu nodes of %10zu limbs, %d-bit digits, transform length %10zu, error %.4f: %.3f s (fft %.3f)\n", lvl,
             n.count, n.sq, e.last_bits, e.last_len, e.last_err, now_s() - ta, e.t_fft - fa);
      snprintf(msg, sizeof msg, "level %zu of %zu", lvl, depth);
      live("pi: series sum", msg, "");
    }
  }
  CK(cudaDeviceSynchronize());
  double t1 = now_s();
  snprintf(msg, sizeof msg, "series done in %.2f s", t1 - t0);
  live("pi: dividing and taking the square root", msg, "");

  // 2. pi = 426880 sqrt(10005) Q / T
  size_t m = (size_t)ceil(((double)digits * LOG2_10 + 64) / 32) + 1;
  uint32_t* F = limb_alloc(m);
  pi_assemble(e, n, m, F);
  series_free(n);
  CK(cudaDeviceSynchronize());
  double t2 = now_s();
  snprintf(msg, sizeof msg, "%.2f s so far", t2 - t_start);
  live("pi: converting to decimal digits", msg, "");

  // 3. decimal digits
  size_t total = 0;
  uint8_t* dig = radix_digits(e, F, m, digits, &total);
  CK(cudaDeviceSynchronize());
  double t3 = now_s();

  // 4. bring them to the CPU side
  std::string s(digits, '?');
  CK(cudaMemcpy(&s[0], dig, digits, cudaMemcpyDeviceToHost));
  double t4 = now_s();

  printf("  start-up (GPU context)       %7.3f s\n", t0 - t_start);
  printf("  series sum                   %7.3f s\n", t1 - t0);
  printf("  division, square root        %7.3f s\n", t2 - t1);
  printf("  conversion to decimal        %7.3f s\n", t3 - t2);
  printf("  copy digits to main memory   %7.3f s\n", t4 - t3);
  printf("  TOTAL                        %7.3f s   (computation alone %.3f s)\n", t4 - t_start, t4 - t0);
  printf("  multiplication batches %ld, redone with smaller digits %ld, slow carry path %ld\n", e.convs, e.retries,
         e.robust_runs);
  printf("  worst FFT rounding error %.4f (a multiplication is redone with smaller digits above 0.25)\n", e.max_err);
  if (profile) {
    printf("  stage time: unpack %.2f  fft %.2f  pointwise %.2f  gather %.2f  carry %.2f\n", e.t_unpack, e.t_fft,
           e.t_point, e.t_gather, e.t_norm);
    printf("  peak GPU memory in use: %.1f GB\n", (double)e.peak_bytes / 1073741824.0);
  }
  printf("  pi = 3.%.50s...\n", s.c_str());
  printf("  last digits: ...%s\n", s.substr(digits > 50 ? digits - 50 : 0).c_str());

  int rc = 0;
  if (check) {
    FILE* f = fopen(check, "rb");
    if (!f) {
      printf("  CHECK: cannot open %s\n", check);
      return 3;
    }
    std::string ref(digits + 2, '\0');
    size_t got = fread(&ref[0], 1, digits + 2, f);
    fclose(f);
    if (got < digits + 2 || ref[0] != '3' || ref[1] != '.') {
      printf("  CHECK: reference file too short or not in the form 3.1415...\n");
      return 3;
    }
    size_t bad = 0;
    while (bad < digits && ref[bad + 2] == s[bad]) ++bad;
    if (bad == digits) {
      printf("  CHECK: all %zu digits match the reference\n", digits);
    } else {
      printf("  CHECK: FAILED, first wrong digit is number %zu (want %.20s, got %.20s)\n", bad + 1, ref.c_str() + bad + 2,
             s.c_str() + bad);
      rc = 1;
    }
  }
  if (outpath) {
    FILE* f = fopen(outpath, "wb");
    if (f) {
      fputs("3.", f);
      fwrite(s.data(), 1, digits, f);
      fclose(f);
      printf("  digits written to %s\n", outpath);
    }
  }
  snprintf(msg, sizeof msg, "%.2f s", t4 - t_start);
  char det[200];
  snprintf(det, sizeof det, "%zu digits%s", digits,
           check ? (rc ? ", DIGITS WRONG" : ", every digit checked against the reference") : "");
  live("pi on the GPU, full run", msg, det);
  return rc;
}
