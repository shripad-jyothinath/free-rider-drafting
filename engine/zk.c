// zk.c: ZAYA1.5-8B single-stream inference engine (CPU, int8 weights, int8 activations).
//
// Weights come from the int8 shards produced by convert.py through w/zmanifest.bin (mmap, no copy).
// Every matmul is a VNNI dot product of int8 weights with per-128-block-scaled int8 activations.
// The 262k tied head is a 4-bit group-64 sketch (w/sketch4g64.bin) whose top-64 candidates are
// rescored exactly with the int8 embedding rows; zhead.py measured 0/1024 argmax changes from full int8.
// KV cache is int8 per (layer, kv head, position) with its own scale, exact softmax and exact P.V.
//
// Build: gcc -O3 -march=native -mavx2 -mavxvnni -mf16c -fopenmp -shared -fPIC zk.c -o libzk.so -lm
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#define D 2048
#define NH 8
#define NKV 2
#define HD 128
#define QD (NH * HD)          // 1024
#define KD (NKV * HD)         // 256
#define QKD (QD + KD)         // 1280 (conv groups: 8 q heads + 2 kv heads)
#define QPROJ (QD + KD + 2 * HD)  // 1536 fused q|k|vc|vd rows
#define NL 40
#define NE 16
#define V 262272
#define RD 64
#define SK_ROW (D / 2 + (D / 64) * 2)     // int4 packed row + fp16 group scales = 1088 B
#define ROW4(K) ((K) / 2 + ((K) / 64) * 2)
#define QKV4_ROWS 1536
#define O4_ROWS 2048
#define GU4_ROWS (NE * 4096)
#define DN4_ROWS (NE * 2048)
#define O4_OFF ((size_t)QKV4_ROWS * ROW4(D))
#define GU4_OFF (O4_OFF + (size_t)O4_ROWS * ROW4(QD))
#define DN4_OFF (GU4_OFF + (size_t)GU4_ROWS * ROW4(D))
#define LB4 (DN4_OFF + (size_t)DN4_ROWS * ROW4(D))
#define KTOPK 64
#define NBLK (D / 128)

static int G_NT = 12;
static int G_STOP = 99;
#ifdef ZK_KV16
typedef int16_t kvt;
#define KVMAX 32767.f
#define KVI 32767
#define KVLOAD(p) _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(p)))
#else
typedef int8_t kvt;
#define KVMAX 127.f
#define KVI 127
#define KVLOAD(p) _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p)))
#endif
static int G_PFD = 4096;
static int G_HEAD16 = 0;

typedef struct {
  char name[96];
  int hq, qf; uint64_t qo, qn; int qnd, qd[4];
  int hs, sf; uint64_t so, sn; int snd, sd[3];
  int hr, rf; uint64_t ro, rn; int rnd, rd[4], rdt;
  float *f32;
} MRec;

typedef struct {
  const int8_t *wqkv, *wo;
  const uint8_t *qkv4, *o4, *gu4, *dn4;
  const float *sqkv, *so;
  const int8_t *gu, *dn;
  const float *gus, *dns;
  float *n1, *n2, *rn, *f1, *f1b, *f2, *f2b, *ro, *rdw, *rdb, *rss, *bb;
  uint16_t *rdw16, *f1_16, *f2_16, *gw0_16, *gw1_16;   // exact bf16 copies (checkpoint is bf16): half the bytes
  float *dw0, *dw1, *dwb, *gw0, *gw1, *gwb, *temp;
  float *hbA, *hsA, *rbA, *rsA, *hbM, *hsM, *rbM, *rsM;
  float qk_prev[QKD], d_prev[QKD], vd_prev[HD], prev_r[256];
  kvt *kq, *vq; float *ks, *vs;                    // [NKV][cap][HD] int8 (or int16 with -DZK_KV16), [NKV][cap] scale
} Layer;

typedef struct {
  int cap, n, nthreads, use4, arena_mode;
  void *fb[64]; size_t fs[64]; char fname[64][64];
  MRec *rec; int nrec;
  Layer L[NL];
  const int8_t *embq; const float *embs;
  float *ib, *isc, *nf;
  const uint8_t *sketch; const uint8_t *e4base; uint8_t *arena; size_t arena_size;
  float X[D], h[D], h2[D], hn[D], ao[D], abuf[D], y[D];
  int8_t xq[D], aq[D]; int16_t xq16[D], aq16[D]; float xs[NBLK], as[NBLK], xs16[NBLK], as16[NBLK]; int32_t s64[D / 64], as64[D / 64];
  float qkv[QPROJ], qk[QKD], dbuf[QKD], cv[QKD], qr[QD], krr[KD];
  float qbuf[QD], kbuf[KD], vbuf[KD], att[QD];
  float rh[256], zr[256], rg[256], lg[17], pr[17], gu[4096];
  int16_t q16[QD]; float qs[NH];
  float *score;                                     // [NH][cap]
  float dbgX[D], dbg[NL][D], prev_r[256]; int dbg_e[NL];
  float *CS, *SN; int cs_cap;
  int *tk_n; float *tk_s; int *tk_i;
  double t_gemv, t_attn, t_head, t_conv, t_router, t_other;
} ZK;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *amalloc(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63) & ~(size_t)63)) { perror("alloc"); exit(1); } memset(p, 0, n); return p; }

static MRec *find_rec(ZK *z, const char *name) {
  for (int i = 0; i < z->nrec; i++) if (!strcmp(z->rec[i].name, name)) return &z->rec[i];
  fprintf(stderr, "zk: tensor not found: %s\n", name); exit(1);
}
static const void *ptr_at(ZK *z, int f, uint64_t off) { return (const char *)z->fb[f] + off; }
static const int8_t *get_q(ZK *z, const char *name) { MRec *r = find_rec(z, name); if (!r->hq) { fprintf(stderr, "zk: no int8 for %s\n", name); exit(1); } return (const int8_t *)ptr_at(z, r->qf, r->qo); }
static const float *get_s(ZK *z, const char *name) { MRec *r = find_rec(z, name); if (!r->hs) { fprintf(stderr, "zk: no scale for %s\n", name); exit(1); } return (const float *)ptr_at(z, r->sf, r->so); }
static float *get_f32(ZK *z, const char *name) {
  MRec *r = find_rec(z, name);
  if (!r->hr) { fprintf(stderr, "zk: no raw for %s\n", name); exit(1); }
  if (r->rdt == 0) return (float *)ptr_at(z, r->rf, r->ro);
  if (!r->f32) {
    size_t n = r->rn / 2; float *p = amalloc(n * 4);
    const uint16_t *b = (const uint16_t *)ptr_at(z, r->rf, r->ro);
    for (size_t i = 0; i < n; i++) { uint32_t u = (uint32_t)b[i] << 16; memcpy(&p[i], &u, 4); }
    r->f32 = p;
  }
  return r->f32;
}

static void load_manifest(ZK *z, const char *dir) {
  char path[1024]; snprintf(path, sizeof path, "%s/zmanifest.bin", dir);
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  char magic[4]; uint32_t ver, nfiles, nrec; int32_t hdr[8];
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "ZMAN", 4) || fread(&ver, 4, 1, f) != 1 ||
      fread(&nfiles, 4, 1, f) != 1 || fread(&nrec, 4, 1, f) != 1 || fread(hdr, 4, 8, f) != 8) {
    fprintf(stderr, "zk: bad manifest\n"); exit(1);
  }
  if (hdr[0] != NL || hdr[1] != NH || hdr[2] != NKV || hdr[3] != HD || hdr[6] != V || hdr[7] != D) {
    fprintf(stderr, "zk: config mismatch\n"); exit(1);
  }
  z->nrec = nrec;
  for (uint32_t i = 0; i < nfiles; i++) {
    if (fread(z->fname[i], 1, 64, f) != 64) exit(1);
    char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, z->fname[i]);
    int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
    struct stat st; fstat(fd, &st); z->fs[i] = st.st_size;
    z->fb[i] = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (z->fb[i] == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
  }
  z->rec = calloc(nrec, sizeof(MRec));
  for (uint32_t i = 0; i < nrec; i++) {
    MRec *r = &z->rec[i];
    if (fread(r->name, 1, 96, f) != 96) exit(1);
    fread(&r->hq, 4, 1, f); fread(&r->qf, 4, 1, f); fread(&r->qo, 8, 1, f); fread(&r->qn, 8, 1, f);
    fread(&r->qnd, 4, 1, f); fread(r->qd, 4, 4, f);
    fread(&r->hs, 4, 1, f); fread(&r->sf, 4, 1, f); fread(&r->so, 8, 1, f); fread(&r->sn, 8, 1, f);
    fread(&r->snd, 4, 1, f); fread(r->sd, 4, 3, f);
    fread(&r->hr, 4, 1, f); fread(&r->rf, 4, 1, f); fread(&r->ro, 8, 1, f); fread(&r->rn, 8, 1, f);
    fread(&r->rnd, 4, 1, f); fread(&r->rdt, 4, 1, f); fread(r->rd, 4, 4, f);
  }
  fclose(f);
}

// ------------------------------------------------------------------ kernels
static inline int hsum256(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

// int8 activation quantization: one scale per 128 values, int32 sum per 64 values (for int4 rows)
static void quant_act(const float *x, int K, int8_t *q, float *xs, int32_t *s64) {
  for (int b = 0; b < K / 128; b++) {
    const float *xb = x + b * 128;
    float m = 0.f;
    for (int i = 0; i < 128; i++) { float a = fabsf(xb[i]); if (a > m) m = a; }
    float s = m / 127.f; if (s < 1e-12f) s = 1e-12f;
    xs[b] = s; float inv = 1.f / s;
    int32_t sum[2] = {0, 0};
    for (int i = 0; i < 128; i++) {
      int v = (int)lrintf(xb[i] * inv);
      if (v > 127) v = 127; else if (v < -127) v = -127;
      q[b * 128 + i] = (int8_t)v; sum[i >> 6] += v;
    }
    s64[2 * b] = sum[0]; s64[2 * b + 1] = sum[1];
  }
}

// y[N] = W[N,K] int8 (row scales ws) . x int8 (block scales xs, block sums s64)
static void gemv8(const int8_t *W, const float *ws, int N, int K, const int8_t *x, const float *xs, const int32_t *s64, float *y) {
  int nb = K / 128;
  #pragma omp parallel for schedule(dynamic, 16) num_threads(G_NT)
  for (int r = 0; r < N; r++) {
    const int8_t *wr = W + (size_t)r * K;
    float total = 0.f;
    for (int b = 0; b < nb; b++) {
      const int8_t *wb = wr + b * 128, *xb = x + b * 128;
      __m256i acc = _mm256_setzero_si256();
      for (int j = 0; j < 128; j += 32) {
        __m256i wv = _mm256_loadu_si256((const __m256i *)(wb + j));
        __m256i wu = _mm256_xor_si256(wv, _mm256_set1_epi8((char)0x80));
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xb + j));
        acc = _mm256_dpbusd_avx_epi32(acc, wu, xv);
      }
      int dot = hsum256(acc) - 128 * (s64[2 * b] + s64[2 * b + 1]);
      total += (float)dot * xs[b];
    }
    y[r] = total * ws[r];
  }
}

// int16 activations: one scale per 128 values (essentialy lossless vs fp32)
static void quant_act16(const float *x, int K, int16_t *q, float *xs) {
  for (int b = 0; b < K / 128; b++) {
    const float *xb = x + b * 128;
    float m = 0.f;
    for (int i = 0; i < 128; i++) { float a = fabsf(xb[i]); if (a > m) m = a; }
    float s = m / 32767.f; if (s < 1e-20f) s = 1e-20f;
    xs[b] = s; float inv = 1.f / s;
    for (int i = 0; i < 128; i++) {
      int v = (int)lrintf(xb[i] * inv);
      if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
      q[b * 128 + i] = (int16_t)v;
    }
  }
}

static void gemv16(const int8_t *W, const float *ws, int N, int K, const int16_t *x, const float *xs, float *y) {
  int nb = K / 128;
  #pragma omp parallel for schedule(dynamic, 16) num_threads(G_NT)
  for (int r = 0; r < N; r++) {
    const int8_t *wr = W + (size_t)r * K;
    __m256 facc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
      const int8_t *wb = wr + b * 128;
      const int16_t *xb = x + b * 128;
      if (G_PFD) {   // software prefetch G_PFD bytes ahead: keeps streaming across 4 KB page boundaries
        const int8_t *pf = wb + G_PFD;
        if (pf + 128 <= W + (size_t)N * K) { _mm_prefetch((const char *)pf, _MM_HINT_T0); _mm_prefetch((const char *)pf + 64, _MM_HINT_T0); }
      }
      __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
      for (int j = 0; j < 128; j += 32) {
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wb + j))), _mm256_loadu_si256((const __m256i *)(xb + j))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wb + j + 16))), _mm256_loadu_si256((const __m256i *)(xb + j + 16))));
      }
      facc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), _mm256_set1_ps(xs[b]), facc);
    }
    __m128 lo = _mm256_castps256_ps128(facc), hi = _mm256_extractf128_ps(facc, 1);
    __m128 s4 = _mm_add_ps(lo, hi); s4 = _mm_hadd_ps(s4, s4); s4 = _mm_hadd_ps(s4, s4);
    y[r] = _mm_cvtss_f32(s4) * ws[r];
  }
}

#define ROW4(K) ((K) / 2 + ((K) / 64) * 2)
// y[N] = int4 group-64 weights (split-half packing) x int16 activations, per-128 activation scales
static void gemv4(const uint8_t *W, int N, int K, const int16_t *x, const float *xs, float *y) {
  int ng = K / 64, stride = ROW4(K);
  const __m256i m4 = _mm256_set1_epi8(15), m8 = _mm256_set1_epi8(8);
  #pragma omp parallel for schedule(dynamic, 16) num_threads(G_NT)
  for (int r = 0; r < N; r++) {
    const uint8_t *row = W + (size_t)r * stride;
    const uint16_t *sc = (const uint16_t *)(row + K / 2);
    float total = 0.f;
    for (int g = 0; g < ng; g++) {
      __m256i b = _mm256_loadu_si256((const __m256i *)(row + g * 32));
      __m256i lo = _mm256_and_si256(b, m4);
      __m256i hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
      lo = _mm256_sub_epi8(_mm256_xor_si256(lo, m8), m8);
      hi = _mm256_sub_epi8(_mm256_xor_si256(hi, m8), m8);
      const int16_t *xg = x + g * 64;
      __m256i a0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo)), _mm256_loadu_si256((const __m256i *)(xg)));
      __m256i a1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1)), _mm256_loadu_si256((const __m256i *)(xg + 16)));
      __m256i a2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi)), _mm256_loadu_si256((const __m256i *)(xg + 32)));
      __m256i a3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1)), _mm256_loadu_si256((const __m256i *)(xg + 48)));
      __m256i acc = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
      total += (float)hsum256(acc) * (xs[g >> 1] * _cvtsh_ss(sc[g]));
    }
    y[r] = total;
  }
}

static float dot8_16(const int8_t *w, float ws, int K, const int16_t *x, const float *xs) {
  float total = 0.f;
  for (int b = 0; b < K / 128; b++) {
    const int8_t *wb = w + b * 128;
    const int16_t *xb = x + b * 128;
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 128; j += 16) {
      __m128i w8 = _mm_loadu_si128((const __m128i *)(wb + j));
      __m256i w16 = _mm256_cvtepi8_epi16(w8);
      __m256i xv = _mm256_loadu_si256((const __m256i *)(xb + j));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, xv));
    }
    total += (float)hsum256(acc) * xs[b];
  }
  return total * ws;
}

// int4 group-64 row (split-half nibble packing) x int16 activations
static float dot4_16(const uint8_t *row, int K, const int16_t *x, const float *xs) {
  const uint16_t *sc = (const uint16_t *)(row + K / 2);
  const __m256i m4 = _mm256_set1_epi8(15), m8 = _mm256_set1_epi8(8), c8 = _mm256_set1_epi8(8);
  float total = 0.f;
  for (int g = 0; g < K / 64; g++) {
    __m256i b = _mm256_loadu_si256((const __m256i *)(row + g * 32));
    __m256i lo = _mm256_and_si256(b, m4);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
    lo = _mm256_sub_epi8(_mm256_xor_si256(lo, m8), c8);   // sign-extended int4
    hi = _mm256_sub_epi8(_mm256_xor_si256(hi, m8), c8);
    __m256i a0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo)),
                                   _mm256_loadu_si256((const __m256i *)(x + g * 64)));
    __m256i a1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1)),
                                   _mm256_loadu_si256((const __m256i *)(x + g * 64 + 16)));
    __m256i a2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi)),
                                   _mm256_loadu_si256((const __m256i *)(x + g * 64 + 32)));
    __m256i a3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1)),
                                   _mm256_loadu_si256((const __m256i *)(x + g * 64 + 48)));
    __m256i acc = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    total += (float)hsum256(acc) * (xs[g >> 1] * _cvtsh_ss(sc[g]));
  }
  return total;
}

static float dot8_row(const int8_t *w, float ws, int K, const int8_t *x, const float *xs, const int32_t *s64) {
  float total = 0.f;
  for (int b = 0; b < K / 128; b++) {
    const int8_t *wb = w + b * 128, *xb = x + b * 128;
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 128; j += 32) {
      __m256i wv = _mm256_loadu_si256((const __m256i *)(wb + j));
      __m256i wu = _mm256_xor_si256(wv, _mm256_set1_epi8((char)0x80));
      __m256i xv = _mm256_loadu_si256((const __m256i *)(xb + j));
      acc = _mm256_dpbusd_avx_epi32(acc, wu, xv);
    }
    int dot = hsum256(acc) - 128 * (s64[2 * b] + s64[2 * b + 1]);
    total += (float)dot * xs[b];
  }
  return total * ws;
}

// one int4 group-64 row (split-half packing: low nibbles = w[0..31], high = w[32..63])
static float dot4_row(const uint8_t *row, int K, const int8_t *x, const float *xs, const int32_t *s64) {
  const uint16_t *sc = (const uint16_t *)(row + K / 2);
  float total = 0.f;
  const __m256i m4 = _mm256_set1_epi8(15), m8 = _mm256_set1_epi8(8), c120 = _mm256_set1_epi8(120);
  for (int g = 0; g < K / 64; g++) {
    __m256i b = _mm256_loadu_si256((const __m256i *)(row + g * 32));
    __m256i lo = _mm256_and_si256(b, m4);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
    lo = _mm256_add_epi8(_mm256_xor_si256(lo, m8), c120);   // w+128 as u8
    hi = _mm256_add_epi8(_mm256_xor_si256(hi, m8), c120);
    __m256i xv0 = _mm256_loadu_si256((const __m256i *)(x + g * 64));
    __m256i xv1 = _mm256_loadu_si256((const __m256i *)(x + g * 64 + 32));
    __m256i acc = _mm256_setzero_si256();
    acc = _mm256_dpbusd_avx_epi32(acc, lo, xv0);
    acc = _mm256_dpbusd_avx_epi32(acc, hi, xv1);
    int dot = hsum256(acc) - 128 * s64[g];
    total += (float)dot * (xs[g >> 1] * _cvtsh_ss(sc[g]));
  }
  return total;
}

static void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
  float ss = 0.f;
  for (int i = 0; i < n; i++) ss += x[i] * x[i];
  float r = 1.f / sqrtf(ss / n + eps);
  for (int i = 0; i < n; i++) y[i] = x[i] * r * w[i];
}

static uint16_t *to_bf16(const float *x, size_t n) {   // exact only if every value is bf16-representable; else NULL
  uint16_t *p = amalloc(n * 2);
  for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); if (u & 0xffff) { free(p); return NULL; } p[i] = (uint16_t)(u >> 16); }
  return p;
}
static inline __m256 bf16x8(const uint16_t *p) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16)); }
static void matvec_bf16(const uint16_t *W, const float *b, int n, int K, const float *x, float *y, int nt) {
  #pragma omp parallel for schedule(static) num_threads(nt)
  for (int r = 0; r < n; r++) {
    const uint16_t *wr = W + (size_t)r * K;
    __m256 acc = _mm256_setzero_ps();
    for (int j = 0; j < K; j += 8) acc = _mm256_fmadd_ps(bf16x8(wr + j), _mm256_loadu_ps(x + j), acc);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float v = _mm_cvtss_f32(s);
    y[r] = b ? v + b[r] : v;
  }
}
static void matvec_f32(const float *W, const float *b, int n, int K, const float *x, float *y, int nt) {
  #pragma omp parallel for schedule(static) num_threads(nt)
  for (int r = 0; r < n; r++) {
    const float *wr = W + (size_t)r * K;
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= K; j += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j), _mm256_loadu_ps(x + j), acc);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float v = _mm_cvtss_f32(s);
    for (; j < K; j++) v += wr[j] * x[j];
    y[r] = b ? v + b[r] : v;
  }
}

static inline float gelu_f(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118f)); }
static inline float silu_f(float x) { return x / (1.f + expf(-x)); }

static void rope_apply(float *t, int pos, const float *CS, const float *SN) {
  float r[RD]; memcpy(r, t, RD * 4);
  const float *c = CS + (size_t)pos * (RD / 2), *s = SN + (size_t)pos * (RD / 2);
  for (int i = 0; i < RD / 2; i++) {
    t[i] = r[i] * c[i] - r[i + RD / 2] * s[i];
    t[i + RD / 2] = r[i + RD / 2] * c[i] + r[i] * s[i];
  }
}

// ------------------------------------------------------------------ init
static void layer_init(ZK *z, int l) {
  Layer *L = &z->L[l];
  char n[256], base[128];
  snprintf(base, sizeof base, "model.layers.%d.", l);
  #define R(name) (snprintf(n, sizeof n, "%s%s", base, name), get_f32(z, n))
  L->n1 = R("input_layernorm.weight"); L->n2 = R("post_attention_layernorm.weight");
  L->rn = R("mlp.gate.router_mlp.norm.weight");
  L->f1 = R("mlp.gate.router_mlp.fc1.weight"); L->f1b = R("mlp.gate.router_mlp.fc1.bias");
  L->f2 = R("mlp.gate.router_mlp.fc2.weight"); L->f2b = R("mlp.gate.router_mlp.fc2.bias");
  L->ro = R("mlp.gate.router_mlp.out_proj.weight");
  L->rdw = R("mlp.gate.down_proj.weight"); L->rdb = R("mlp.gate.down_proj.bias");
  L->rss = l ? R("mlp.gate.router_states_scale") : NULL; L->bb = R("mlp.gate.balancing_biases");
  L->temp = R("self_attn.qk_norm.temp");
  {
    float *dw = R("self_attn.qkv_proj.conv_qk_depthwise.weight");
    float *dwb = R("self_attn.qkv_proj.conv_qk_depthwise.bias");
    float *gw = R("self_attn.qkv_proj.conv_qk_grouped.weight");
    float *gwb = R("self_attn.qkv_proj.conv_qk_grouped.bias");
    L->dw0 = amalloc(QKD * 4); L->dw1 = amalloc(QKD * 4);
    for (int i = 0; i < QKD; i++) { L->dw0[i] = dw[i * 2]; L->dw1[i] = dw[i * 2 + 1]; }
    L->dwb = dwb;
    L->gw0 = amalloc((size_t)QKD * HD * 4); L->gw1 = amalloc((size_t)QKD * HD * 4);
    for (int go = 0; go < QKD; go++) for (int i = 0; i < HD; i++) {
      L->gw0[(size_t)go * HD + i] = gw[((size_t)go * HD + i) * 2];
      L->gw1[(size_t)go * HD + i] = gw[((size_t)go * HD + i) * 2 + 1];
    }
    L->gwb = gwb;
  }
  L->rdw16 = to_bf16(L->rdw, (size_t)256 * D); L->f1_16 = to_bf16(L->f1, 256 * 256); L->f2_16 = to_bf16(L->f2, 256 * 256);
  L->gw0_16 = to_bf16(L->gw0, (size_t)QKD * HD); L->gw1_16 = to_bf16(L->gw1, (size_t)QKD * HD);
  if (!l) fprintf(stderr, "zk: bf16 router/conv copies: %s\n", (L->rdw16 && L->f1_16 && L->f2_16 && L->gw0_16 && L->gw1_16) ? "all exact" : "some kept f32");
  L->hbA = R("post_attention_residual_scale.hidden_states_bias"); L->hsA = R("post_attention_residual_scale.hidden_states_scale");
  L->rbA = R("post_attention_residual_scale.residual_bias"); L->rsA = R("post_attention_residual_scale.residual_scale");
  L->hbM = R("post_mlp_residual_scale.hidden_states_bias"); L->hsM = R("post_mlp_residual_scale.hidden_states_scale");
  L->rbM = R("post_mlp_residual_scale.residual_bias"); L->rsM = R("post_mlp_residual_scale.residual_scale");
  #undef R
  // fuse q,k,vc,vd into one [1536,2048] int8 matrix + row scales
  const char *nm[4] = { "self_attn.qkv_proj.q_proj.weight", "self_attn.qkv_proj.k_proj.weight",
                        "self_attn.qkv_proj.v_proj_current.weight", "self_attn.qkv_proj.v_proj_delayed.weight" };
  int rows[4] = { QD, KD, HD, HD };
  int8_t *fq = amalloc((size_t)QPROJ * D); float *fs = amalloc(QPROJ * 4);
  size_t off = 0, offs = 0;
  for (int i = 0; i < 4; i++) {
    snprintf(n, sizeof n, "%s%s", base, nm[i]);
    const int8_t *q8 = get_q(z, n); const float *s8 = get_s(z, n);
    memcpy(fq + off, q8, (size_t)rows[i] * D); memcpy(fs + offs, s8, (size_t)rows[i] * 4);
    off += (size_t)rows[i] * D; offs += rows[i];
  }
  L->wqkv = fq; L->sqkv = fs;
  snprintf(n, sizeof n, "%s%s", base, "self_attn.o_proj.weight");
  L->wo = get_q(z, n); L->so = get_s(z, n);
  snprintf(n, sizeof n, "%s%s", base, "mlp.experts.gate_up_proj");
  L->gu = get_q(z, n); L->gus = get_s(z, n);
  snprintf(n, sizeof n, "%s%s", base, "mlp.experts.down_proj");
  L->dn = get_q(z, n); L->dns = get_s(z, n);
  for (int i = 0; i < QKD; i++) L->d_prev[i] = L->dwb[i];   // zeng: cached last-token depthwise output is dwb
  L->kq = amalloc((size_t)NKV * z->cap * HD * sizeof(kvt)); L->vq = amalloc((size_t)NKV * z->cap * HD * sizeof(kvt));
  L->ks = amalloc((size_t)NKV * z->cap * 4); L->vs = amalloc((size_t)NKV * z->cap * 4);
}

static int needed(const char *n) {
  return strncmp(n, "diffusion_", 10) != 0;          // diffusion heads are not used by the AR engine
}
static inline size_t a64(size_t x) { return (x + 63) & ~(size_t)63; }
static void build_arena(ZK *z) {
  const uint8_t *oldsk = z->sketch;
  size_t total = 0;
  for (int i = 0; i < z->nrec; i++) {
    MRec *r = &z->rec[i]; if (!needed(r->name)) continue;
    if (r->hq) total += a64(r->qn);
    if (r->hs) total += a64(r->sn);
    if (r->hr) total += a64(r->rn);
  }
  total += a64((size_t)V * SK_ROW);
  // drop the shards' page cache first, then copy shard by shard, dropping each after use,
  // so the arena never competes with 8+ GB of clean source pages for physical memory.
  for (int i = 0; i < 63; i++) if (z->fb[i]) madvise(z->fb[i], z->fs[i], MADV_DONTNEED);
  total = (total + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
  {   // 2 MB-aligned arena so every weight page can be a transparent huge page
    uint8_t *raw = mmap(NULL, total + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) { perror("arena mmap"); exit(1); }
    z->arena = (uint8_t *)(((uintptr_t)raw + (2u << 20) - 1) & ~(uintptr_t)((2u << 20) - 1));
  }
  madvise(z->arena, total, MADV_HUGEPAGE);
  z->arena_size = total; z->fb[63] = z->arena;
  size_t off = 0;
  for (int fi = 0; fi < 63; fi++) {
    int used = 0;
    for (int i = 0; i < z->nrec; i++) {
      MRec *r = &z->rec[i]; if (!needed(r->name)) continue;
      if (r->hq && r->qf == fi) { memcpy(z->arena + off, ptr_at(z, fi, r->qo), r->qn); r->qf = 63; r->qo = off; off += a64(r->qn); used = 1; }
      if (r->hs && r->sf == fi) { memcpy(z->arena + off, ptr_at(z, fi, r->so), r->sn); r->sf = 63; r->so = off; off += a64(r->sn); used = 1; }
      if (r->hr && r->rf == fi) { memcpy(z->arena + off, ptr_at(z, fi, r->ro), r->rn); r->rf = 63; r->ro = off; off += a64(r->rn); used = 1; }
    }
    if (used && z->fb[fi]) { madvise(z->fb[fi], z->fs[fi], MADV_DONTNEED); munmap(z->fb[fi], z->fs[fi]); z->fb[fi] = NULL; }
  }
  memcpy(z->arena + off, oldsk, (size_t)V * SK_ROW);
  z->sketch = z->arena + off; off += a64((size_t)V * SK_ROW);
  {   // fault every arena page back in; any page the kernel swapped during the copy becomes resident again
    volatile uint64_t sink = 0;
    for (size_t p = 0; p < total; p += 4096) sink += *(volatile uint8_t *)(z->arena + p);
    (void)sink;
  }
  madvise((void *)oldsk, (size_t)V * SK_ROW, MADV_DONTNEED);
  munmap((void *)oldsk, (size_t)V * SK_ROW);
  {   // MADV_COLLAPSE (Linux 6.1+): synchronously rebuild the arena out of 2 MB pages, compacting memory as needed, no root needed
    size_t ok = 0, step = 64u << 20; double t0 = now();
    for (size_t o = 0; o < total; o += step) { size_t n = total - o < step ? total - o : step; if (madvise(z->arena + o, n, 25) == 0) ok += n; else if (o == 0 || o == step * 40) fprintf(stderr, "zk: collapse at %zu MB: %s\n", o >> 20, strerror(errno)); }
    fprintf(stderr, "zk: MADV_COLLAPSE ok on %.2f of %.2f GB in %.1fs\n", ok / 1e9, total / 1e9, now() - t0);
  }
  fprintf(stderr, "zk: arena %.2f GB (weights + int4 head sketch), source mappings dropped\n", total / 1e9);
}
ZK *zk_create(const char *dir, int cap, int threads, int use4) {
  if (threads <= 0) threads = omp_get_max_threads();
  G_NT = threads; if (getenv("ZK_PFD")) G_PFD = atoi(getenv("ZK_PFD")); if (getenv("ZK_HEAD16")) G_HEAD16 = 1;
  ZK *z = calloc(1, sizeof(ZK));
  z->cap = cap; z->n = 0; z->nthreads = threads; z->use4 = use4;
  load_manifest(z, dir);
  {   // map the int4 head sketch, then optionally copy everything used into an anonymous arena
    char p[1024]; snprintf(p, sizeof p, "%s/sketch4g64.bin", dir);
    int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
    struct stat st; fstat(fd, &st);
    if ((size_t)st.st_size != (size_t)V * SK_ROW) { fprintf(stderr, "zk: sketch size mismatch\n"); exit(1); }
    z->sketch = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
  }
  if (getenv("ZK_ARENA")) build_arena(z);
  if (use4) {
    char p[1024]; snprintf(p, sizeof p, "%s/e4.bin", dir);
    int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
    struct stat st; fstat(fd, &st);
    if (st.st_size != 64 + (off_t)NL * LB4) { fprintf(stderr, "zk: e4.bin size mismatch\n"); exit(1); }
    z->e4base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
  }
  z->ib = get_f32(z, "model.input_hidden_states_bias"); z->isc = get_f32(z, "model.input_hidden_states_scale");
  z->nf = get_f32(z, "model.norm.weight");
  z->embq = get_q(z, "model.embed_tokens.weight"); z->embs = get_s(z, "model.embed_tokens.weight");
  for (int l = 0; l < NL; l++) {
    layer_init(z, l);
    if (use4) {
      const uint8_t *base = z->e4base + 64 + (size_t)l * LB4;
      z->L[l].qkv4 = base; z->L[l].o4 = base + O4_OFF; z->L[l].gu4 = base + GU4_OFF; z->L[l].dn4 = base + DN4_OFF;
    }
  }
  z->score = amalloc((size_t)NH * cap * 4);
  z->tk_n = amalloc((size_t)threads * 4); z->tk_s = amalloc((size_t)threads * KTOPK * 4); z->tk_i = amalloc((size_t)threads * KTOPK * 4);
  z->CS = amalloc((size_t)cap * (RD / 2) * 4); z->SN = amalloc((size_t)cap * (RD / 2) * 4);
  for (int p2 = 0; p2 < cap; p2++) for (int i = 0; i < RD / 2; i++) {
    float th = powf(5000000.f, -(float)(2 * i) / (float)RD);
    z->CS[(size_t)p2 * (RD / 2) + i] = cosf(p2 * th); z->SN[(size_t)p2 * (RD / 2) + i] = sinf(p2 * th);
  }
  z->cs_cap = cap;
  return z;
}

// int4 sketch row (unsigned nibbles, zero point 8) x int8 activations with VNNI: candidate filter only
static float dot4_8v(const uint8_t *row, const int8_t *x, const float *xs, const int32_t *s64) {
  const uint16_t *sc = (const uint16_t *)(row + D / 2);
  const __m256i m4 = _mm256_set1_epi8(15);
  __m256 facc = _mm256_setzero_ps(); float corr = 0.f;
  for (int g = 0; g < D / 64; g++) {
    __m256i b = _mm256_loadu_si256((const __m256i *)(row + g * 32));
    const __m256i m8 = _mm256_set1_epi8(8);   // nibbles are two's-complement int4: (n ^ 8) = value + 8 in 0..15
    __m256i lo = _mm256_xor_si256(_mm256_and_si256(b, m4), m8), hi = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), m8);
    __m256i acc = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lo, _mm256_loadu_si256((const __m256i *)(x + g * 64)));
    acc = _mm256_dpbusd_avx_epi32(acc, hi, _mm256_loadu_si256((const __m256i *)(x + g * 64 + 32)));
    float f = xs[g >> 1] * _cvtsh_ss(sc[g]);
    facc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(f), facc);
    corr -= 8.f * (float)s64[g] * f;
  }
  __m128 l = _mm256_castps256_ps128(facc), h = _mm256_extractf128_ps(facc, 1);
  __m128 s = _mm_add_ps(l, h); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s) + corr;
}

static int head_argmax(ZK *z) {
  quant_act16(z->hn, D, z->xq16, z->xs16);
  static int8_t hx8[D]; static float hxs8[D / 128]; static int32_t hs64[D / 64];
  quant_act(z->hn, D, hx8, hxs8, hs64);
  int nt = G_NT; double t0 = now();
  int *tkn = z->tk_n; float *ts = z->tk_s; int *ti = z->tk_i;
  #pragma omp parallel num_threads(nt)
  {
    int tid = omp_get_thread_num();
    float *hs = ts + (size_t)tid * KTOPK; int *hi = ti + (size_t)tid * KTOPK; int cnt = 0;
    #pragma omp for schedule(dynamic, 256)
    for (int r = 0; r < V; r++) {
      const uint8_t *row = z->sketch + (size_t)r * SK_ROW;
      if (G_PFD) _mm_prefetch((const char *)row + 4 * SK_ROW, _MM_HINT_T0);
      float v = G_HEAD16 ? dot4_16(row, D, z->xq16, z->xs16) : dot4_8v(row, hx8, hxs8, hs64);
      if (cnt == KTOPK && v <= hs[KTOPK - 1]) continue;
      int p = cnt < KTOPK ? cnt : KTOPK - 1;
      while (p > 0 && hs[p - 1] < v) { hs[p] = hs[p - 1]; hi[p] = hi[p - 1]; p--; }
      hs[p] = v; hi[p] = r; if (cnt < KTOPK) cnt++;
    }
    tkn[tid] = cnt;
  }
  float best[KTOPK]; int bidx[KTOPK]; int nb = 0;
  for (int t = 0; t < nt; t++) {
    for (int k = 0; k < tkn[t]; k++) {
      float v = ts[(size_t)t * KTOPK + k]; int r = ti[(size_t)t * KTOPK + k];
      if (nb == KTOPK && v <= best[KTOPK - 1]) continue;
      int p = nb < KTOPK ? nb : KTOPK - 1;
      while (p > 0 && best[p - 1] < v) { best[p] = best[p - 1]; bidx[p] = bidx[p - 1]; p--; }
      best[p] = v; bidx[p] = r; if (nb < KTOPK) nb++;
    }
  }
  float bs = -1e30f; int bi = 0;
  for (int k = 0; k < nb; k++) {
    int r = bidx[k];
    float v = dot8_16(z->embq + (size_t)r * D, z->embs[r], D, z->xq16, z->xs16);
    if (v > bs) { bs = v; bi = r; }
  }
  z->t_head += now() - t0;
  return bi;
}

// ------------------------------------------------------------------ forward
int zk_step(ZK *z, int tok) {
  if (z->n >= z->cap) return -1;
  double t0 = now(), t1;
  int pos = z->n;
  const float eps = 1e-5f;
  memset(z->prev_r, 0, sizeof z->prev_r);
  {
    const int8_t *er = z->embq + (size_t)tok * D; float es = z->embs[tok];
    for (int i = 0; i < D; i++) z->X[i] = (er[i] * es + z->ib[i]) * z->isc[i];
    memcpy(z->dbgX, z->X, D * 4);
  }
  for (int l = 0; l < NL; l++) {
    Layer *L = &z->L[l];
    rmsnorm(z->X, L->n1, z->h, D, eps);
    quant_act16(z->h, D, z->xq16, z->xs16);
    t1 = now();
    if (z->use4) gemv4(L->qkv4, QPROJ, D, z->xq16, z->xs16, z->qkv); else gemv16(L->wqkv, L->sqkv, QPROJ, D, z->xq16, z->xs16, z->qkv);
    z->t_gemv += now() - t1;
    float *qp = z->qkv, *kp = z->qkv + QD, *vc = z->qkv + QD + KD, *vd = z->qkv + QD + KD + HD;
    memcpy(z->qk, qp, QD * 4); memcpy(z->qk + QD, kp, KD * 4);
    for (int i = 0; i < QKD; i++) z->dbuf[i] = L->dw0[i] * L->qk_prev[i] + L->dw1[i] * z->qk[i] + L->dwb[i];
    t1 = now();
    #pragma omp parallel for schedule(static) num_threads(G_NT)
    for (int go = 0; go < QKD; go++) {
      const float *w0 = L->gw0 + (size_t)go * HD, *w1 = L->gw1 + (size_t)go * HD;
      const float *a0 = L->d_prev + (go >> 7) * HD, *a1 = z->dbuf + (go >> 7) * HD;
      __m256 acc = _mm256_setzero_ps();
      if (L->gw0_16) {
        const uint16_t *v0 = L->gw0_16 + (size_t)go * HD, *v1 = L->gw1_16 + (size_t)go * HD;
        for (int i = 0; i < HD; i += 8) {
          acc = _mm256_fmadd_ps(bf16x8(v0 + i), _mm256_loadu_ps(a0 + i), acc);
          acc = _mm256_fmadd_ps(bf16x8(v1 + i), _mm256_loadu_ps(a1 + i), acc);
        }
      } else
      for (int i = 0; i < HD; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), _mm256_loadu_ps(a0 + i), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), _mm256_loadu_ps(a1 + i), acc);
      }
      __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
      __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
      z->cv[go] = _mm_cvtss_f32(s) + L->gwb[go];
    }
    z->t_conv += now() - t1;
    for (int h = 0; h < NH; h++) for (int i = 0; i < HD; i++) z->qr[h * HD + i] = (qp[h * HD + i] + kp[(h >> 2) * HD + i]) * 0.5f;
    for (int kv = 0; kv < NKV; kv++) for (int i = 0; i < HD; i++)
      z->krr[kv * HD + i] = 0.25f * (z->qr[(kv * 4) * HD + i] + z->qr[(kv * 4 + 1) * HD + i] + z->qr[(kv * 4 + 2) * HD + i] + z->qr[(kv * 4 + 3) * HD + i]);
    for (int h = 0; h < NH; h++) for (int i = 0; i < HD; i++) z->qbuf[h * HD + i] = z->cv[h * HD + i] + z->qr[h * HD + i];
    for (int kv = 0; kv < NKV; kv++) for (int i = 0; i < HD; i++) z->kbuf[kv * HD + i] = z->cv[(NH + kv) * HD + i] + z->krr[kv * HD + i];
    for (int h = 0; h < NH; h++) {
      float *q = z->qbuf + h * HD; float ss = 0.f;
      for (int i = 0; i < HD; i++) ss += q[i] * q[i];
      float r = sqrtf((float)HD) / fmaxf(sqrtf(ss), 1.2e-7f);
      for (int i = 0; i < HD; i++) q[i] *= r;
      rope_apply(q, pos, z->CS, z->SN);
    }
    for (int kv = 0; kv < NKV; kv++) {
      float *k = z->kbuf + kv * HD; float ss = 0.f;
      for (int i = 0; i < HD; i++) ss += k[i] * k[i];
      float r = sqrtf((float)HD) / fmaxf(sqrtf(ss), 1.2e-7f) * L->temp[kv];
      for (int i = 0; i < HD; i++) k[i] *= r;
      rope_apply(k, pos, z->CS, z->SN);
    }
    memcpy(z->vbuf, vc, HD * 4); memcpy(z->vbuf + HD, L->vd_prev, HD * 4);
    for (int kv = 0; kv < NKV; kv++) {
      float *k = z->kbuf + kv * HD, *vv = z->vbuf + kv * HD;
      float km = 0.f, vm = 0.f;
      for (int i = 0; i < HD; i++) { km = fmaxf(km, fabsf(k[i])); vm = fmaxf(vm, fabsf(vv[i])); }
      float ks = km / KVMAX; if (ks < 1e-20f) ks = 1e-20f;
      float vs = vm / KVMAX; if (vs < 1e-20f) vs = 1e-20f;
      kvt *kd = L->kq + ((size_t)kv * z->cap + pos) * HD;
      kvt *vdp = L->vq + ((size_t)kv * z->cap + pos) * HD;
      for (int i = 0; i < HD; i++) {
        int a = (int)lrintf(k[i] / ks), b = (int)lrintf(vv[i] / vs);
        kd[i] = (kvt)(a > KVI ? KVI : a < -KVI ? -KVI : a);
        vdp[i] = (kvt)(b > KVI ? KVI : b < -KVI ? -KVI : b);
      }
      L->ks[kv * z->cap + pos] = ks; L->vs[kv * z->cap + pos] = vs;
    }
    t1 = now();
    #pragma omp parallel for schedule(static) num_threads(NH)
    for (int h = 0; h < NH; h++) {
      int kv = h >> 2;
      const kvt *kq = L->kq + (size_t)kv * z->cap * HD;
      const float *ks = L->ks + kv * z->cap;
      const float *q = z->qbuf + h * HD;
      float *sc = z->score + (size_t)h * z->cap;
      const float qscale = 1.f / 11.3137085f;
      for (int p = 0; p <= pos; p++) {
        const kvt *kp2 = kq + (size_t)p * HD;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < HD; i += 8) {
          __m256i k32 = KVLOAD(kp2 + i);
          acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_cvtepi32_ps(k32), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
        __m128 s2 = _mm_add_ps(lo, hi); s2 = _mm_hadd_ps(s2, s2); s2 = _mm_hadd_ps(s2, s2);
        sc[p] = _mm_cvtss_f32(s2) * qscale * ks[p];
      }
      float mx = -1e30f;
      for (int p = 0; p <= pos; p++) mx = fmaxf(mx, sc[p]);
      float sm = 0.f;
      for (int p = 0; p <= pos; p++) { sc[p] = expf(sc[p] - mx); sm += sc[p]; }
      float inv = 1.f / sm;
      for (int p = 0; p <= pos; p++) sc[p] *= inv;
      const kvt *vq = L->vq + (size_t)kv * z->cap * HD;
      const float *vs = L->vs + kv * z->cap;
      float *out = z->att + h * HD;
      memset(out, 0, HD * 4);
      for (int p = 0; p <= pos; p++) {
        float w = sc[p] * vs[p];
        const kvt *vp = vq + (size_t)p * HD;
        __m256 wv = _mm256_set1_ps(w);
        for (int i = 0; i < HD; i += 8) {
          __m256i v32 = KVLOAD(vp + i);
          __m256 o = _mm256_loadu_ps(out + i);
          o = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v32), wv, o);
          _mm256_storeu_ps(out + i, o);
        }
      }
    }
    z->t_attn += now() - t1;
    quant_act16(z->att, QD, z->aq16, z->as16);
    t1 = now();
    if (z->use4) gemv4(L->o4, D, QD, z->aq16, z->as16, z->ao); else gemv16(L->wo, L->so, D, QD, z->aq16, z->as16, z->ao);
    z->t_gemv += now() - t1;
    for (int i = 0; i < D; i++) z->X[i] = (z->ao[i] + L->hbA[i]) * L->hsA[i] + (z->X[i] + L->rbA[i]) * L->rsA[i];
    rmsnorm(z->X, L->n2, z->h2, D, eps);
    quant_act16(z->h2, D, z->xq16, z->xs16);
    t1 = now();
    if (L->rdw16) matvec_bf16(L->rdw16, L->rdb, 256, D, z->h2, z->rh, G_NT); else matvec_f32(L->rdw, L->rdb, 256, D, z->h2, z->rh, G_NT);
    if (l) for (int i = 0; i < 256; i++) z->rh[i] += z->prev_r[i] * L->rss[i];
    memcpy(z->prev_r, z->rh, 256 * 4);
    rmsnorm(z->rh, L->rn, z->zr, 256, eps);
    if (L->f1_16) matvec_bf16(L->f1_16, L->f1b, 256, 256, z->zr, z->rg, G_NT); else matvec_f32(L->f1, L->f1b, 256, 256, z->zr, z->rg, G_NT);
    for (int i = 0; i < 256; i++) z->rg[i] = gelu_f(z->rg[i]);
    if (L->f2_16) matvec_bf16(L->f2_16, L->f2b, 256, 256, z->rg, z->zr, G_NT); else matvec_f32(L->f2, L->f2b, 256, 256, z->rg, z->zr, G_NT);
    for (int i = 0; i < 256; i++) z->zr[i] = gelu_f(z->zr[i]);
    matvec_f32(L->ro, NULL, 17, 256, z->zr, z->lg, 4);
    z->t_router += now() - t1;
    float mx = -1e30f;
    for (int i = 0; i < 17; i++) mx = fmaxf(mx, z->lg[i]);
    float sm = 0.f;
    for (int i = 0; i < 17; i++) { z->pr[i] = expf(z->lg[i] - mx); sm += z->pr[i]; }
    for (int i = 0; i < 17; i++) z->pr[i] /= sm;
    int e = 0; float bv = -1e30f;
    for (int i = 0; i < 17; i++) { float v = z->pr[i] + L->bb[i]; if (v > bv) { bv = v; e = i; } }
    z->dbg_e[l] = e;
    memset(z->y, 0, D * 4);
    if (e < NE) {
      t1 = now();
      if (z->use4) gemv4(L->gu4 + (size_t)e * 4096 * ROW4(D), 4096, D, z->xq16, z->xs16, z->gu);
      else gemv16(L->gu + (size_t)e * 4096 * D, L->gus + (size_t)e * 4096, 4096, D, z->xq16, z->xs16, z->gu);
      z->t_gemv += now() - t1;
      for (int i = 0; i < D; i++) z->abuf[i] = silu_f(z->gu[i]) * z->gu[D + i];
      quant_act16(z->abuf, D, z->aq16, z->as16);
      t1 = now();
      if (z->use4) gemv4(L->dn4 + (size_t)e * D * ROW4(D), D, D, z->aq16, z->as16, z->y);
      else gemv16(L->dn + (size_t)e * D * D, L->dns + (size_t)e * D, D, D, z->aq16, z->as16, z->y);
      z->t_gemv += now() - t1;
      for (int i = 0; i < D; i++) z->y[i] *= z->pr[e];
    }
    for (int i = 0; i < D; i++) z->X[i] = (z->y[i] + L->hbM[i]) * L->hsM[i] + (z->X[i] + L->rbM[i]) * L->rsM[i];
    memcpy(L->qk_prev, z->qk, QKD * 4);
    memcpy(L->d_prev, z->dbuf, QKD * 4);
    memcpy(L->vd_prev, vd, HD * 4);
    memcpy(z->dbg[l], z->X, D * 4);
    if (l >= G_STOP) break;
  }
  rmsnorm(z->X, z->nf, z->hn, D, eps);
  z->n++;
  int out = head_argmax(z);
  z->t_other += now() - t0;
  return out;
}

// ------------------------------------------------------------------ api
void zk_set_stop(int n) { G_STOP = n; }
void zk_reset(ZK *z) {
  z->n = 0;
  for (int l = 0; l < NL; l++) {
    Layer *L = &z->L[l];
    memset(L->qk_prev, 0, sizeof L->qk_prev);
    for (int i = 0; i < QKD; i++) L->d_prev[i] = L->dwb[i];
    memset(L->vd_prev, 0, sizeof L->vd_prev); memset(L->prev_r, 0, sizeof L->prev_r);
  }
  z->t_gemv = z->t_attn = z->t_head = z->t_conv = z->t_router = z->t_other = 0;
}
int zk_n(ZK *z) { return z->n; }
void zk_hidden(ZK *z, float *out) { memcpy(out, z->hn, D * 4); }
void zk_dbgX(ZK *z, float *out) { memcpy(out, z->dbgX, D * 4); }
void zk_dbg(ZK *z, int l, float *out) { memcpy(out, z->dbg[l], D * 4); }
void zk_dbg_e(ZK *z, int *out) { memcpy(out, z->dbg_e, NL * 4); }
void zk_meminfo(void) {
  FILE *f = fopen("/proc/self/status", "r"); char line[256];
  while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmRSS", 5) || !strncmp(line, "VmSwap", 6)) fputs(line, stderr);
  if (f) fclose(f);
  f = fopen("/proc/self/smaps_rollup", "r");
  while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "AnonHugePages", 13)) fputs(line, stderr);
  if (f) fclose(f);
}
void zk_kv(ZK *z, int l, int p, int kv, float *k, float *v) {
  Layer *L = &z->L[l];
  for (int i = 0; i < HD; i++) {
    k[i] = (float)L->kq[((size_t)kv * z->cap + p) * HD + i] * L->ks[kv * z->cap + p];
    v[i] = (float)L->vq[((size_t)kv * z->cap + p) * HD + i] * L->vs[kv * z->cap + p];
  }
}
void zk_scratch(ZK *z, int which, float *out) {
  switch (which) {
    case 0: memcpy(out, z->X, D * 4); break;
    case 1: memcpy(out, z->h, D * 4); break;
    case 2: memcpy(out, z->qkv, QPROJ * 4); break;
    case 3: memcpy(out, z->cv, QKD * 4); break;
    case 4: memcpy(out, z->qbuf, QD * 4); break;
    case 5: memcpy(out, z->kbuf, KD * 4); break;
    case 6: memcpy(out, z->att, QD * 4); break;
    case 7: memcpy(out, z->ao, D * 4); break;
    case 8: memcpy(out, z->rh, 256 * 4); break;
    case 9: memcpy(out, z->pr, 17 * 4); break;
    case 10: memcpy(out, z->y, D * 4); break;
    case 11: memcpy(out, z->gu, 4096 * 4); break;
    case 12: memcpy(out, z->dbuf, QKD * 4); break;
    case 13: memcpy(out, z->h2, D * 4); break;
    case 14: memcpy(out, z->q16, QD * 2); break;
    case 15: memcpy(out, z->abuf, D * 4); break;
    case 16: for (int i = 0; i < 128; i++) out[i] = z->L[0].gw0[i]; break;
    case 17: memcpy(out, z->L[0].d_prev, QKD * 4); break;
    case 18: for (int i = 0; i < 128; i++) out[i] = z->L[0].gw1[i]; break;
    case 19: for (int i = 0; i < 128; i++) out[i] = z->L[0].gwb[i]; break;
    case 20: memcpy(out, z->qk, QKD * 4); break;
    case 21: memcpy(out, z->L[0].dw0, QKD * 4); break;
    case 22: memcpy(out, z->L[0].dw1, QKD * 4); break;
    case 23: memcpy(out, z->L[0].dwb, QKD * 4); break;
    case 24: memcpy(out, z->L[0].qk_prev, QKD * 4); break;
    case 25: for (int i = 0; i < 128; i++) out[i] = z->L[0].gw0[640 * HD + i]; break;
    case 26: for (int i = 0; i < 128; i++) out[i] = z->L[0].gw1[640 * HD + i]; break;
  }
}
void zk_timers(ZK *z, double *out) {
  out[0] = z->t_gemv; out[1] = z->t_attn; out[2] = z->t_head; out[3] = z->t_conv;
  out[4] = z->t_router; out[5] = z->t_other;
}
// mmap vs anonymous THP throughput on the real layer-0 expert weights (134 MB)
void zk_bench2(ZK *z) {
  int reps = 10;
  const int8_t *W = z->L[0].gu; const float *ws = z->L[0].gus;
  size_t bytes = (size_t)NE * 4096 * D;
  int8_t *A = amalloc(bytes); memcpy(A, W, bytes);
  madvise(A, bytes, MADV_HUGEPAGE);
  float *y = amalloc(4096 * 4);
  int16_t *x = amalloc(D * 2); float xs[16];
  float xx[D]; for (int i = 0; i < D; i++) xx[i] = sinf(i * 0.01f);
  quant_act16(xx, D, x, xs);
  for (int e = 0; e < NE; e++) gemv16(A + (size_t)e * 4096 * D, ws + (size_t)e * 4096, 4096, D, x, xs, y);
  double t0 = now();
  for (int r = 0; r < reps; r++) for (int e = 0; e < NE; e++)
    gemv16(W + (size_t)e * 4096 * D, ws + (size_t)e * 4096, 4096, D, x, xs, y);
  double dt = now() - t0;
  printf("mmap file weights: %.1f GB/s\n", (double)bytes * reps / dt / 1e9);
  t0 = now();
  for (int r = 0; r < reps; r++) for (int e = 0; e < NE; e++)
    gemv16(A + (size_t)e * 4096 * D, ws + (size_t)e * 4096, 4096, D, x, xs, y);
  dt = now() - t0;
  printf("anon THP weights:  %.1f GB/s\n", (double)bytes * reps / dt / 1e9);
}
// synthetic kernel throughput (warm RAM, no mmap)
void zk_bench(int reps) {
  int N = 4096, K = 2048;
  int8_t *W = amalloc((size_t)N * K); float *ws = amalloc(N * 4); int8_t *x = amalloc(K);
  float *y = amalloc(N * 4); float *xs = amalloc(16 * 4); int32_t *s64 = amalloc(32 * 4);
  for (int i = 0; i < (size_t)N * K; i++) W[i] = (int8_t)(i * 7);
  for (int r = 0; r < N; r++) ws[r] = 0.001f;
  float xx[2048]; for (int i = 0; i < K; i++) xx[i] = sinf(i * 0.01f);
  quant_act(xx, K, x, xs, s64);
  double t0 = now();
  for (int r = 0; r < reps; r++) gemv8(W, ws, N, K, x, xs, s64, y);
  double dt = now() - t0;
  printf("gemv8 %dx%d: %.2f ms/pass, %.1f GB/s, %.0f GMAC/s\n", N, K, dt / reps * 1e3,
         (double)N * K * reps / dt / 1e9, (double)N * K * reps / dt / 1e9);
  int16_t *x16 = amalloc(K * 2); float xs16[16]; quant_act16(xx, K, x16, xs16);
  t0 = now();
  for (int r = 0; r < reps; r++) gemv16(W, ws, N, K, x16, xs16, y);
  dt = now() - t0;
  printf("gemv16 %dx%d: %.2f ms/pass, %.1f GB/s, %.0f GMAC/s\n", N, K, dt / reps * 1e3,
         (double)N * K * reps / dt / 1e9, (double)N * K * reps / dt / 1e9);
  uint8_t *W4 = amalloc((size_t)N * ROW4(K)); float *y4 = amalloc(N * 4);
  for (size_t i = 0; i < (size_t)N * ROW4(K); i++) W4[i] = (uint8_t)(i * 11);
  t0 = now();
  for (int r = 0; r < reps; r++) gemv4(W4, N, K, x16, xs16, y4);
  dt = now() - t0;
  printf("gemv4  %dx%d: %.2f ms/pass, %.1f GB/s, %.0f GMAC/s\n", N, K, dt / reps * 1e3,
         (double)N * ROW4(K) * reps / dt / 1e9, (double)N * K * reps / dt / 1e9);
  int R = 32768; uint8_t *S = amalloc((size_t)R * SK_ROW);
  for (size_t i = 0; i < (size_t)R * SK_ROW; i++) S[i] = (uint8_t)(i * 13);
  volatile float sink = 0;
  t0 = now();
  for (int r = 0; r < reps; r++)
    #pragma omp parallel for schedule(static) num_threads(G_NT) reduction(+:sink)
    for (int q = 0; q < R; q++) sink += dot4_row(S + (size_t)q * SK_ROW, D, x, xs, s64);
  dt = now() - t0;
  printf("dot4 sketch %d rows: %.2f ms/pass, %.1f GB/s (equiv %d rows -> %.1f ms)\n", R, dt / reps * 1e3,
         (double)R * SK_ROW * reps / dt / 1e9, V, dt / reps * 1e3 * V / R);
}
// full int8 head logits (validation only, 1 MB output)
void zk_logits_int8(ZK *z, float *out) {
  for (int b = 0; b < V; b += 256) {
    int n = b + 256 <= V ? 256 : V - b;
    #pragma omp parallel for schedule(static) num_threads(G_NT)
    for (int r = 0; r < n; r++)
      out[b + r] = dot8_16(z->embq + (size_t)(b + r) * D, z->embs[b + r], D, z->xq16, z->xs16);
  }
}
