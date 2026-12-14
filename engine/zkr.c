// zkp.c: multi-token passes for the ZAYA engine (self-speculative decoding with the model's own diffusion canvas).
//
// One pass runs T tokens through all 40 layers, reading every weight matrix once for all T rows:
//   rows 0..nv-1  : anchor + drafts, causal, at cache slots n..n+nv-1 (exactly where they live if accepted)
//   rows nv..T-1  : 16 mask tokens (the canvas), attending to the cache, the anchor and each other
// Each row has a predecessor par[t] (-1 = last committed token) for the 2-tap causal convs and the delayed value,
// so the canvas branches off the anchor. Rows with lock[t]=1 may only use experts already chosen by unlocked rows
// of the same layer (zero extra expert bytes for the canvas; drafts never affect correctness).
// zk_commit(m) keeps rows 0..m-1. Verification is exact greedy, so output == plain greedy decoding.
//
// Build: gcc -O3 -march=native -mavx2 -mavxvnni -mf16c -fopenmp -shared -fPIC zkr.c -o libzkr.so -lm
// zkr.c = zkp.c + routing modes for draft-only rows (zk_setlock) + per-layer expert logs (zk_elog).
#include "zk.c"
#include <unistd.h>

#define MAXT 32
#define DKTOP 32

static struct {
  float X[MAXT][D], h[MAXT][D], h2[MAXT][D], qkv[MAXT][QPROJ], dbuf[MAXT][QKD], cv[MAXT][QKD];
  float q[MAXT][QD], k[MAXT][KD], v[MAXT][KD], att[MAXT][QD], ao[MAXT][D], y[MAXT][D];
  int16_t xq[MAXT][D], aq[MAXT][QD]; float xs[MAXT][NBLK], as[MAXT][NBLK];
  float rh[MAXT][256], zr[MAXT][256], rg[MAXT][256], prev_r[MAXT][256], lg[MAXT][17], pr[MAXT][17];
  int e[MAXT];
  int16_t gx[MAXT][D]; float gxs[MAXT][NBLK]; float gu[MAXT][4096]; float ab[MAXT][D]; int16_t aq2[MAXT][D]; float as2[MAXT][NBLK]; float yo[MAXT][D];
  float st_qk[NL][MAXT][QKD], st_d[NL][MAXT][QKD], st_vd[NL][MAXT][HD];
  int8_t x8[MAXT][D], g8[MAXT][D], a8[MAXT][D]; float xs8[MAXT][NBLK], gxs8[MAXT][NBLK], as8[MAXT][NBLK];
  int32_t s8[MAXT][D / 64], gs8[MAXT][D / 64], aS8[MAXT][D / 64];
  int T, n0;
} P;
static float *PSC;                      // attention scores [MAXT*NH][cap+MAXT]
static double pt_gemm, pt_attn, pt_router, pt_exp, pt_misc;
static int LK_MODE = 1, LK_B = 0;
static int8_t ELOG_A[NL][MAXT], ELOG_N[NL][MAXT];   // per layer, per row: actual / natural (unconstrained) expert, 16 = skip
void zk_setlock(int mode, int b) { LK_MODE = mode; LK_B = b; }
void zk_elog(int8_t *a, int8_t *n) { memcpy(a, ELOG_A, sizeof ELOG_A); memcpy(n, ELOG_N, sizeof ELOG_N); }

// Y[m][r] = ws[r] * sum_k W[r][k] x[m][k]   (int8 weights, int16 activations with per-128 scales), W read once
static void gemm16(const int8_t *W, const float *ws, int N, int K, int M, const int16_t *X, int ldx, const float *XS, int ldxs, float *Y, int ldy) {
  int nb = K / 128;
  #pragma omp parallel for schedule(static) num_threads(G_NT)
  for (int r = 0; r < N; r++) {
    const int8_t *wr = W + (size_t)r * K;
    __m256 facc[MAXT];
    for (int m = 0; m < M; m++) facc[m] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
      __m256i w16[8];
      for (int j = 0; j < 8; j++) w16[j] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wr + b * 128 + j * 16)));
      for (int m = 0; m < M; m++) {
        const int16_t *xb = X + (size_t)m * ldx + b * 128;
        __m256i acc = _mm256_madd_epi16(w16[0], _mm256_loadu_si256((const __m256i *)xb));
        for (int j = 1; j < 8; j++) acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16[j], _mm256_loadu_si256((const __m256i *)(xb + j * 16))));
        facc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(XS[(size_t)m * ldxs + b]), facc[m]);
      }
    }
    for (int m = 0; m < M; m++) {
      __m128 lo = _mm256_castps256_ps128(facc[m]), hi = _mm256_extractf128_ps(facc[m], 1);
      __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
      Y[(size_t)m * ldy + r] = _mm_cvtss_f32(s) * ws[r];
    }
  }
}

// exact rows (int16 activations) and draft-only rows (int8 activations, VNNI) against one read of W.
// Y rows: 0..M16-1 exact, M16..M16+M8-1 int8.
static void gemm_mix(const int8_t *W, const float *ws, int N, int K, int M16, const int16_t *X16, int ld16, const float *XS16,
                     int M8, const int8_t *X8, int ld8, const float *XS8, const int32_t *S8, float *Y, int ldy) {
  int nb = K / 128;
  #pragma omp parallel for schedule(static) num_threads(G_NT)
  for (int r = 0; r < N; r++) {
    const int8_t *wr = W + (size_t)r * K;
    __m256 facc[MAXT]; float corr[MAXT];
    for (int m = 0; m < M16 + M8; m++) { facc[m] = _mm256_setzero_ps(); corr[m] = 0.f; }
    for (int b = 0; b < nb; b++) {
      const int8_t *wb = wr + b * 128;
      if (M16) {
        __m256i w16[8];
        for (int j = 0; j < 8; j++) w16[j] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wb + j * 16)));
        for (int m = 0; m < M16; m++) {
          const int16_t *xb = X16 + (size_t)m * ld16 + b * 128;
          __m256i acc = _mm256_madd_epi16(w16[0], _mm256_loadu_si256((const __m256i *)xb));
          for (int j = 1; j < 8; j++) acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16[j], _mm256_loadu_si256((const __m256i *)(xb + j * 16))));
          facc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(XS16[(size_t)m * NBLK + b]), facc[m]);
        }
      }
      if (M8) {
        __m256i wu[4];
        for (int j = 0; j < 4; j++) wu[j] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(wb + 32 * j)), _mm256_set1_epi8((char)0x80));
        for (int m = 0; m < M8; m++) {
          const int8_t *xb = X8 + (size_t)m * ld8 + b * 128;
          __m256i acc = _mm256_setzero_si256();
          for (int j = 0; j < 4; j++) acc = _mm256_dpbusd_avx_epi32(acc, wu[j], _mm256_loadu_si256((const __m256i *)(xb + 32 * j)));
          float xs = XS8[(size_t)m * NBLK + b];
          facc[M16 + m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(xs), facc[M16 + m]);
          corr[M16 + m] -= 128.f * (float)(S8[(size_t)m * (D / 64) + 2 * b] + S8[(size_t)m * (D / 64) + 2 * b + 1]) * xs;
        }
      }
    }
    for (int m = 0; m < M16 + M8; m++) {
      __m128 lo = _mm256_castps256_ps128(facc[m]), hi = _mm256_extractf128_ps(facc[m], 1);
      __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
      Y[(size_t)m * ldy + r] = (_mm_cvtss_f32(s) + corr[m]) * ws[r];
    }
  }
}

// Y[m][r] = b[r] + W[r] . X[m]   fp32 weights read once for all rows
static void gemm_f32(const float *W, const float *b, int N, int K, int M, const float *X, int ldx, float *Y, int ldy) {
  #pragma omp parallel for schedule(static) num_threads(G_NT)
  for (int r = 0; r < N; r++) {
    const float *wr = W + (size_t)r * K;
    for (int m = 0; m < M; m++) {
      const float *x = X + (size_t)m * ldx;
      __m256 acc = _mm256_setzero_ps();
      for (int j = 0; j < K; j += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j), _mm256_loadu_ps(x + j), acc);
      __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
      __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
      Y[(size_t)m * ldy + r] = _mm_cvtss_f32(s) + (b ? b[r] : 0.f);
    }
  }
}

static void kv_store(ZK *z, Layer *L, int slot, const float *k, const float *v) {
  for (int kv = 0; kv < NKV; kv++) {
    const float *kk = k + kv * HD, *vv = v + kv * HD;
    float km = 0.f, vm = 0.f;
    for (int i = 0; i < HD; i++) { km = fmaxf(km, fabsf(kk[i])); vm = fmaxf(vm, fabsf(vv[i])); }
    float ks = km / KVMAX; if (ks < 1e-20f) ks = 1e-20f;
    float vs = vm / KVMAX; if (vs < 1e-20f) vs = 1e-20f;
    kvt *kd = L->kq + ((size_t)kv * z->cap + slot) * HD, *vd = L->vq + ((size_t)kv * z->cap + slot) * HD;
    for (int i = 0; i < HD; i++) {
      int a = (int)lrintf(kk[i] / ks), b = (int)lrintf(vv[i] / vs);
      kd[i] = (kvt)(a > KVI ? KVI : a < -KVI ? -KVI : a);
      vd[i] = (kvt)(b > KVI ? KVI : b < -KVI ? -KVI : b);
    }
    L->ks[kv * z->cap + slot] = ks; L->vs[kv * z->cap + slot] = vs;
  }
}

// ids[T], pos[T], par[T] (-1 or an earlier row), allow[T*T] (row t may attend pass row j), lock[T]; hout [T][D]
int zk_pass(ZK *z, int T, const int *ids, const int *pos, const int *par, const uint8_t *allow, const uint8_t *lock, float *hout) {
  if (T > MAXT || z->n + T > z->cap) return -1;
  const float eps = 1e-5f; int n = z->n; double t0, t1;
  if (!PSC) PSC = amalloc((size_t)MAXT * NH * (z->cap + MAXT) * 4);
  P.T = T; P.n0 = n;
  int ne = T; while (ne > 0 && lock && lock[ne - 1]) ne--;        // rows >= ne are draft-only (int8 activations)
  for (int t = 0; t < ne; t++) if (lock && lock[t]) return -2;     // locked rows must be a suffix
  for (int t = 0; t < T; t++) {
    const int8_t *er = z->embq + (size_t)ids[t] * D; float es = z->embs[ids[t]];
    for (int i = 0; i < D; i++) P.X[t][i] = (er[i] * es + z->ib[i]) * z->isc[i];
    memset(P.prev_r[t], 0, sizeof P.prev_r[t]);
  }
  for (int l = 0; l < NL; l++) {
    Layer *L = &z->L[l];
    t0 = now();
    for (int t = 0; t < T; t++) {
      rmsnorm(P.X[t], L->n1, P.h[t], D, eps);
      if (t < ne) quant_act16(P.h[t], D, P.xq[t], P.xs[t]); else quant_act(P.h[t], D, P.x8[t], P.xs8[t], P.s8[t]);
    }
    t1 = now(); pt_misc += t1 - t0;
    gemm_mix(L->wqkv, L->sqkv, QPROJ, D, ne, &P.xq[0][0], D, &P.xs[0][0], T - ne, &P.x8[ne][0], D, &P.xs8[ne][0], &P.s8[ne][0], &P.qkv[0][0], QPROJ);
    t0 = now(); pt_gemm += t0 - t1;
    // causal 2-tap depthwise then 2-tap grouped conv along each row's predecessor chain
    for (int t = 0; t < T; t++) {
      const float *raw = P.qkv[t], *rawp = par[t] < 0 ? L->qk_prev : P.qkv[par[t]];
      for (int i = 0; i < QKD; i++) P.dbuf[t][i] = L->dw0[i] * rawp[i] + L->dw1[i] * raw[i] + L->dwb[i];
    }
    #pragma omp parallel for schedule(static) num_threads(G_NT) collapse(2)
    for (int t = 0; t < T; t++) for (int go = 0; go < QKD; go++) {
      const float *dp = par[t] < 0 ? L->d_prev : P.dbuf[par[t]];
      const float *w0 = L->gw0 + (size_t)go * HD, *w1 = L->gw1 + (size_t)go * HD;
      const float *a0 = dp + (go >> 7) * HD, *a1 = P.dbuf[t] + (go >> 7) * HD;
      __m256 acc = _mm256_setzero_ps();
      for (int i = 0; i < HD; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), _mm256_loadu_ps(a0 + i), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), _mm256_loadu_ps(a1 + i), acc);
      }
      __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
      __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
      P.cv[t][go] = _mm_cvtss_f32(s) + L->gwb[go];
    }
    for (int t = 0; t < T; t++) {
      const float *qp = P.qkv[t], *kp = P.qkv[t] + QD, *vc = P.qkv[t] + QD + KD;
      const float *vdp = par[t] < 0 ? L->vd_prev : P.qkv[par[t]] + QD + KD + HD;
      float qr[QD], krr[KD];
      for (int h = 0; h < NH; h++) for (int i = 0; i < HD; i++) qr[h * HD + i] = (qp[h * HD + i] + kp[(h >> 2) * HD + i]) * 0.5f;
      for (int kv = 0; kv < NKV; kv++) for (int i = 0; i < HD; i++)
        krr[kv * HD + i] = 0.25f * (qr[(kv * 4) * HD + i] + qr[(kv * 4 + 1) * HD + i] + qr[(kv * 4 + 2) * HD + i] + qr[(kv * 4 + 3) * HD + i]);
      for (int i = 0; i < QD; i++) P.q[t][i] = P.cv[t][i] + qr[i];
      for (int i = 0; i < KD; i++) P.k[t][i] = P.cv[t][QD + i] + krr[i];
      for (int h = 0; h < NH; h++) {
        float *q = P.q[t] + h * HD, ss = 0.f;
        for (int i = 0; i < HD; i++) ss += q[i] * q[i];
        float r = sqrtf((float)HD) / fmaxf(sqrtf(ss), 1.2e-7f);
        for (int i = 0; i < HD; i++) q[i] *= r;
        rope_apply(q, pos[t], z->CS, z->SN);
      }
      for (int kv = 0; kv < NKV; kv++) {
        float *k = P.k[t] + kv * HD, ss = 0.f;
        for (int i = 0; i < HD; i++) ss += k[i] * k[i];
        float r = sqrtf((float)HD) / fmaxf(sqrtf(ss), 1.2e-7f) * L->temp[kv];
        for (int i = 0; i < HD; i++) k[i] *= r;
        rope_apply(k, pos[t], z->CS, z->SN);
      }
      memcpy(P.v[t], vc, HD * 4); memcpy(P.v[t] + HD, vdp, HD * 4);
      kv_store(z, L, n + t, P.k[t], P.v[t]);
      memcpy(P.st_qk[l][t], P.qkv[t], QKD * 4); memcpy(P.st_d[l][t], P.dbuf[t], QKD * 4); memcpy(P.st_vd[l][t], P.qkv[t] + QD + KD + HD, HD * 4);
    }
    t1 = now(); pt_misc += t1 - t0;
    // attention: row t sees cache [0,n) and pass rows j with allow[t][j]
    int span = z->cap + MAXT;
    #pragma omp parallel for schedule(dynamic) num_threads(G_NT) collapse(2)
    for (int t = 0; t < T; t++) for (int h = 0; h < NH; h++) {
      int kv = h >> 2;
      const kvt *kq = L->kq + (size_t)kv * z->cap * HD, *vq = L->vq + (size_t)kv * z->cap * HD;
      const float *ks = L->ks + kv * z->cap, *vs = L->vs + kv * z->cap;
      const float *q = P.q[t] + h * HD; float *sc = PSC + (size_t)(t * NH + h) * span;
      const float qscale = 1.f / 11.3137085f; float mx = -1e30f;
      for (int p = 0; p < n + T; p++) {
        if (p >= n && !allow[t * T + (p - n)]) { sc[p] = -1e30f; continue; }
        const kvt *kp2 = kq + (size_t)p * HD;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < HD; i += 8)
          acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_cvtepi32_ps(KVLOAD(kp2 + i)), acc);
        __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
        __m128 s2 = _mm_add_ps(lo, hi); s2 = _mm_hadd_ps(s2, s2); s2 = _mm_hadd_ps(s2, s2);
        sc[p] = _mm_cvtss_f32(s2) * qscale * ks[p]; if (sc[p] > mx) mx = sc[p];
      }
      float sm = 0.f;
      for (int p = 0; p < n + T; p++) { float e = sc[p] <= -1e29f ? 0.f : expf(sc[p] - mx); sc[p] = e; sm += e; }
      float inv = 1.f / sm; float *out = P.att[t] + h * HD;
      __m256 o[HD / 8]; for (int i = 0; i < HD / 8; i++) o[i] = _mm256_setzero_ps();
      for (int p = 0; p < n + T; p++) {
        if (sc[p] == 0.f) continue;
        __m256 wv = _mm256_set1_ps(sc[p] * inv * vs[p]); const kvt *vp = vq + (size_t)p * HD;
        for (int i = 0; i < HD / 8; i++) o[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(KVLOAD(vp + 8 * i)), wv, o[i]);
      }
      for (int i = 0; i < HD / 8; i++) _mm256_storeu_ps(out + 8 * i, o[i]);
    }
    t0 = now(); pt_attn += t0 - t1;
    for (int t = 0; t < T; t++) { if (t < ne) quant_act16(P.att[t], QD, P.aq[t], P.as[t]); else quant_act(P.att[t], QD, P.x8[t], P.xs8[t], P.s8[t]); }
    gemm_mix(L->wo, L->so, D, QD, ne, &P.aq[0][0], QD, &P.as[0][0], T - ne, &P.x8[ne][0], D, &P.xs8[ne][0], &P.s8[ne][0], &P.ao[0][0], D);
    t1 = now(); pt_gemm += t1 - t0;
    for (int t = 0; t < T; t++) {
      for (int i = 0; i < D; i++) P.X[t][i] = (P.ao[t][i] + L->hbA[i]) * L->hsA[i] + (P.X[t][i] + L->rbA[i]) * L->rsA[i];
      rmsnorm(P.X[t], L->n2, P.h2[t], D, eps);
      if (t < ne) quant_act16(P.h2[t], D, P.xq[t], P.xs[t]); else quant_act(P.h2[t], D, P.x8[t], P.xs8[t], P.s8[t]);
    }
    // router (fp32, weights read once for all rows); EDA state chains across layers within each row
    gemm_f32(L->rdw, L->rdb, 256, D, T, &P.h2[0][0], D, &P.rh[0][0], 256);
    for (int t = 0; t < T; t++) {
      if (l) for (int i = 0; i < 256; i++) P.rh[t][i] += P.prev_r[t][i] * L->rss[i];
      memcpy(P.prev_r[t], P.rh[t], 256 * 4); rmsnorm(P.rh[t], L->rn, P.zr[t], 256, eps);
    }
    gemm_f32(L->f1, L->f1b, 256, 256, T, &P.zr[0][0], 256, &P.rg[0][0], 256);
    for (int t = 0; t < T; t++) for (int i = 0; i < 256; i++) P.rg[t][i] = gelu_f(P.rg[t][i]);
    gemm_f32(L->f2, L->f2b, 256, 256, T, &P.rg[0][0], 256, &P.zr[0][0], 256);
    for (int t = 0; t < T; t++) for (int i = 0; i < 256; i++) P.zr[t][i] = gelu_f(P.zr[t][i]);
    gemm_f32(L->ro, NULL, 17, 256, T, &P.zr[0][0], 256, &P.lg[0][0], 17);
    // routing. Unlocked (verify) rows always take their natural top-1 (exact). Locked (draft-only canvas) rows:
    //   LK_MODE 0: natural routing (reference behaviour, canvas pays for its own experts)
    //   LK_MODE 1: free-rider: restricted to experts already chosen by unlocked rows (+ skip): zero extra expert bytes
    //   LK_MODE 2: budgeted free-rider: additionally admit up to LK_B new experts, chosen by canvas plurality vote
    int allowed[17] = {0}; allowed[NE] = 1;
    for (int t = 0; t < T; t++) {
      float mx = -1e30f; for (int i = 0; i < 17; i++) mx = fmaxf(mx, P.lg[t][i]);
      float sm = 0.f; for (int i = 0; i < 17; i++) { P.pr[t][i] = expf(P.lg[t][i] - mx); sm += P.pr[t][i]; }
      for (int i = 0; i < 17; i++) P.pr[t][i] /= sm;
      int e = 0; float bv = -1e30f;
      for (int i = 0; i < 17; i++) { float v = P.pr[t][i] + L->bb[i]; if (v > bv) { bv = v; e = i; } }
      ELOG_N[l][t] = (int8_t)e;
      if (!(lock && lock[t])) { P.e[t] = e; allowed[e] = 1; }
    }
    if (LK_MODE == 2 && LK_B > 0) {
      float vote[17] = {0};
      for (int t = ne; t < T; t++) { int e = ELOG_N[l][t]; if (!allowed[e]) vote[e] += 1.f + P.pr[t][e]; }
      for (int b = 0; b < LK_B; b++) {
        int be = -1; float bvv = 0.f;
        for (int i = 0; i < NE; i++) if (!allowed[i] && vote[i] > bvv) { bvv = vote[i]; be = i; }
        if (be < 0) break; allowed[be] = 1;
      }
    }
    for (int t = 0; t < T; t++) {
      if (!(lock && lock[t])) continue;
      if (LK_MODE == 0) { P.e[t] = ELOG_N[l][t]; continue; }
      int e = NE; float bv = -1e30f;
      for (int i = 0; i < 17; i++) { if (!allowed[i]) continue; float v = P.pr[t][i] + L->bb[i]; if (v > bv) { bv = v; e = i; } }
      P.e[t] = e;
    }
    for (int t = 0; t < T; t++) ELOG_A[l][t] = (int8_t)P.e[t];
    t0 = now(); pt_router += t0 - t1;
    // experts: rows grouped by expert, each expert's weights read once
    for (int t = 0; t < T; t++) memset(P.y[t], 0, D * 4);
    for (int e = 0; e < NE; e++) {
      int rows[MAXT], M = 0, M16 = 0;
      for (int t = 0; t < T; t++) if (P.e[t] == e) { rows[M++] = t; if (t < ne) M16++; }   // exact rows come first (t < ne)
      if (!M) continue;
      int M8 = M - M16;
      for (int m = 0; m < M16; m++) { memcpy(P.gx[m], P.xq[rows[m]], D * 2); memcpy(P.gxs[m], P.xs[rows[m]], NBLK * 4); }
      for (int m = 0; m < M8; m++) { int t = rows[M16 + m]; memcpy(P.g8[m], P.x8[t], D); memcpy(P.gxs8[m], P.xs8[t], NBLK * 4); memcpy(P.gs8[m], P.s8[t], (D / 64) * 4); }
      gemm_mix(L->gu + (size_t)e * 4096 * D, L->gus + (size_t)e * 4096, 4096, D, M16, &P.gx[0][0], D, &P.gxs[0][0], M8, &P.g8[0][0], D, &P.gxs8[0][0], &P.gs8[0][0], &P.gu[0][0], 4096);
      for (int m = 0; m < M; m++) {
        for (int i = 0; i < D; i++) P.ab[m][i] = silu_f(P.gu[m][i]) * P.gu[m][D + i];
        if (m < M16) quant_act16(P.ab[m], D, P.aq2[m], P.as2[m]); else quant_act(P.ab[m], D, P.a8[m - M16], P.as8[m - M16], P.aS8[m - M16]);
      }
      gemm_mix(L->dn + (size_t)e * D * D, L->dns + (size_t)e * D, D, D, M16, &P.aq2[0][0], D, &P.as2[0][0], M8, &P.a8[0][0], D, &P.as8[0][0], &P.aS8[0][0], &P.yo[0][0], D);
      for (int m = 0; m < M; m++) { float pe = P.pr[rows[m]][e]; for (int i = 0; i < D; i++) P.y[rows[m]][i] = P.yo[m][i] * pe; }
    }
    t1 = now(); pt_exp += t1 - t0;
    for (int t = 0; t < T; t++)
      for (int i = 0; i < D; i++) P.X[t][i] = (P.y[t][i] + L->hbM[i]) * L->hsM[i] + (P.X[t][i] + L->rbM[i]) * L->rsM[i];
  }
  for (int t = 0; t < T; t++) rmsnorm(P.X[t], z->nf, hout + (size_t)t * D, D, eps);
  return 0;
}

// keep the first m rows of the last pass (rows 0..m-1 must be the causal chain starting at the last committed token)
void zk_commit(ZK *z, int m) {
  if (m <= 0) return;
  for (int l = 0; l < NL; l++) {
    Layer *L = &z->L[l];
    memcpy(L->qk_prev, P.st_qk[l][m - 1], QKD * 4); memcpy(L->d_prev, P.st_d[l][m - 1], QKD * 4); memcpy(L->vd_prev, P.st_vd[l][m - 1], HD * 4);
  }
  z->n = P.n0 + m;
}

// exact-int8-quality argmax for R rows: int4 sketch proposes KTOPK candidates per row, exact int8 rows rescore them
void zk_heads(ZK *z, int R, const float *hn, int *out) {
  double t0 = now();
  static int16_t xq[MAXT][D]; static float xs[MAXT][NBLK];
  for (int m = 0; m < R; m++) quant_act16(hn + (size_t)m * D, D, xq[m], xs[m]);
  int nt = G_NT;
  float *ts = amalloc((size_t)nt * R * KTOPK * 4); int *ti = amalloc((size_t)nt * R * KTOPK * 4); int *tc = amalloc((size_t)nt * R * 4);
  #pragma omp parallel num_threads(nt)
  {
    int tid = omp_get_thread_num();
    #pragma omp for schedule(static)
    for (int r = 0; r < V; r++) {
      const uint8_t *row = z->sketch + (size_t)r * SK_ROW;
      for (int m = 0; m < R; m++) {
        float v = dot4_16(row, D, xq[m], xs[m]);
        float *hs = ts + ((size_t)tid * R + m) * KTOPK; int *hi = ti + ((size_t)tid * R + m) * KTOPK; int *cnt = tc + tid * R + m;
        if (*cnt == KTOPK && v <= hs[KTOPK - 1]) continue;
        int p = *cnt < KTOPK ? *cnt : KTOPK - 1;
        while (p > 0 && hs[p - 1] < v) { hs[p] = hs[p - 1]; hi[p] = hi[p - 1]; p--; }
        hs[p] = v; hi[p] = r; if (*cnt < KTOPK) (*cnt)++;
      }
    }
  }
  for (int m = 0; m < R; m++) {      // exact rescoring of every candidate any thread kept (superset of the global top-K)
    float bs = -1e30f; int bi = 0;
    for (int t = 0; t < nt; t++) for (int k = 0; k < tc[t * R + m]; k++) {
      int r = ti[((size_t)t * R + m) * KTOPK + k];
      float v = dot8_16(z->embq + (size_t)r * D, z->embs[r], D, xq[m], xs[m]);
      if (v > bs || (v == bs && r < bi)) { bs = v; bi = r; }
    }
    out[m] = bi;
  }
  free(ts); free(ti); free(tc);
  z->t_head += now() - t0;
}

// ---- drafting head: diffusion_output_layer restricted to a hot vocabulary + rank-256 Markov correction
static int NHOT; static int *HOT; static int8_t *DOH; static float *DOHS;   // hot rows of diffusion_output_layer
static float DMARGIN[MAXT];
void zk_dmargin(float *o, int R) { memcpy(o, DMARGIN, R * 4); }
static const int8_t *MW1; static const float *MW1S; static int8_t *MW2T; static const float *MW2S;
int zk_draft_init(ZK *z, const char *hotfile) {
  FILE *f = fopen(hotfile, "rb"); if (!f) { perror(hotfile); return -1; }
  if (fread(&NHOT, 4, 1, f) != 1) return -1;
  HOT = malloc((size_t)NHOT * 4); if (fread(HOT, 4, NHOT, f) != (size_t)NHOT) return -1; fclose(f);
  const int8_t *dq = get_q(z, "diffusion_output_layer.weight"); const float *ds = get_s(z, "diffusion_output_layer.weight");
  DOH = amalloc((size_t)NHOT * D); DOHS = amalloc((size_t)NHOT * 4);
  for (int i = 0; i < NHOT; i++) { memcpy(DOH + (size_t)i * D, dq + (size_t)HOT[i] * D, D); DOHS[i] = ds[HOT[i]]; }
  MW1 = get_q(z, "diffusion_markov_head.w1"); MW1S = get_s(z, "diffusion_markov_head.w1");          // [V,256], [V]
  const int8_t *w2 = get_q(z, "diffusion_markov_head.w2"); MW2S = get_s(z, "diffusion_markov_head.w2"); // [256,V], [256]
  MW2T = amalloc((size_t)V * 256);
  for (int r = 0; r < 256; r++) for (int v = 0; v < V; v++) MW2T[(size_t)v * 256 + r] = w2[(size_t)r * V + v];
  return NHOT;
}
// R canvas rows in order; prev = committed token before the first draft. out[R] drafted tokens.
void zk_draft(ZK *z, int R, const float *hn, int prev, int *out) {
  double t0 = now();
  static int16_t xq[MAXT][D]; static float xs[MAXT][NBLK];
  for (int m = 0; m < R; m++) quant_act16(hn + (size_t)m * D, D, xq[m], xs[m]);
  float *L = amalloc((size_t)R * NHOT * 4);
  #pragma omp parallel for schedule(static) num_threads(G_NT)
  for (int i = 0; i < NHOT; i++) {
    const int8_t *w = DOH + (size_t)i * D;
    for (int m = 0; m < R; m++) L[(size_t)m * NHOT + i] = dot8_16(w, DOHS[i], D, xq[m], xs[m]);
  }
  for (int m = 0; m < R; m++) {
    float *lm = L + (size_t)m * NHOT; float cs[DKTOP]; int ci[DKTOP], nc = 0;
    for (int i = 0; i < NHOT; i++) {
      float v = lm[i]; if (nc == DKTOP && v <= cs[DKTOP - 1]) continue;
      int p = nc < DKTOP ? nc : DKTOP - 1;
      while (p > 0 && cs[p - 1] < v) { cs[p] = cs[p - 1]; ci[p] = ci[p - 1]; p--; }
      cs[p] = v; ci[p] = i; if (nc < DKTOP) nc++;
    }
    float u[256]; const int8_t *w1 = MW1 + (size_t)prev * 256; float s1 = MW1S[prev];
    for (int r = 0; r < 256; r++) u[r] = w1[r] * s1 * MW2S[r];
    float bs = -1e30f, b2 = -1e30f; int bt = HOT[ci[0]];
    for (int c = 0; c < nc; c++) {
      int tok = HOT[ci[c]]; const int8_t *w2 = MW2T + (size_t)tok * 256; float mk = 0.f;
      for (int r = 0; r < 256; r++) mk += u[r] * w2[r];
      if (cs[c] + mk > bs) { b2 = bs; bs = cs[c] + mk; bt = tok; } else if (cs[c] + mk > b2) b2 = cs[c] + mk;
    }
    out[m] = bt; prev = bt; DMARGIN[m] = bs - b2;   // draft confidence: top-1 minus top-2 combined score
  }
  free(L);
  z->t_head += now() - t0;
}

void zk_ptimers(double *o) { o[0] = pt_gemm; o[1] = pt_attn; o[2] = pt_router; o[3] = pt_exp; o[4] = pt_misc; }
void zk_ptimers_reset(void) { pt_gemm = pt_attn = pt_router = pt_exp = pt_misc = 0; }

// raw streaming rate over the real expert weights: one expert per layer (as one decoded token would), M rows
double zk_bwtest(ZK *z, int M, int reps, int stride) {
  static int16_t x[MAXT][D]; static float xs[MAXT][NBLK]; static float y[MAXT][4096];
  float xx[D]; for (int i = 0; i < D; i++) xx[i] = sinf(i * 0.37f);
  for (int m = 0; m < M; m++) quant_act16(xx, D, x[m], xs[m]);
  double t0 = now(); size_t bytes = 0;
  for (int r = 0; r < reps; r++) for (int l = 0; l < NL; l++) {
    int e = (l * stride + r * 5) % NE; Layer *L = &z->L[l];
    gemm_mix(L->gu + (size_t)e * 4096 * D, L->gus + (size_t)e * 4096, 4096, D, M, &x[0][0], D, &xs[0][0], 0, NULL, D, NULL, NULL, &y[0][0], 4096);
    gemm_mix(L->dn + (size_t)e * D * D, L->dns + (size_t)e * D, D, D, M, &x[0][0], D, &xs[0][0], 0, NULL, D, NULL, NULL, &y[0][0], 4096);
    bytes += (size_t)4096 * D + (size_t)D * D;
  }
  double dt = now() - t0;
  return bytes / dt / 1e9;
}

// ---- trace-driven memory replay: stream exactly the weight bytes a logged pass reads (no compute), to measure
// the DRAM time a purely bandwidth-bound device would need for the same access trace on this machine.
// masks[p*NL + l]: bit e = expert e of layer l is loaded in pass p. head: 1 = also stream the head sketch + hot draft rows.
typedef struct { const char *p; size_t n; } Chunk;
static Chunk *RC; static size_t RCN, RCCAP;
static void rc_add(const void *p, size_t n) {
  const size_t G = 1 << 18;                                   // 256 KB work items
  for (size_t o = 0; o < n; o += G) {
    if (RCN == RCCAP) { RCCAP = RCCAP ? 2 * RCCAP : 4096; RC = realloc(RC, RCCAP * sizeof *RC); }
    RC[RCN].p = (const char *)p + o; RC[RCN].n = n - o < G ? n - o : G; RCN++;
  }
}
double zk_replay(ZK *z, int P, const uint16_t *masks, int head, double *bytes_out) {
  double t0 = now(), tot = 0; long long sink = 0;
  for (int p = 0; p < P; p++) {
    RCN = 0;
    for (int l = 0; l < NL; l++) {
      Layer *L = &z->L[l];
      rc_add(L->wqkv, (size_t)QPROJ * D); rc_add(L->sqkv, QPROJ * 4); rc_add(L->wo, (size_t)D * QD); rc_add(L->so, D * 4);
      rc_add(L->rdw, (size_t)256 * D * 4); rc_add(L->f1, 256 * 256 * 4); rc_add(L->f2, 256 * 256 * 4); rc_add(L->ro, 17 * 256 * 4);
      rc_add(L->gw0, (size_t)QKD * HD * 4); rc_add(L->gw1, (size_t)QKD * HD * 4);
      for (int e = 0; e < NE; e++) if (masks[(size_t)p * NL + l] >> e & 1) {
        rc_add(L->gu + (size_t)e * 4096 * D, (size_t)4096 * D); rc_add(L->gus + (size_t)e * 4096, 4096 * 4);
        rc_add(L->dn + (size_t)e * D * D, (size_t)D * D); rc_add(L->dns + (size_t)e * D, D * 4);
      }
    }
    if (head) { rc_add(z->sketch, (size_t)V * SK_ROW); if (DOH && head == 1) rc_add(DOH, (size_t)NHOT * D); }   // head 2: AR (no drafting head)
    #pragma omp parallel for schedule(dynamic, 4) num_threads(G_NT) reduction(+:sink)
    for (size_t c = 0; c < RCN; c++) {
      const char *q = RC[c].p; size_t n = RC[c].n, i = 0; __m256i acc = _mm256_setzero_si256();
      for (; i + 128 <= n; i += 128) {
        acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(q + i)));
        acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(q + i + 32)));
        acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(q + i + 64)));
        acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(q + i + 96)));
      }
      for (; i < n; i++) sink += q[i];
      sink += _mm256_extract_epi64(acc, 0) ^ _mm256_extract_epi64(acc, 3);
    }
    for (size_t c = 0; c < RCN; c++) tot += RC[c].n;
  }
  if (bytes_out) *bytes_out = tot;
  if (sink == 42) fprintf(stderr, " ");
  return now() - t0;
}
