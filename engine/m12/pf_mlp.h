// pf_mlp.h: MLP half of bulk prefill on one GPU / rank: up to PF_N prompt tokens per call, on the packed layout of mlp.h.
//   pf_mlp(w, x, x8, x8s, N, out, s, st): x bf16 [N][6144] (normed), its MXFP8 x8 / x8s, out bf16 [N][6144] = this rank's partial.
// Four ordinary launches on stream st (dense layers: two). Same maths and rounding points as mlp.h; the sums over
// a token's experts are exact fixed-point integers, so the result does not depend on scheduling.
#pragma once
#include "mlp.h"
#ifndef PF_SET
#define PF_SET 48                             // tokens a set in 3. and 4. (16, 32, 48 or 64); 64 makes 4. spill registers
#endif
constexpr int PF_N = 1024, PF_W = PF_N / 32, PF_E = EXPERTS + 1, PF_TS = PF_SET;         // tokens a call, bitmap words, experts + shared, tokens a gate / up task
struct PfScratch {                            // one per GPU, device memory
  uint32_t bits[PF_E][PF_W];                  // which tokens picked expert e
  float lg[PF_N][EXPERTS], gam[PF_N][EXPERTS];// router logits, route weights (valid where the bit is set)
  uint8_t mid[PF_N * NPICK][256], midc[PF_N * NPICK][8];   // intermediates by list position (experts ascending, then tokens ascending)
  uint32_t tok[PF_N * NPICK]; float w[PF_N * NPICK];       // token and weight of a list position
  int32_t emax[PF_N];                         // per token: exponent bound of weight x intermediate over its experts (for the fixed-point sums of 4.)
  uint32_t next;                              // next gate / up task
};
#define PF_KERNEL static __global__ __launch_bounds__(THREADS)
DEV Ctx pf_ctx() { Ctx c{}; c.cta = blockIdx.x; c.tid = threadIdx.x; c.lane = c.tid & 63; c.wave = __builtin_amdgcn_readfirstlane(c.tid >> 6); return c; }

// ---------------------------------------------------------------- 1. router logits: workgroup = 16 tokens x 64 experts, wave = 16 experts x half of K
PF_KERNEL void pf_router_k(const __bf16* router, const __bf16* x, int N, PfScratch* s) {
  __shared__ float red[WAVES][64][4];
  const Ctx c = pf_ctx(); const int t0 = c.cta % 64 * 16, e0 = (c.cta / 64 * 4 + (c.wave >> 1)) * 16, r = c.lane & 15, j = c.lane >> 4;
  if (c.tid < PF_E * PF_W / CTAS + 1) { const int i = c.cta * (PF_E * PF_W / CTAS + 1) + c.tid; if (i < PF_E * PF_W) glb(&s->bits[0][0])[i] = 0; }
  if (t0 >= N) return;
  const int k0 = (c.wave & 1) * (HID / 2) + 8 * j;
  auto* a = glb((const v4i*)(router + size_t(e0 + r) * HID + k0)); auto* b = glb((const v4i*)(x + size_t(min(t0 + r, N - 1)) * HID + k0));
  v4f acc = {0, 0, 0, 0}; v4i pa[8], pb[8]; constexpr int S = HID / 64;
#pragma unroll
  for (int i = 0; i < 8; i++) { pa[i] = a[4 * i]; pb[i] = b[4 * i]; }
  for (int q = 0; q < S; q += 8) { v4i na[8], nb[8]; const bool more = q + 8 < S;
    if (more) {
#pragma unroll
      for (int i = 0; i < 8; i++) { na[i] = a[4 * (q + 8 + i)]; nb[i] = b[4 * (q + 8 + i)]; } }
#pragma unroll
    for (int i = 0; i < 8; i++) acc = mfma_bf(pa[i], pb[i], acc);
    if (more) {
#pragma unroll
      for (int i = 0; i < 8; i++) { pa[i] = na[i]; pb[i] = nb[i]; } } }
  *(v4f*)red[c.wave][c.lane] = acc; lbar();
  if (!(c.wave & 1) && t0 + r < N) { const v4f o = acc + *(v4f*)red[c.wave + 1][c.lane]; for (int i = 0; i < 4; i++) glb(&s->lg[t0 + r][e0 + 4 * j])[i] = o[i]; }
}

// ---------------------------------------------------------------- 2. exact top 8 (as mlp_table_local): two tokens a workgroup at a time
PF_KERNEL void pf_pick_k(const float* rbias, int N, PfScratch* s) {
  __shared__ uint32_t ck[2][32]; __shared__ float cs[2][32]; __shared__ uint32_t ce[2][32];
  const Ctx c = pf_ctx(); const int h = c.wave >> 2, e = c.tid & 255; const float bias = glb(rbias)[e];
  for (int t = c.cta * 2 + h; (t & ~1) < N; t += 2 * CTAS) {
    if (t < N) { const float p = 1.0f / (1.0f + __expf(-glb(&s->lg[t][0])[e])); const uint32_t k = order_key(p + bias); const uint64_t m = top8_mask(k, ~0ull);
      if (m >> c.lane & 1) { const int at = (c.wave & 3) * TOPE + mask_index(m); ck[h][at] = k; cs[h][at] = p; ce[h][at] = e; } }
    lbar();
    if (!(c.wave & 3) && t < N) { const int l = c.lane & 31; const uint64_t m = top8_mask(ck[h][l], 0xffffffffull); const bool on = m >> c.lane & 1;
      const float p = on ? cs[h][l] : 0.0f, g = p / wave_red(p, 64, OpAdd()) * 2.5f;
      if (on) { const int ex = ce[h][l]; glb(&s->gam[t][0])[ex] = g; __scoped_atomic_fetch_or(&s->bits[ex][t >> 5], 1u << (t & 31), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); } }
    lbar();
  }
  if (c.cta < PF_N / THREADS) glb(s->emax)[c.cta * THREADS + c.tid] = -1000;
  if (c.cta == 0 && c.tid == 0) glb(&s->next)[0] = 0;
}
// dense layers: 6 pseudo experts, picked by every token
PF_KERNEL void pf_dense_k(int N, PfScratch* s) {
  const Ctx c = pf_ctx(); if (c.cta < PF_N / THREADS) glb(s->emax)[c.cta * THREADS + c.tid] = -1000;
  if (c.cta >= PF_E || c.tid >= PF_W) return; const int n = N - c.tid * 32;
  for (int e = c.cta; e < PF_E; e += CTAS) glb(&s->bits[e][0])[c.tid] = e >= 6 || n <= 0 ? 0 : n >= 32 ? ~0u : (1u << n) - 1;
  if (c.cta == 0 && c.tid == 0) glb(&s->next)[0] = 0;
}

// Tables every workgroup of 3. and 4. builds from the bitmap: picks per expert, where its list starts. All sums are parallel: a serial
// walk over 257 LDS values would cost ~10 us.
struct PfLds { uint16_t pre[PF_E][PF_W + 1]; int off[PF_E + 1], ts[PF_E + 1]; int g[4][17]; };   // pre: tokens of e before word i
DEV uint32_t lane_from(uint32_t v, int o) { return __builtin_amdgcn_ds_bpermute((__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0)) - o) << 2, v); }
// exclusive prefix over e = 0..257 of val(m, e), M <= 4 independent sums, results by put(m, e, sum); val must be cheap
template <int M, class V, class P> DEV void pf_prefix(const Ctx& c, int (&g)[4][17], V val, P put) {
  if (c.tid < M * 17) { const int m = c.tid / 17, k = c.tid % 17; int v[16], n = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = k * 16 + i < PF_E ? val(m, k * 16 + i) : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) n += v[i];
    g[m][k] = n; }
  lbar();
  for (int x = c.tid; x < M * (PF_E + 1); x += THREADS) { const int m = x / (PF_E + 1), e = x % (PF_E + 1), k = e / 16; int v[16], u[17], n = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = i < e % 16 ? val(m, k * 16 + i) : 0;
#pragma unroll
    for (int i = 0; i < 17; i++) u[i] = i < k ? g[m][i] : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) n += v[i];
#pragma unroll
    for (int i = 0; i < 17; i++) n += u[i];
    put(m, e, n); }
  lbar();
}
DEV void pf_tables(const Ctx& c, const PfScratch* s, PfLds& L, uint32_t (*bits)[PF_W], int N, bool dense) {
  const int wd = c.lane & 31;
  for (int i = c.tid; i < PF_E * PF_W; i += THREADS) { uint32_t v = glb(&s->bits[0][0])[i]; const int e = i / PF_W, n = N - wd * 32;     // one lane a word, 32 lanes an expert
    if (e == EXPERTS && !dense) v = n >= 32 ? ~0u : n <= 0 ? 0u : (1u << n) - 1;
    if (bits) bits[e][wd] = v;
    uint32_t a = __builtin_popcount(v);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const uint32_t q = lane_from(a, o); a += wd >= o ? q : 0; }
    L.pre[e][wd + 1] = a; if (wd == 0) L.pre[e][0] = 0; }
  lbar();
  pf_prefix<2>(c, L.g, [&](int m, int e) { const int n = L.pre[e][PF_W]; return m ? (n + PF_TS - 1) / PF_TS : n; }, [&](int m, int e, int v) { (m ? L.ts : L.off)[e] = v; });
}

// ---------------------------------------------------------------- 3. gate / up: task = (expert, up to 64 of its tokens, 32-column group g), whole K
// Workgroups draw tasks from a counter. Weights: the packed stream of (expert, g), window UW steps; each step meets 1..4 blocks of 16 tokens.
#ifndef PF_UW
#define PF_UW 2                               // steps of weights + inputs in flight in 3.: 1..4 are equal (382 us at 1024 tokens), 6: 522, 12: 850, same bits
#endif
constexpr int UW = PF_UW;
#ifndef PF_U
#define PF_U 2                                // jobs a wave has in flight in 4. (at depth 2: down 1122 -> 372 us at 1024 tokens; 4 and 8 are slower, same bits)
#endif
struct UgLds { PfLds t; uint32_t bits[PF_E][PF_W]; int tok[PF_TS]; alignas(16) float red[4][4][4][64][4]; float act[32][PF_TS]; };       // red: [K pair][row tile][token tile][lane]
// one wave = one eighth of K (768 columns, 6 steps) for all 4 row tiles (gate 0, gate 1, up 0, up 1): the token rows go through the L1 cache once, not once a row tile.
template <int A> DEV void pf_ug_stream(const Ctx& c0, const MlpW& w, const uint8_t* x8, const uint8_t* x8s, UgLds& L, int e, int g) {
  const Ctx c = renew(c0); const int r = c.lane & 15, j = c.lane >> 4, q = c.wave >> 1, h = c.wave & 1;
  auto* base = glb((const v4i*)(w.ug_w + size_t(e) * UGW_B + size_t(g) * 4 * 98304) + q * 6144 + h * 768 + c.lane);
  auto* sb = glb((const uint64_t*)(w.ug_s + size_t(e) * UGS_B + size_t(g) * 4 * 4096) + q * 512 + h * 64 + c.lane);
  uint64_t sc[4]; uint64_t xs[A]; GLB const v4i* xp[A]; v4f acc[4][A];
#pragma unroll
  for (int k = 0; k < 4; k++) sc[k] = sb[k * 128];
#pragma unroll
  for (int a = 0; a < A; a++) { const int t = L.tok[a * 16 + r]; xp[a] = glb((const v4i*)(x8 + size_t(t) * HID + (2 * q + h) * 768)) + j;
    auto* z = glb((const uint32_t*)(x8s + size_t(t) * (HID / 32) + (2 * q + h) * 24)); uint32_t v[6]; xs[a] = 0;
#pragma unroll
    for (int i = 0; i < 6; i++) v[i] = z[i];
#pragma unroll
    for (int i = 0; i < 6; i++) xs[a] |= uint64_t(v[i] >> (8 * j) & 255) << (8 * i);
#pragma unroll
    for (int k = 0; k < 4; k++) acc[k][a] = v4f{0, 0, 0, 0}; }
#pragma unroll
  for (int s0 = 0; s0 < 6; s0 += UW) {
    v4i lo[UW][4], hi[UW][4], bl[UW][A], bh[UW][A];
#pragma unroll
    for (int k = 0; k < UW; k++) { const int i = s0 + k;
#pragma unroll
      for (int m = 0; m < 4; m++) { lo[k][m] = base[m * 1536 + i * 128]; hi[k][m] = base[m * 1536 + i * 128 + 64]; }
#pragma unroll
      for (int a = 0; a < A; a++) { bl[k][a] = xp[a][i * 8]; bh[k][a] = xp[a][i * 8 + 4]; } }
#pragma unroll
    for (int k = 0; k < UW; k++) { const int i = s0 + k;
#pragma unroll
      for (int m = 0; m < 4; m++)
#pragma unroll
        for (int a = 0; a < A; a++) acc[m][a] = mfma_mx(lo[k][m], hi[k][m], bl[k][a], bh[k][a], acc[m][a], uint32_t(sc[m] >> (8 * i)) & 255, uint32_t(xs[a] >> (8 * i)) & 255); }
  }
  if (!h) {
#pragma unroll
    for (int m = 0; m < 4; m++)
#pragma unroll
      for (int a = 0; a < A; a++) *(v4f*)L.red[q][m][a][c.lane] = acc[m][a]; }
  lbar();
  if (h) {
#pragma unroll
    for (int m = 0; m < 4; m++)
#pragma unroll
      for (int a = 0; a < A; a++) *(v4f*)L.red[q][m][a][c.lane] = *(v4f*)L.red[q][m][a][c.lane] + acc[m][a]; }
  lbar();
}
PF_KERNEL void pf_ug_k(const MlpW* wp, const uint8_t* x8, const uint8_t* x8s, int N, PfScratch* s) {
  __shared__ UgLds L; __shared__ int job;
  const Ctx c = pf_ctx(); const MlpW w = *wp; pf_tables(c, s, L.t, L.bits, N, w.dense); const int tasks = L.t.ts[PF_E] * 8;
  for (;;) {
    if (c.tid == 0) job = __scoped_atomic_fetch_add(&s->next, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    lbar(); const int jb = __builtin_amdgcn_readfirstlane(job); if (jb >= tasks) return;
    const int g = jb & 7, k = jb >> 3; int e = 0;                                             // expert of token set k: last e with ts[e] <= k and a non-empty list
    { int lo = 0, hi = PF_E; while (hi - lo > 1) { const int m = (lo + hi) / 2; if (L.t.ts[m] <= k) lo = m; else hi = m; } e = lo; }
    const int p0 = (k - L.t.ts[e]) * PF_TS, n = min(int(L.t.pre[e][PF_W]) - p0, PF_TS), at = L.t.off[e] + p0;
    { const int wd = c.tid & (PF_W - 1), b = c.tid >> 5;                                       // 512 threads = 32 words x 16 bit positions, two passes
      const int before = L.t.pre[e][wd]; const uint32_t v = L.bits[e][wd];
      for (int h = 0; h < 2; h++) { const int bit = b + 16 * h; if (v >> bit & 1) { const int p = before + __builtin_popcount(v & ((1u << bit) - 1)) - p0; if (p >= 0 && p < n) L.tok[p] = wd * 32 + bit; } } }
    lbar();
    if (c.tid >= n && c.tid < PF_TS) L.tok[c.tid] = L.tok[0];
    lbar();
    const int A = (n + 15) / 16;
    if (A == 1) pf_ug_stream<1>(c, w, x8, x8s, L, e, g); else if (A == 2) pf_ug_stream<2>(c, w, x8, x8s, L, e, g); else if (A == 3 || PF_TS == 48) pf_ug_stream<3>(c, w, x8, x8s, L, e, g); else pf_ug_stream<4>(c, w, x8, x8s, L, e, g);
    for (int i = c.tid; i < 32 * 64; i += THREADS) { const int row = i >> 6, p = i & 63; if (p >= n) continue;      // C element (row, col): lane 16 (row / 4) + col, element row % 4
      const int tl = row >> 4, rr = row & 15, a = p >> 4, ln = (rr >> 2) * 16 + (p & 15), q = rr & 3;
      auto sum = [&](int m) { return (L.red[0][m][a][ln][q] + L.red[1][m][a][ln][q]) + (L.red[2][m][a][ln][q] + L.red[3][m][a][ln][q]); }; L.act[row][p] = swiglu(sum(tl), sum(2 + tl)); }
    lbar();
    if (c.tid < 8 * n) { const int p = c.tid >> 3, wd = c.tid & 7; float am = 0;
#pragma unroll
      for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(L.act[i][p]));
      const uint32_t code = mx_code(am); const float rc = mx_inv(code); float f[4]; for (int i = 0; i < 4; i++) f[i] = clamp8(L.act[4 * wd + i][p] * rc);
      glb((uint32_t*)&s->mid[at + p][g * 32])[wd] = fp8x4(f[0], f[1], f[2], f[3]);
      if (wd == 0) { const int t = L.tok[p]; const float gm = w.dense || e == EXPERTS ? 1.0f : glb(&s->gam[t][0])[e]; glb(&s->midc[at + p][0])[g] = code; if (g == 0) { glb(s->tok)[at + p] = t; glb(s->w)[at + p] = gm; }
        int ex; (void)frexpf(gm, &ex); __scoped_atomic_fetch_max(glb(s->emax) + t, int(code) - 127 + ex, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); } }
    lbar();
  }
}

// ---------------------------------------------------------------- 4. down: workgroup b = output rows 24 b .. + 24 of all tokens
// wave = every 8th set (expert, up to 64 of its tokens), both row tiles (16 + 8), so weights and intermediates pass the L1 cache once. The sums of a
// (token, row) come from several waves in any order: they are kept in int32 fixed point, where the order cannot change the bits. The scale is a power of
// two from bounds that always hold: |weight x intermediate| < 512 2^emax[t], |d| <= 448 2^(scale), 32 columns a scale, at most 9 experts a token.
constexpr int PF_SETS = PF_E + PF_N * NPICK / PF_TS + 8;
// Two sums share one int64 (high x 2^32 + low, exact), and the layout spreads the 64 lanes of an add over the LDS banks: plain int[1024][24] cost 60 us more.
#ifndef PF_DP
#define PF_DP 2                               // sets of weights and intermediates in flight a wave
#endif
DEV int dn_at(int t, int g, int h) { return (h * 6 + g) * PF_N + ((t + 4 * g) & (PF_N - 1)); }                 // token, row group of 4 (0..5), pair
struct DnLds { PfLds t; alignas(8) int64_t out[PF_N * 12]; float st[PF_N]; uint16_t je[PF_SETS], jp[PF_SETS]; uint8_t jn[PF_SETS]; float rd[WAVES][24], fx[24]; };
struct PfDnW { v4i a[4], h[4]; uint8_t sa[2], sh[2]; int A, n, p; };          // sa, sh, sb: only the two scale bytes this lane needs. pf_down_k sits at 256 VGPRs: check 'VGPRs Spill: 0' after any change, 21 spills cost 90 us
struct PfDnX { v4i b[4]; uint8_t sb[2]; float g; int t; };
PF_KERNEL void pf_down_k(const MlpW* wp, int N, const PfScratch* s, __bf16* out) {
  __shared__ DnLds L; const Ctx c = pf_ctx(); const MlpW w = *wp; pf_tables(c, s, L.t, nullptr, N, w.dense);
  const int r = c.lane & 15, j = c.lane >> 4, r8 = r & 7; const int ne = w.dense ? 6 : PF_E;
  for (int i = c.tid; i < PF_N * 12; i += THREADS) L.out[i] = 0;
  for (int i = c.tid; i < N; i += THREADS) L.st[i] = ldexpf(1.0f, -glb(s->emax)[i]);
  for (int e = c.tid; e < PF_E; e += THREADS) { int n = L.t.pre[e][PF_W], p = L.t.off[e]; for (int k = L.t.ts[e]; n > 0; n -= PF_TS, p += PF_TS, k++) { L.je[k] = e; L.jp[k] = p; L.jn[k] = min(n, PF_TS); } }
  // row bound: the largest sum of the 8 scales of a row over all experts; wave k takes every 8th expert, lanes 0..23 one row each
  { float m = 0; if (c.lane < 24) for (int e = c.wave; e < ne; e += WAVES) { const uint64_t q = glb((const uint64_t*)(w.dn_s + size_t(e) * DNS_B + c.cta * 192))[c.lane]; float v = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) v += u2f((uint32_t(q >> (8 * i)) & 255) << 23);
      m = fmaxf(m, v); } if (c.lane < 24) L.rd[c.wave][c.lane] = m; }
  lbar();
  if (c.tid < 24) { float m = 0;
#pragma unroll
    for (int i = 0; i < WAVES; i++) m = fmaxf(m, L.rd[i][c.tid]);
    int ex; (void)frexpf(m, &ex); L.fx[c.tid] = m > 0 ? ldexpf(1.0f, 31 - 9 - 9 - 5 - 4 - ex) : 1.0f; }              // 448 -> 9 bits twice, 32 columns -> 5, 9 experts -> 4
  lbar();
  const int ns = L.t.ts[PF_E];
  auto loadw = [&](PfDnW& J, int k) { const size_t e = L.je[k]; J.n = __builtin_amdgcn_readfirstlane(int(L.jn[k])); J.p = __builtin_amdgcn_readfirstlane(int(L.jp[k])); J.A = (J.n + 15) / 16; auto* q = glb((const v4i*)(w.dn_w + e * DNW_B + c.cta * 6144)); auto* z = glb((const uint8_t*)(w.dn_s + e * DNS_B + c.cta * 192)) + j;
#pragma unroll
    for (int i = 0; i < 4; i++) { J.a[i] = q[c.lane * 4 + i]; J.h[i] = q[256 + ((j * 8 + r8) * 4) + i]; }
    J.sa[0] = z[8 * r]; J.sa[1] = z[8 * r + 4]; J.sh[0] = z[8 * (16 + r8)]; J.sh[1] = z[8 * (16 + r8) + 4]; };
  auto loadx = [&](PfDnX& X, const PfDnW& J, int a) { const int i = 16 * a + r, p = J.p + (i < J.n ? i : 0); auto* m = glb((const v4i*)s->mid[p]) + j;
#pragma unroll
    for (int k = 0; k < 4; k++) X.b[k] = m[4 * k];
    { auto* q = glb((const uint8_t*)s->midc[p]) + j; X.sb[0] = q[0]; X.sb[1] = q[4]; } X.g = glb(s->w)[p]; X.t = glb(s->tok)[p]; };
  auto loads = [&](PfDnW& J, PfDnX (&X)[PF_TS / 16], int k) { loadw(J, k);
#pragma unroll
    for (int a = 0; a < PF_TS / 16; a++) if (a < J.A) loadx(X[a], J, a); };
  if (c.wave < ns) { PfDnW J, K[PF_DP - 1]; PfDnX X[PF_TS / 16], Y[PF_DP - 1][PF_TS / 16]; loads(J, X, c.wave);
#pragma unroll
    for (int d = 0; d < PF_DP - 2; d++) if (c.wave + (d + 1) * WAVES < ns) loads(K[d], Y[d], c.wave + (d + 1) * WAVES);
    for (int k = c.wave; k < ns; k += WAVES) { const bool more = k + WAVES < ns; if (k + (PF_DP - 1) * WAVES < ns) loads(K[PF_DP - 2], Y[PF_DP - 2], k + (PF_DP - 1) * WAVES);
#pragma unroll
      for (int a = 0; a < PF_TS / 16; a++) if (a < J.A) { const PfDnX& x = X[a]; v4f u = {0, 0, 0, 0}, v = {0, 0, 0, 0};
#pragma unroll
        for (int st = 0; st < 2; st++) { const uint32_t cb = x.sb[st]; u = mfma_mx(J.a[2 * st], J.a[2 * st + 1], x.b[2 * st], x.b[2 * st + 1], u, uint32_t(J.sa[st]), cb);
          v = mfma_mx(J.h[2 * st], J.h[2 * st + 1], x.b[2 * st], x.b[2 * st + 1], v, uint32_t(J.sh[st]), cb); }
        if (16 * a + r < J.n) { const float g = x.g * L.st[x.t];
#pragma unroll
          for (int h = 0; h < 2; h++) { auto two = [&](const v4f& y, const float* f) { return int64_t(int(rintf(y[2 * h + 1] * g * f[2 * h + 1]))) * (int64_t(1) << 32) + int64_t(int(rintf(y[2 * h] * g * f[2 * h]))); };
            __scoped_atomic_fetch_add(&L.out[dn_at(x.t, j, h)], two(u, L.fx + 4 * j), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); if (j < 2) __scoped_atomic_fetch_add(&L.out[dn_at(x.t, 4 + j, h)], two(v, L.fx + 16 + 4 * j), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); } } }
      if (more) { J = K[0];
#pragma unroll
        for (int a = 0; a < PF_TS / 16; a++) X[a] = Y[0][a];
#pragma unroll
        for (int d = 0; d < PF_DP - 2; d++) { K[d] = K[d + 1];
#pragma unroll
          for (int a = 0; a < PF_TS / 16; a++) Y[d][a] = Y[d + 1][a]; } } } }
  lbar();
  for (int i = c.tid; i < N * 12; i += THREADS) { const int t = i / 12, k = 2 * (i % 12); const float q = 1.0f / L.st[t]; const int64_t z = L.out[dn_at(t, k >> 2, k >> 1 & 1)]; const int lo = int(z), hi = int((z - lo) >> 32); glb((uint32_t*)(out + size_t(t) * HID + c.cta * 24))[k / 2] = bf_pair(float(lo) * (q / L.fx[k]), float(hi) * (q / L.fx[k + 1])); }
}

// wp: this layer's MlpW in GPU memory; the other pointers too. dense is known to the caller, so nothing is read back.
inline hipError_t pf_mlp(const MlpW* wp, const MlpW& host, const __bf16* x, const uint8_t* x8, const uint8_t* x8s, int N, __bf16* out, PfScratch* s, hipStream_t st) {
  if (N < 1 || N > PF_N) return hipErrorInvalidValue;
  if (host.dense) pf_dense_k<<<PF_E, THREADS, 0, st>>>(N, s);
  else { pf_router_k<<<CTAS, THREADS, 0, st>>>(host.router, x, N, s); pf_pick_k<<<CTAS, THREADS, 0, st>>>(host.rbias, N, s); }
  pf_ug_k<<<CTAS, THREADS, 0, st>>>(wp, x8, x8s, N, s); pf_down_k<<<CTAS, THREADS, 0, st>>>(wp, N, s, out); return hipGetLastError(); }
