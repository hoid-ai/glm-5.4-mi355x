// prefill.h: bulk prefill. Up to PF_N prompt tokens a call, ordinary launches (one per stage) on every GPU, same packed weights
// and the same BF16 KV rows as the decode engine, which then takes over at p0 = plen - 1. Rounding points follow the decode stages.
// All-reduce: rank d owns N / 8 tokens: every rank writes its partial of those rows to d, d adds the 8 in rank order (f32 -> bf16)
// and writes the sum to every rank. A row's flag is stored after its data was acknowledged. A launch only waits for launches that are
// earlier in every rank's stream, so nothing can deadlock.
#pragma once
#include <stdexcept>
#include "env.h"
#include "pf_mlp.h"                                      // pf_mlp(), PfScratch
#pragma clang fp contract(off)
constexpr int PF_S = PF_N / RANKS, PF_Q = HID / 4;        // PF_N from pf_mlp.h; PF_Q: u64 words (4 bf16) a row
constexpr int PF_VT = DSA_K + 192;                       // columns (keys) of a transposed value bank, and most keys of one group
struct PfPeer { uint64_t in[RANKS][PF_S][PF_Q], sum[PF_N][PF_Q]; uint32_t in_f[RANKS][PF_S], sum_f[PF_N]; };      // uncached, peer-mapped
struct PfPart { alignas(16) float o[LH][KVL], lz[LH]; };      // listed attention of one token over a part of its keys
struct PfBuf {                                           // this GPU, rows = tokens of the chunk
  uint64_t *res, *x0, *xbf, *part; float* beta; uint8_t *x8, *x8s;              // [N][PF_Q] / [N] / [N][6144], [N][192]
  __bf16 *qkv, *q, *qf, *vt, *lat, *ex, *ixr; uint8_t *q8, *q8s, *o8, *o8s;           // [N][2624] [N][2048] [LH][N][576] [2][512][PF_VT] [LH][N][512] [N][1536]
  PfPeer* px[RANKS]; PfScratch* mlp;
  __bf16 *iq, *sw; float *iw, *score, *sg; int32_t* list; uint32_t* uni; PfPart* pl;          // long contexts: [N][32][128] index queries, [N][32] head weights, [N][kv_len] scores, [22 groups][N][2048] positions
};
#define PFK template <int Dummy = 0> __global__ __launch_bounds__(THREADS)
DEV void pf4(uint64_t w, float* f) { f[0] = bf_lo(uint32_t(w)); f[1] = bf_hi(uint32_t(w)); f[2] = bf_lo(uint32_t(w >> 32)); f[3] = bf_hi(uint32_t(w >> 32)); }
DEV uint64_t pk4(const float* f) { return uint64_t(bf_pair(f[0], f[1])) | (uint64_t(bf_pair(f[2], f[3])) << 32); }
DEV uint64_t ld_sys(const uint64_t* p) { return __scoped_atomic_load_n(glb(p), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM); }
DEV void st_sys(uint64_t* p, uint64_t v) { __scoped_atomic_store_n(glb(p), v, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM); }
DEV void flag_set(uint32_t* p, uint32_t tag) { __scoped_atomic_store_n(glb(p), tag, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM); }
DEV void flag_wait(const uint32_t* p, uint32_t tag) { while (__scoped_atomic_load_n(glb(p), __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != tag) __builtin_amdgcn_s_sleep(2); }

// ---- all-reduce
PFK void pf_push(PfBuf B, int rank, int N, uint32_t tag) {
  const int tok = blockIdx.x, S = (N + 7) / 8, d = tok / S, i = tok % S, tid = threadIdx.x;
  for (int k = 0; k < 3; k++) { const int w = tid + k * THREADS; st_sys(&B.px[d]->in[rank][i][w], B.part[size_t(tok) * PF_Q + w]); }
  drain(); bar();
  if (tid == 0) flag_set(&B.px[d]->in_f[rank][i], tag); }
PFK void pf_sum(PfBuf B, int rank, int N, uint32_t tag, int solo) {        // solo: one GPU plays 8 equal ranks (tests)
  const int S = (N + 7) / 8, i = blockIdx.x, tok = solo ? i : rank * S + i, tid = threadIdx.x; if (tok >= N) return;
  PfPeer* me = B.px[rank];
  if (!solo && tid < RANKS) flag_wait(&me->in_f[tid][i], tag);
  bar();
  for (int k = 0; k < 3; k++) { const int w = tid + k * THREADS; float s[4] = {0, 0, 0, 0}; uint64_t v[RANKS];
    for (int r = 0; r < RANKS; r++) v[r] = solo ? B.part[size_t(tok) * PF_Q + w] : ld_sys(&me->in[r][i][w]);
    for (int r = 0; r < RANKS; r++) { float f[4]; pf4(v[r], f); for (int j = 0; j < 4; j++) s[j] = r ? s[j] + f[j] : f[j]; }
    const uint64_t o = pk4(s); for (int r = 0; r < (solo ? 1 : RANKS); r++) st_sys(&B.px[solo ? rank : r]->sum[tok][w], o); }
  drain(); bar();
  if (tid < (solo ? 1 : RANKS)) flag_set(&B.px[solo ? rank : tid]->sum_f[tok], tag); }

// ---- layer boundary: residual, loop region, RMSNorm, MXFP8. cyc_close / cyc_open: cycle 0, 1 or -1. ids: embedding rows (first slot)
struct PfSeam { const float* nw; const uint32_t* ids; const __bf16* embed; int fresh, cyc_close, cyc_open; const __bf16* gw; float gb; };
PFK void pf_seam(PfBuf B, int rank, uint32_t tag, PfSeam P) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6; __shared__ float red[WAVES];
  if (!P.ids) { if (tid == 0) flag_wait(&B.px[rank]->sum_f[tok], tag); bar(); }
  const size_t at = size_t(tok) * PF_Q + tid; float v[3][4], ss = 0; const float beta = P.cyc_close >= 0 ? B.beta[tok] : 0;
  for (int k = 0; k < 3; k++) { const int w = tid + k * THREADS;
    pf4(P.ids ? ((const uint64_t*)(P.embed + size_t(P.ids[tok]) * HID))[w] : ld_sys(&B.px[rank]->sum[tok][w]), v[k]);
    if (!P.ids && !P.fresh) { float r[4]; pf4(B.res[at + k * THREADS], r); for (int j = 0; j < 4; j++) v[k][j] = bf_round(v[k][j] + r[j]); }
    if (P.cyc_close >= 0) { float z[4]; pf4(B.x0[at + k * THREADS], z); for (int j = 0; j < 4; j++) v[k][j] = bf_round(z[j] + bf_round(beta * bf_round(v[k][j] - z[j]))); }
    const uint64_t o = pk4(v[k]); B.res[at + k * THREADS] = o; if (P.cyc_open >= 0) B.x0[at + k * THREADS] = o;
    for (int j = 0; j < 4; j++) ss += v[k][j] * v[k][j]; }
  ss = wave_red(ss, 64, OpAdd()); if (lane == 0) red[wave] = ss;
  bar(); float mean = 0; for (int i = 0; i < WAVES; i++) mean += red[i]; mean /= float(HID); bar();
  if (P.cyc_open >= 0) { const float g = 1.f / sqrtf(mean + 1.1920928955078125e-7f); float d = 0;
    for (int k = 0; k < 3; k++) for (int j = 0; j < 4; j++) d += bf_round(v[k][j] * g) * float(P.gw[(tid + k * THREADS) * 4 + j]);
    d = wave_red(d, 64, OpAdd()); if (lane == 0) red[wave] = d; bar();
    if (tid == 0) { d = 0; for (int i = 0; i < WAVES; i++) d += red[i]; const float l = bf_round(bf_round(d) + P.gb); B.beta[tok] = bf_round(1.f / (1.f + expf(-l))); } bar(); }
  const float inv = 1.f / sqrtf(mean + 1e-5f);
  for (int k = 0; k < 3; k++) { const int w = tid + k * THREADS; float n[4], m = 0;
    for (int j = 0; j < 4; j++) { n[j] = bf_round(v[k][j] * inv * P.nw[4 * w + j]); m = fmaxf(m, fabsf(n[j])); }
    B.xbf[at + k * THREADS] = pk4(n); m = wave_red(m, 8, OpMax()); const uint32_t code = mx_code(m); const float s = mx_inv(code);
    ((uint32_t*)B.x8)[at + k * THREADS] = fp8x4(clamp8(n[0] * s), clamp8(n[1] * s), clamp8(n[2] * s), clamp8(n[3] * s));
    if ((w & 7) == 0) B.x8s[size_t(tok) * (HID / 32) + (w >> 3)] = uint8_t(code); } }

// ---- y[N][os] (from column oc) = x (MXFP8 [N][K]) * W^T. One wave = 16 A rows x 16 BT tokens. Buffers hold whole groups of 128 tokens.
// The limit is what a compute unit can read, not the matrix unit: big tiles, and one 16-byte read of scales for 4 steps (each g lane keeps its byte).
// Up to three matrices of the same input in one launch: blockIdx.x runs over the row tiles of all.
struct PfOut { MxW m; __bf16* y; int os, oc, tiles; };
struct PfJobs { PfOut j[3]; };
template <int K, int A, int BT> __global__ __launch_bounds__(64) void pf_gemm(const uint8_t* x8, const uint8_t* xs, PfJobs J) {
  int n = 0, bx = blockIdx.x; while (n < 2 && bx >= J.j[n].tiles) bx -= J.j[n++].tiles;
  const PfOut o = J.j[n]; const int lane = threadIdx.x, g = lane >> 4, r = lane & 15, row0 = bx * 16 * A, t0 = blockIdx.y * 16 * BT; constexpr int NS = K / 128; static_assert(NS % 4 == 0);
  const uint8_t *mw = (const uint8_t*)glb(o.m.w), *ms = (const uint8_t*)glb(o.m.s); v4f acc[A][BT]; for (auto& p : acc) for (auto& q : p) q = (v4f){0, 0, 0, 0};
  for (int st = 0; st < NS; st += 4) { v4i sa[A], sb[BT];
#pragma unroll
    for (int i = 0; i < A; i++) sa[i] = *(const v4i*)glb(ms + size_t(row0 + 16 * i + r) * (K / 32) + st * 4);
#pragma unroll
    for (int i = 0; i < BT; i++) sb[i] = *(const v4i*)glb(xs + size_t(t0 + 16 * i + r) * (K / 32) + st * 4);
#pragma unroll
    for (int d = 0; d < 4; d++) { const int k = (st + d) * 128 + 16 * g; v8i a[A], b[BT];
#pragma unroll
      for (int i = 0; i < A; i++) { const uint8_t* q = mw + size_t(row0 + 16 * i + r) * K + k; a[i].lo = *(const v4i*)glb(q); a[i].hi = *(const v4i*)glb(q + 64); }
#pragma unroll
      for (int i = 0; i < BT; i++) { const uint8_t* q = x8 + size_t(t0 + 16 * i + r) * K + k; b[i].lo = *(const v4i*)glb(q); b[i].hi = *(const v4i*)glb(q + 64); }
#pragma unroll
      for (int i = 0; i < A; i++)
#pragma unroll
        for (int j = 0; j < BT; j++) acc[i][j] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a[i], b[j], acc[i][j], 0, 0, 0, int(uint32_t(sa[i][d]) >> (8 * g)), 0, int(uint32_t(sb[j][d]) >> (8 * g))); } }
  for (int i = 0; i < A; i++) for (int j = 0; j < BT; j++) { const v4f c = acc[i][j]; const float f[4] = {c[0], c[1], c[2], c[3]};
    *(uint64_t*)(o.y + size_t(t0 + 16 * j + r) * o.os + o.oc + row0 + 16 * i + 4 * g) = pk4(f); } }
// same for a bf16 matrix and bf16 input (eh_proj)
template <int K> __global__ __launch_bounds__(64) void pf_gemm_bf(const __bf16* x, const __bf16* w, __bf16* y, int os) {
  const int lane = threadIdx.x, g = lane >> 4, r = lane & 15, row0 = blockIdx.x * 32, t0 = blockIdx.y * 32; constexpr int D = 4;
  v4f acc[2][2]; for (auto& p : acc) for (auto& q : p) q = (v4f){0, 0, 0, 0};
  for (int st = 0; st < K / 32; st += D) { v4i a[2][D], b[2][D];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int d = 0; d < D; d++) { const int k = (st + d) * 32 + 8 * g; a[i][d] = *(const v4i*)(w + size_t(row0 + 16 * i + r) * K + k); b[i][d] = *(const v4i*)(x + size_t(t0 + 16 * i + r) * K + k); }
#pragma unroll
    for (int d = 0; d < D; d++) for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) acc[i][j] = mfma_bf(a[i][d], b[j][d], acc[i][j]); }
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) { const v4f c = acc[i][j]; const float f[4] = {c[0], c[1], c[2], c[3]};
    *(uint64_t*)(y + size_t(t0 + 16 * j + r) * os + row0 + 16 * i + 4 * g) = pk4(f); } }

// ---- q: RMSNorm + MXFP8. kv: RMSNorm of the latent, RoPE of the key part, row into the cache (kvb = bank base)
PFK void pf_qkv(PfBuf B, const float* nq, const float* nkv, const float* cs, __bf16* kvb, int p0) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6; __shared__ float red[2][WAVES];
  const __bf16* src = B.qkv + size_t(tok) * QKV_ROWS; float q[4], ss = 0; pf4(((const uint64_t*)src)[tid], q); const float l = float(src[QL + tid]);
  for (int j = 0; j < 4; j++) ss += q[j] * q[j];
  ss = wave_red(ss, 64, OpAdd()); const float sl = wave_red(l * l, 64, OpAdd()); if (lane == 0) { red[0][wave] = ss; red[1][wave] = sl; }
  bar(); float a = 0, b = 0; for (int i = 0; i < WAVES; i++) { a += red[0][i]; b += red[1][i]; }
  a = 1.f / sqrtf(a / QL + 1e-5f); b = 1.f / sqrtf(b / KVL + 1e-5f); float m = 0;
  for (int j = 0; j < 4; j++) { q[j] = bf_round(q[j] * a * nq[4 * tid + j]); m = fmaxf(m, fabsf(q[j])); }
  m = wave_red(m, 8, OpMax()); const uint32_t code = mx_code(m); const float s = mx_inv(code);
  ((uint32_t*)B.q8)[size_t(tok) * (QL / 4) + tid] = fp8x4(clamp8(q[0] * s), clamp8(q[1] * s), clamp8(q[2] * s), clamp8(q[3] * s)); if ((tid & 7) == 0) B.q8s[size_t(tok) * (QL / 32) + (tid >> 3)] = uint8_t(code);
  __bf16* row = kvb + size_t(p0 + tok) * KV_DIM; ((uint16_t*)row)[tid] = uint16_t(bf_bits(l * b * nkv[tid]));
  if (tid < 32) { const float x = float(src[QL + KVL + 2 * tid]), y = float(src[QL + KVL + 2 * tid + 1]), c = cs[size_t(p0 + tok) * 64 + tid], n = cs[size_t(p0 + tok) * 64 + 32 + tid];
    ((uint32_t*)(row + KVL))[tid] = bf_pair(x * c - y * n, x * n + y * c); } }

// ---- q of (head, 16 tokens) -> 512 latent dims (x W_UK) and 64 rotated dims
PFK void pf_uk(PfBuf B, const __bf16* uk, const float* cs, int p0, int N) {
  const int h = blockIdx.x, t0 = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 63, g = lane >> 4, r = lane & 15, wave = tid >> 6; v4i b[6];
  const __bf16* q = B.q + size_t(t0 + r) * QL + h * QK; for (int i = 0; i < 6; i++) b[i] = *(const v4i*)(q + 32 * i + 8 * g);
  for (int k = 0; k < 4; k++) { const int row = (wave * 4 + k) * 16; v4f c = {0, 0, 0, 0}; v4i a[6];
    for (int i = 0; i < 6; i++) a[i] = *(const v4i*)(uk + (size_t(h) * KVL + row + r) * QNOPE + 32 * i + 8 * g);
    for (int i = 0; i < 6; i++) c = mfma_bf(a[i], b[i], c);
    const float f[4] = {c[0], c[1], c[2], c[3]}; *(uint64_t*)(B.qf + (size_t(h) * PF_N + t0 + r) * KV_DIM + row + 4 * g) = pk4(f); }
  const int t = t0 + (tid >> 4 >> 1), i = tid & 31; if (t >= N) return;      // rows past the chunk could read past the end of the RoPE table
  const uint32_t w = ((const uint32_t*)(B.q + size_t(t) * QL + h * QK + QNOPE))[i]; const float x = bf_lo(w), y = bf_hi(w), c = cs[size_t(p0 + t) * 64 + i], s = cs[size_t(p0 + t) * 64 + 32 + i];
  ((uint32_t*)(B.qf + (size_t(h) * PF_N + t) * KV_DIM + KVL))[i] = bf_pair(x * c - y * s, x * s + y * c); }
// ---- values of a bank, transposed: vt[dim][key], keys k0 .. of 8 a workgroup
template <int Dummy = 0> __global__ __launch_bounds__(64) void pf_vt(const __bf16* kvb, __bf16* vt) {
  const int d = blockIdx.x * 64 + threadIdx.x, k = blockIdx.y * 8; const uint16_t* s = (const uint16_t*)kvb + d; uint32_t v[8];
  for (int i = 0; i < 8; i++) v[i] = s[size_t(k + i) * KV_DIM];
  *(v4i*)(vt + size_t(d) * PF_VT + k) = (v4i){int(v[0] | v[1] << 16), int(v[2] | v[3] << 16), int(v[4] | v[5] << 16), int(v[6] | v[7] << 16)}; }

// ---- (head, 16 tokens) x all keys: bank A = rows 0 .. pos (cycle 1: of the paired cycle-0 slot), bank B (cycle 1 only) = own last 128
PFK void pf_attn(PfBuf B, const __bf16* ka, const __bf16* kb /*null: one bank*/, int p0) {
  __shared__ alignas(16) float sc[16][PF_VT];
  const int h = blockIdx.x, t0 = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 63, g = lane >> 4, r = lane & 15, wave = tid >> 6, p = p0 + t0;
  int KA = (p + 16 + 31) & ~31; if (KA > DSA_K) KA = DSA_K;
  const int fB = p > 127 ? (p - 127) & ~31 : 0; int KB = kb ? ((p + 16 + 31) & ~31) - fB : 0; if (KB > PF_VT - DSA_K) KB = PF_VT - DSA_K; const int NK = KA + KB;
  v4i b[18]; for (int i = 0; i < 18; i++) b[i] = *(const v4i*)(B.qf + (size_t(h) * PF_N + t0 + r) * KV_DIM + 32 * i + 8 * g);
  for (int kt = wave; kt < NK / 16; kt += WAVES) { const int k0 = kt * 16; const __bf16* s = (k0 < KA ? ka + size_t(k0 + r) * KV_DIM : kb + size_t(fB + k0 - KA + r) * KV_DIM) + 8 * g; v4i a[18]; v4f c = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 18; i++) a[i] = *(const v4i*)(s + 32 * i);
#pragma unroll
    for (int i = 0; i < 18; i++) c = mfma_bf(a[i], b[i], c);
    *(v4f*)&sc[r][k0 + 4 * g] = c * (1.0f / 16.0f); }
  bar();
  for (int t = 2 * wave; t < 2 * wave + 2; t++) { const int pos = p + t; auto ok = [&](int k) { if (k >= NK) return false; if (k < KA) return k <= pos; const int q = fB + k - KA; return q <= pos && q > pos - SWA_W; };
    float m = -INFINITY, z = 0; for (int k = lane; k < NK; k += 64) if (ok(k)) m = fmaxf(m, sc[t][k]);
    m = wave_red(m, 64, OpMax());
    for (int k = lane; k < NK; k += 64) { const float e = ok(k) ? expf(sc[t][k] - m) : 0.0f; z += e; sc[t][k] = e; }
    z = 1.0f / wave_red(z, 64, OpAdd()); for (int k = lane; k < NK; k += 64) sc[t][k] *= z; }
  bar();
  v4f o[4]; for (auto& q : o) q = (v4f){0, 0, 0, 0};
  for (int ks = 0; ks < NK / 32; ks++) { const int k0 = 32 * ks + 8 * g; const v4f u = *(const v4f*)&sc[r][k0], v = *(const v4f*)&sc[r][k0 + 4];
    const v4i pb = {int(bf_pair(u[0], u[1])), int(bf_pair(u[2], u[3])), int(bf_pair(v[0], v[1])), int(bf_pair(v[2], v[3]))};
    const __bf16* s = k0 < KA ? B.vt + k0 : B.vt + size_t(KVL) * PF_VT + fB + k0 - KA; v4i a[4];
#pragma unroll
    for (int q = 0; q < 4; q++) a[q] = *(const v4i*)(s + size_t((wave * 4 + q) * 16 + r) * PF_VT);
#pragma unroll
    for (int q = 0; q < 4; q++) o[q] = mfma_bf(a[q], pb, o[q]); }
  for (int q = 0; q < 4; q++) { const float f[4] = {o[q][0], o[q][1], o[q][2], o[q][3]}; *(uint64_t*)(B.lat + (size_t(h) * PF_N + t0 + r) * KVL + (wave * 4 + q) * 16 + 4 * g) = pk4(f); } }
// ---- latent x W_UV -> 256 values of (head, 16 tokens), MXFP8
PFK void pf_uv(PfBuf B, const __bf16* uv) {
  __shared__ alignas(16) float y[16][VH];
  const int h = blockIdx.x, t0 = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 63, g = lane >> 4, r = lane & 15, wave = tid >> 6; v4i b[16];
  for (int i = 0; i < 16; i++) b[i] = *(const v4i*)(B.lat + (size_t(h) * PF_N + t0 + r) * KVL + 32 * i + 8 * g);
  for (int k = 0; k < 2; k++) { const int row = (wave * 2 + k) * 16; v4i a[16]; v4f c = {0, 0, 0, 0};
    for (int i = 0; i < 16; i++) a[i] = *(const v4i*)(uv + (size_t(h) * VH + row + r) * KVL + 32 * i + 8 * g);
    for (int i = 0; i < 16; i++) c = mfma_bf(a[i], b[i], c);
    *(v4f*)&y[r][row + 4 * g] = c; }
  bar();
  const int t = tid >> 5, c = (tid & 31) * 8; float f[8], m = 0; for (int i = 0; i < 8; i++) { f[i] = bf_round(y[t][c + i]); m = fmaxf(m, fabsf(f[i])); }
  m = wave_red(m, 4, OpMax()); const uint32_t code = mx_code(m); const float s = mx_inv(code); uint32_t w[2]; for (int i = 0; i < 2; i++) w[i] = fp8x4(clamp8(f[4 * i] * s), clamp8(f[4 * i + 1] * s), clamp8(f[4 * i + 2] * s), clamp8(f[4 * i + 3] * s));
  ((uint64_t*)(B.o8 + size_t(t0 + t) * OK + h * VH))[tid & 31] = uint64_t(w[0]) | (uint64_t(w[1]) << 32); if ((c & 31) == 0) B.o8s[size_t(t0 + t) * (OK / 32) + h * 8 + (c >> 5)] = uint8_t(code); }
// ---- index keys (st_ixkey): LayerNorm of wk x8, RoPE on the first 64 dims, into the key cache of the slot's group
template <int Dummy = 0> __global__ __launch_bounds__(64) void pf_ixk(PfBuf B, const float* w, const float* bias, const float* cs, __bf16* keys, int p0) {
  const int tok = blockIdx.x, l = threadIdx.x, d = 2 * l; const uint32_t v = ((const uint32_t*)(B.ixr + size_t(tok) * IDX_D))[l]; float a = bf_lo(v), b = bf_hi(v);
  const float m = wave_red(a + b, 64, OpAdd()) / IDX_D; a -= m; b -= m; const float r = 1.0f / sqrtf(wave_red(a * a + b * b, 64, OpAdd()) / IDX_D + 1e-6f);
  a = a * r * w[d] + bias[d]; b = b * r * w[d + 1] + bias[d + 1];
  if (l < 32) { const float c = cs[size_t(p0 + tok) * 64 + l], s = cs[size_t(p0 + tok) * 64 + 32 + l], x = a * c - b * s, y = a * s + b * c; a = x; b = y; }
  ((uint32_t*)(keys + size_t(p0 + tok) * IDX_D))[l] = bf_pair(a, b); }
// ================================================================ contexts beyond 2048: every token reads its own 2048 best positions
// Same score as st_ixtop: sum over 32 heads of w_h * relu(q_h . k), exact top 2048 of positions 0 .. pos, ties: lowest position.
PFK void pf_ixw(PfBuf B, const __bf16* wp) {               // head weights of 16 tokens: weights_proj (32 x 6144) on the unquantised input
  __shared__ alignas(16) float red[WAVES][64][8];
  const int t0 = blockIdx.x * 16, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r = lane & 15; v4f y[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  for (int i = wave; i < HID / 32; i += WAVES) { const v4i b = *(const v4i*)((const __bf16*)B.xbf + size_t(t0 + r) * HID + 32 * i + 8 * g);
    for (int k = 0; k < 2; k++) y[k] = mfma_bf(*(const v4i*)(wp + size_t(16 * k + r) * HID + 32 * i + 8 * g), b, y[k]); }
  *(v4f*)&red[wave][lane][0] = y[0]; *(v4f*)&red[wave][lane][4] = y[1]; bar();
  const int t = tid >> 5, h = tid & 31, hr = h & 15, l = 16 * (hr >> 2) + t, k = (h >> 4) * 4 + (hr & 3); float s = 0; for (int w = 0; w < WAVES; w++) s += red[w][l][k];
  B.iw[size_t(t0 + t) * IDX_H + h] = s; }
template <int Dummy = 0> __global__ __launch_bounds__(64) void pf_ixrope(PfBuf B, const float* cs, int p0) {   // first 64 of a head's 128 dims
  const int tok = blockIdx.x, h = blockIdx.y * 2 + (threadIdx.x >> 5), i = threadIdx.x & 31; uint32_t* p = (uint32_t*)(B.iq + (size_t(tok) * IDX_H + h) * IDX_D) + i;
  const float c = cs[size_t(p0 + tok) * 64 + i], s = cs[size_t(p0 + tok) * 64 + 32 + i], a = bf_lo(*p), b = bf_hi(*p); *p = bf_pair(a * c - b * s, a * s + b * c); }
// Scores: 16 tokens x 1024 positions a workgroup. The tokens' 32 x 128 query values (128 KB) are read once into local memory instead of once per
// 64 positions, and a wave keeps 128 positions' keys in registers. Same operations in the same order as before: the scores are the same bits.
constexpr int SC_J = 8;                                  // tiles of 16 positions a wave
constexpr int SC_POS = WAVES * 16 * SC_J;
PFK void pf_score(PfBuf B, const __bf16* keys, size_t kvl) {
  __shared__ alignas(16) struct { v4i q[IDX_H][4][64]; float w[IDX_H][16]; } Q;       // q[h][32-dim step][lane]: exactly the B operand of one matrix instruction
  const int t0 = blockIdx.x * 16, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r = lane & 15; const size_t k0 = size_t(blockIdx.y) * SC_POS + wave * 16 * SC_J;
  v4i a[SC_J][4]; v4f s[SC_J];
#pragma unroll
  for (int j = 0; j < SC_J; j++) { s[j] = (v4f){0, 0, 0, 0}; const size_t k = k0 + 16 * j + r;
#pragma unroll
    for (int i = 0; i < 4; i++) a[j][i] = *(const v4i*)(keys + (k < kvl ? k : 0) * IDX_D + 32 * i + 8 * g); }
  { v4i b[IDX_H / WAVES][4]; float w[IDX_H / WAVES];     // 4 heads a wave
#pragma unroll
    for (int n = 0; n < IDX_H / WAVES; n++) { const int h = wave * (IDX_H / WAVES) + n; w[n] = B.iw[size_t(t0 + r) * IDX_H + h];
#pragma unroll
      for (int i = 0; i < 4; i++) b[n][i] = *(const v4i*)(B.iq + (size_t(t0 + r) * IDX_H + h) * IDX_D + 8 * g + 32 * i); }
#pragma unroll
    for (int n = 0; n < IDX_H / WAVES; n++) { const int h = wave * (IDX_H / WAVES) + n; if (g == 0) Q.w[h][r] = w[n];
#pragma unroll
      for (int i = 0; i < 4; i++) Q.q[h][i][lane] = b[n][i]; } }
  bar();
  for (int h = 0; h < IDX_H; h++) { v4i b[4]; const float w = Q.w[h][r];
#pragma unroll
    for (int i = 0; i < 4; i++) b[i] = Q.q[h][i][lane];
#pragma unroll
    for (int j = 0; j < SC_J; j++) { v4f y = {0, 0, 0, 0};
#pragma unroll
      for (int i = 0; i < 4; i++) y = mfma_bf(a[j][i], b[i], y);
#pragma unroll
      for (int z = 0; z < 4; z++) { const float yz = y[z]; s[j][z] += fmaxf(yz, 0.0f) * w; } } }
#pragma unroll
  for (int j = 0; j < SC_J; j++) { const size_t k = k0 + 16 * j + 4 * g; if (k + 3 < kvl) *(v4f*)(B.score + size_t(t0 + r) * kvl + k) = s[j]; } }
DEV uint32_t pf_key(float f) { const uint32_t u = f2u(f + 0.0f); return u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u); }     // unsigned order = float order
PFK void pf_top(PfBuf B, int32_t* list, size_t kvl, int p0) {  // one token: radix select on the score bits (4 x 8 bits), then positions in ascending order
  constexpr int NWD = 4096;                              // bitmap words: 131072 positions
  __shared__ uint32_t hist[256], gt[NWD], eq[NWD], cnt[THREADS]; __shared__ int pick[2];
  const int tok = blockIdx.x, tid = threadIdx.x, n = p0 + tok + 1; const float* sc = B.score + size_t(tok) * kvl; int32_t* out = list + size_t(tok) * DSA_K;
  if (n <= DSA_K) { for (int i = tid; i < n; i += THREADS) out[i] = i; return; }
  for (int i = tid; i < NWD; i += THREADS) gt[i] = eq[i] = 0;
  uint32_t pre = 0; int need = DSA_K;
  for (int sh = 24; sh >= 0; sh -= 8) {
    if (tid < 256) hist[tid] = 0; bar();
    for (int i = tid; i < n; i += THREADS) { const uint32_t k = pf_key(sc[i]); if (sh == 24 || (k >> (sh + 8)) == pre) __scoped_atomic_fetch_add(&hist[(k >> sh) & 255], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); }
    bar();
    if (tid == 0) { int c = 0, b = 255; while (b > 0 && c + int(hist[b]) < need) c += hist[b--]; pick[0] = b; pick[1] = need - c; }
    bar(); pre = (pre << 8) | uint32_t(pick[0]); need = pick[1]; bar(); }
  for (int i = tid; i < n; i += THREADS) { const uint32_t k = pf_key(sc[i]); if (k >= pre) __scoped_atomic_fetch_or(k > pre ? &gt[i >> 5] : &eq[i >> 5], 1u << (i & 31), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); }
  bar();
  // words of thread tid: 8 tid .. 8 tid + 7. First the ties (keep the first `need`), then all positions.
  auto prefix = [&](int v) { cnt[tid] = v; bar(); for (int o = 1; o < THREADS; o <<= 1) { const uint32_t w = tid >= o ? cnt[tid - o] : 0; bar(); cnt[tid] += w; bar(); } const int r = int(cnt[tid]) - v; bar(); return r; };
  int c = 0; for (int i = 0; i < 8; i++) c += __builtin_popcount(eq[8 * tid + i]); int at = prefix(c);
  c = 0; for (int i = 0; i < 8; i++) { uint32_t e = eq[8 * tid + i], keep = 0; while (e) { const uint32_t b = e & -e; if (at++ < need) keep |= b; e ^= b; } gt[8 * tid + i] |= keep; c += __builtin_popcount(gt[8 * tid + i]); }
  at = prefix(c); for (int i = 0; i < 8; i++) { uint32_t e = gt[8 * tid + i]; while (e) { const int b = __builtin_ctz(e); if (at < DSA_K) out[at] = (8 * tid + i) * 32 + b; at++; e &= e - 1; } } }
#ifndef PF_VW
#define PF_VW 1
#endif
// 8 x 8 transpose of bf16 across the 8 lanes that share lane >> 3: in = 8 dims of key (lane & 7), out = keys 0 .. 7 of dim (lane & 7). 20 ops.
struct Tr8 { uint32_t sel; bool hi; };                     // hi: lane bit 1
DEV Tr8 tr8_init(int lane) { return {lane & 1 ? 0x03020706u : 0x05040100u, bool(lane & 2)}; }
DEV v4i tr8(v4i x, Tr8 t) { uint32_t d[4];
#pragma unroll
  for (int i = 0; i < 4; i++) d[i] = __builtin_amdgcn_perm(__builtin_amdgcn_mov_dpp(uint32_t(x[i]), 0xB1, 15, 15, true), uint32_t(x[i]), t.sel);        // neighbour lane, 16-bit halves
#pragma unroll
  for (int i = 0; i < 4; i += 2) { const uint32_t a = d[i], b = d[i + 1], fa = __builtin_amdgcn_mov_dpp(a, 0x4E, 15, 15, true), fb = __builtin_amdgcn_mov_dpp(b, 0x4E, 15, 15, true); d[i] = t.hi ? fb : a; d[i + 1] = t.hi ? b : fa; }   // lanes 2 apart
#pragma unroll
  for (int i = 0; i < 2; i++) { const uint32_t c = d[i], e = d[i + 2]; d[i + 2] = __builtin_amdgcn_update_dpp(e, c, 0x104, 15, 5, false); d[i] = __builtin_amdgcn_update_dpp(c, e, 0x114, 15, 10, false); }   // 4 apart; the mask counts blocks of 4 lanes (measured)
  return v4i{int(d[0]), int(d[1]), int(d[2]), int(d[3])}; }
// Four neighbouring tokens pick mostly the same positions: every key row is read once for all four, over the UNION of their lists.
// union entry: position | (mask of the tokens that listed it) << 17; [0] = how many. Exact: a key a token did not list gets weight 0.
constexpr int UNI = 4 * DSA_K + 1, UK = 4 * DSA_K + SWA_W + 32;                      // UK: union + own last rows, rounded up to 32
PFK void pf_union(const int32_t* list, uint32_t* uni, int p0, int N, int S) {          // S = 1, 2 or 4 tokens a workgroup
  constexpr int NWD = 4096; __shared__ uint32_t bit[4][NWD], cnt[THREADS]; const int t0 = blockIdx.x * S, tid = threadIdx.x; uint32_t* out = uni + size_t(blockIdx.x) * UNI;
  for (int i = tid; i < NWD; i += THREADS) for (auto& b : bit) b[i] = 0;
  bar();
  for (int t = 0; t < S && t0 + t < N; t++) { const int n = p0 + t0 + t + 1 < DSA_K ? p0 + t0 + t + 1 : DSA_K; const int32_t* s = list + size_t(t0 + t) * DSA_K;
    for (int i = tid; i < n; i += THREADS) __scoped_atomic_fetch_or(&bit[t][s[i] >> 5], 1u << (s[i] & 31), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); }
  bar(); auto any = [&](int w) { return bit[0][w] | bit[1][w] | bit[2][w] | bit[3][w]; };
  int c = 0; for (int i = 0; i < 8; i++) c += __builtin_popcount(any(8 * tid + i));
  cnt[tid] = c; bar(); for (int o = 1; o < THREADS; o <<= 1) { const uint32_t w = tid >= o ? cnt[tid - o] : 0; bar(); cnt[tid] += w; bar(); }
  int at = int(cnt[tid]) - c; if (tid == THREADS - 1) out[0] = cnt[tid];
  for (int i = 0; i < 8; i++) { const int w = 8 * tid + i; uint32_t e = any(w); while (e) { const int b = __builtin_ctz(e); e &= e - 1; uint32_t m = 0; for (int t = 0; t < 4; t++) m |= (bit[t][w] >> b & 1) << t; out[1 + at++] = uint32_t(w * 32 + b) | m << 17; } } }
// four tokens x 8 heads = 32 rows: bank A = listed rows (cycle 1: of the paired slot), bank B (cycle 1) = own last 128 rows
PFK void pf_attn_sel(PfBuf B, const __bf16* ka, const __bf16* kb, const uint32_t* uni, int p0, int N, int TG, int SG) {      // SG workgroups share the keys of a group; their parts are joined by pf_join
  __shared__ uint32_t pos[UK]; __shared__ float red[WAVES][2][64], rm[32], rz[32];
  const int grp = blockIdx.x, t0 = grp * TG, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r = lane & 15, h8 = r & 7, NT = N - t0 < TG ? N - t0 : TG, p = p0 + t0;
  uni += size_t(grp) * UNI; const int nA = uni[0], lo = p + 1 > SWA_W ? p + 1 - SWA_W : 0, all = nA + (kb ? p + NT - lo : 0), a32 = (all + 31) / 32, k0 = 32 * (a32 * int(blockIdx.y) / SG), k1 = 32 * (a32 * (int(blockIdx.y) + 1) / SG), NK = (all < k1 ? all : k1) - k0, n32 = (k1 - k0) / 32;
  for (int l = tid; l < 32 * n32; l += THREADS) { uint32_t e = 0; const int i = k0 + l;
    if (i < nA) e = uni[1 + i]; else if (i < all) { const int q = lo + i - nA; for (int t = 0; t < NT; t++) if (q <= p + t && q > p + t - SWA_W) e |= 1u << (17 + t); e |= uint32_t(q) | 1u << 31; }
    pos[l] = e; }
  bar();
  auto row = [&](int k) { const uint32_t e = pos[k]; return (e >> 31 ? kb : ka) + size_t(e & 0x1ffffu) * KV_DIM; };
  float* S = B.sg + size_t(grp) * 32 * UK + k0; __bf16* W = B.sw + size_t(grp) * 32 * UK + k0;      // [32 rows][keys]: scores, then weights
  { v4i b[2][18]; float m[2] = {-INFINITY, -INFINITY};
    for (int j = 0; j < 2; j++) for (int i = 0; i < 18; i++) b[j][i] = *(const v4i*)(B.qf + (size_t(h8) * PF_N + t0 + 2 * j + (r >> 3)) * KV_DIM + 32 * i + 8 * g);
    for (int kt = wave; kt < 2 * n32; kt += WAVES) { const __bf16* s = row(kt * 16 + r) + 8 * g; v4i a[18]; v4f c[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}}; const int k = kt * 16 + 4 * g;
#pragma unroll
      for (int i = 0; i < 18; i++) a[i] = *(const v4i*)(s + 32 * i);
#pragma unroll
      for (int i = 0; i < 18; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) c[j] = mfma_bf(a[i], b[j][i], c[j]);
#pragma unroll
      for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) { c[j][i] = pos[k + i] >> (17 + 2 * j + (r >> 3)) & 1 ? c[j][i] * (1.0f / 16.0f) : -INFINITY; m[j] = fmaxf(m[j], c[j][i]); }
        *(v4f*)(S + size_t(16 * j + r) * UK + k) = c[j]; } }
    red[wave][0][lane] = m[0]; red[wave][1][lane] = m[1]; }
  bar(); if (tid < 32) { float m = -INFINITY; for (int w = 0; w < WAVES; w++) for (int q = 0; q < 4; q++) m = fmaxf(m, red[w][tid >> 4][16 * q + (tid & 15)]); rm[tid] = m; }
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_WRKGRP); bar(); __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP);
  for (int q = wave; q < 32; q += WAVES) { const float m = rm[q]; float z = 0; if ((q & 15) >> 3 < NT - 2 * (q >> 4)) for (int k = 4 * lane; k < 32 * n32; k += 256) { v4f e = *(const v4f*)(S + size_t(q) * UK + k);
#pragma unroll
        for (int i = 0; i < 4; i++) { e[i] = expf(e[i] - m); z += e[i]; }
        *(uint64_t*)(W + size_t(q) * UK + k) = uint64_t(bf_pair(e[0], e[1])) | uint64_t(bf_pair(e[2], e[3])) << 32; }
    z = wave_red(z, 64, OpAdd()); if (lane == 0) rz[q] = 1.0f / z; }
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_WRKGRP); bar(); __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP);
  // values: wave = 64 latent dims in tiles of 16, tile (16 dims x 32 keys) x (32 keys x 16 rows); the keys' rows come transposed
  v4f o[2][4]; for (auto& u : o) for (auto& q : u) q = (v4f){0, 0, 0, 0}; const Tr8 tr = tr8_init(lane);
  auto load = [&](int kt, v4i* v) { const __bf16* s = row(32 * kt + 8 * g + h8) + wave * 64 + (r & 8);
#pragma unroll
    for (int q = 0; q < 4; q++) v[q] = *(const v4i*)(s + 16 * q);
#pragma unroll
    for (int j = 0; j < 2; j++) v[4 + j] = *(const v4i*)(W + size_t(16 * j + r) * UK + 32 * kt + 8 * g); };
  v4i cur[PF_VW][6]; auto fetch = [&](int kt, v4i (&w)[PF_VW][6]) {
#pragma unroll
    for (int u = 0; u < PF_VW; u++) load(kt + u < n32 ? kt + u : 0, w[u]); };
  fetch(0, cur);
  for (int kt = 0; kt < n32; kt += PF_VW) { v4i nxt[PF_VW][6]; if (kt + PF_VW < n32) fetch(kt + PF_VW, nxt);
#pragma unroll
    for (int u = 0; u < PF_VW; u++) { if (kt + u >= n32) for (int j = 0; j < 2; j++) cur[u][4 + j] = v4i{0, 0, 0, 0};
#pragma unroll
      for (int q = 0; q < 4; q++) { const v4i a = tr8(cur[u][q], tr);
#pragma unroll
        for (int j = 0; j < 2; j++) o[j][q] = mfma_bf(a, cur[u][4 + j], o[j][q]); } }
    if (kt + PF_VW < n32) {
#pragma unroll
      for (int u = 0; u < PF_VW; u++)
#pragma unroll
        for (int q = 0; q < 6; q++) cur[u][q] = nxt[u][q]; } }
  if (SG > 1) { PfPart& P = B.pl[size_t(grp) * SG + blockIdx.y];      // one token: f32 parts and their weight (log of the sum of exponentials)
    if (r < NT * LH) { for (int q = 0; q < 4; q++) *(v4f*)&P.o[r][(wave * 4 + q) * 16 + 4 * g] = o[0][q] * rz[r]; if (tid < LH) P.lz[tid] = rm[tid] - logf(rz[tid]); }
    return; }
  for (int j = 0; j < 2; j++) if (2 * j + (r >> 3) < NT) { const float z = rz[16 * j + r];
    for (int q = 0; q < 4; q++) { const float f[4] = {o[j][q][0] * z, o[j][q][1] * z, o[j][q][2] * z, o[j][q][3] * z}; *(uint64_t*)(B.lat + (size_t(h8) * PF_N + t0 + 2 * j + (r >> 3)) * KVL + (wave * 4 + q) * 16 + 4 * g) = pk4(f); } } }
PFK void pf_join(PfBuf B, int SG) {                         // one token: latent = sum over the parts, weighted by their share of the softmax
  const int tok = blockIdx.x, tid = threadIdx.x; const PfPart* P = B.pl + size_t(tok) * SG;
  for (int h = 0; h < LH; h++) { float m = -INFINITY, z = 0, f[2] = {0, 0}; for (int s = 0; s < SG; s++) m = fmaxf(m, P[s].lz[h]);
    for (int s = 0; s < SG; s++) { const float w = expf(P[s].lz[h] - m); z += w; if (tid < KVL / 2) for (int i = 0; i < 2; i++) f[i] += w * P[s].o[h][2 * tid + i]; }
    if (tid < KVL / 2) ((uint32_t*)(B.lat + (size_t(h) * PF_N + tok) * KVL))[tid] = bf_pair(f[0] / z, f[1] / z); } }
// ---- draft layer input of this rank: enorm(embedding of the NEXT token) or hnorm(normed hidden state), 1536 columns
PFK void pf_eh(PfBuf B, HeadEnv e, int rank, const uint32_t* next) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6; __shared__ float red[WAVES]; uint32_t* o = (uint32_t*)(B.ex + size_t(tok) * EH_K);
  if (rank < RANKS / 2) { const uint32_t* s = (const uint32_t*)(e.enormed + size_t(next[tok]) * EH_K); o[tid] = s[tid]; if (tid < 256) o[512 + tid] = s[512 + tid]; return; }
  const uint64_t* x = B.xbf + size_t(tok) * PF_Q; float ss = 0; for (int k = 0; k < 3; k++) { float f[4]; pf4(x[tid + k * THREADS], f); for (float q : f) ss += q * q; }
  ss = wave_red(ss, 64, OpAdd()); if (lane == 0) red[wave] = ss; bar(); ss = 0; for (float q : red) ss += q; ss = 1.f / sqrtf(ss / float(HID) + 1e-5f);
  const int k0 = (rank - RANKS / 2) * EH_K; const uint32_t* s = (const uint32_t*)x + k0 / 2;
  for (int k = 0; k < 2; k++) { const int i = tid + k * THREADS; if (i < EH_K / 2) o[i] = bf_pair(bf_lo(s[i]) * ss * e.hnorm[k0 + 2 * i], bf_hi(s[i]) * ss * e.hnorm[k0 + 2 * i + 1]); } }

// ================================================================ host side: one object a GPU, called with that device current
#ifdef PF_TIME                                            // build flag for tests only: waits after every stage, so the sum is more than a normal run
#include <chrono>
#include <map>
#include <string>
#define PFT(name) do { if (rank == 0) pf_lap(st, name); } while (0)
inline std::map<std::string, double>& pf_laps() { static std::map<std::string, double> m; return m; }
inline void pf_lap(hipStream_t st, const char* n) { static auto t0 = std::chrono::steady_clock::now(); hipStreamSynchronize(st); auto t = std::chrono::steady_clock::now(); pf_laps()[n] += std::chrono::duration<double>(t - t0).count(); t0 = t; }
#else
#define PFT(name)
#endif
struct Prefill {
  PfBuf B{}; EngineEnv env{}; const EngineEnv* denv = nullptr; int rank = 0, solo = 0; hipStream_t st = nullptr;
  template <class X> static X* get(size_t n, bool unc = false) { void* p = nullptr; const hipError_t e = unc ? hipExtMallocWithFlags(&p, n * sizeof(X), hipDeviceMallocUncached) : hipMalloc(&p, n * sizeof(X)); if (e != hipSuccess || hipMemset(p, 0, n * sizeof(X)) != hipSuccess) throw std::runtime_error("prefill: out of GPU memory"); return (X*)p; }
  void init(const EngineEnv& e, const EngineEnv* de, hipStream_t s, PfPeer* const* peers, bool one) {     // e: host copy; peers[r] mapped here
    env = e; denv = de; st = s; rank = e.rank; solo = one; constexpr size_t N = PF_N; for (int r = 0; r < RANKS; r++) B.px[r] = peers[one ? rank : r];
    B.res = get<uint64_t>(N * PF_Q); B.x0 = get<uint64_t>(N * PF_Q); B.xbf = get<uint64_t>(N * PF_Q); B.part = get<uint64_t>(N * PF_Q); B.beta = get<float>(N); B.x8 = get<uint8_t>(N * HID); B.x8s = get<uint8_t>(N * HID / 32);
    B.qkv = get<__bf16>(N * QKV_ROWS); B.q = get<__bf16>(N * QL); B.qf = get<__bf16>(LH * N * KV_DIM); B.vt = get<__bf16>(2 * size_t(KVL) * PF_VT); B.lat = get<__bf16>(LH * N * KVL); B.ex = get<__bf16>(N * EH_K); B.ixr = get<__bf16>(N * IDX_D);
    if (e.attn.ixk) { B.iq = get<__bf16>(N * IDX_H * IDX_D); B.iw = get<float>(N * IDX_H); B.score = get<float>(N * e.attn.kv_len); B.list = get<int32_t>(size_t(GROUPS) * N * DSA_K); B.uni = get<uint32_t>(size_t(GROUPS) * (N / 4) * UNI); B.sg = get<float>(N * 8 * UK); B.sw = get<__bf16>(N * 8 * UK); B.pl = get<PfPart>(256); if (e.attn.kv_len > 131072 || e.attn.kv_len % 512) throw std::runtime_error("prefill: kv_len must be a multiple of 512, at most 131072"); }
    B.q8 = get<uint8_t>(N * QL); B.q8s = get<uint8_t>(N * QL / 32); B.o8 = get<uint8_t>(N * OK); B.o8s = get<uint8_t>(N * OK / 32); B.mlp = get<PfScratch>(1); }
  void reduce(int N, uint32_t tag) { const int S = (N + 7) / 8; if (!solo) pf_push<><<<N, THREADS, 0, st>>>(B, rank, N, tag); pf_sum<><<<solo ? N : S, THREADS, 0, st>>>(B, rank, N, tag, solo); PFT("reduce"); }
  void attention(const LayerW& L, int bank, int pair, int N, int p0) {
    const int G4 = (N + 63) / 64, H16 = (N + 15) / 16; const size_t BK = env.attn.kv_len * KV_DIM; __bf16* own = env.attn.kv + bank * BK; const __bf16* a = pair >= 0 ? env.attn.kv + pair * BK : own; const int nk = (p0 + N + 7) / 8;
    const bool ixs = env.attn.ixk && L.has_index && pair < 0; const PfJobs in{{{L.q_a, B.qkv, QKV_ROWS, 0, QL / 64}, {L.kv_a, B.qkv, QKV_ROWS, QL, KV_DIM / 64}, {L.ix_wk, B.ixr, IDX_D, 0, IDX_D / 64}}};
    if (N > 256) pf_gemm<HID, 4, 4><<<dim3((QL + KV_DIM + (ixs ? IDX_D : 0)) / 64, G4), 64, 0, st>>>(B.x8, B.x8s, in);
    else { PfJobs s = in; for (auto& o : s.j) o.tiles *= 2; pf_gemm<HID, 2, 2><<<dim3((QL + KV_DIM + (ixs ? IDX_D : 0)) / 32, (N + 31) / 32), 64, 0, st>>>(B.x8, B.x8s, s); }      // few tokens: small tiles, or most compute units idle
    if (ixs) { const int l = stored_layer(bank), g = bank >= SLOTS ? GROUPS - 1 : l < 3 ? l : (l - 2) / 4 + 2;
      pf_ixk<><<<N, 64, 0, st>>>(B, L.ix_kn_w, L.ix_kn_b, env.attn.cos_sin, env.attn.ixk + size_t(g) * env.attn.kv_len * IDX_D, p0); }
    PFT("q_a kv_a wk"); const bool sel = p0 + N > DSA_K; if (sel && !env.attn.ixk) throw std::runtime_error("prefill: more than 2048 tokens needs index keys");
    pf_qkv<><<<N, THREADS, 0, st>>>(B, L.n_q, L.n_kv, env.attn.cos_sin, own, p0);
    pf_gemm<QL, 8, 4><<<dim3(LH * QK / 128, G4), 64, 0, st>>>(B.q8, B.q8s, PfJobs{{{L.q_b, B.q, QL, 0, LH * QK / 128}}}); pf_uk<><<<dim3(LH, H16), THREADS, 0, st>>>(B, L.w_uk, env.attn.cos_sin, p0, N);
    PFT("q_b uk"); if (sel) { const int S = N <= 256 ? 1 : N <= 512 ? 2 : 4, SG = p0 < DSA_K || N > 128 ? 1 : N > 64 ? 2 : 4;      // few tokens: one a workgroup, so that no compute unit is idle while one walks a long union
      const int b = pair >= 0 ? pair : bank, l = stored_layer(b), g = bank >= SLOTS ? GROUPS - 1 : l < 3 ? l : (l - 2) / 4 + 2; int32_t* list = B.list + size_t(g) * PF_N * DSA_K; uint32_t* uni = B.uni + size_t(g) * (PF_N / 4) * UNI; const size_t kvl = env.attn.kv_len;
      if (L.has_index && pair < 0) { pf_gemm<QL, 8, 4><<<dim3(IDX_H * IDX_D / 128, G4), 64, 0, st>>>(B.q8, B.q8s, PfJobs{{{L.ix_wq, B.iq, IDX_H * IDX_D, 0, IDX_H * IDX_D / 128}}}); pf_ixrope<><<<dim3(N, IDX_H / 2), 64, 0, st>>>(B, env.attn.cos_sin, p0);
        pf_ixw<><<<H16, THREADS, 0, st>>>(B, L.ix_wp); PFT("index query"); pf_score<><<<dim3(H16, (p0 + N + SC_POS - 1) / SC_POS), THREADS, 0, st>>>(B, env.attn.ixk + size_t(g) * kvl * IDX_D, kvl); PFT("index score"); pf_top<><<<N, THREADS, 0, st>>>(B, list, kvl, p0); pf_union<><<<(N + S - 1) / S, THREADS, 0, st>>>(list, uni, p0, N, S); PFT("index top"); }
      pf_attn_sel<><<<dim3((N + S - 1) / S, SG), THREADS, 0, st>>>(B, a, pair >= 0 ? own : nullptr, uni, p0, N, S, SG); if (SG > 1) pf_join<><<<N, THREADS, 0, st>>>(B, SG); }
    else {
    pf_vt<><<<dim3(KVL / 64, nk), 64, 0, st>>>(a, B.vt); if (pair >= 0) pf_vt<><<<dim3(KVL / 64, nk), 64, 0, st>>>(own, B.vt + size_t(KVL) * PF_VT);
    pf_attn<><<<dim3(LH, H16), THREADS, 0, st>>>(B, a, pair >= 0 ? own : nullptr, p0); }
    PFT("attention"); pf_uv<><<<dim3(LH, H16), THREADS, 0, st>>>(B, L.w_uv);
    pf_gemm<OK, 8, 4><<<dim3(HID / 128, G4), 64, 0, st>>>(B.o8, B.o8s, PfJobs{{{L.o, (__bf16*)B.part, HID, 0, HID / 128}}}); PFT("uv o"); }
#ifdef PF_TIME
  void mlp(int l, int N) { const MlpW& h = env.mlp[l]; const MlpW* wp = &denv->mlp[l]; const __bf16* x = (const __bf16*)B.xbf; __bf16* out = (__bf16*)B.part;      // the launches of pf_mlp, one by one
    if (h.dense) pf_dense_k<<<PF_E, THREADS, 0, st>>>(N, B.mlp); else { pf_router_k<<<CTAS, THREADS, 0, st>>>(h.router, x, N, B.mlp); pf_pick_k<<<CTAS, THREADS, 0, st>>>(h.rbias, N, B.mlp); } PFT("mlp route");
    pf_ug_k<<<CTAS, THREADS, 0, st>>>(wp, B.x8, B.x8s, N, B.mlp); PFT("mlp gate/up"); pf_down_k<<<CTAS, THREADS, 0, st>>>(wp, N, B.mlp, out); PFT("mlp down"); }
#else
  void mlp(int l, int N) { if (pf_mlp(&denv->mlp[l], env.mlp[l], (const __bf16*)B.xbf, B.x8, B.x8s, N, (__bf16*)B.part, B.mlp, st) != hipSuccess) throw std::runtime_error("pf_mlp"); }
#endif
  // rows [p0, p0 + N) of every bank, draft layer included. ids: this GPU's prompt copy (ids[p0 + N] must exist). tag: counts up by 256 a call
  void run(const uint32_t* ids, int p0, int N, uint32_t tag) {
    PfSeam P{}; P.embed = env.seam.embed; auto seam = [&](const float* nw, uint32_t t) { P.nw = nw; pf_seam<><<<N, THREADS, 0, st>>>(B, rank, t, P); PFT("seam"); };
    for (int s = 0; s < SLOTS; s++) { const int l = stored_layer(s); const LayerW& L = env.layer[l]; P.ids = s ? nullptr : ids + p0; P.cyc_close = s == 54 ? 0 : s == 82 ? 1 : -1; P.cyc_open = s == 26 ? 0 : s == 54 ? 1 : -1;
      if (P.cyc_open >= 0) { P.gw = env.seam.gate_w[P.cyc_open]; P.gb = env.seam.gate_b[P.cyc_open]; }
      seam(L.n_in, tag); attention(L, s, is_cycle1(s) ? s - 28 : -1, N, p0); reduce(N, ++tag); P = PfSeam{}; P.embed = env.seam.embed; P.cyc_close = P.cyc_open = -1;
      seam(L.n_post, tag); mlp(l, N); reduce(N, ++tag); }
    seam(env.norm_final.n_in, tag); pf_eh<><<<N, THREADS, 0, st>>>(B, env.head, rank, ids + p0 + 1); pf_gemm_bf<EH_K><<<dim3(HID / 32, (N + 31) / 32), 64, 0, st>>>(B.ex, env.head.eh, (__bf16*)B.part, HID); reduce(N, ++tag);
    P.fresh = 1; seam(env.layer[STORED].n_in, tag); attention(env.layer[STORED], SLOTS, -1, N, p0); }        // the draft layer's output is not needed: only its KV rows
};
