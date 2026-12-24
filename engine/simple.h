// engine/simple.h: a slow, simple, correct version of every stage of batch.h, made from m12's reader (prefill.h and pf_mlp.h). For checking: put your
// kernel in its place and compare. S must be a multiple of 16 here.
#pragma once
#include "batch.h"
#include "prefill.h"
#include "row_attention.h"
namespace simple {
template <class X> struct P8 { X* p[RANKS]; };
// ---- 1, 9: parts [8][S][6144] in rank order -> bf16, residual, loop region, RMSNorm, MXFP8 (pf_seam)
struct Seam { const float* nw; const __bf16* embed; const __bf16* parts; int close, open; const __bf16* gw; float gb; };
PFK void seam_k(Call2 C, Buf2 B, Seam P, int fan, P8<uint8_t> a8, P8<uint8_t> a8s, P8<__bf16> axbf) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, all = C.rank * C.S + tok; __shared__ float red[WAVES]; const bool pad = C.own_pos[tok] < 0;
  const size_t at = size_t(tok) * PF_Q + tid; float v[3][4], ss = 0; const float beta = P.close ? B.beta[tok] : 0; auto *res = (uint64_t*)B.res, *x0 = (uint64_t*)B.x0;
  for (int k = 0; k < 3; k++) { const int w = tid + k * THREADS;
    if (pad) for (int j = 0; j < 4; j++) v[k][j] = 0;
    else if (P.embed) pf4(((const uint64_t*)(P.embed + size_t(C.row[all].token) * HID))[w], v[k]);
    else { for (int p = 0; p < 8; p++) { float f[4]; pf4(((const uint64_t*)P.parts)[(size_t(p) * C.S + tok) * PF_Q + w], f); for (int j = 0; j < 4; j++) v[k][j] = p ? v[k][j] + f[j] : f[j]; }
      float r[4]; pf4(res[at + k * THREADS], r); for (int j = 0; j < 4; j++) v[k][j] = bf_round(bf_round(v[k][j]) + r[j]); }
    if (P.close) { float z[4]; pf4(x0[at + k * THREADS], z); for (int j = 0; j < 4; j++) v[k][j] = bf_round(z[j] + bf_round(beta * bf_round(v[k][j] - z[j]))); }
    const uint64_t o = pk4(v[k]); res[at + k * THREADS] = o; if (P.open) x0[at + k * THREADS] = o;
    for (int j = 0; j < 4; j++) ss += v[k][j] * v[k][j]; }
  ss = wave_red(ss, 64, OpAdd()); if (lane == 0) red[wave] = ss;
  bar(); float mean = 0; for (int i = 0; i < WAVES; i++) mean += red[i]; mean /= float(HID); bar();
  if (P.open) { const float g = 1.f / sqrtf(mean + 1.1920928955078125e-7f); float d = 0;
    for (int k = 0; k < 3; k++) for (int j = 0; j < 4; j++) d += bf_round(v[k][j] * g) * float(P.gw[(tid + k * THREADS) * 4 + j]);
    d = wave_red(d, 64, OpAdd()); if (lane == 0) red[wave] = d; bar();
    if (tid == 0) { d = 0; for (int i = 0; i < WAVES; i++) d += red[i]; const float l = bf_round(bf_round(d) + P.gb); B.beta[tok] = bf_round(1.f / (1.f + expf(-l))); } bar(); }
  const float inv = 1.f / sqrtf(mean + 1e-5f);
  for (int k = 0; k < 3; k++) { const int w = tid + k * THREADS; float n[4], m = 0;
    for (int j = 0; j < 4; j++) { n[j] = bf_round(v[k][j] * inv * P.nw[4 * w + j]); m = fmaxf(m, fabsf(n[j])); }
    const uint64_t nx = pk4(n); ((uint64_t*)B.xbf)[at + k * THREADS] = nx; m = wave_red(m, 8, OpMax()); const uint32_t code = mx_code(m); const float s = mx_inv(code);
    const uint32_t q = fp8x4(clamp8(n[0] * s), clamp8(n[1] * s), clamp8(n[2] * s), clamp8(n[3] * s));
    ((uint32_t*)B.x8)[at + k * THREADS] = q; if ((w & 7) == 0) B.x8s[size_t(tok) * (HID / 32) + (w >> 3)] = uint8_t(code);
    if (fan) for (int p = 0; p < RANKS; p++) { ((uint32_t*)a8.p[p])[size_t(all) * PF_Q + w] = q; if ((w & 7) == 0) a8s.p[p][size_t(all) * (HID / 32) + (w >> 3)] = uint8_t(code); ((uint64_t*)axbf.p[p])[size_t(all) * PF_Q + w] = nx; } } }
// ---- products: y[S][os] from column oc, x rows xst bytes apart
template <int K, int A> __global__ __launch_bounds__(64) void gemm_k(const uint8_t* x8, const uint8_t* xs, int xst, MxW m, __bf16* y, int os, int oc) {
  const int lane = threadIdx.x, g = lane >> 4, r = lane & 15, row0 = blockIdx.x * 16 * A, t0 = blockIdx.y * 16; v4f acc[A]; for (auto& p : acc) p = (v4f){0, 0, 0, 0};
  for (int st = 0; st < K / 128; st += 4) { v4i sa[A], b0 = *(const v4i*)glb(xs + size_t(t0 + r) * (xst / 32) + st * 4);
    for (int i = 0; i < A; i++) sa[i] = *(const v4i*)glb(m.s + size_t(row0 + 16 * i + r) * (K / 32) + st * 4);
#pragma unroll
    for (int d = 0; d < 4; d++) { const int k = (st + d) * 128 + 16 * g; v8i a[A], b; const uint8_t* p = x8 + size_t(t0 + r) * xst + k; b.lo = *(const v4i*)glb(p); b.hi = *(const v4i*)glb(p + 64);
#pragma unroll
      for (int i = 0; i < A; i++) { const uint8_t* q = m.w + size_t(row0 + 16 * i + r) * K + k; a[i].lo = *(const v4i*)glb(q); a[i].hi = *(const v4i*)glb(q + 64);
        acc[i] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a[i], b, acc[i], 0, 0, 0, int(uint32_t(sa[i][d]) >> (8 * g)), 0, int(uint32_t(b0[d]) >> (8 * g))); } } }
  for (int i = 0; i < A; i++) { const float f[4] = {acc[i][0], acc[i][1], acc[i][2], acc[i][3]}; *(uint64_t*)(y + size_t(t0 + r) * os + oc + row0 + 16 * i + 4 * g) = pk4(f); } }
template <int K> inline void gemm(int S, const uint8_t* x8, const uint8_t* xs, int xst, MxW m, int rows, __bf16* y, int os, int oc, hipStream_t st) { gemm_k<K, 4><<<dim3(rows / 64, S / 16), 64, 0, st>>>(x8, xs, xst, m, y, os, oc); }
// ---- 3: q norm, KV norm + rope, index key norm + rope -> all GPUs
PFK void qkv_k(Call2 C, Buf2 B, const float* nq, const float* nkv, const float* cs, P8<__bf16> kvin) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, pos = C.own_pos[tok] < 0 ? 0 : C.own_pos[tok]; __shared__ float red[2][WAVES];
  const __bf16* src = B.qkv + size_t(tok) * QKV_ROWS; float q[4], ss = 0; pf4(((const uint64_t*)src)[tid], q); const float l = float(src[QL + tid]);
  for (int j = 0; j < 4; j++) ss += q[j] * q[j];
  ss = wave_red(ss, 64, OpAdd()); const float sl = wave_red(l * l, 64, OpAdd()); if (lane == 0) { red[0][wave] = ss; red[1][wave] = sl; }
  bar(); float a = 0, b = 0; for (int i = 0; i < WAVES; i++) { a += red[0][i]; b += red[1][i]; }
  a = 1.f / sqrtf(a / QL + 1e-5f); b = 1.f / sqrtf(b / KVL + 1e-5f); float m = 0;
  for (int j = 0; j < 4; j++) { q[j] = bf_round(q[j] * a * nq[4 * tid + j]); m = fmaxf(m, fabsf(q[j])); }
  m = wave_red(m, 8, OpMax()); const uint32_t code = mx_code(m); const float s = mx_inv(code);
  ((uint32_t*)B.q8)[size_t(tok) * (QL / 4) + tid] = fp8x4(clamp8(q[0] * s), clamp8(q[1] * s), clamp8(q[2] * s), clamp8(q[3] * s)); if ((tid & 7) == 0) B.q8s[size_t(tok) * (QL / 32) + (tid >> 3)] = uint8_t(code);
  const uint16_t lv = uint16_t(bf_bits(l * b * nkv[tid])); uint32_t kv = 0; const float *co = cs + size_t(pos) * 64;
  if (tid < 32) { const float x = float(src[QL + KVL + 2 * tid]), y = float(src[QL + KVL + 2 * tid + 1]), c = co[tid], n = co[32 + tid]; kv = bf_pair(x * c - y * n, x * n + y * c); }
  for (int p = 0; p < RANKS; p++) { __bf16* row = kvin.p[p] + size_t(C.rank * C.S + tok) * KV_DIM; ((uint16_t*)row)[tid] = lv; if (tid < 32) ((uint32_t*)(row + KVL))[tid] = kv; } }
template <int Dummy = 0> __global__ __launch_bounds__(64) void ixk_k(Call2 C, Buf2 B, const float* w, const float* bias, const float* cs, P8<__bf16> ikin) {
  const int tok = blockIdx.x, l = threadIdx.x, d = 2 * l, pos = C.own_pos[tok] < 0 ? 0 : C.own_pos[tok]; const uint32_t v = ((const uint32_t*)(B.ixr + size_t(tok) * IDX_D))[l]; float a = bf_lo(v), b = bf_hi(v);
  const float m = wave_red(a + b, 64, OpAdd()) / IDX_D; a -= m; b -= m; const float r = 1.0f / sqrtf(wave_red(a * a + b * b, 64, OpAdd()) / IDX_D + 1e-6f);
  a = a * r * w[d] + bias[d]; b = b * r * w[d + 1] + bias[d + 1];
  if (l < 32) { const float c = cs[size_t(pos) * 64 + l], s = cs[size_t(pos) * 64 + 32 + l], x = a * c - b * s, y = a * s + b * c; a = x; b = y; }
  for (int p = 0; p < RANKS; p++) ((uint32_t*)(ikin.p[p] + size_t(C.rank * C.S + tok) * IDX_D))[l] = bf_pair(a, b); }
// ---- 4: rows of all owners into this GPU's banks
template <int D> __global__ __launch_bounds__(64) void store_k(Call2 C, const __bf16* in, __bf16* bank) {      // D bf16 a row (576 or 128), 64 lanes x D / 128 words of 4 bytes... D / 2 words
  const Row2 w = C.row[blockIdx.x]; if (w.pos < 0) return; auto* s = (const uint32_t*)(in + size_t(blockIdx.x) * D); auto* d = (uint32_t*)(bank + (size_t(w.base) + w.pos) * D); for (int i = threadIdx.x; i < D / 2; i += 64) d[i] = s[i]; }
// ---- 5: q -> latent space, rope
PFK void uk_k(Call2 C, const __bf16* Q, __bf16* qf, const __bf16* uk, const float* cs) {
  const int h = blockIdx.x, t0 = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 63, g = lane >> 4, r = lane & 15, wave = tid >> 6; v4i b[6];
  const __bf16* q = Q + (size_t(t0 + r) * HEADS + h) * QK; for (int i = 0; i < 6; i++) b[i] = *(const v4i*)(q + 32 * i + 8 * g);
  for (int k = 0; k < 4; k++) { const int row = (wave * 4 + k) * 16; v4f c = {0, 0, 0, 0};
    for (int i = 0; i < 6; i++) c = mfma_bf(*(const v4i*)(uk + (size_t(h) * KVL + row + r) * QNOPE + 32 * i + 8 * g), b[i], c);
    const float f[4] = {c[0], c[1], c[2], c[3]}; *(uint64_t*)(qf + (size_t(t0 + r) * HEADS + h) * KV_DIM + row + 4 * g) = pk4(f); }
  const int t = t0 + (tid >> 5), i = tid & 31, pos = C.own_pos[t] < 0 ? 0 : C.own_pos[t];
  const uint32_t w = ((const uint32_t*)(Q + (size_t(t) * HEADS + h) * QK + QNOPE))[i]; const float x = bf_lo(w), y = bf_hi(w), c = cs[size_t(pos) * 64 + i], s = cs[size_t(pos) * 64 + 32 + i];
  ((uint32_t*)(qf + (size_t(t) * HEADS + h) * KV_DIM + KVL))[i] = bf_pair(x * c - y * s, x * s + y * c); }
// ---- 6: index
template <int Dummy = 0> __global__ __launch_bounds__(64) void ixrope_k(Call2 C, __bf16* iq, const float* cs) {
  const int tok = blockIdx.x, h = blockIdx.y * 2 + (threadIdx.x >> 5), i = threadIdx.x & 31, pos = C.own_pos[tok] < 0 ? 0 : C.own_pos[tok]; uint32_t* p = (uint32_t*)(iq + (size_t(tok) * IDX_H + h) * IDX_D) + i;
  const float c = cs[size_t(pos) * 64 + i], s = cs[size_t(pos) * 64 + 32 + i], a = bf_lo(*p), b = bf_hi(*p); *p = bf_pair(a * c - b * s, a * s + b * c); }
PFK void score_k(Call2 C, Buf2 B, const __bf16* keys) {    // (row, 1024 positions); a tile = 16 keys x 16 heads of the row, sum over heads 0 .. 31 as pf_score
  __shared__ alignas(16) float Y[WAVES][32][16]; const int tok = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, g = lane >> 4, r = lane & 15, pos = C.own_pos[tok], k0 = blockIdx.y * 1024; if (k0 > pos) return;
  keys += size_t(C.own_base[tok]) * IDX_D; float w[32]; for (int h = 0; h < 32; h++) w[h] = B.iw[size_t(tok) * IDX_H + h];
  for (int j = 0; j < 8; j++) { const int k = k0 + (wave * 8 + j) * 16 + r;
    for (int ht = 0; ht < 2; ht++) { v4f y = {0, 0, 0, 0}; for (int i = 0; i < 4; i++) y = mfma_bf(*(const v4i*)(keys + size_t(k <= pos ? k : 0) * IDX_D + 32 * i + 8 * g), *(const v4i*)(B.iq + (size_t(tok) * IDX_H + 16 * ht + r) * IDX_D + 32 * i + 8 * g), y); *(v4f*)&Y[wave][16 * ht + r][4 * g] = y; }
    bar(); if (lane < 16) { float s = 0; for (int h = 0; h < 32; h++) s += fmaxf(Y[wave][h][lane], 0.0f) * w[h]; B.score[size_t(tok) * B.score_stride + k0 + (wave * 8 + j) * 16 + lane] = s; } bar(); } }
PFK void top_k(Call2 C, const float* score, int stride, int32_t* list) {      // slow exact: rank by counting bits of the threshold (pf_top's radix steps), then ascending positions
  constexpr int NWD = 8192; __shared__ uint32_t hist[256], bit[NWD], cnt[THREADS]; __shared__ int pick[2];
  const int tok = blockIdx.x, tid = threadIdx.x, n = C.own_pos[tok] + 1; const float* sc = score + size_t(tok) * stride; int32_t* out = list + size_t(tok) * DSA_K; if (n <= 0) return;
  if (n <= DSA_K) { for (int i = tid; i < n; i += THREADS) out[i] = i; return; }
  for (int i = tid; i < NWD; i += THREADS) bit[i] = 0;
  uint32_t pre = 0; int need = DSA_K;
  for (int sh = 24; sh >= 0; sh -= 8) { if (tid < 256) hist[tid] = 0; bar();
    for (int i = tid; i < n; i += THREADS) { const uint32_t k = pf_key(sc[i]); if (sh == 24 || (k >> (sh + 8)) == pre) __scoped_atomic_fetch_add(&hist[(k >> sh) & 255], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); }
    bar(); if (tid == 0) { int c = 0, b = 255; while (b > 0 && c + int(hist[b]) < need) c += hist[b--]; pick[0] = b; pick[1] = need - c; }
    bar(); pre = (pre << 8) | uint32_t(pick[0]); need = pick[1]; bar(); }
  if (tid == 0) for (int i = 0; i < n && need > 0; i++) if (pf_key(sc[i]) == pre) { __scoped_atomic_fetch_or(&bit[i >> 5], 1u << (i & 31), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); need--; }
  for (int i = tid; i < n; i += THREADS) if (pf_key(sc[i]) > pre) __scoped_atomic_fetch_or(&bit[i >> 5], 1u << (i & 31), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
  bar(); int c = 0; for (int i = 0; i < NWD / THREADS; i++) c += __builtin_popcount(bit[NWD / THREADS * tid + i]);
  cnt[tid] = c; bar(); int at = 0; for (int i = 0; i < tid; i++) at += cnt[i];
  for (int i = 0; i < NWD / THREADS; i++) { const int w = NWD / THREADS * tid + i; uint32_t e = bit[w]; while (e) { out[at++] = w * 32 + __builtin_ctz(e); e &= e - 1; } } }
// ---- 8: latent -> values, MXFP8
PFK void uv_k(const __bf16* lat, const __bf16* uv, uint8_t* o8, uint8_t* o8s) {
  __shared__ alignas(16) float y[16][VH]; const int h = blockIdx.x, t0 = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 63, g = lane >> 4, r = lane & 15, wave = tid >> 6;
  for (int k = 0; k < 2; k++) { const int row = (wave * 2 + k) * 16; v4f c = {0, 0, 0, 0};
    for (int i = 0; i < 16; i++) c = mfma_bf(*(const v4i*)(uv + (size_t(h) * VH + row + r) * KVL + 32 * i + 8 * g), *(const v4i*)(lat + (size_t(t0 + r) * HEADS + h) * KVL + 32 * i + 8 * g), c);
    *(v4f*)&y[r][row + 4 * g] = c; }
  bar(); const int t = tid >> 5, c = (tid & 31) * 8; float f[8], m = 0; for (int i = 0; i < 8; i++) { f[i] = bf_round(y[t][c + i]); m = fmaxf(m, fabsf(f[i])); }
  m = wave_red(m, 4, OpMax()); const uint32_t code = mx_code(m); const float s = mx_inv(code); uint32_t w[2]; for (int i = 0; i < 2; i++) w[i] = fp8x4(clamp8(f[4 * i] * s), clamp8(f[4 * i + 1] * s), clamp8(f[4 * i + 2] * s), clamp8(f[4 * i + 3] * s));
  const size_t row = size_t(t0 + t) * HEADS + h; ((uint64_t*)(o8 + row * VH))[tid & 31] = uint64_t(w[0]) | (uint64_t(w[1]) << 32); if ((c & 31) == 0) o8s[row * 8 + (c >> 5)] = uint8_t(code); }
// ---- 13: my partial of rows n0 .. -> the owners
template <int Dummy = 0> __global__ __launch_bounds__(THREADS) void back_k(Call2 C, const __bf16* part, int n0, P8<__bf16> back) {
  const int i = n0 + blockIdx.x; auto* s = (const uint64_t*)(part + size_t(blockIdx.x) * HID); auto* d = (uint64_t*)(back.p[i / C.S] + (size_t(C.rank) * C.S + i % C.S) * HID); for (int k = threadIdx.x; k < PF_Q; k += THREADS) d[k] = s[k]; }
}  // namespace simple
