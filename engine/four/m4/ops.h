// ops.h : small device helpers shared by the stages. gfx950 only.
// MFMA operand layouts as used by ROCm/ATOM and vLLM deepseek_v41/amd/mono (MIT / Apache-2.0).
#pragma once
#include "glm54.h"
typedef int   v4i __attribute__((ext_vector_type(4)));
typedef int   v8i __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
#define DEV __device__ __forceinline__

DEV float u2f(uint32_t x) { return __builtin_bit_cast(float, x); }
DEV uint32_t f2u(float x) { return __builtin_bit_cast(uint32_t, x); }
DEV float bf_lo(uint32_t w) { return u2f(w << 16); }
DEV float bf_hi(uint32_t w) { return u2f(w & 0xffff0000u); }
DEV uint32_t bf_bits(float x) {                         // round to nearest even, finite input
  uint32_t u = f2u(x); u += 0x7fffu + ((u >> 16) & 1u); return u >> 16; }
DEV uint32_t bf_pair(float a, float b) { return bf_bits(a) | (bf_bits(b) << 16); }
DEV float bf_round(float x) { return u2f(bf_bits(x) << 16); }
DEV void drain() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }   // gfx9: stores count in vmcnt too
DEV void bar() { __syncthreads(); }

// MXFP8 scale of a 32-group: code = clamp(ceil(log2(amax / 448)) + 127), value 2^(code-127)
DEV uint32_t mx_code(float amax) {
  uint32_t b = f2u(amax * (1.0f / 448.0f)); int e = int((b >> 23) & 255) + ((b & 0x7fffff) != 0);
  return uint32_t(e < 1 ? 1 : (e > 253 ? 253 : e)); }
DEV float mx_inv(uint32_t code) { return u2f((254u - code) << 23); }
DEV float clamp8(float v) { return fminf(fmaxf(v, -448.0f), 448.0f); }
DEV uint32_t fp8x4(float a, float b, float c, float d) { // E4M3, nearest even; input already clamped
  int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  return uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true)); }

#ifdef TIMELINE
#define STAMP(c, i) do { if ((c).tl && (c).tid == 0) (c).tl[i] = __builtin_amdgcn_s_memrealtime(); } while (0)
#else
#define STAMP(c, i) do { } while (0)
#endif
// -DJITTER: timing fuzz. Every wave sleeps a random time at each stage start and around each poll (mostly < 0.1 us, 1 in 8 up to 1.7 us, 1 in 256 up to
// 27 us). Results must stay bit-identical; if they do not, some code relies on who is faster.
#ifdef JITTER
DEV void jitter() {
  uint32_t h = __builtin_amdgcn_readfirstlane(int(uint32_t(__builtin_readcyclecounter()) * 2654435761u ^ uint32_t(__builtin_amdgcn_s_memrealtime()) * 40503u)); h ^= h >> 15; h *= 0x85ebca6bu; h ^= h >> 13;
  int n = (h & 255) == 0 ? int(h >> 8 & 1023) : (h & 7) == 0 ? int(h >> 8 & 63) : int(h >> 8 & 3);
  for (int z = 0; z < n; z++) __builtin_amdgcn_s_sleep(1); }
#else
DEV void jitter() {}
#endif
// Call at the top of EVERY stage: `Ctx c = renew(c0);`. Without it LLVM computes all stages' per-thread addresses once,
// before the slot loop, and keeps them in registers for the whole launch (hundreds of spills). Same trick as `fresh` in ATOM/vLLM.
DEV Ctx renew(const Ctx& o) {
  jitter(); Ctx n = o; int t, b;
  asm volatile("v_mov_b32 %0, %1" : "=v"(t) : "v"(o.tid));
  asm volatile("s_mov_b32 %0, %1" : "=s"(b) : "s"(__builtin_amdgcn_readfirstlane(o.cta)));
  n.tid = t; n.lane = t & 63; n.wave = __builtin_amdgcn_readfirstlane(t >> 6); n.cta = b; return n; }

// wave-wide xor shuffle reduction over lanes (width: 64, or a smaller power of two group)
// The value of lane ^ o (o = 1, 2, 4 .. 32, a constant after inlining). In the vector unit, not through the shared-memory unit (ds_bpermute): a sum over 64 lanes
// takes 72 instead of 133 ns, MEASURED. A lane that is switched off gives 0, as before.
DEV uint32_t lane_xor(uint32_t v, int o) {
#ifndef RED_LDS
  const int x = int(v);
  if (o == 1) return uint32_t(__builtin_amdgcn_update_dpp(0, x, 0xB1, 0xf, 0xf, true));                  // swap neighbours
  if (o == 2) return uint32_t(__builtin_amdgcn_update_dpp(0, x, 0x4E, 0xf, 0xf, true));                  // swap pairs
  if (o == 4) return uint32_t(__builtin_amdgcn_update_dpp(0, __builtin_amdgcn_update_dpp(0, x, 0x141, 0xf, 0xf, true), 0x1B, 0xf, 0xf, true));   // mirror 8, mirror 4
  if (o == 8) return uint32_t(__builtin_amdgcn_update_dpp(0, x, 0x128, 0xf, 0xf, true));                 // turn 16 lanes by 8
#endif
  const int me = __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0)); return uint32_t(__builtin_amdgcn_ds_bpermute((me ^ o) << 2, int(v))); }
template <int C> DEV float dpp(float v) { return u2f(uint32_t(__builtin_amdgcn_update_dpp(0, int(f2u(v)), C, 0xf, 0xf, true))); }
// After k steps all lanes of a group of 2^k hold the same bits, so it does not matter from which lane of the other half one reads: same pairs, same bits as lane ^ o.
template <class Op> DEV float wave_red(float v, int width, Op op) {
#ifdef RED_LDS
#ifdef RED_LDS_NOFUSE
  asm("" : "+v"(v));
#endif
  for (int o = 1; o < width; o <<= 1) v = op(v, u2f(lane_xor(f2u(v), o)));
#else
#ifndef RED_FUSE
  asm("" : "+v"(v));                                  // else the compiler fuses a product before the sum into the first add, and the two lanes of a pair no longer hold the same bits
#endif
  if (width > 1) v = op(v, dpp<0xB1>(v));
  if (width > 2) v = op(v, dpp<0x4E>(v));
  if (width > 4) v = op(v, dpp<0x141>(v));              // mirror 8 lanes
  if (width > 8) v = op(v, dpp<0x140>(v));              // mirror 16 lanes
  if (width == 32) v = op(v, u2f(lane_xor(f2u(v), 16)));
  if (width == 64) { const float w = op(v, dpp<0x142>(v));                                       // rows 1 and 3 add the last lane of the row before them
    v = op(u2f(uint32_t(__builtin_amdgcn_readlane(int(f2u(w)), 16))), u2f(uint32_t(__builtin_amdgcn_readlane(int(f2u(w)), 48)))); }
#endif
  return v; }
struct OpAdd { DEV float operator()(float a, float b) const { return a + b; } };
struct OpMin { DEV float operator()(float a, float b) const { return fminf(a, b); } };
struct OpMax { DEV float operator()(float a, float b) const { return fmaxf(a, b); } };

// poll n pairs together: issue all loads, reissue until every tag is live (POLL_SELECT=1: reissue only the missing ones)
#ifndef POLL_SELECT
#define POLL_SELECT 0
#endif
template <int N, class At> DEV void poll(uint32_t (&out)[N], uint32_t tag, bool on, At at) {
  if constexpr(N==48){
#pragma unroll
      for(int b=0;b<N;b+=24){
        uint32_t chunk[24];
        poll<24>(chunk,tag,on,[&](int j){return at(b+j);});
#pragma unroll
        for(int j=0;j<24;j++)out[b+j]=chunk[j];
        __builtin_amdgcn_sched_barrier(0);
      }
      return;
    }
  if (!on) { for (int i = 0; i < N; i++) out[i] = 0; return; }
#ifdef POLL_GATE                          // one lane of the wave waits for one pair before all 64 lanes load everything
  if (__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0)) == POLL_GATE) get_dev(at(N - 1), tag);
#endif
  jitter();
  pair_t x[N];                                          // one copy of the loads (smaller code; measured T=1 4.67 -> 4.60 ms a step, T=4 unchanged)
  for (;;) {
    uint32_t bad = 0;
    #pragma unroll
    for (int i = 0; i < N; i++) x[i] = __scoped_atomic_load_n(glb(at(i)), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    #pragma unroll
    for (int i = 0; i < N; i++) bad |= uint32_t(x[i] >> 32) ^ tag;
    if (!bad) break;
    __builtin_amdgcn_s_sleep(POLL_SLEEP);
  }
  jitter();
  for (int i = 0; i < N; i++) out[i] = uint32_t(x[i]);
}
// n pairs at src -> LDS words dst (all threads of the workgroup share the work)
template <int PER> DEV void pairs_to_lds(const pair_t* src, uint32_t* dst, int n, int tid, uint32_t tag) {
  uint32_t v[PER];
  poll<PER>(v, tag, tid < n, [&](int i) { int u = tid + i * THREADS; return src + (u < n ? u : tid); });
  for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u < n) dst[u] = v[i]; }
}

// MXFP8 vectors of T tokens (codes and scales) -> LDS, as ONE batch: one round trip after the last writer, not two
template <int K, int T> DEV void fetch_x(const pair_t* p8, const pair_t* ps, uint32_t* x, uint32_t* xs, int tid, uint32_t tag) {
  constexpr int N1 = T * K / 4, N = N1 + T * K / 32, PER = (N + THREADS - 1) / THREADS;
  uint32_t v[PER]; auto at = [&](int i) { int u = tid + i * THREADS; if (u >= N) u = tid; return u < N1 ? p8 + u : ps + (u - N1); };
  poll<PER>(v, tag, tid < N, at);
  #pragma unroll
  for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u < N) (u < N1 ? x[u] : xs[u - N1]) = v[i]; }
}

// ---------------------------------------------------------------- MXFP8 GEMV, 16 rows x K, up to 16 tokens
// wave w takes the 128-wide K steps w, w+8, ... ; weights are loaded early and stay in registers until x arrives.
template <int STEPS> struct GemvW { v4i lo[STEPS], hi[STEPS]; uint32_t s[STEPS]; };
template <int K, int STEPS = K / 128 / WAVES>
DEV void gemv_load(GemvW<STEPS>& g, const MxW& m, int row0, int lane, int wave, bool on) {
  static_assert(STEPS * WAVES * 128 == K);
  if (!on) return;
  int j = lane >> 4, r = row0 + (lane & 15);
  auto w = glb(m.w) + size_t(r) * K; auto s = glb(m.s) + size_t(r) * (K / 32);
  #pragma unroll
  for (int i = 0; i < STEPS; i++) {
    int st = wave + WAVES * i;
    g.lo[i] = *(GLB const v4i*)(w + 128 * st + 16 * j);
    g.hi[i] = *(GLB const v4i*)(w + 128 * st + 64 + 16 * j);
    g.s[i] = s[4 * st + j];
  }
}
// x: LDS words [tokens][xstride], xs: LDS codes [tokens][sstride]; red: LDS f32 [WAVES][64][4]
template <int K, int STEPS = K / 128 / WAVES>
DEV void gemv_run(const GemvW<STEPS>& g, const uint32_t* x, int xstride, const uint32_t* xs, int sstride, int T,
                  int lane, int wave, float* red) {
  int j = lane >> 4, t = lane & 15; if (t >= T) t = T - 1;
  v4f acc = {0, 0, 0, 0}; v8i b[STEPS]; uint32_t sb[STEPS];
  #pragma unroll
  for (int i = 0; i < STEPS; i++) {
    int st = wave + WAVES * i;
    const uint32_t* p = x + t * xstride + 32 * st + 4 * j;
    b[i].lo = *(const v4i*)p; b[i].hi = *(const v4i*)(p + 16); sb[i] = xs[t * sstride + 4 * st + j];
  }
  #pragma unroll
  for (int i = 0; i < STEPS; i++) {
    v8i a; a.lo = g.lo[i]; a.hi = g.hi[i];
    acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b[i], acc, 0, 0, 0, int(g.s[i]), 0, int(sb[i]));
  }
  *(v4f*)(red + (wave * 64 + lane) * 4) = acc;
}
// row r (0..15), token t of the summed 16x16 result
DEV float red_sum(const float* red, int r, int t) {
  float v[WAVES], s = 0;
  #pragma unroll
  for (int w = 0; w < WAVES; w++) v[w] = red[(w * 64 + 16 * (r >> 2) + t) * 4 + (r & 3)];
  #pragma unroll
  for (int w = 0; w < WAVES; w++) s += v[w];
  return s; }

// bf16 MFMA 16x16x32: lane = 16 g + r holds elements 8 g .. 8 g + 7 of row (A) / column (B) r; C row 4 g + i, column lane % 16
DEV v4f mfma_bf(v4i a, v4i b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(v8bf, a), __builtin_bit_cast(v8bf, b), c, 0, 0, 0); }
