// seam.h: the layer boundary of the one-launch GLM-5.4 engine, fused into the persistent kernel.
//   all-reduce sum (8 ranks' bf16 partials, f32, rank order) -> residual add -> [loop-region blend + damp gate] -> RMSNorm -> MXFP8
// One workgroup owns 128 columns of one token for the WHOLE step, so the residual stream (and the loop's cycle input) never
// leaves LDS. Two hops inside this GPU per seam: the sum of squares, then the normed input. The damp gate adds no hop: its dot
// product is posted when a region opens and only read when the region closes, 28 slots later.
// Needs T * 48 <= 256 workgroups, so T <= 5.
#pragma once
#include "ops.h"

constexpr int SL_COLS = 128, SL_PAIRS = SL_COLS / 2, SL_N = HID / SL_COLS;      // 48 slices a token
constexpr int SL_P = MAX_T * SL_N > CTAS ? 2 : 1;                               // slices a workgroup holds at most: slice i and i + 256
static_assert(MAX_T * SL_N <= SL_P * CTAS);

struct SeamLds {                      // keep this in the PERSISTENT part of the engine's LDS (never overlaid by a stage)
  uint32_t res[SL_P][SL_PAIRS];             // residual stream of my slice, bf16 pairs
  uint32_t x0[SL_P][SL_PAIRS];              // loop: input of the running cycle
  uint32_t in[SL_P][RANKS][SL_PAIRS];       // stage-local; may be overlaid by other stages
};
struct SeamBox {                      // this GPU, device scope
  // [parity, +2 for the pseudo slots >= 106][half][token][slice] sum of squares. The pseudo slots need their own copy: the last one
  // and slot 0 of the next step have the same parity, and a rejected row's workgroup may still be reading when slot 0 starts.
  pair_t ss[4][2][MAX_T][64];
  pair_t gdot[2][MAX_T][64];          // [cycle][token][slice] damp-gate dot product
};
struct SeamEnv {
  SeamBox* box;
  const pair_t* next;                 // [MAX_T] input tokens of the step, tag = tag of slot 0 (HeadBox.next)
  const __bf16* embed;                // [VOCAB][6144] embedding table
  const __bf16* gate_w[2];            // loop_region_gate_1_{0,1}.weight [6144]
  float gate_b[2];                    // its bias (bf16 value)
};

typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
typedef short i16x2_t __attribute__((ext_vector_type(2)));
__device__ inline float lo_f(uint32_t p) { return float(__builtin_bit_cast(bf16x2_t, p)[0]); }
__device__ inline float hi_f(uint32_t p) { return float(__builtin_bit_cast(bf16x2_t, p)[1]); }
__device__ inline uint32_t mk_bf(float a, float b) { bf16x2_t v; v[0] = (__bf16)a; v[1] = (__bf16)b; return __builtin_bit_cast(uint32_t, v); }
__device__ inline float rbf(float a) { return float((__bf16)a); }

// ---- wave reductions (64 lanes), same tree on every rank, so the ranks stay bit-identical
#define DPPF(v, ctl) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), ctl, 0xf, 0xf, true))
template <class Op> __device__ inline float row16_reduce(float v, Op op) {
  v = op(v, DPPF(v, 0xB1)); v = op(v, DPPF(v, 0x4E)); v = op(v, DPPF(v, 0x124)); return op(v, DPPF(v, 0x128)); }   // quad_perm x2, row_ror 4, 8
// TRAP (measured, clang 23 in the ROCm image): __builtin_bit_cast(float, vec[1]) reads vec[0]. Copy the element out first.
__device__ inline float as_f(uint32_t v) { return __builtin_bit_cast(float, v); }
template <class Op> __device__ inline float wave_reduce(float v, Op op) {
  v = row16_reduce(v, op); uint32_t x = __builtin_bit_cast(uint32_t, v);
  auto a = __builtin_amdgcn_permlane16_swap(x, x, false, false); uint32_t a0 = a[0], a1 = a[1];
  v = op(as_f(a0), as_f(a1)); x = __builtin_bit_cast(uint32_t, v);
  auto b = __builtin_amdgcn_permlane32_swap(x, x, false, false); uint32_t b0 = b[0], b1 = b[1];
  return op(as_f(b0), as_f(b1)); }

// biased exponent of the smallest power of two >= v = the UE8M0 code of ceil(log2(v)), clamped to [1, 254]
__device__ inline uint32_t code_ceil(float v) {
  uint32_t b = __builtin_bit_cast(uint32_t, v), e = ((b >> 23) & 255) + ((b & 0x7fffff) != 0); return e < 1 ? 1 : e > 254 ? 254 : e; }

// sum of the 48 slice values of one token; every workgroup that needs it polls all 48 with one load instruction
__device__ inline float gather48(const pair_t* p, int lane, uint32_t tag) {
  float v = 0.f; if (lane < SL_N) v = __builtin_bit_cast(float, get_dev(p + lane, tag)); return wave_reduce(v, OpAdd()); }

// two get_sys in one round trip
__device__ inline void get_sys2(const pair_t* p, const pair_t* q, uint32_t tag, uint32_t (&v)[2]) {
  for (;;) { const pair_t a = __scoped_atomic_load_n(glb(p), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM), b = __scoped_atomic_load_n(glb(q), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    if (uint32_t(a >> 32) == tag && uint32_t(b >> 32) == tag) { v[0] = uint32_t(a); v[1] = uint32_t(b); return; } __builtin_amdgcn_s_sleep(POLL_SLEEP); } }

// half 0: before attention (reads the previous slot's MLP partials, or the embedding rows of `next` in slot 0). half 1: before the MLP.
// fresh: the 8 partials ARE the new residual (input of the MTP layer, slots 107 + 2 m), nothing is added.
// ask(): issues the next stage's weight loads. Loads of one wave return in order, so weights asked before a poll delay that poll (measured: seam 7-11 us
// instead of 3.5). Hence: idle workgroups ask at once, the owners' waves only when their part of the seam is over.
struct AskNothing { __device__ void operator()() const {} };
template <int P = 1, class Ask = AskNothing> DEV void seam(const Ctx& c0, int half, const SeamEnv& E, SeamLds& L, bool fresh = false, Ask ask = Ask()) {
  // MEASURED: with HIP's default contraction clang turns x0 + bf16(beta * d) into one FMA and drops the bf16 rounding in between
  #pragma clang fp contract(off)
  const int own = c0.cta - (c0.T == 1 ? 164 : 0);      // one row: on workgroups without a q_a tile and without a router task
  if (own < 0 || own >= c0.T * SL_N) { ask(); return; }
  const Ctx c = renew(c0);
  // P = 2 (more than 5 rows): wave 0 owns slice `own`, wave 1 slice own + 256 where there is one; both arrive in the same round trip
  const int nsl = P == 2 && own + CTAS < c0.T * SL_N ? 2 : 1, me_ = P == 2 && c.wave == 1 && nsl == 2 ? 1 : 0, mine_ = own + me_ * CTAS;
  const int t = mine_ / SL_N, s = mine_ % SL_N, base = s * SL_PAIRS, par = c.slot & 1, lane = c.lane;
  const bool first = half == 0 && c.slot == 0;
  if (first) { if (c.wave < nsl) { const uint32_t tok = get_dev(E.next + t, c.tag); L.in[me_][0][lane] = ((const uint32_t*)(E.embed + size_t(tok) * HID))[base + lane]; } }
  else {       // wave r waits for rank r's 64 pairs
    const PeerBox* me = c.peer[c.rank];
    auto src = [&](int o) { const int tt = o / SL_N, bb = o % SL_N * SL_PAIRS; return (half ? me->part[par][0][c.wave][tt] : me->part[par ^ 1][1][c.wave][tt]) + bb + lane; };
    const uint32_t tg = half ? c.tag : c.tag - 1;
    if (P == 2 && nsl == 2) { uint32_t v[2]; get_sys2(src(own), src(own + CTAS), tg, v); L.in[0][c.wave][lane] = v[0]; L.in[P - 1][c.wave][lane] = v[1]; }
    else L.in[0][c.wave][lane] = get_sys(src(own), tg);
  }
  __syncthreads();
  if (c.wave >= nsl) { if (c.T > 1) __syncthreads(); ask(); return; }      // T > 1: not before wave 0 has published (measured: 8.03 -> 7.93 ms a step)

  float a = lo_f(L.in[me_][0][lane]), b = hi_f(L.in[me_][0][lane]);
  if (first) { L.res[me_][lane] = mk_bf(a, b); }
  else {
    for (int r = 1; r < RANKS; r++) { a += lo_f(L.in[me_][r][lane]); b += hi_f(L.in[me_][r][lane]); }
    a = rbf(a); b = rbf(b);
    if (fresh) L.res[me_][lane] = mk_bf(a, b);
    else { a = rbf(a + lo_f(L.res[me_][lane])); b = rbf(b + hi_f(L.res[me_][lane])); }
  }
  const bool region = half == 0 && is_region_entry(c.slot);
  if (region && c.slot != 26) {        // close the cycle: x = x0 + beta * (x - x0), rounded op by op like the engines
    const int cyc = c.slot == 54 ? 0 : 1;
    const float logit = rbf(gather48(E.box->gdot[cyc][t], lane, c.tag - 28) + E.gate_b[cyc]);
    const float beta = rbf(1.f / (1.f + __builtin_expf(-logit)));
    const float a0 = lo_f(L.x0[me_][lane]), b0 = hi_f(L.x0[me_][lane]);
    a = rbf(a0 + rbf(beta * rbf(a - a0))); b = rbf(b0 + rbf(beta * rbf(b - b0)));
  }
  if (!first) L.res[me_][lane] = mk_bf(a, b);
  pair_t* ss = E.box->ss[par + (c.slot >= SLOTS ? 2 : 0)][half][t];
  const float mine = wave_reduce(a * a + b * b, OpAdd());
  if (lane == 0) put_dev(ss + s, __builtin_bit_cast(uint32_t, mine), c.tag);
  // the norm weights are loaded while the sum of squares travels
  const float* nw = half ? c.L->n_post : c.L->n_in;
  const float wa = nw[2 * (base + lane)], wb = nw[2 * (base + lane) + 1];
  const float mean = gather48(ss, lane, c.tag) / float(HID);
  if (region && c.slot != 82) {        // open the next cycle: keep x, post the gate's dot product (read 28 slots later)
    const int cyc = c.slot == 26 ? 0 : 1;
    L.x0[me_][lane] = mk_bf(a, b);
    const float g = 1.f / __builtin_sqrtf(mean + 1.1920928955078125e-7f);
    const __bf16* gw = E.gate_w[cyc] + 2 * (base + lane);
    const float d = wave_reduce(rbf(a * g) * float(gw[0]) + rbf(b * g) * float(gw[1]), OpAdd());
    if (lane == 0) put_dev(E.box->gdot[cyc][t] + s, __builtin_bit_cast(uint32_t, d), c.tag);
  }
  const float inv = 1.f / __builtin_sqrtf(mean + 1e-5f);
  const uint32_t n = mk_bf(a * inv * wa, b * inv * wb);
  const float na = lo_f(n), nb = hi_f(n);
  const uint32_t code = code_ceil(row16_reduce(__builtin_fmaxf(__builtin_fabsf(na), __builtin_fabsf(nb)), OpMax()) * (1.f / 448.f));
  // divide by the power of two exactly, then round to E4M3 (|x| <= 448 by construction)
  i16x2_t q = __builtin_amdgcn_cvt_scalef32_pk_fp8_bf16(i16x2_t{0, 0}, __builtin_bit_cast(bf16x2_t, n), __builtin_bit_cast(float, code << 23), false);
  const uint32_t two = __builtin_bit_cast(uint32_t, q) & 0xffff;
  const uint32_t nxt = uint32_t(__builtin_amdgcn_update_dpp(0, int(two), 0xB1, 0xf, 0xf, true));       // neighbour lane's two bytes
  HalfScratch& H = c.hs[2 * par + half];
  if (!(lane & 1)) put_dev(&H.x8[t][(base + lane) >> 1], two | (nxt << 16), c.tag);
  put_dev(&H.xbf[t][base + lane], n, c.tag);
  if (!(lane & 15)) put_dev(&H.x8s[t][4 * s + (lane >> 4)], code, c.tag);              // one UE8M0 code per pair
  if (c.T > 1) __syncthreads();
  ask();
}
