// mlp_router.h: router of a GLM-5.4 MoE layer with one hop instead of three.
//   mlp_router1<TT,EPW> : a workgroup scores EPW experts over the whole hidden row (row-major bf16 [256][6144]); f32 logit per (token, expert)
//   mlp_table_local<TT> : EVERY workgroup takes all 256 x TT logits and finds the picks itself: sigmoid, + bias, exact top 8 (ties: lower
//                         id), weights / sum x 2.5, and the step's table of distinct experts in ascending id, the shared expert last.
// Top 8 = threshold search over the key's bits with lane masks: one compare a bit, no sort, no key-to-key compares.
#pragma once
#include "ops.h"
#ifndef MLP_MARK
#define MLP_MARK(k)
#endif

struct RouterBox { pair_t lg[MAX_T][EXPERTS]; };        // one per slot parity, this GPU
#ifndef TOP8_SLOW
#define TOP8_SLOW 1
#endif
#ifndef TOP8_SLOW
constexpr int CPW = 2 * TOPE;                           // candidates a wave may hand on: 8 to 16 of its 64
#else
constexpr int CPW = TOPE;
#endif
struct RouterLds { uint32_t ck[MAX_T][4 * CPW]; float cs[MAX_T][4 * CPW]; uint32_t ce[MAX_T][4 * CPW]; int cn[MAX_T][4]; float red[WAVES][64]; uint32_t um[EXPERTS / 32]; };

// Sum M values over the 64 lanes by recursive halving: M/2 + M/4 + ... exchanges instead of 6 M. Lane l < M ends with value halve_index(l).
template <int M> DEV float wave_red_many(float (&a)[M], int lane) {
  static_assert(M == 1 || M == 2 || M == 4 || M == 8 || M == 16 || M == 32 || M == 64); int o = 1;
  #pragma unroll
  for (int n = M / 2; n >= 1; n /= 2, o *= 2) { const bool hi = lane & o;
    #pragma unroll
    for (int i = 0; i < n; i++) { const float send = hi ? a[i] : a[i + n], keep = hi ? a[i + n] : a[i]; a[i] = keep + u2f(lane_xor(f2u(send), o)); } }
  #pragma unroll
  for (; o < 64; o *= 2) a[0] += u2f(lane_xor(f2u(a[0]), o));
  return a[0]; }
template <int M> DEV int halve_index(int lane) { int v = 0; for (int n = M / 2, o = 1; n >= 1; n /= 2, o *= 2) v += (lane & o) ? n : 0; return v; }

// EPW experts a workgroup, on workgroups [first, first + 256 / EPW)
#ifndef RT_ONE
#define RT_ONE 2                              // from this many rows on: one expert a workgroup, on all 256 (2 since the shared expert sits on workgroups 224-255)
#endif
template <int TT, int EPW = (TT >= RT_ONE ? 1 : 2)> DEV void mlp_router1(const Ctx& c0, const __bf16* router, RouterBox& b, RouterLds& R, int first = 0) {
  const int g = c0.cta - first; if (g < 0 || g >= EXPERTS / EPW) return;
  const Ctx c = renew(c0); typedef __bf16 b2 __attribute__((ext_vector_type(2)));
  constexpr int N = HID / 2 / THREADS, TP = TT == 3 ? 4 : TT > 4 ? 8 : TT, M = EPW * TP;          // 6 pairs a thread
  const uint32_t* wp = (const uint32_t*)(router + size_t(g) * EPW * HID) + c.tid; const pair_t* x = &c.hs[2 * (c.slot & 1) + 1].xbf[0][0] + c.tid;
  uint32_t w[N * EPW], v[N * TT]; float a[M];
  #pragma unroll
  for (int i = 0; i < N * EPW; i++) w[i] = wp[i * THREADS];                          // in flight while the input is awaited
  poll<N * TT>(v, c.tag, true, [&](int i) { return x + (i / N) * (HID / 2) + (i % N) * THREADS; });
  MLP_MARK(8);
  #pragma unroll
  for (int m = 0; m < M; m++) { a[m] = 0; const int e = m / TP, t = m % TP; if (t < TT)
    #pragma unroll
    for (int i = 0; i < N; i++) a[m] = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, w[e * N + i]), __builtin_bit_cast(b2, v[t * N + i]), a[m], false); }
  const float r = wave_red_many<M>(a, c.lane);
  if (c.lane < M) R.red[c.wave][halve_index<M>(c.lane)] = r;
  bar();
  if (c.tid < M && c.tid % TP < TT) { float q = 0; for (int i = 0; i < WAVES; i++) q += R.red[i][c.tid]; put_dev(&b.lg[c.tid % TP][g * EPW + c.tid / TP], f2u(q), c.tag); }
  bar();
}
// Same scores by matrix instructions: 8 experts a workgroup, on the 32 workgroups from RT_CTA on, which never own a seam slice: their weights are
// in registers before x exists. MFMA rows 0-7 take the first half of the columns, rows 8-15 the second; B columns 4 h + t hold token t's half h.
constexpr int RT_CTA = CTAS - 32, RT_EPW = 8, RT_ST = HID / 2 / 32 / WAVES;      // 12 MFMAs a wave
template <int TT> DEV void mlp_router_mm(const Ctx& c0, const __bf16* router, RouterBox& b, float* red, uint32_t* xb) {
  const int n = c0.cta - RT_CTA; if (n < 0) return;
  const Ctx c = renew(c0); const int g = c.lane >> 4, r = c.lane & 15, h = r >> 3, ch = (r >> 2) & 1, ct = (r & 3) < TT ? r & 3 : 0;
  v4i a[RT_ST]; auto* wp = glb((const v4i*)(router + size_t(n * RT_EPW + (r & 7)) * HID + (h * WAVES * RT_ST + c.wave * RT_ST) * 32 + 8 * g));
  #pragma unroll
  for (int i = 0; i < RT_ST; i++) a[i] = wp[i * 4];
  constexpr int N = HID / 2 / THREADS; uint32_t v[N * TT]; const pair_t* x = &c.hs[2 * (c.slot & 1) + 1].xbf[0][0] + c.tid;
  poll<N * TT>(v, c.tag, true, [&](int i) { return x + (i / N) * (HID / 2) + (i % N) * THREADS; });
  MLP_MARK(8);
  #pragma unroll
  for (int i = 0; i < N * TT; i++) xb[(i / N) * (HID / 2) + (i % N) * THREADS + c.tid] = v[i];
  bar();
  v4f y = {0, 0, 0, 0}; const v4i* bp = (const v4i*)(xb + ct * (HID / 2) + (ch * WAVES * RT_ST + c.wave * RT_ST) * 16 + 4 * g);
  #pragma unroll
  for (int i = 0; i < RT_ST; i++) y = mfma_bf(a[i], bp[i * 4], y);
  *(v4f*)(red + (c.wave * 64 + c.lane) * 4) = y;
  bar();
  if (c.tid < RT_EPW * TT) { const int e = c.tid % RT_EPW, t = c.tid / RT_EPW; put_dev(&b.lg[t][n * RT_EPW + e], f2u(red_sum(red, e, t) + red_sum(red, e + 8, 4 + t)), c.tag); }
  bar();
}
// lanes holding the 8 largest keys among `cand`; equal keys: lowest lanes first
#if FOUR_RANKED8
template<int I,int N> DEV int higher(uint32_t k,uint32_t other,int lane){
  constexpr int h=1<<(31-__builtin_clz(unsigned(I)));
  const uint32_t v=__builtin_amdgcn_ds_swizzle(I<32?k:other,31|((I&31)<<10));
  const int contributes=v > k-uint32_t((lane&h)!=0);
  if constexpr(I+1==N)return contributes;
  else return contributes+higher<I+1,N>(k,other,lane);
}
template<int N> DEV uint64_t ranked8(uint32_t k){
  static_assert(N==32 || N==64);
  const int lane=threadIdx.x&63;
  uint32_t other=0;
  if constexpr(N==64)other=__builtin_amdgcn_ds_bpermute((lane^32)*4,k);
  // k=0 wraps k-1 to UINT_MAX, so add back all lower IDs.
  int rank=higher<1,N>(k,other,lane) + (k==0 ? lane : 0);
  return __builtin_amdgcn_ballot_w64(rank<8 && lane<N);
}
#endif

#if FOUR_RANKED8 && FOUR_SHORTLIST
// Four independent groups of 16 lanes each nominate eight keys.
// Compact them in ascending lane order, so exact ties retain their priority.
// Every destination 0..63 receives one value even when all scores are equal.
DEV uint64_t shortlist8(uint32_t k){
    int lane=threadIdx.x&63;
    int rank=higher<1,16>(k,0,lane)+(k==0?(lane&15):0);
    const bool keep=rank<8;
    uint64_t m=__builtin_amdgcn_ballot_w64(keep);
    int n=__builtin_amdgcn_mbcnt_hi(uint32_t(m>>32),__builtin_amdgcn_mbcnt_lo(uint32_t(m),0));
    int dst=keep?n:32+lane-n;
    uint32_t remapped=__builtin_amdgcn_ds_permute(dst*4,k);
    uint64_t chosen=ranked8<32>(remapped);
    return __builtin_amdgcn_ballot_w64(keep && ((chosen>>dst)&1));
}
#endif
DEV uint64_t top8_mask(uint32_t key, uint64_t cand) {
  uint64_t sel = 0; int need = TOPE, left = __builtin_popcountll(cand); key = __builtin_bitreverse32(key);
  for (int b = 0; b < 32 && left > need; b++) {         // stop as soon as the remaining candidates exactly fill the open places
    const uint64_t h = __builtin_amdgcn_ballot_w64(key & (1u << b)) & cand; const int n = __builtin_popcountll(h);
    if (n >= need) { cand = h; left = n; } else { sel |= h; need -= n; left -= n; cand &= ~h; } }
  while (left > need) { cand &= ~(1ull << (63 - __builtin_clzll(cand))); left--; }     // exact ties: drop the highest lanes
  return sel | cand; }
// Lanes of cand whose value is at or above a cut chosen so that lo_n to hi_n of them remain: halving of a 20-bit fixed-point key of the distance to the value of
// one lane of the wave (official biases lie between 5 and 36, the 256 of a layer within 0.7), which never orders two values the wrong way round, so whatever
// is left out is smaller than everything kept. 0 = no such cut (equal at 20 bits, or a distance above 2): the caller takes top8_mask.
DEV uint32_t fix_key(float f, float ref) { f = (f - ref + 2.0f) * 262144.0f; f = f > 0.0f ? f : 0.0f; return uint32_t(int(f < 1048575.0f ? f : 1048575.0f)); }
DEV float first_of(float f) { return u2f(__builtin_amdgcn_readfirstlane(f2u(f))); }
DEV uint64_t cut_mask(uint32_t co, uint64_t cand, int lo_n, int hi_n) {
  uint32_t lo = 0, hi = 1u << 20;
  while (hi - lo > 1) { const uint32_t mid = (lo + hi) >> 1; const uint64_t h = __builtin_amdgcn_ballot_w64(co >= mid) & cand; const int n = __builtin_popcountll(h);
    if (n < lo_n) hi = mid; else if (n > hi_n) lo = mid; else return h; }
  return 0; }
DEV uint32_t order_key(float f) { const uint32_t u = f2u(f + 0.0f); return u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u); }
DEV int mask_index(uint64_t m) { return __builtin_amdgcn_mbcnt_hi(uint32_t(m >> 32), __builtin_amdgcn_mbcnt_lo(uint32_t(m), 0)); }

// L needs uid[], uw[][>= TT] and uk[][>= TT] (as MlpLds); uk = which of the token's 8 picks (ascending id) the expert is. Returns the number of distinct routed experts U; entry U is the shared expert.
template <int TT, class Lds> DEV int mlp_table_local(const Ctx& c0, const float* rbias, const RouterBox& b, RouterLds& R, Lds& L) {
  const Ctx c = renew(c0);
  constexpr int NT = (TT + 1) / 2; const int g = c.wave >> 2, e = c.tid & 255;       // waves 0-3: tokens 0, 2; waves 4-7: tokens 1, 3
  const float bias = rbias[e]; uint32_t v[NT];
  poll<NT>(v, c.tag, g < TT, [&](int i) { const int t = 2 * i + g; return &b.lg[t < TT ? t : g][e]; });
  MLP_MARK(9);
  if (c.tid < EXPERTS / 32) R.um[c.tid] = 0;
  { constexpr int Z = (TT * TOPE + 1) * TT; for (int i = c.tid; i < Z; i += THREADS) { L.uw[i / TT][i % TT] = 0; L.uk[i / TT][i % TT] = -1; } }
  for (int i = 0; i < NT; i++) { const int t = 2 * i + g; if (t >= TT) break;
    const float s = 1.0f / (1.0f + __expf(-u2f(v[i]))); const uint32_t k = order_key(s + bias);
#ifndef TOP8_SLOW
    uint64_t m = cut_mask(fix_key(s + bias, first_of(s + bias)), ~0ull, TOPE, CPW); if (!m) m = top8_mask(k, ~0ull);
    if (c.lane == 0) R.cn[t][c.wave & 3] = __builtin_popcountll(m);
#else
#if FOUR_RANKED8
#if FOUR_SHORTLIST
    const uint64_t m = shortlist8(k);
#else
    const uint64_t m = ranked8<64>(k);
#endif
#else
    const uint64_t m = top8_mask(k, ~0ull);
#endif
#endif
    if (m >> c.lane & 1) { const int at = (c.wave & 3) * CPW + mask_index(m); R.ck[t][at] = k; R.cs[t][at] = s; R.ce[t][at] = e; } }
  bar();
  bool on = false; int ex = 0; float rw = 0; uint64_t m = 0;
  if (c.wave < TT) {
#ifndef TOP8_SLOW
    const int l = c.lane; const uint32_t k = R.ck[c.wave][l]; const uint64_t cand = __builtin_amdgcn_ballot_w64(l % CPW < R.cn[c.wave][l / CPW]);
    const float f = u2f(k & 0x80000000u ? k ^ 0x80000000u : ~k); m = cut_mask(fix_key(f, first_of(f)), cand, TOPE, TOPE); if (!m) m = top8_mask(k, cand);
#else
    const int l = c.lane & 31;
#if FOUR_RANKED8
    m = ranked8<32>(R.ck[c.wave][l]);
#else
    m = top8_mask(R.ck[c.wave][l], 0xffffffffull);
#endif
#endif
    on = m >> c.lane & 1; ex = R.ce[c.wave][l]; const float s = on ? R.cs[c.wave][l] : 0.0f;
#ifdef SUMFIX                                              // test only: a sum that does not depend on the order of the lanes
    rw = s / (float(wave_red(int(s * 1048576.0f), 64, OpAdd())) / 1048576.0f) * 2.5f;
#else
    rw = s / wave_red(s, 64, OpAdd()) * 2.5f;
#endif
    if (on) __scoped_atomic_fetch_or(&R.um[ex >> 5], 1u << (ex & 31), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
  }
  bar();
  int U = 0, at = 0; for (int i = 0; i < EXPERTS / 32; i++) { const uint32_t m = R.um[i]; const int n = __builtin_popcount(m); at += i < (ex >> 5) ? n : i == (ex >> 5) ? __builtin_popcount(m & ((1u << (ex & 31)) - 1)) : 0; U += n; }
  if (on) { L.uw[at][c.wave] = rw; L.uid[at] = ex; L.uk[at][c.wave] = mask_index(m); L.gamma[c.wave][mask_index(m)]=rw; }
  if (c.tid < TT) { L.uw[U][c.tid] = 1.0f; L.uk[U][c.tid] = TOPE; }       // the shared expert: every token's last pick. Before the barrier: some workgroups have none after it
  if (c.tid == 0) L.uid[U] = EXPERTS;
  bar();
  return U;
}

// rout_packed.h computes 96 consecutive K steps per half.
// Each participant owns one 16-expert tile, with one wave per half.
#if FOUR_EARLY_ROUTER && FOUR_PACKED_ROUTER
template<int TT>
DEV void router_overlap(const Ctx& c0,const __bf16* w,RouterBox& b,RouterLds& R,
                          uint32_t (*x)[HID/2]){
  if(c0.cta<128||c0.cta>=144)return;
  const Ctx c=renew(c0);
  const int r=c.lane%16,j=c.lane/16;
  const int first=(c.cta-128)*16;
  v4f acc{};
  {
    const int base=(c.wave&1)*3072+j*8;
#if FOUR_PACKED_ROUTER
    auto* a=glb((const v4i*)w+first*768+(c.wave&1)*6144+c.lane);
    constexpr int stride=64;
#else
    auto* a=glb((const v4i*)(w+(first+r)*HID+base));
    constexpr int stride=4;
#endif

    #if FOUR_PACKED_ROUTER
    constexpr int D=18;
#else
    constexpr int D=8;
#endif
    v4i wa[D];
    if(c.wave<2){
#pragma unroll
    for(int i=0;i<D;i++)wa[i]=a[stride*i];}
  const auto* src=c.hs[2*(c.slot&1)+1].xbf;
  uint32_t words[6*TT];
  poll<6*TT>(words,c.tag,true,[&](int i){return &src[i/6][(i%6)*THREADS+c.tid];});
#pragma unroll
  for(int i=0;i<6*TT;i++)x[i/6][(i%6)*THREADS+c.tid]=words[i];
  bar();
  if(c.wave<2){
    auto* y=(const v4i*)(x[r<TT?r:0]+base/2);
#pragma unroll
    for(int i=0;i<96;i++){
      auto u=wa[i%D];
      if(i+D<96)wa[i%D]=a[stride*(i+D)];
      acc=mfma_bf(u,y[4*i],acc);
      if((i&7)==7)__builtin_amdgcn_sched_barrier(0);
    }
    if(c.wave==1)*(v4f*)(&R.red[0][0]+c.lane*4)=acc;
  }
  bar();
  if(!c.wave&&r<TT){
    acc+=*(v4f*)(&R.red[0][0]+c.lane*4);
#pragma unroll
    for(int k=0;k<4;k++)put_dev(&b.lg[r][first+4*j+k],f2u(acc[k]),c.tag);
  }
  bar();}
}

#endif
template<int TT>
DEV void m12_exact_router(const Ctx& c0,const __bf16* w,RouterBox& b,RouterLds& R,
                          uint32_t (*x)[HID/2]){
#if FOUR_EARLY_ROUTER && FOUR_PACKED_ROUTER
  if constexpr(TT==4)return router_overlap<TT>(c0,w,b,R,x);
#endif
  if(c0.cta>=16)return;
  const Ctx c=renew(c0);
  const auto* src=c.hs[2*(c.slot&1)+1].xbf;
  uint32_t words[6*TT];
  poll<6*TT>(words,c.tag,true,[&](int i){return &src[i/6][(i%6)*THREADS+c.tid];});
#pragma unroll
  for(int i=0;i<6*TT;i++)x[i/6][(i%6)*THREADS+c.tid]=words[i];
  bar();
  const int r=c.lane%16,j=c.lane/16;
  const int first=c.cta*16;
  v4f acc{};
  if(c.wave<2){
    const int base=c.wave*3072+j*8;
#if FOUR_PACKED_ROUTER
    auto* a=glb((const v4i*)w+first*768+c.wave*6144+c.lane);
    constexpr int stride=64;
#else
    auto* a=glb((const v4i*)(w+(first+r)*HID+base));
    constexpr int stride=4;
#endif
    auto* y=(const v4i*)(x[r<TT?r:0]+base/2);
    #if FOUR_PACKED_ROUTER
    constexpr int D=16;
#else
    constexpr int D=8;
#endif
    v4i wa[D];
#pragma unroll
    for(int i=0;i<D;i++)wa[i]=a[stride*i];
#pragma unroll
    for(int i=0;i<96;i++){
      auto u=wa[i%D];
      if(i+D<96)wa[i%D]=a[stride*(i+D)];
      acc=mfma_bf(u,y[4*i],acc);
      if((i&7)==7)__builtin_amdgcn_sched_barrier(0);
    }
    if(c.wave==1)*(v4f*)(&R.red[0][0]+c.lane*4)=acc;
  }
  bar();
  if(!c.wave&&r<TT){
    acc+=*(v4f*)(&R.red[0][0]+c.lane*4);
#pragma unroll
    for(int k=0;k<4;k++)put_dev(&b.lg[r][first+4*j+k],f2u(acc[k]),c.tag);
  }
  bar();
}
