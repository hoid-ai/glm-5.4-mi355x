// index.h : DSA indexer inside the launch. Included by attention.h.
// Full slots (stored layers 0, 1, 2, 6, 10, ... and the draft layer) always write an index key per token; when the context is longer than
// 2048 they also score every earlier key and publish the 2048 best positions per token. The next 3 slots and cycle 1 reuse that list.
//   key    k = rope(LayerNorm(wk x8)), kept as BF16      score = sum_h w_h relu(q_h . k)
// Selection, exact: (1) every workgroup scores the same 128 sample keys and so derives, without talking, the same window around the cut; (2) one
// global histogram of 128 bins over that window (open ends) finds the bin that holds the cut; everything above is in; (3) the few keys inside
// that bin go to one workgroup per token, which picks the best of them and hands out list offsets. If the bin holds more than 7 keys on some
// workgroup (the window missed, or massive ties), st_ixslow does it with 4 global radix rounds. Equal scores: lower position first. No sort. Constants (1/sqrt(128), 1/sqrt(32)) do not change the order and are left out.
#pragma once
constexpr int GROUPS = 22, IX_ROUNDS = 4, IX_CTA = QKV_TILES, IXN_CTA = KV_CTA - MAX_T, IXW_CTA = QKV_TILES + IDX_D / 16, IXW_N = 16;   // workgroups of wk, its norm, weights_proj
DEV int stored_of(int slot) { return slot >= SLOTS ? STORED : stored_layer(slot); }
DEV int group_of(int slot) { const int l = stored_of(slot); return l == STORED ? GROUPS - 1 : l < 3 ? l : (l - 2) / 4 + 2; }
DEV bool full_slot(int slot) { const int l = stored_of(slot); return l == STORED || (!is_cycle1(slot) && (l < 3 || (l & 3) == 2)); }
DEV int list_slot(int slot) {                           // the slot of the same step whose indexer made this slot's list
  const int b = is_cycle1(slot) ? slot - 28 : slot, l = stored_of(b); return l == STORED || l < 3 ? b : b - ((l - 2) & 3); }
DEV bool ix_select(const AttnRun& e, int T) { int m = e.up[0];
  for (int u = 1; u < NU; u++) m = e.up[u] > m ? e.up[u] : m;
  return e.list && m + T / NU > DSA_K; }

#ifndef IX_SIGMA
#define IX_SIGMA 3.0f
#endif
DEV uint32_t uni_u(uint32_t v) { return uint32_t(__builtin_amdgcn_readfirstlane(int(v))); }
DEV float uni_f(float v) { return u2f(uni_u(f2u(v))); }
DEV uint32_t red_u(uint32_t v) {                        // sum over the wave
  #pragma unroll
  for (int o = 1; o < 64; o <<= 1) v += lane_xor(v, o);
  return v; }
template <int C> DEV uint32_t dppu(uint32_t v) { return uint32_t(__builtin_amdgcn_update_dpp(0, int(v), C, 0xf, 0xf, true)); }
DEV uint32_t scan_u(uint32_t v, int lane, bool down) {  // inclusive scan over the wave; down: from lane 63. All 64 lanes must be on.
#ifdef SCAN_LDS
  for (int o = 1; o < 64; o <<= 1) { const int s = down ? lane + o : lane - o; const uint32_t w = uint32_t(__builtin_amdgcn_ds_bpermute((s & 63) << 2, int(v))); v += (s >= 0 && s < 64) ? w : 0u; }
#else                                                   // inside the rows of 16 lanes by shifts, then the totals of the rows before (or behind)
  const int q = lane >> 4;
  if (!down) { v += dppu<0x111>(v); v += dppu<0x112>(v); v += dppu<0x114>(v); v += dppu<0x118>(v);
    const uint32_t a = uint32_t(__builtin_amdgcn_readlane(int(v), 15)), b = uint32_t(__builtin_amdgcn_readlane(int(v), 31)), d = uint32_t(__builtin_amdgcn_readlane(int(v), 47)); v += q == 0 ? 0u : q == 1 ? a : q == 2 ? a + b : a + b + d; }
  else { v += dppu<0x101>(v); v += dppu<0x102>(v); v += dppu<0x104>(v); v += dppu<0x108>(v);
    const uint32_t a = uint32_t(__builtin_amdgcn_readlane(int(v), 48)), b = uint32_t(__builtin_amdgcn_readlane(int(v), 32)), d = uint32_t(__builtin_amdgcn_readlane(int(v), 16)); v += q == 3 ? 0u : q == 2 ? a : q == 1 ? a + b : a + b + d; }
#endif
  return v; }

// ---- index key of every new token: LayerNorm, RoPE on the first 64 dims, cache + mailbox. One wave of workgroup IXN_CTA + t.
template <int T> DEV void st_ixkey(const Ctx& c0, const AttnRun& e, AttnScratch& S) {
  if (!e.ixk || e.share_back || !full_slot(c0.slot) || c0.cta < IXN_CTA || c0.cta >= IXN_CTA + T || c0.tid >= 64) return;
  const Ctx c = renew(c0); const int t = c.cta - IXN_CTA, d = 2 * c.lane; const LayerW& L = *c.L;
  auto cs = glb(e.cos_sin) + size_t(pos_of<T>(e, t)) * 64 + (c.lane & 31); const float co = cs[0], si = cs[32];
  const float wa = glb(L.ix_kn_w)[d], wb = glb(L.ix_kn_w)[d + 1], ba = glb(L.ix_kn_b)[d], bb = glb(L.ix_kn_b)[d + 1];
  uint32_t v[1]; poll<1>(v, c.tag, true, [&](int) { return &S.qkv[c.cta % QREP][t][QKV_ROWS / 2 + c.lane]; });
  float a = bf_lo(v[0]), b = bf_hi(v[0]); const float m = wave_red(a + b, 64, OpAdd()) / IDX_D; a -= m; b -= m;
  const float r = 1.0f / sqrtf(wave_red(a * a + b * b, 64, OpAdd()) / IDX_D + 1e-6f);
  a = a * r * wa + ba; b = b * r * wb + bb;
  if (c.lane < 32) { const float x = a * co - b * si, y = a * si + b * co; a = x; b = y; }
  const uint32_t w = bf_pair(a, b); put_dev(&S.ixown[t][c.lane], w, c.tag);
  __scoped_atomic_store_n(glb((uint32_t*)(e.ixk + (size_t(group_of(c.slot)) * e.kv_len + row_of<T>(e, t)) * IDX_D) + c.lane), w, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
// ---- index query: wq_b (32 heads x 128) on the normed, quantised q; 32 rows on each workgroup without a q_b tile, which norms q for itself
struct IxPre { GemvW<2> q[2]; v4i w[3]; };                // weights of a selecting slot's extra stages, asked for before the slot's input exists
template <int T> DEV void ixw_load(const Ctx& c, IxPre& P);
template <int T> DEV void index_prefetch(const Ctx& c0, IxPre& P) {
  const Ctx c = renew(c0); const bool on = c.cta < 128;
  #pragma unroll
  for (int k = 0; k < 2; k++) ordered_load<QL>(P.q[k], c.L->ix_wq, on ? (2 * c.cta + k) * 16 : 0, c.lane, c.wave, on);
  ixw_load<T>(c, P); }
template <int T> DEV void st_ixq(const Ctx& c0, const AttnRun& e, const IxPre& P, AttnScratch& S, uint32_t* lds) {
  const Ctx c = renew(c0); const LayerW& L = *c.L;
  float nq[4]; for (int i = 0; i < 4; i++) nq[i] = glb(L.n_q)[4 * c.tid + i];
  const int h = c.cta >> 2, k = (c.tid >> 3) & 1, d = (c.cta & 3) * 32 + k * 16 + 2 * (c.tid & 7), t = (c.tid >> 4) % T;
  auto cs = glb(e.cos_sin) + size_t(pos_of<T>(e, t)) * 64 + ((d >> 1) & 31); const float co = cs[0], si = cs[32];
  uint32_t *x = lds, *xs = lds + T * QL / 4; float* red = (float*)(xs + T * QL / 32);
  q_norm_mx<T>(c, S, nq, x, xs, red); STAMP(c, 25);
  #pragma unroll
  for (int q = 0; q < 2; q++) ordered_run<QL>(P.q[q], x, QL / 4, xs, QL / 32, T, c.lane, c.wave, red + q * WAVES * 256);
  bar();
  if (c.tid < 16 * T) { const int i = c.tid & 7; const float* rd = red + k * WAVES * 256; float a = bf_round(ordered_sum(rd, 2 * i, t)), b = bf_round(ordered_sum(rd, 2 * i + 1, t));
    if (d < IDX_D / 2) { const float na = a * co - b * si, nb = a * si + b * co; a = na; b = nb; }
    const uint32_t w = bf_pair(a, b);
    #pragma unroll
    for (int m = 0; m < QREP; m++) put_dev(&S.ixq[m][t][h][d >> 1], w, c.tag); }
  bar(); STAMP(c, 26);
}
// index hidden-state weights. The eight parts interleave groups of
// 32 columns. Each part uses one wave and 24 consecutive BF16 MFMAs.
template <int T> DEV void ixw_load(const Ctx& c, IxPre& P) {
  const int u = c.cta - IXW_CTA;
  const bool on = u >= 0 && u < IXW_N && c.wave == 0;
  const int h = (u >> 3) * 16 + (c.lane & 15), g = c.lane >> 4;
  #pragma unroll
  for (int i = 0; i < 3; i++)
    P.w[i] = *(GLB const v4i*)(glb(c.L->ix_wp) + (on ? size_t(h) * HID + ((u & 7) + i * 8) * 32 + 8 * g : 0));
}
template <int T> DEV void st_ixw(const Ctx& c0, const IxPre& P, AttnScratch& S, uint32_t* lds) {
  if (c0.cta < IXW_CTA || c0.cta >= IXW_CTA + IXW_N) return;
  const Ctx c = renew(c0);
  const int u = c.cta - IXW_CTA, g = c.lane >> 4;
  const HalfScratch& H = c.hs[2 * (c.slot & 1)];
  {
    constexpr int PER = (T * 384 + THREADS - 1) / THREADS;
    uint32_t v[PER];
    auto at = [&](int q) { int n = c.tid + q * THREADS; return n < T * 384 ? n : c.tid % 384; };
    poll<PER>(v, c.tag, true, [&](int q) {
      const int n = at(q), j = n % 384;
      return &H.xbf[n / 384][((j / 16) * 8 + (u & 7)) * 16 + j % 16];
    });
    #pragma unroll
    for (int q = 0; q < PER; q++)
      if (c.tid + q * THREADS < T * 384) lds[c.tid + q * THREADS] = v[q];
  }
  bar();
  if (c.wave == 0) {
    const int r = c.lane & 15, h = (u >> 3) * 16 + r;
    const int row = r < T ? r : 0;
    v4f y = {0,0,0,0};
    #pragma unroll
    for (int i = 0; i < 24; i++) {
      const v4i a = i < 3 ? P.w[i] : *(GLB const v4i*)(glb(c.L->ix_wp) +
                     size_t(h) * HID + ((u & 7) + i * 8) * 32 + 8 * g);
      y = mfma_bf(a, *(const v4i*)(lds + row * 384 + i * 16 + g * 4), y);
    }
    if (r < T) {
      #pragma unroll
      for (int j = 0; j < 4; j++)
        put_dev(&S.ixw[r][u & 7][(u >> 3) * 16 + g * 4 + j], f2u(y[j]), c.tag);
    }
  }
  bar(); STAMP(c, 27);
}
// ---- scores of this workgroup's block of positions, then the global top 2048 of every token
constexpr int IX_SMP = 128, IX_BINS = 128, IX_CAND = 8, IX_ZOOM = 2, IX_UP = 32;  // sample keys; bins; pairs a workgroup sends the picker: 1 count + 7 scores
DEV uint32_t cnt64(bool b) { return uint32_t(__builtin_popcountll(__builtin_amdgcn_ballot_w64(b))); }
template <int T> DEV void st_ixslow(const Ctx& c0, const AttnRun& e, AttnScratch& S, const float* sc, float* tmp, uint32_t* hist);
struct IxKey { v4i a[4]; };
DEV void ix_block(int n, int cta, int& block, int& first, int& cnt) { block = ((n + CTAS * 16 - 1) / (CTAS * 16)) * 16; first = cta * block; cnt = n - first; if (cnt > block) cnt = block; if (cnt < 0) cnt = 0; }
// Where word u = (row t * 32 + head h) * 64 + w of the queries sits in the shared memory: in the order in which the 64 lanes of a wave read it. Row by row
// (256 bytes apart) all 16 lanes of a tile row met in the same 4 of the 32 banks, and a tile took 4.0 us instead of 1.7 (MEASURED).
DEV int ix_qat(int u) { const int w = u & 63, h = (u >> 6) & (IDX_H - 1), t = u / (IDX_H * 64); return (((t * (IDX_H / 16) + (h >> 4)) * 4 + (w >> 4)) * 64 + ((w >> 2) & 3) * 16 + (h & 15)) * 4 + (w & 3); }
// serial head accumulation after an LDS transpose. Each wave has
// 2 * 4 * 16 * 4 = 512 words and writes only its own 16-key output.
template <int T, int J> DEV void ix_score(const IxKey (&k)[J], const uint32_t* q, const float* hw,
                  int lane, float* const (&out)[J], float* tmp, int wave) {
  const int g = lane >> 4, r = lane & 15;
  v4f* slab = (v4f*)(tmp + wave * 512);
  for (int t = 0; t < T; t++) {
    #pragma unroll
    for (int j = 0; j < J; j++) {
      #pragma unroll
      for (int b = 0; b < 2; b++) {
        v4f y = {0,0,0,0};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          v4i a = *(const v4i*)(q + (((t * 2 + b) * 4 + i) * 64 + lane) * 4);
          y = mfma_bf(a, k[j].a[i], y);
        }
        slab[(b * 4 + g) * 16 + r] = y;
      }
      __syncwarp();
      if (lane < 16) {
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          v4f y = slab[i * 16 + r];
          #pragma unroll
          for (int z = 0; z < 4; z++) sum += fmaxf(y[z], 0.f) * hw[t * IDX_H + i * 4 + z];
        }
        out[j][t * THREADS + r] = sum;
      }
      __syncwarp();
    }
  }
}
// Exact order of finite scores. Canonicalize signed zero, flip sign for positives and all bits for negatives.
// As in pf_top, refine on the actual bits. Range subdivision can conflate distinct scores near zero.
DEV uint32_t ix_key(uint32_t u) {
  if ((u << 1) == 0) u = 0;
  return u ^ ((0u - (u >> 31)) | 0x80000000u);
}
// the best `need` of this wave's workgroup-wide candidate set; runs on one workgroup a token
template <int T> DEV void ix_pick(const Ctx& c, AttnScratch& S, int t, uint32_t need, uint32_t* tmp, uint32_t* hist) {
  constexpr int PER = IX_CAND / 2; const int tid = c.tid, lane = c.lane, wave = c.wave, half = (tid & 1) * PER; uint32_t w[PER]; poll<PER>(w, c.tag, true, [&](int i) { return &S.ixcand[t][tid >> 1][half + i]; });
  STAMP(c, 9);
  uint32_t live = 0, sel = 0; float a = INFINITY, b = -INFINITY;                        // live: bit per own candidate
  #pragma unroll
  for (int i = 0; i < PER; i++) { const float v = u2f(w[i]); const bool on = !(half == 0 && i == 0) && v > -INFINITY; live |= uint32_t(on) << i; a = on ? fminf(a, v) : a; b = on ? fmaxf(b, v) : b; }
  const uint32_t sure = half == 0 ? w[0] >> 16 : 0u;
#ifndef IX_RADIX
  // Few candidates (the rule: 50 .. 100): put them into a short list, let every one count the better ones. One step instead of up to four radix rounds.
  // The list is in position order, and of equal scores the lower position wins, as below. Places by prefix sum: 512 atomic adds on one word take 2.7 us, MEASURED.
  constexpr uint32_t SHORT = 256; uint32_t *list = hist, *rank = hist + SHORT; const uint32_t mine_n = uint32_t(__builtin_popcount(live)), upto = scan_u(mine_n, lane, false);
  if (lane == 63) tmp[16 + wave] = upto;
  if (tid < int(SHORT)) rank[tid] = 0;
  bar();
  const uint32_t wn = lane < 8 ? tmp[16 + (lane & 7)] : 0u, at0 = upto - mine_n + red_u(lane < wave ? wn : 0u), nc = uni_u(red_u(wn));
  if (nc <= SHORT) { { uint32_t at = at0;
    #pragma unroll
    for (int i = 0; i < PER; i++) if (live >> i & 1) list[at++] = ix_key(w[i]); }
    bar();
    const int G = nc <= 64 ? 1 : nc <= 128 ? 2 : 4, per = 8 / G, grp = wave / per, part = wave % per;        // 64 candidates a group; the waves of a group share the others
    const uint32_t me = uint32_t(grp * 64 + lane), j0 = nc * uint32_t(part) / uint32_t(per), j1 = nc * uint32_t(part + 1) / uint32_t(per), my = me < nc ? list[me] : ~0u; uint32_t better = 0;
    for (uint32_t b = j0; b < j1; b += 64) { const uint32_t m = j1 - b < 64 ? j1 - b : 64; const int o = int(uint32_t(lane) < m ? list[b + lane] : 0u);
      for (uint32_t k = 0; k < m; k++) { const uint32_t x = uint32_t(__builtin_amdgcn_readlane(o, int(k))); better += uint32_t(x > my) + uint32_t(x == my && b + k < me); } }
    if (me < nc) __scoped_atomic_fetch_add(rank + me, better, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
    bar(); { uint32_t at = at0;
    #pragma unroll
    for (int i = 0; i < PER; i++) if (live >> i & 1) { sel |= uint32_t(rank[at] < need) << i; at++; } }
    live = 0; bar(); STAMP(c, 19);
  } else
#endif
  {
  a = wave_red(a, 64, OpMin()); b = wave_red(b, 64, OpMax()); if (lane == 0) { tmp[2 * wave] = f2u(a); tmp[2 * wave + 1] = f2u(b); }
  bar();
  float lo = wave_red(lane < 8 ? u2f(tmp[2 * (lane & 7)]) : INFINITY, 64, OpMin()), hi = wave_red(lane < 8 ? u2f(tmp[2 * (lane & 7) + 1]) : -INFINITY, 64, OpMax());
  bar();
  // Shift the smallest surviving key to zero. Skip the common leading zero bits of the resulting range.
  // Never discard low bits while they can change which candidate wins, even across a sign boundary.
  const uint32_t first = ix_key(f2u(uni_f(lo))), last = ix_key(f2u(uni_f(hi)));
  const int width = 32 - __builtin_clz((last - first) | 1u);
  #pragma unroll
  for (int i = 0; i < PER; i++) w[i] = ix_key(w[i]) - first;
  STAMP(c, 32);
  for (int rd = 0; rd * 8 < width && need; rd++) {
    const int sh = width > (rd + 1) * 8 ? width - (rd + 1) * 8 : 0;
    if (tid < 256) hist[tid] = 0;
    bar(); if (rd == 0) STAMP(c, 33);
    int bin[PER];
    #pragma unroll
    for (int i = 0; i < PER; i++) { bin[i] = int((w[i] >> sh) & 255);
      if (live >> i & 1) __scoped_atomic_fetch_add(hist + bin[i], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); }
    bar(); if (rd == 0) STAMP(c, 34);
    if (wave == 0) { uint32_t h[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) h[i] = hist[4 * lane + i];
      const uint32_t own = h[0] + h[1] + h[2] + h[3]; uint32_t up = scan_u(own, lane, true) - own, above = 0, in = 0; int at = -1;
      #pragma unroll
      for (int i = 3; i >= 0; i--) { if (at < 0 && up < need && up + h[i] >= need) { at = 4 * lane + i; above = up; in = h[i]; } up += h[i]; }
      const int j = int(wave_red(float(at), 64, OpMax())); above = red_u(above); in = red_u(in); if (lane == 0) { tmp[0] = uint32_t(j); tmp[1] = above; tmp[2] = in; } }
    bar();
    const int j = int(uni_u(tmp[0])); const uint32_t above = uni_u(tmp[1]), in = uni_u(tmp[2]);
    bar(); if (rd == 0) STAMP(c, 35); if (rd == 1) STAMP(c, 36); if (rd == 2) STAMP(c, 37); if (rd == 3) STAMP(c, 38);
    if (j < 0) { sel |= live; live = 0; break; }                                                     // fewer than needed: cannot happen, take all
    uint32_t in_bin = 0;
    #pragma unroll
    for (int i = 0; i < PER; i++) { sel |= (live >> i & 1 && bin[i] > j) ? 1u << i : 0u; in_bin |= uint32_t(bin[i] == j) << i; }
    live &= in_bin; need -= above; if (in == need) { sel |= live; live = 0; break; }
  }
  STAMP(c, 19);
  // equal scores: position order = (workgroup, rank) order = thread order
  { const uint32_t n = uint32_t(__builtin_popcount(live)), in = scan_u(n, lane, false); if (lane == 63) tmp[wave] = in;
    bar();
    uint32_t p = in - n + red_u(lane < wave ? tmp[lane & 7] : 0u);
    #pragma unroll
    for (int i = 0; i < PER; i++) if (live >> i & 1) { if (p < need) sel |= 1u << i; p++; } }
  }
  // selected set and list offset of every workgroup
  { const uint32_t nb = uint32_t(__builtin_amdgcn_update_dpp(0, int(sel), 0xB1, 0xf, 0xf, true)), mask = half ? 0u : sel | nb << PER, n = half ? 0u : sure + uint32_t(__builtin_popcount(mask)), in = scan_u(n, lane, false);
    bar();
    if (lane == 63) tmp[8 + wave] = in;
    bar();
    const uint32_t off = in - n + red_u(lane < wave ? tmp[8 + (lane & 7)] : 0u);
    if (!half) { put_dev(&S.ixoff[t][tid >> 1][0], off, c.tag); put_dev(&S.ixoff[t][tid >> 1][1], mask, c.tag); } }
  bar();
}
namespace ixshort {
using u32=uint32_t;
using u64=unsigned long long;
constexpr int K=2048,T=512,W=T/64;
__device__ __forceinline__ u32 key(float f){
  u32 b=__builtin_bit_cast(u32, f+0.f);
  return b^(u32(int32_t(b)>>31)|0x80000000u);
}
__device__ __forceinline__ u32 scan(u32 x,int lane){
#pragma unroll
  for(int s=1;s<64;s*=2){
    u32 t=__shfl_up(x,s);
    if(lane>=s)x+=t;
  }
  return x;
}
constexpr int PERWAVE=768;
template<int MEM> struct Shared{
  u32 mem[MEM];
  u32 waves[W],cutoff,ties,valid;
};

template<int PER,int MEM>
__device__ __forceinline__ void choose(Shared<MEM>& sh,const u32* keys, const float* sc, int n, u32& cur, u32& need){

  unsigned raw_tid=threadIdx.x;
#if FOUR_FRESH_TID
  asm volatile("" : "+v"(raw_tid));
#endif
  const int t=int(raw_tid), lane=t%64,wave=t/64;
  u32* hist=sh.mem;
  cur=0;
#pragma unroll
  for(int step=0;step<4;step++){
    const int BANK=step==0?8:step==1?4:2;
    int shift=24-step*8;
    for(int i=t;i<256*BANK;i+=T)hist[i]=0;
    __syncthreads();
    auto add=[&](u32 v){
      const u32 bin=(v>>shift)&255;
      if(v && ((v>>shift)>>8)==cur)atomicAdd(&hist[bin*BANK+t%BANK],1u);
    };
    if constexpr(PER){
#pragma unroll
      for(int i=0;i<PER;i++)add(keys[i]);
    }else{
      for(int i=t;i<n;i+=T)add(key(sc[i]));
    }
    __syncthreads();
    u32 sum=0;
    if(t<256){
#pragma unroll
      for(int j=0;j<BANK;j++)sum+=hist[(255-t)*BANK+j];
    }
    u32 local=scan(sum,lane);
    if(lane==63)sh.waves[wave]=local;
    __syncthreads();
    u32 base=0;
#pragma unroll
    for(int j=0;j<4;j++)base+=(j<wave)?sh.waves[j]:0;
    if(base+local>=need && base+local-sum<need){
      sh.cutoff=(cur<<8)|(255-t); sh.ties=need-(base+local-sum);
      if(step==2)sh.valid=base+local==need;
    }
    __syncthreads();
    cur=sh.cutoff; need=sh.ties;
    // If the entire prefix bin qualifies, a conservative floor at its
    // lowest possible key is exact. Keep all equal candidates. Skip zero
    // to exclude padding. Pivots can conservatively shortlist extra items.
    const bool done=step==2 && cur && sh.valid;
    __syncthreads();
    if(done){cur<<=8;return;}
  }
}

template<int PER,bool MAP,int MEM>
__device__ __forceinline__ void emit(Shared<MEM>& sh, const u32* keys, const u32* indices,
                                     const float* sc, int n, u32 cur,u32 need,pair_t* out,u32 tag){
  // Prefix records hold (#equal << 12) + #greater. At most 2047 greater.
  constexpr int MAX=PER?PER*T:262144, GROUP=(MAX/64+T-1)/T;
  unsigned raw_tid=threadIdx.x;
#if FOUR_FRESH_TID
  asm volatile("" : "+v"(raw_tid));
#endif
  const int t=int(raw_tid),lane=t%64,wave=t/64;
  u32* counts=sh.mem;
  for(int j=t;j<GROUP*T;j+=T)counts[j]=0;
  __syncthreads();
  const int rounds=PER?PER:(n+T-1)/T;
  for(int i=0;i<rounds;i++){
    const int pos=i*T+t;
    const u32 k=PER?keys[i]:(pos<n?key(sc[pos]):0);
    const u64 gt=__ballot(k>cur),eq=__ballot(k==cur);
    if(lane==0)counts[i*W+wave]=__popcll(gt)+(__popcll(eq)<<12);
  }
  __syncthreads();
  u32 c[GROUP],total=0;
#pragma unroll
  for(int i=0;i<GROUP;i++){c[i]=counts[t*GROUP+i];total+=c[i];}
  const u32 local=scan(total,lane);
  if(lane==63)sh.waves[wave]=local;
  __syncthreads();
  u32 start=local-total;
#pragma unroll
  for(int i=0;i<W;i++)start+=(i<wave)?sh.waves[i]:0;
#pragma unroll
  for(int i=0;i<GROUP;i++){counts[t*GROUP+i]=start;start+=c[i];}
  __syncthreads();
  const u64 lower=(1ull<<lane)-1;
  for(int i=0;i<rounds;i++){
    const int pos=i*T+t;
    const u32 k=PER?keys[i]:(pos<n?key(sc[pos]):0);
    const u64 gt=__ballot(k>cur),eq=__ballot(k==cur);
    const u32 before=counts[i*W+wave];
    const u32 eq0=(before>>12)+__popcll(eq&lower);
    const u32 gt0=(before&4095)+__popcll(gt&lower);
    if(k>cur || (k==cur && eq0<need))put_dev(out+gt0+(eq0<need?eq0:need),pos,tag);
  }
}

// For up to 8,192 keys the ordinary radix fits in one workgroup.
// Keep the original score order and publish each FP32 word with its tag.
// One workgroup per live row consumes this slot's scores, emits an ordered
// list into the regular tagged mailbox, and all other workgroups move on.
template<int PER>
DEV void consume(const Ctx& c,const AttnRun& e,AttnScratch& s,int row,int n,uint32_t* lds){
  const int tid=c.tid;
  auto* out=e.list+(size_t(group_of(c.slot))*MAX_T+row)*DSA_K;
  if(n<=K){
    for(int i=tid;i<K;i+=T)put_dev(out+i,i<n?unsigned(i):~0u,c.tag);
    return;
  }
  auto& sh=*reinterpret_cast<Shared<2048>*>(lds);
  u32 values[PER];
  poll<PER>(values,c.tag,true,[&](int i){
    int idx=i*T+tid;
    idx=idx<n?idx:0;
    return &s.ixhist[0][row][idx>>8][idx&255];
  });
  #pragma unroll
  for(int i=0;i<PER;i++)values[i]=i*T+tid<n?ix_key(values[i]):0;
  u32 cur,need=K;
  choose<PER>(sh,values,nullptr,n,cur,need);
  emit<PER,false>(sh,values,nullptr,nullptr,n,cur,need,out,c.tag);
}
template<int ROWS>
DEV void exchange(const Ctx& c,const AttnRun& e,AttnScratch& s,int p0,int first,int count,const float* sc,uint32_t* lds){
  if(c.tid<count){
    const int idx=first+c.tid;
    #pragma unroll
    for(int row=0;row<ROWS;row++)
      if(idx<=p0+row)put_dev(&s.ixhist[0][row][idx>>8][idx&255],f2u(sc[row*T+c.tid]),c.tag);
  }
  bar();
  if(c.cta<ROWS){
    const int n=p0+c.cta+1;
    if(n<=4096)consume<8>(c,e,s,c.cta,n,lds);
    else consume<16>(c,e,s,c.cta,n,lds);
  }
  bar();
}
}
template <int T> DEV void st_ixtop(const Ctx& c0, const AttnRun& e, AttnScratch& S, uint32_t* lds) {
  static_assert(T <= 8, "up to eight rows");
  static_assert(T * (IDX_H * (IDX_D/2 + 1) + 2 * THREADS) + WAVES * 512 <= 36864, "This configuration has no live LDS keys here");
  const Ctx c = renew(c0); const int tid = c.tid, lane = c.lane, wave = c.wave, grp = group_of(c.slot); constexpr int R = T / NU;
  int blk[NU], fst[NU], cn[NU];                           // every user has an own set of positions: this workgroup takes one block of each; <= 512 for 128K tokens
  #pragma unroll
  for (int u = 0; u < NU; u++) ix_block(e.up[u] + R, c.cta, blk[u], fst[u], cn[u]);
  uint32_t* q = lds; float *hw = (float*)(q + T * IDX_H * IDX_D / 2), *sc = hw + T * IDX_H, *smp = sc + T * THREADS, *tmp = smp + T * THREADS; uint32_t* hist = (uint32_t*)(tmp + 64);
  const int g = lane >> 4, r = lane & 15;
  auto load = [&](int u, int pos) __attribute__((device, always_inline)) { IxKey k;                // the new tokens' own keys come by mailbox, never from the cache
    #pragma unroll
    for (int i = 0; i < 4; i++) k.a[i] = *(GLB const v4i*)(glb(e.ixk) + (size_t(grp) * e.kv_len + pick(e.ub,u) + (pos < pick(e.up,u) ? pos : 0)) * IDX_D + i * 32 + 8 * g);
    return k; };
  // this wave's keys (1, 2 or 4 tiles: up to 32K, 64K, 128K tokens) and its 16 sample keys are on their way while q is not there yet
  IxKey sk, ks[4];
  auto ask = [&](int u) __attribute__((device, always_inline)) { sk = load(u, int((long long)(wave * 16 + r) * e.up[u] / IX_SMP));
    auto mine_k = [&](int j) __attribute__((device, always_inline)) { const int kp = (wave + WAVES * j) * 16 + r; return load(u, fst[u] + (kp < cn[u] ? kp : 0)); };
    ks[0] = mine_k(0); if (blk[u] > THREADS / 4) ks[1] = mine_k(1); if (blk[u] > THREADS / 2) { ks[2] = mine_k(2); ks[3] = mine_k(3); } };
  if constexpr(T<7){
  if(NU==1 && e.up[0]+T<=8192){
    ks[0]=load(0,fst[0]+r);
    ks[1]=load(0,fst[0]+16+r);
  }else ask(0);
  }
  { constexpr int N1 = T * IDX_H * IDX_D / 2, N = N1 + T * IDX_H * 8, PER = (N + THREADS - 1) / THREADS; uint32_t v[PER]; const int k = c.cta % QREP; float* part = tmp;    // 256 T parts of hw
    if constexpr(T==8){
      constexpr int P=18;
      static_assert(PER%P==0);
#pragma unroll 2
      for(int offset=0;offset<PER;offset+=P){
        uint32_t u0[P];
    poll<P>(u0, c.tag, true, [&](int i) { int u = tid + (i + offset) * THREADS; if (u >= N) u = tid; return u < N1 ? &S.ixq[k][0][0][u] : &S.ixw[(u - N1) >> 8][((u - N1) >> 5) & 7][(u - N1) & 31]; });
    #pragma unroll
    for (int i = 0; i < P; i++) { const int u = tid + (i + offset) * THREADS; if (u < N1) q[ix_qat(u)] = u0[i]; else if (u < N) part[u - N1] = u2f(u0[i]); }
      }
    }else{
    poll<PER>(v, c.tag, true, [&](int i) { int u = tid + i * THREADS; if (u >= N) u = tid; return u < N1 ? &S.ixq[k][0][0][u] : &S.ixw[(u - N1) >> 8][((u - N1) >> 5) & 7][(u - N1) & 31]; });
    #pragma unroll
    for (int i = 0; i < PER; i++) { const int u = tid + i * THREADS; if (u < N1) q[ix_qat(u)] = v[i]; else if (u < N) part[u - N1] = u2f(v[i]); }
    }
    bar();
    if (tid < T * IDX_H) { float s = 0;
      #pragma unroll
      for (int i = 0; i < 8; i++) s += part[(tid >> 5) * 256 + i * 32 + (tid & 31)];
      hw[tid] = s; } }
  bar(); STAMP(c, 28);
  // Up to 32 keys per CTA. One wave per prompt token. No pivot sample.
  if constexpr(NU==1) if(e.up[0]+T<=8192){
    if(wave<T && cn[0]){
      if constexpr(T>=7){
        ks[0]=load(0,fst[0]+r);
        ks[1]=load(0,fst[0]+16+r);
      }
      IxKey tile[2]={ks[0],ks[1]};
      #pragma unroll
      for(int j=0;j<2;j++){
        const int pos=fst[0]+j*16+r;
        if(pos>=e.up[0] && pos<e.up[0]+T){
          uint32_t w[16];
          poll<16>(w,c.tag,true,[&](int i){return &S.ixown[pos-e.up[0]][(i>>2)*16+4*g+(i&3)];});
          #pragma unroll
          for(int i=0;i<4;i++)tile[j].a[i]=(v4i){int(w[4*i]),int(w[4*i+1]),int(w[4*i+2]),int(w[4*i+3])};
        }
      }
      auto* qq=q+wave*IDX_H*64;
      auto* ww=hw+wave*IDX_H;
      float* const dest[2]={sc+wave*THREADS,sc+wave*THREADS+16};
      ix_score<1>(tile,qq,ww,lane,dest,tmp,wave);
    }
    bar();
    ixshort::exchange<T>(c,e,S,e.up[0],fst[0],cn[0],sc,lds);
    return;
  }
  if constexpr(NU==2 && T==8) if(e.up[0]+4<=8192 && e.up[1]+4<=8192){
    const int user=wave/4, base=user*4;
    const int first=pick(fst,user),count=pick(cn,user),start=pick(e.up,user);
    if(wave<T && count){
      if constexpr(T>=7){
        ks[0]=load(user,first+r);
        ks[1]=load(user,first+16+r);
      }
      IxKey tile[2]={ks[0],ks[1]};
      #pragma unroll
      for(int j=0;j<2;j++){
        const int pos=first+j*16+r;
        if(pos>=start && pos<start+4){
          uint32_t w[16];
          poll<16>(w,c.tag,true,[&](int i){return &S.ixown[base+pos-start][(i>>2)*16+4*g+(i&3)];});
          #pragma unroll
          for(int i=0;i<4;i++)tile[j].a[i]=(v4i){int(w[4*i]),int(w[4*i+1]),int(w[4*i+2]),int(w[4*i+3])};
        }
      }
      auto* qq=q+wave*IDX_H*64;
      auto* ww=hw+wave*IDX_H;
      float* const dest[2]={sc+wave*THREADS,sc+wave*THREADS+16};
      ix_score<1>(tile,qq,ww,lane,dest,tmp,wave);
    }
    bar();
    // Each user's scores remain in local sequence order.
#pragma unroll
    for(int row=0;row<T;row++){
      const int u=row/4,idx=fst[u]+tid;
      if(tid<cn[u] && idx<=e.up[u]+row%4)
        put_dev(&S.ixhist[0][row][idx>>8][idx&255],f2u(sc[row*THREADS+tid]),c.tag);
    }
    bar();
    if(c.cta<T){
      const int n=pick(e.up,c.cta/4)+c.cta%4+1;
      if(n<=4096)ixshort::consume<8>(c,e,S,c.cta,n,lds);
      else ixshort::consume<16>(c,e,S,c.cta,n,lds);
    }
    bar();
    return;
  }
  if constexpr(T>=7)ask(0);

  #pragma unroll
  for (int u = 0; u < NU; u++) { if (u) ask(u); const int first = fst[u], cnt = cn[u], block = blk[u], p0 = e.up[u];
  { int own = -1;                                          // the new tokens' own keys (at most one a lane) come by mailbox
    #pragma unroll
    for (int j = 0; j < 4; j++) { const int kp = (wave + WAVES * j) * 16 + r; if (kp < cnt && first + kp >= p0) own = j; }
    if (own >= 0) { const int kp = (wave + WAVES * own) * 16 + r; uint32_t w[16]; poll<16>(w, c.tag, true, [&](int i) { return &S.ixown[u * R + first + kp - p0][(i >> 2) * 16 + 4 * g + (i & 3)]; });
      #pragma unroll
      for (int j = 0; j < 4; j++) if (own == j)
        #pragma unroll
        for (int i = 0; i < 4; i++) ks[j].a[i] = (v4i){int(w[4 * i]), int(w[4 * i + 1]), int(w[4 * i + 2]), int(w[4 * i + 3])}; } }
  { float *o0 = sc + u * R * THREADS + wave * 16, *os = smp + u * R * THREADS + wave * 16; const uint32_t* uq = q + u * R * (IDX_H * 64); const float* uw = hw + u * R * IDX_H;
    if (block > THREADS / 2) { const IxKey k5[5] = {ks[0], ks[1], ks[2], ks[3], sk}; float* const o[5] = {o0, o0 + THREADS / 4, o0 + THREADS / 2, o0 + 3 * THREADS / 4, os}; ix_score<R>(k5, uq, uw, lane, o, tmp, wave); }
    else if (block > THREADS / 4) { const IxKey k3[3] = {ks[0], ks[1], sk}; float* const o[3] = {o0, o0 + THREADS / 4, os}; ix_score<R>(k3, uq, uw, lane, o, tmp, wave); }
    else { const IxKey k2[2] = {ks[0], sk}; float* const o[2] = {o0, os}; ix_score<R>(k2, uq, uw, lane, o, tmp, wave); } } }
  bar(); STAMP(c, 29);
  // window: waves 2 t (lower end) and 2 t + 1 (upper end) bisect for the sample value with the wanted number of larger ones
  if (T > 4 ? wave < T : wave < 2 * T) for (int end = T > 4 ? 0 : wave & 1; end < (T > 4 ? 2 : (wave & 1) + 1); end++) { const int t = T > 4 ? wave : wave >> 1; const float a = smp[t * THREADS + lane], a2 = smp[t * THREADS + 64 + lane], p = float(DSA_K) / float(pos_of<T>(e, t) + 1);
    const float mid = float(IX_SMP) * p, m = IX_SIGMA * sqrtf(float(IX_SMP) * p * fmaxf(1.0f - p, 0.0f)) + 2.0f, want = end ? mid - m : mid + m;
    float x = wave_red(fminf(a, a2), 64, OpMin()), y = wave_red(fmaxf(a, a2), 64, OpMax());
    if (want <= 0.0f) x = y; else if (want >= float(IX_SMP)) y = x;
    else { const uint32_t w = uint32_t(want);
      for (int i = 0; i < 8; i++) { const float z = 0.5f * (x + y); if (cnt64(a > z) + cnt64(a2 > z) > w) x = z; else y = z; } }
    if (lane == 0) tmp[2 * t + end] = y; }
  bar();
  float v[T], lo[T], hi[T]; int bin[T]; bool ok[T];
  #pragma unroll
  for (int t = 0; t < T; t++) { lo[t] = uni_f(tmp[2 * t]); hi[t] = uni_f(tmp[2 * t + 1]); ok[t] = tid < cn[t / R] && fst[t / R] + tid <= e.up[t / R] + t % R; v[t] = ok[t] ? sc[t * THREADS + tid] : 0.0f;
    // the last IX_UP bins reach one window past hi. At 100K tokens the cut is the top 2 %, and for 1 row in 4 none of 64 samples lay above it.
    const float d = hi[t] - lo[t], f = d > 0.0f ? (v[t] < hi[t] ? (v[t] - lo[t]) * (float(IX_BINS - IX_UP) / d) : float(IX_BINS - IX_UP) + (v[t] - hi[t]) * (float(IX_UP) / d)) : 0.0f;
    const int b = int(fminf(fmaxf(f, 0.0f), float(IX_BINS - 1))); bin[t] = b; }
  bar();
  // The cut's bin may hold more scores of one workgroup than the picker takes (neighbours in real text score alike): zoom into that bin, at most IX_ZOOM times.
  // Every bin function is monotone, so the order stays exact whatever the rounding. Pass z reuses the mailboxes with its own tag: its sums exist only after
  // every workgroup has read the sums of pass z - 1, and nobody writes ixhist[1] again before all its reducers have read it.
  uint32_t need[T], big = 0; int cut[T];
  #pragma unroll
  for (int t = 0; t < T; t++) need[t] = DSA_K;
  for (int z = 0;; z++) { const uint32_t tag = c.tag ^ uint32_t(z) << 30; const int hz = z ? 1 : 0;
  if (tid < T * IX_BINS) hist[tid] = 0;
  if (T > 4 && tid + THREADS < T * IX_BINS) hist[tid + THREADS] = 0;
  bar();
  #pragma unroll
  for (int t = 0; t < T; t++) if (ok[t] && uint32_t(bin[t]) < uint32_t(IX_BINS)) __scoped_atomic_fetch_add(hist + t * IX_BINS + bin[t], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
  bar(); STAMP(c, 30);
  if (tid < T * 64) put_dev(&S.ixhist[hz][tid >> 6][tid & 63][c.cta], hist[2 * tid] | (hist[2 * tid + 1] << 16), tag);
  // reducers: one line = two bins of one token over all 256 workgroups; 4 waves a line, one line a workgroup (two above 4 rows). Sum and largest single count.
  { const int line = T > 4 ? c.cta + (wave >> 2) * CTAS : wave < 4 ? c.cta : CTAS; uint32_t* u = (uint32_t*)tmp;
    if (line < T * 64) { uint32_t w[1]; poll<1>(w, tag, true, [&](int) { return &S.ixhist[hz][line >> 6][line & 63][tid & 255]; });
      const uint32_t l = w[0] & 0xffff, h = w[0] >> 16, a = red_u(l), b = red_u(h), ma = uint32_t(wave_red(float(l), 64, OpMax())), mb = uint32_t(wave_red(float(h), 64, OpMax()));
      if (lane == 0) { u[4 * wave] = a; u[4 * wave + 1] = b; u[4 * wave + 2] = ma; u[4 * wave + 3] = mb; } }
    bar();
    if (lane < 2 && (wave & 3) == 0 && line < T * 64) { const uint32_t* o = u + 4 * wave + lane; const uint32_t sum = o[0] + o[4] + o[8] + o[12]; uint32_t m = o[2] > o[6] ? o[2] : o[6]; const uint32_t m2 = o[10] > o[14] ? o[10] : o[14]; m = m > m2 ? m : m2;
      #pragma unroll
      for (int k = 0; k < QREP; k++) put_dev(&S.ixsumf[k][line >> 6][2 * (line & 63) + lane], sum | m << 20, tag); } }
  bar();
  if (wave < T) { uint32_t h[2], w[2]; poll<2>(w, tag, true, [&](int i) { return &S.ixsumf[c.cta % QREP][wave][2 * lane + i]; }); const uint32_t nd = need[wave];
    #pragma unroll
    for (int i = 0; i < 2; i++) h[i] = w[i] & 0xfffff;
    const uint32_t own = h[0] + h[1]; uint32_t up = scan_u(own, lane, true) - own, above = 0, big = 0; int at = -1;
    #pragma unroll
    for (int i = 1; i >= 0; i--) { if (at < 0 && up < nd && up + h[i] >= nd) { at = 2 * lane + i; above = up; big = w[i] >> 20; } up += h[i]; }
    const int j = int(wave_red(float(at), 64, OpMax())); above = red_u(above); big = red_u(big); uint32_t* u = (uint32_t*)tmp + 3 * wave; if (lane == 0) { u[0] = uint32_t(j); u[1] = above; u[2] = big; } }
  bar(); STAMP(c, 31);
  big = 0;
  #pragma unroll
  for (int t = 0; t < T; t++) { const uint32_t* u = (const uint32_t*)tmp + 3 * t; cut[t] = int(uni_u(u[0])); need[t] = cut[t] < 0 ? 0u : need[t] - uni_u(u[1]); const uint32_t b = cut[t] < 0 ? 0u : uni_u(u[2]); big = b > big ? b : big; }
  bar();
#ifdef IX_COUNT
  if (z && c.cta == 0 && tid == 0) __scoped_atomic_fetch_add((uint32_t*)&S.ixcand[0][0][22], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#endif
  if (big < IX_CAND || z == IX_ZOOM) break;
  #pragma unroll
  for (int t = 0; t < T; t++) { const float d = hi[t] - lo[t], a = lo[t]; const int j = cut[t], m = z ? IX_BINS : IX_BINS - IX_UP;      // the first and the last bin of pass 0 are open ended: look further there
    const float w = d / float(j < m ? m : IX_UP), x = j < m ? a + float(j) * w : hi[t] + float(j - m) * w;
    lo[t] = z == 0 && j == 0 ? a - d : x; hi[t] = z == 0 && j == IX_BINS - 1 ? x + 4.0f * d : x + w;
    const float f = hi[t] > lo[t] ? (v[t] - lo[t]) * (float(IX_BINS) / (hi[t] - lo[t])) : 0.0f; const int b = int(fminf(fmaxf(f, 0.0f), float(IX_BINS - 1)));
    bin[t] = j < 0 || bin[t] > j ? 1 << 20 : bin[t] < j ? -2 : b; }                         // decided positions keep their side of every later cut (-1 = take all)
  }
#ifdef IX_FORCE_SLOW
  big = 1000;
#endif
#ifdef IX_COUNT                                          // measurement: how many selections went the fast / the slow way (words nobody else uses)
  if (c.cta == 0 && tid == 0) __scoped_atomic_fetch_add((uint32_t*)&S.ixcand[0][0][big >= IX_CAND ? 21 : 20], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#endif
  if (big >= IX_CAND) { st_ixslow<T>(c0, e, S, sc, tmp, hist); return; }                     // same decision everywhere: it comes from the shared sums
  uint32_t mine[T], *cw = (uint32_t*)tmp;                 // selected << 16 | in the cut's bin: counts of the waves, then rank of this position
  #pragma unroll
  for (int t = 0; t < T; t++) { const uint32_t f = uint32_t(ok[t] && bin[t] > cut[t]) << 16 | uint32_t(ok[t] && bin[t] == cut[t]); mine[t] = scan_u(f, lane, false); if (lane == 63) cw[t * 8 + wave] = mine[t]; mine[t] -= f; }
  bar();
  uint32_t all[T];
  #pragma unroll
  for (int t = 0; t < T; t++) { const uint32_t w = lane < 8 ? cw[t * 8 + (lane & 7)] : 0u; mine[t] += red_u(lane < wave ? w : 0u); all[t] = red_u(w);
    if (ok[t] && bin[t] == cut[t]) put_dev(&S.ixcand[t][c.cta][1 + (mine[t] & 0xffff)], f2u(v[t]), c.tag); }
  { const int t = tid / IX_CAND, i = tid % IX_CAND;                                          // count, and "nothing" for the unused places
    if (t < T) { uint32_t a = 0;
      #pragma unroll
      for (int k = 0; k < T; k++) a = t == k ? all[k] : a;
      if (i == 0) put_dev(&S.ixcand[t][c.cta][0], a, c.tag); else if (uint32_t(i) > (a & 0xffff)) put_dev(&S.ixcand[t][c.cta][i], f2u(-INFINITY), c.tag); } }
  bar();
  if (c.cta < T) { uint32_t nd = 0;
    #pragma unroll
    for (int k = 0; k < T; k++) nd = c.cta == k ? need[k] : nd;
    ix_pick<T>(c, S, c.cta, nd, (uint32_t*)tmp, hist); }
  if (tid < 2 * T) { uint32_t w[1]; poll<1>(w, c.tag, true, [&](int) { return &S.ixoff[tid >> 1][c.cta][tid & 1]; }); cw[tid] = w[0]; }
  bar();
  #pragma unroll
  for (int t = 0; t < T; t++) { const uint32_t off = uni_u(cw[2 * t]), mask = uni_u(cw[2 * t + 1]), rk = mine[t] & 0xffff; int at = -1;
    // Emit in position order, independent of how many histogram passes the other rows needed.
    // mine counts earlier positions above the cut and earlier candidates. Mask bit zero is unused.
    if (ok[t] && (bin[t] > cut[t] || (bin[t] == cut[t] && (mask >> (1 + rk) & 1))))
      at = int(off + (mine[t] >> 16) + uint32_t(__builtin_popcount(mask & ((2u << rk) - 1u))));
    if (at >= 0 && at < DSA_K) put_dev(e.list + (size_t(grp) * MAX_T + t) * DSA_K + at, uint32_t(fst[t / R] + tid), c.tag); }
  bar(); STAMP(c, 18);
}
// ---- the general way: four global radix rounds (one per byte)
template <int T> DEV void st_ixslow(const Ctx& c0, const AttnRun& e, AttnScratch& S, const float* sc, float* tmp, uint32_t* hist) {
  const Ctx c = renew(c0); const int tid = c.tid, lane = c.lane, wave = c.wave, grp = group_of(c.slot); constexpr int R = T / NU;
  int blk[NU], fst[NU], cn[NU];
  #pragma unroll
  for (int u = 0; u < NU; u++) ix_block(e.up[u] + R, c.cta, blk[u], fst[u], cn[u]);
  // thread = one position of the block; state per token: 0 out, 1 still in the boundary bin, 2 selected
  uint32_t key[T]; int st[T]; uint32_t need[T];
  #pragma unroll
  for (int t = 0; t < T; t++) { const bool ok = tid < cn[t / R] && fst[t / R] + tid <= e.up[t / R] + t % R;
    key[t] = ok ? ix_key(f2u(sc[t * THREADS + tid])) : 0u; st[t] = ok; need[t] = DSA_K; }
  STAMP(c, 30);
  for (int rd = 0; rd < IX_ROUNDS; rd++) {
    { const int k = tid & 255, t = tid >> 8; if (t < T) hist[tid] = 0; if (tid + 512 < T * 256) hist[tid + 512] = 0; (void)k;
      if constexpr (T > 4) { for (int i = tid + 1024; i < T * 256; i += THREADS) hist[i] = 0; if (tid < T * 256) hist[tid] = 0; } }
    bar();
    int bin[T];
    #pragma unroll
    for (int t = 0; t < T; t++) { bin[t] = int((key[t] >> (24 - 8 * rd)) & 255);
      if (st[t] == 1) __scoped_atomic_fetch_add(hist + t * 256 + bin[t], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); }
    bar();
    if (tid < T * 128) put_dev(&S.ixhist[1 + rd][tid >> 7][tid & 127][c.cta], hist[2 * tid] | (hist[2 * tid + 1] << 16), c.tag);
    if constexpr (T > 4) { const int i = tid + THREADS; if (i < T * 128) put_dev(&S.ixhist[1 + rd][i >> 7][i & 127][c.cta], hist[2 * i] | (hist[2 * i + 1] << 16), c.tag); }
    // reducers: one line = two bins of one token over all 256 workgroups; 4 waves a line, at most 2 lines a workgroup at a time
    for (int more = 0; more < (T > 4 ? 2 : 1); more++) { const int line = c.cta + (wave >> 2) * CTAS + more * 2 * CTAS;
      if (line < T * 128) { uint32_t w[1]; poll<1>(w, c.tag, true, [&](int) { return &S.ixhist[1 + rd][line >> 7][line & 127][tid & 255]; });
        const uint32_t a = red_u(w[0] & 0xffff), b = red_u(w[0] >> 16); if (lane == 0) { ((uint32_t*)tmp)[2 * wave] = a; ((uint32_t*)tmp)[2 * wave + 1] = b; } }
      bar();
      if ((lane == 0) && (wave & 3) == 0 && line < T * 128) { const uint32_t* u = (const uint32_t*)tmp + 2 * wave;
        put_dev(&S.ixsum[rd][line >> 7][2 * (line & 127)], u[0] + u[2] + u[4] + u[6], c.tag); put_dev(&S.ixsum[rd][line >> 7][2 * (line & 127) + 1], u[1] + u[3] + u[5] + u[7], c.tag); }
      if (T > 4) bar(); }
    bar();
    // one wave per token: the bin where the count from the top reaches what is still needed
    if (wave < T) { uint32_t h[4]; poll<4>(h, c.tag, true, [&](int i) { return &S.ixsum[rd][wave][4 * lane + i]; });
      const uint32_t own = h[0] + h[1] + h[2] + h[3]; uint32_t up = scan_u(own, lane, true) - own; int at = -1; uint32_t above = 0; const uint32_t nd = need[wave < T ? wave : 0];
      for (int i = 3; i >= 0; i--) { if (at < 0 && up < nd && up + h[i] >= nd) { at = 4 * lane + i; above = up; } up += h[i]; }
      const int j = int(wave_red(float(at), 64, OpMax())); const uint32_t ab = red_u(at >= 0 ? above : 0u);
      if (lane == 0) { ((int*)tmp)[2 * wave] = j; ((uint32_t*)tmp)[2 * wave + 1] = ab; } }
    bar();
    #pragma unroll
    for (int t = 0; t < T; t++) { int j = ((const int*)tmp)[2 * t]; const uint32_t ab = ((const uint32_t*)tmp)[2 * t + 1];
      if (j < 0) { if (st[t] == 1) st[t] = 2; continue; }                                                       // fewer than 2048 left: take all
      if (st[t] == 1) st[t] = bin[t] > j ? 2 : (bin[t] == j ? 1 : 0);
      need[t] -= ab; }
    bar();
  }
  STAMP(c, 31);
  // counts of every workgroup -> where this one's positions go in the list
  #pragma unroll
  for (int t = 0; t < T; t++) { const uint32_t a = red_u(uint32_t(st[t] == 2) << 16 | uint32_t(st[t] == 1)); if (lane == 0) ((uint32_t*)tmp)[t * 8 + wave] = a; }
  bar();
  if (tid < T) { uint32_t a = 0;
    #pragma unroll
    for (int w = 0; w < 8; w++) a += ((const uint32_t*)tmp)[tid * 8 + w];
    put_dev(&S.ixcnt[tid][c.cta], a, c.tag); }
  // offset inside the workgroup: positions in lower waves + lower lanes
  uint32_t mine[T];
  #pragma unroll
  for (int t = 0; t < T; t++) { const uint32_t f = uint32_t(st[t] == 2) << 16 | uint32_t(st[t] == 1), in = scan_u(f, lane, false) - f; const uint32_t lw = red_u(lane < wave ? ((const uint32_t*)tmp)[t * 8 + (lane & 7)] : 0u); mine[t] = in + lw; }
  bar();
  // token t: waves 2 t, 2 t + 1 read the 256 counts (selected so far, tied) and add up all of them and those of lower workgroups
  if (T > 4 ? wave < T : wave < 2 * T) for (int hf = T > 4 ? 0 : wave & 1; hf < (T > 4 ? 2 : (wave & 1) + 1); hf++) { const int t = T > 4 ? wave : wave >> 1, b = hf * 128 + 2 * lane; uint32_t w[2]; poll<2>(w, c.tag, true, [&](int i) { return &S.ixcnt[t][b + i]; });
    const uint32_t all = red_u((w[0] >> 16) + (w[1] >> 16)), pa = red_u((b < c.cta ? w[0] >> 16 : 0) + (b + 1 < c.cta ? w[1] >> 16 : 0)), pi = red_u((b < c.cta ? w[0] & 0xffff : 0) + (b + 1 < c.cta ? w[1] & 0xffff : 0));
    if (lane == 0) { uint32_t* o = (uint32_t*)tmp + 3 * (2 * t + hf); o[0] = all; o[1] = pa; o[2] = pi; } }
  bar();
  #pragma unroll
  for (int t = 0; t < T; t++) { const uint32_t* o = (const uint32_t*)tmp + 6 * t; const uint32_t all = o[0] + o[3], pa = o[1] + o[4], pi = o[2] + o[5]; int at = -1;
    // The first (DSA_K - all) tied positions win. Merge these with the sure positions in position order.
    const uint32_t prior = pi + (mine[t] & 0xffff), take = DSA_K - all;
    if (st[t] == 2 || (st[t] == 1 && prior < take))
      at = int(pa + (mine[t] >> 16) + (prior < take ? prior : take));
    if (at >= 0 && at < DSA_K) put_dev(e.list + (size_t(grp) * MAX_T + t) * DSA_K + at, uint32_t(fst[t / R] + tid), c.tag); }
  bar(); STAMP(c, 18);
}
