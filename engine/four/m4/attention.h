// attention.h : the attention half of one GLM-5.4 slot, on one rank of eight.
// hs[half 0] (normed MXFP8 input) -> q_a/kv_a -> norms, RoPE, KV insert -> q_b -> W_UK -> attention -> W_UV -> o_proj -> push.
// KV cache: BF16, [slot][position][576] = normed latent 512 | rotated rope 64.
// Two-bank slots (cycle 1): one softmax over the paired cycle-0 slot's rows and the slot's own last 128 rows.
// Works while every earlier position is selected (total length <= 2048), or with a top-k list per token (indexer stage).
#pragma once
#include "ops.h"

template <int K, int STEPS = K / 128 / WAVES>
DEV void ordered_load(GemvW<STEPS>& g, const MxW& m, int row0, int lane, int wave, bool on) {
  static_assert(STEPS * WAVES * 128 == K);
  if (!on) return;
  auto w = glb((const v4i*)(m.w+row0*K))+lane;
  auto s = glb(m.s)+row0*(K/32)+lane*4;
#pragma unroll
  for(int i=0;i<STEPS;i++){
    const int st=wave*STEPS+i;
    g.lo[i]=w[st*128];
    g.hi[i]=w[st*128+64];
    g.s[i]=s[(st>>2)*256+(st&3)];
  }
}
// x: LDS words [tokens][xstride], xs: LDS codes [tokens][sstride]; red: LDS f32 [WAVES][64][4]
template <int K, int STEPS = K / 128 / WAVES>
DEV void ordered_run(const GemvW<STEPS>& g, const uint32_t* x, int xstride, const uint32_t* xs, int sstride, int T,
                  int lane, int wave, float* red) {
  int j = lane >> 4, t = lane & 15; if (t >= T) t = T - 1;
  v4f acc = {0, 0, 0, 0}; v8i b[STEPS]; uint32_t sb[STEPS];
  #pragma unroll
  for (int i = 0; i < STEPS; i++) {
    int st = wave * STEPS + i;
    const uint32_t* p = x + t * xstride + 32 * st + 4 * j;
    b[i].lo = *(const v4i*)p; b[i].hi = *(const v4i*)(p + 16); sb[i] = xs[t * sstride + 4 * st + j];
  }
  auto* relay=(v4f*)red;
  #pragma unroll 1
  for(int k=0;k<WAVES;k++){
    if(k==wave){
      if(k)acc=relay[lane];
  #pragma unroll
  for (int i = 0; i < STEPS; i++) {
    v8i a; a.lo = g.lo[i]; a.hi = g.hi[i];
    acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b[i], acc, 0, 0, 0, int(g.s[i]), 0, int(sb[i]));
  }
      relay[lane]=acc;
    }
    if(k+1<WAVES)bar();
  }
}
DEV float ordered_sum(const float* red,int r,int t){
  return red[(16*(r>>2)+t)*4+(r&3)];
}

constexpr int CK = 64;                                  // keys per attention unit
constexpr int NCH_A = DSA_K / CK, NCH_B = SWA_W / CK, NCH = NCH_A + NCH_B;   // 32 + 2
constexpr int QKV_ROWS = QL + KV_DIM, QKV_TILES = QKV_ROWS / 16;             // 2624, 164
constexpr int QB_TILES = LH * QK / 16;                                        // 128
constexpr int UK_TILES = LH * KVL / 32;                                       // 128, on the workgroups with a q_b tile
constexpr int O_TILES = HID / 16;                                             // 384
constexpr int KV_CTA = 128 - MAX_T;                             // the kv row of token t: workgroup KV_CTA + t (has a q_a tile, but no q_b tile)
constexpr int OK = LH * VH;                                                   // 2048

struct AttnScratch {                                    // one per slot parity
  // QREP copies: workgroups cta and cta + 8 sit on the same chiplet, so with 8 copies no line is polled by two L2 caches
#ifndef QREP
#define QREP 8
#endif
  pair_t qkv[QREP][MAX_T][(QKV_ROWS + IDX_D) / 2];      // bf16 pairs; the last 64 are the raw index key
  pair_t sq[QREP][MAX_T][QKV_TILES + IDX_D / 16];                          // f32, sum of squares of one 16-row tile
  pair_t kvrow[MAX_T][KV_DIM / 2];                      // bf16 pairs, this step's rows
  pair_t q[MAX_T][LH][QK / 2];                          // bf16 pairs, rope part rotated
  pair_t ql[MAX_T][LH][KVL / 2];                        // bf16 pairs, q_nope x W_UK
  // BF16 reader arithmetic, independent of the scheduling order.
  pair_t score[MAX_T][68][LH][32], maximum[MAX_T][68][LH][2];
  pair_t fp[MAX_T][4][LH][KVL], fm[MAX_T][4][LH], fz[MAX_T][4][LH];
#ifndef XREP
#define XREP 8                                          // same for o_proj's input
#endif
  pair_t xo[XREP][MAX_T][OK / 4], xos[XREP][MAX_T][OK / 32];
  // DSA indexer (index.h)
  pair_t ixown[MAX_T][IDX_D / 2], ixq[QREP][MAX_T][IDX_H][IDX_D / 2], ixw[MAX_T][8][IDX_H];
  pair_t ixhist[5][MAX_T][128][CTAS], ixsum[4][MAX_T][256], ixcnt[MAX_T][CTAS];
  pair_t ixsumf[QREP][MAX_T][256], ixcand[MAX_T][CTAS][24], ixoff[MAX_T][CTAS][2];
};
struct AttnEnv {
  AttnScratch* as;                                      // [2]
  __bf16* kv; size_t kv_len;                            // [SLOTS][kv_len][576]
  const float* cos_sin;                                 // [kv_len][64]: cos 0..31, sin 32..63
  const int32_t* topk;                                  // unused, kept so that older set-up code compiles
  __bf16* ixk;                                          // [22 groups][kv_len][128] index keys, or null: no indexer, at most 2048 tokens
  pair_t* list;                                         // [22 groups][MAX_T][2048] selected positions, tagged by the slot that selected them
  int p0;                                               // position of token 0 of this step; token t is at p0 + t
  // Draft rounds >= 1 (one row, slot 109, 111): the config's index_share_for_mtp_iteration. They read exactly the positions that slot 107 used for the
  // last accepted row (row share_row, position p0 - share_back): no selection, and not their own new rows. SGLang and vLLM do the same.
  // MEASURED, real weights, 8 texts: acceptance is the same with and without (round 1 62.96 vs 62.85 %, round 2 50.7 vs 50.2 %).
  int share_row, share_back;                            // set by the engine for those slots; share_back = 0: not such a slot
};
// What one slot of a step works on: AttnEnv plus every user's place. Positions count from 0 for each user; row ub[u] + position of the KV arrays holds it.
struct AttnRun : AttnEnv { int up[NU], ub[NU], srow[NU]; private: using AttnEnv::p0; using AttnEnv::share_row; };     // position of the user's first row; section; share_row
template <int N> DEV int pick(const int (&a)[N], int u) { int v = a[0];                    // a select chain: indexing by a vector register would put the array into scratch memory
  #pragma unroll
  for (int k = 1; k < N; k++) v = u == k ? a[k] : v;
  return v; }
template <int T> DEV int pos_of(const AttnRun& e, int t) { constexpr int R = T / NU; const int u = t / R; return pick(e.up, u) + t - u * R; }
template <int T> DEV int row_of(const AttnRun& e, int t) { return pick(e.ub, t / (T / NU)) + pos_of<T>(e, t); }
DEV __bf16* kv_row(const AttnRun& e, int slot, int pos) { return e.kv + (size_t(slot) * e.kv_len + pos) * KV_DIM; }

struct AttnPre {                                        // weights issued ahead of the input
  GemvW<6> a; GemvW<2> b; GemvW<2> o[3]; v4i uk[2]; v4i uv[4]; float nq[4]; float kc[2];
};
DEV bool full_slot(int slot);
DEV int qkv_tiles(const Ctx& c, const AttnRun& e) { return e.ixk && !e.share_back && full_slot(c.slot) ? QKV_TILES + IDX_D / 16 : QKV_TILES; }   // full slots: 8 tiles of the indexer's wk
// q_a tiles on 0 .. 127. kv_a and wk on the last 44 workgroups: up to 4 rows these own no slice of the seam, so their weights are here before the slot's input,
// and they are done with it before their q_b tile starts. (On 128 .. 171, after a slice, the kv_a tile made them 3 us late for q_b, and st_attn waited for them.)
constexpr int KVT_CTA = CTAS - (QKV_TILES + IDX_D / 16 - QL / 16);
DEV int qkv_of(const Ctx& c, const AttnRun& e) {          // the tile of this workgroup, or -1
  if (c.cta < QL / 16) return c.cta;
  const int t = QL / 16 + c.cta - KVT_CTA; return c.cta >= KVT_CTA && t < qkv_tiles(c, e) ? t : -1; }
DEV MxW qkv_tile(const LayerW& L, int tile, int& row) {
  if (tile >= QKV_TILES) { row = (tile - QKV_TILES) * 16; return L.ix_wk; }
  if (tile < QL / 16) { row = tile * 16; return L.q_a; }
  row = (tile - QL / 16) * 16; return L.kv_a; }

// Put all 8 output tiles that read a given head on the same chiplet (round-robin workgroup placement).
// (token, head, 32-row tile) of the W_UV task `cta`, or false
template <int T> DEV bool uv_task(int cta, int& t, int& h, int& rt) {
  if (T > 4) { t = cta / 64 * 2; h = cta & 7; rt = (cta / 8) & 7; return t < T; }          // a task takes tokens t and t + 1
  if (T == 1) cta -= 64;                                // the units of a T = 1 step sit on 0 .. 33
  t = cta / 64; h = cta & 7; rt = (cta / 8) & 7; return cta >= 0 && cta < T * 64; }

template <int T> DEV void attention_prefetch(const Ctx& c0, const AttnRun& e, AttnPre& p) {
  // Rows of older positions are read with plain loads, and a compute unit's L1 is not told about other units' writes. MEASURED: a rewritten row reads back
  // OLD until 32-64 KB of other loads have pushed it out; after an acquire never. Once a step is enough, because a row is never loaded in the slot that
  // writes it (attention_keys, st_ixtop) and is written once between two acquires. In every slot it would cost 9.6 us a slot.
  if (c0.slot == 0) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  const Ctx c = renew(c0);
  const LayerW& L = *c.L; int lane = c.lane, wave = c.wave, row;
  const int qt = qkv_of(c, e); const bool on = qt >= 0;
  MxW m = qkv_tile(L, on ? qt : 0, row);
  ordered_load<HID>(p.a, m, row, lane, wave, on);
  int qb = CTAS - 1 - c.cta;                            // q_b tasks start on the workgroups without a q_a tile
  ordered_load<QL>(p.b, L.q_b, qb * 16, lane, wave, qb < QB_TILES);
  if (qb < QB_TILES) for (int i = 0; i < 4; i++) p.nq[i] = glb(L.n_q)[4 * c.tid + i];
  if (qb < UK_TILES) for (int i = 0; i < 2; i++) { int h = qb >> 4, r = (qb & 15) * 32 + i * 16 + (lane & 15), k = (wave < 6 ? wave : 5) * 32 + 8 * (lane >> 4);
    p.uk[i] = glb((const v4i*)L.w_uk)[((h*KVL+r)/16*(QNOPE/32)+k/32)*64+lane]; }
}
// W_UV and o_proj weights, issued where a workgroup has nothing critical to wait for (loads complete in order: a poll queues behind them).
// o_proj sits on the q_b workgroups alone, 3 tiles each: they idle from st_uk to st_o, the others run the attention units.
template <int T> DEV void prefetch_uv(const Ctx& c0, AttnPre& p) {
  const Ctx c = renew(c0);
  const LayerW& L = *c.L; int lane = c.lane, wave = c.wave;
  int t, h, rt;
  if (uv_task<T>(c.cta, t, h, rt)) for (int i = 0; i < 4; i++) {
    int r = rt * 32 + (wave >> 2) * 16 + (lane & 15), k = ((wave & 3) * 4 + i) * 32 + 8 * (lane >> 4);
    p.uv[i] = glb((const v4i*)L.w_uv)[((h*VH+r)/16*(KVL/32)+k/32)*64+lane]; }
}
DEV void prefetch_o(const Ctx& c0, AttnPre& p) {        // a function of its own: else LLVM keeps these 54 registers live across st_qb
  const Ctx c = renew(c0); const LayerW& L = *c.L; int lane = c.lane, wave = c.wave;
  const int q = c.cta - (CTAS - QB_TILES);
  for (int k = 0; k < 3; k++) ordered_load<OK>(p.o[k], L.o, (q + k * QB_TILES) * 16, lane, wave, true);
}

// ---- q_a / kv_a
template <int T> DEV void st_qkv(const Ctx& c0, const AttnRun& e, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  const Ctx c = renew(c0);
  const int tile = qkv_of(c, e); if (tile < 0) return;
  const HalfScratch& H = c.hs[2 * (c.slot & 1)];                 // 8 copies of the slot input: measured, 3-7 us slower
  uint32_t *x = lds, *xs = lds + T * HID / 4; float* red = (float*)(xs + T * HID / 32);
  fetch_x<HID, T>(&H.x8[0][0], &H.x8s[0][0], x, xs, c.tid, c.tag);
  bar();
  STAMP(c, 16);
  ordered_run<HID>(p.a, x, HID / 4, xs, HID / 32, T, c.lane, c.wave, red);
  bar();
  STAMP(c, 17);
  if (c.wave < (8 * T + 63) / 64) { int i = c.tid & 7, t = c.tid >> 3; float a = 0, b = 0; bool on = t < T;
    if (on) { a = bf_round(ordered_sum(red, 2 * i, t)); b = bf_round(ordered_sum(red, 2 * i + 1, t));
      #pragma unroll
      for (int k = 0; k < QREP; k++) put_dev(&S.qkv[k][t][tile * 8 + i], (f2u(a) >> 16) | f2u(b), c.tag); }
  }
  bar();
}
// ---- kv: RMSNorm of the latent, RoPE of k, KV insert: one workgroup per token
template <int T> DEV void st_kv(const Ctx& c0, const AttnRun& e, const AttnPre& p, AttnScratch& S,uint32_t* lds) {
  if (c0.cta < KV_CTA || c0.cta >= KV_CTA + T) return;
  const Ctx c=renew(c0);
  const int t=c.cta-KV_CTA,i=c.tid;
  // The caller passes the shared stage area. No previous stage still consumes it.
  const uint32_t raw=get_dev(&S.qkv[c.cta%QREP][t][QL/2+i/2],c.tag);
  const float v=(i&1)?bf_hi(raw):bf_lo(raw);
  const float sq=wave_red(v*v,64,OpAdd());
  float* red=(float*)lds;
  if(!c.lane)red[c.wave]=sq;
  bar();
  float total=0;
#pragma unroll
  for(int j=0;j<8;j++)total+=red[j];
  const float gain=1.f/sqrtf(total/KVL+1.e-5f);
  const float z=v*gain*glb(c.L->n_kv)[i];
  const float b=__shfl_xor(z,1);
  auto* dst=(uint32_t*)kv_row(e,c.slot,row_of<T>(e,t));
  if(!(i&1)){
    uint32_t y=bf_pair(z,b);
    put_dev(&S.kvrow[t][i/2],y,c.tag);
    __scoped_atomic_store_n(glb(dst+i/2),y,__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
  }
  if(i<32){
    const auto bits=get_dev(&S.qkv[c.cta%QREP][t][(QL+KVL)/2+i],c.tag);
    const float x=bf_lo(bits),y=bf_hi(bits);
    auto cs=glb(e.cos_sin)+size_t(pos_of<T>(e,t))*64+i;
    const uint32_t u=bf_pair(x*cs[0]-y*cs[32],x*cs[32]+y*cs[0]);
    put_dev(&S.kvrow[t][KVL/2+i],u,c.tag);
    __scoped_atomic_store_n(glb(dst+KVL/2+i),u,__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
  }
  bar();
}
template<int T> DEV void q_norm_mx(const Ctx& c,AttnScratch& S,const float (&nq)[4],uint32_t* x,uint32_t* xs,float* g){
  uint32_t bits[2*T];
  poll<2*T>(bits,c.tag,true,[&](int i){
    return &S.qkv[c.cta%QREP][i/2][2*c.tid+i%2];
  });
#pragma unroll
  for(int t=0;t<T;t++){
    float ss=0;
#pragma unroll
    for(int j=0;j<2;j++){
      float a=bf_lo(bits[2*t+j]),b=bf_hi(bits[2*t+j]);
      ss+=a*a;ss+=b*b;
    }
    ss=wave_red(ss,64,OpAdd());
    if(!c.lane)g[t*8+c.wave]=ss;
  }
  bar();
#pragma unroll
  for(int t=0;t<T;t++){
    float total=0;
#pragma unroll
    for(int w=0;w<8;w++)total+=g[t*8+w];
    float rq=1.f/sqrtf(total/QL+1.e-5f),m=0;
    float y[4]={bf_lo(bits[2*t]),bf_hi(bits[2*t]),bf_lo(bits[2*t+1]),bf_hi(bits[2*t+1])};
#pragma unroll
    for(int i=0;i<4;i++){y[i]=bf_round(y[i]*rq*nq[i]);m=fmaxf(m,fabsf(y[i]));}
    m=wave_red(m,8,OpMax());uint32_t code=mx_code(m);float s=mx_inv(code);
    x[t*(QL/4)+c.tid]=fp8x4(clamp8(y[0]*s),clamp8(y[1]*s),clamp8(y[2]*s),clamp8(y[3]*s));
    if(!(c.tid&7))xs[t*(QL/32)+(c.tid>>3)]=code;
  }
  bar();
}
// ---- q: RMSNorm + MXFP8 of all 2048 values (every q_b workgroup for itself: one hop less), q_b, RoPE of its last 64 dims
template <int T> DEV void st_qb(const Ctx& c0, const AttnRun& e, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  const Ctx c = renew(c0);
  int tile = CTAS - 1 - c.cta; if (tile >= QB_TILES) return;
  uint32_t *x = lds, *xs = lds + T * QL / 4; float* red = (float*)(xs + T * QL / 32);
  float co, si; { int d = (tile & 15) * 16 + 2 * (c.tid & 7), t = (c.tid >> 3) % T; auto cs = glb(e.cos_sin) + size_t(pos_of<T>(e, t)) * 64 + (((d - QNOPE) >> 1) & 31); co = cs[0]; si = cs[32]; }
  q_norm_mx<T>(c, S, p.nq, x, xs, red);
  STAMP(c, 20);
  ordered_run<QL>(p.b, x, QL / 4, xs, QL / 32, T, c.lane, c.wave, red);
  bar();
  STAMP(c, 21);
  if (c.tid < 8 * T) { int i = c.tid & 7, t = c.tid >> 3; int h = tile >> 4, d = (tile & 15) * 16 + 2 * i;
    float a = bf_round(ordered_sum(red, 2 * i, t)), b = bf_round(ordered_sum(red, 2 * i + 1, t));
    if (d >= QNOPE) { float na = a * co - b * si, nb = a * si + b * co; a = na; b = nb; }
    put_dev(&S.q[t][h][d >> 1], bf_pair(a, b), c.tag); }
  bar();
}
#include "index.h"
// ---- W_UK: 32 of a head's 512 latent dims, from its 192 q values
template <int T> DEV void st_uk(const Ctx& c0, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  const Ctx c = renew(c0); const int tile = CTAS - 1 - c.cta; if (tile >= UK_TILES) return;
  int h = tile >> 4, rt = tile & 15; float* red = (float*)(lds + T * QNOPE / 2);
  { constexpr int NW = T * QNOPE / 2, N = (NW + THREADS - 1) / THREADS; uint32_t v[N]; const bool on = c.tid < NW;      // 96 words a token: two a thread above 5 rows
    poll<N>(v, c.tag, on, [&](int i) { int u = c.tid + i * THREADS; if (u >= NW) u = c.tid; return &S.q[u / (QNOPE / 2)][h][u % (QNOPE / 2)]; });
    if (on) for (int i = 0; i < N; i++) { const int u = c.tid + i * THREADS; if (u < NW) lds[u] = v[i]; } }
  bar();
  STAMP(c, 22);
  int t = c.lane & 15; if (t >= T) t = T - 1;
  auto* vals=(v4f*)red;
  v4i q{};
  if(c.wave<6)q=*(const v4i*)(lds+t*QNOPE/2+c.wave*16+4*(c.lane>>4));
#pragma unroll 1
  for(int j=0;j<6;j++){
    if(c.wave==j){
      v4f a{},b{};
      if(j){a=vals[c.lane];b=vals[c.lane+8*64];}
      vals[c.lane]=mfma_bf(p.uk[0],q,a);
      vals[c.lane+8*64]=mfma_bf(p.uk[1],q,b);
    }
    bar();
  }
  if (c.tid < 16 * T) { int i = c.tid & 7, k = (c.tid >> 3) & 1, tt = c.tid >> 4; const float* rd = red + k * WAVES * 256;
    put_dev(&S.ql[tt][h][rt * 16 + k * 8 + i], bf_pair(ordered_sum(rd, 2 * i, tt), ordered_sum(rd, 2 * i + 1, tt)), c.tag); }
  bar();
}
// ---- one unit: token t, 64 keys, all 8 heads. LDS: K rows (bf16) at KEYS_AT (filled at slot start), q, scores at 0.
constexpr int MAX_OWN = MAX_T;                            // tokens of one step at most (own rows a unit can hold)
constexpr int KEYS_AT = 18432;                          // words; every stage before st_attn must stay below this
// unit u = token u % T, chunk: in two-bank slots the 2 window chunks come first (they sit on workgroups without a q_b tile; the last ones are empty below ~1900 tokens)
template <int T> DEV int unit_chunk(const Ctx& c, int u) { const int k = u / T; return is_cycle1(c.slot) ? (k + NCH_A) % NCH : k; }
struct KeyList { int kslot, first, cnt; const pair_t* tk; uint32_t tag; int p0, r0, base; };     // the user's first position of this step, its row, its section
template <int T> DEV KeyList key_list(const Ctx& c, const AttnRun& e, int t, int ch) {
  constexpr int R = T / NU; const int u = t / R, p0 = pick(e.up, u);
  if (e.share_back) { const int last = p0 - e.share_back; KeyList k; k.p0 = p0; k.r0 = u * R; k.base = pick(e.ub, u); k.kslot = c.slot; k.first = ch * CK; k.tk = nullptr; k.tag = c.tag - uint32_t(c.slot - (SLOTS + 1));
    int n = ch < NCH_A ? (last + 1 < DSA_K ? last + 1 : DSA_K) : 0; if (last + 1 > DSA_K && e.list) k.tk = e.list + (size_t(GROUPS - 1) * MAX_T + pick(e.srow, u)) * DSA_K;
    k.cnt = n - k.first; if (k.cnt > CK) k.cnt = CK; if (k.cnt < 0) k.cnt = 0; return k; }
  const int pos = p0 + t - u * R; const bool two = is_cycle1(c.slot); KeyList k; int n; k.p0 = p0; k.r0 = u * R; k.base = pick(e.ub, u); k.tk = nullptr; k.tag = c.tag - uint32_t(c.slot - list_slot(c.slot));
  if (ch < NCH_A) { k.kslot = two ? c.slot - 28 : c.slot; k.first = ch * CK; n = pos + 1 < DSA_K ? pos + 1 : DSA_K;
                    if (pos + 1 > DSA_K && e.list) k.tk = e.list + (size_t(group_of(c.slot)) * MAX_T + t) * DSA_K; }
  else { k.kslot = c.slot; int lo = pos - SWA_W + 1; if (lo < 0) lo = 0; k.first = lo + (ch - NCH_A) * CK; n = two ? pos + 1 : 0; }
  k.cnt = n - k.first; if (k.cnt > CK) k.cnt = CK; if (k.cnt < 0) k.cnt = 0;
  return k; }
using B4=__bf16 __attribute__((ext_vector_type(4)));
using X2=int __attribute__((ext_vector_type(2)));
template<int Stride>
__device__ __forceinline__ v4i transpose(__bf16* p) {
  auto addr=(__attribute__((address_space(3))) B4*)p;
  v4i v;
  v.lo=__builtin_bit_cast(X2,__builtin_amdgcn_ds_read_tr16_b64_v4bf16(addr));
  v.hi=__builtin_bit_cast(X2,__builtin_amdgcn_ds_read_tr16_b64_v4bf16(addr+Stride));
  return v;
}

struct SourceKey {
  const __bf16* raw;
  const pair_t* live;
  DEV v4i word(int j,uint32_t tag) const {
    if(!live)return ((GLB const v4i*)glb(raw))[j];
    uint32_t a[4];
    poll<4>(a,tag,true,[&](int k){return live+4*j+k;});
    return v4i{int(a[0]),int(a[1]),int(a[2]),int(a[3])};
  }
};
template<int T> DEV SourceKey locate(const Ctx& c,const AttnRun& e,AttnScratch& S,const KeyList& L,int n,int nb,int t,int j){
  if(j>=n+nb)j=0;
  const bool second=j>=n;
  const int id=second?pos_of<T>(e,t)-nb+1+j-n:(L.tk?int(get_dev(L.tk+j,L.tag)):j);
  const int slot=second?c.slot:L.kslot;
  if(slot==c.slot && id>=L.p0)return {nullptr,S.kvrow[L.r0+id-L.p0]};
  return {kv_row(e,slot,L.base+id),nullptr};
}
template<int T> DEV void scores(const Ctx& c,const AttnRun& e,AttnScratch& S,uint32_t* sm){
  const int t=c.cta%T,first=(c.cta/T)*64,l=c.lane,r=l%16,h=r%8,g=l/16;
  const int len=pos_of<T>(e,t)+1-e.share_back;
  const int n=min(DSA_K,len),nb=is_cycle1(c.slot)?min(SWA_W,len):0,all=n+nb;
  if(first>=all)return;
  auto L=key_list<T>(c,e,t,0);
  const int tid=c.tid;
  auto* tile=(v4i*)sm;
  auto* query=sm+64*288;
  const int key_id=tid/8,word=tid%8;
  const auto key=locate<T>(c,e,S,L,n,nb,t,first+key_id);
  v4i staged[9];
  if(key.live){
    uint32_t raw[36];
    poll<36>(raw,c.tag,true,[&](int i){return key.live+4*word+32*(i/4)+i%4;});
#pragma unroll
    for(int j=0;j<9;j++)staged[j]=v4i{int(raw[4*j]),int(raw[4*j+1]),int(raw[4*j+2]),int(raw[4*j+3])};
  }else{
#pragma unroll
    for(int j=0;j<9;j++)staged[j]=((GLB const v4i*)glb(key.raw))[8*j+word];
  }
  uint32_t q[5];
  poll<5>(q,c.tag,true,[&](int i){
    const int z=tid+512*i,idx=z<2304?z:tid;
    int hh=idx/288,k=idx%288;
    return k<256?S.ql[t][hh]+k:S.q[t][hh]+96+k-256;
  });
#pragma unroll
  for(int j=0;j<9;j++)tile[key_id*72+8*j+word]=staged[j];
#pragma unroll
  for(int i=0;i<5;i++)if(tid+512*i<2304)query[tid+512*i]=q[i];
  bar();
  const int j=first+16*c.wave,b=j/16;
  if(c.wave>=4||j>=((all+31)/32)*32)return;
  v4f a{};
#pragma unroll
  for(int i=0;i<18;i++){
    auto x=tile[(c.wave*16+r)*72+4*i+g];
    auto y=((v4i*)query)[h*72+4*i+g];
    a=mfma_bf(x,y,a);
  }
  a*=1.f/16.f;
  #pragma unroll
  for(int i=0;i<4;i++){
    if(j+4*g+i>=all)a[i]=-INFINITY;
    if(r<8)put_dev(&S.score[t][b/2][r][16*(b&1)+4*g+i],f2u(a[i]),c.tag);
  }
}
template<int T> DEV void ordered_panel(const Ctx& c,const AttnRun& e,AttnScratch& S,uint32_t* sm){
#pragma clang fp contract(off)
  constexpr int D=64,W=8,Pad=8,Group=4,B=17;
  if(c.cta>=T*4*8)return;
  const int t=c.cta%T,s=c.cta/T%4,stripe=c.cta/(T*4),tid=c.tid,wave=c.wave;
  const int l=tid%64,r=l%16,h=r%8,g=l/16,head=l/8,i=4*(l%8);
  const int len=pos_of<T>(e,t)+1-e.share_back;
  const int n=min(DSA_K,len),nb=is_cycle1(c.slot)?min(SWA_W,len):0,all=n+nb,chunks=(all+31)/32;
  const int first=chunks*s/4,count=chunks*(s+1)/4-first;
  auto L=key_list<T>(c,e,t,0);
  if(!count){
    if(!stripe && tid<8){
      put_dev(&S.fm[t][s][tid],f2u(-INFINITY),c.tag);
      put_dev(&S.fz[t][s][tid],0,c.tag);
    }
    return;
  }
  struct Storage {
    alignas(16) __bf16 keys[B][32][D+Pad],wt[B][8][32];
    float mx[B][8],f[B][8],zs[B][8];
  };
  static_assert(sizeof(Storage)<=98304);
  auto& tmp=*(Storage*)sm;
  auto& keys=tmp.keys;auto& wt=tmp.wt;
  auto& mx=tmp.mx;auto& f=tmp.f;auto& zs=tmp.zs;
  constexpr int rounds=(B+W-1)/W;
  constexpr int R=64/Group,G=32/R;
  auto index=[&](int u){
    return (first+wave+(u/G)*W)*32+(u%G)*R+l/Group;
  };
  uint32_t pos[rounds*G];
  if(L.tk)poll<rounds*G>(pos,L.tag,true,[&](int u){
    return L.tk+(index(u)<n?index(u):0);
  });
#pragma unroll
  for(int u=0;u<rounds*G;u++){
    int b=wave+(u/G)*W;if(b>=count)continue;
    int j=index(u);if(j>=all)j=0;
    bool second=j>=n;
    int row=second?pos_of<T>(e,t)-nb+1+j-n:(L.tk?int(pos[u]):j);
    int slot=second?c.slot:L.kslot;
    auto* dst=(v4i*)keys[b][(u%G)*R+l/Group];
    if(slot==c.slot && row>=L.p0){
      uint32_t raw[D/(2*Group)];
      poll<D/(2*Group)>(raw,c.tag,true,[&](int i){
        return &S.kvrow[L.r0+row-L.p0][stripe*(D/2)+4*(i/4*Group+l%Group)+i%4];
      });
#pragma unroll
      for(int i=0;i<D/(8*Group);i++)
        dst[i*Group+l%Group]=v4i{int(raw[4*i]),int(raw[4*i+1]),int(raw[4*i+2]),int(raw[4*i+3])};
    }else{
      auto* src=(GLB const v4i*)glb(kv_row(e,slot,L.base+row));
#pragma unroll
      for(int i=0;i<D/(8*Group);i++)
        dst[i*Group+l%Group]=src[stripe*(D/8)+i*Group+l%Group];
    }
  }
  v4f saved[rounds]{};
#pragma unroll
  for(int j=0;j<rounds;j++){
    int b=wave+j*W;if(b>=count)continue;
    uint32_t raw[4];
    poll<4>(raw,c.tag,true,[&](int z){return &S.score[t][first+b][head][i+z];});
    v4f x{u2f(raw[0]),u2f(raw[1]),u2f(raw[2]),u2f(raw[3])};
    saved[j]=x;
    float current=-INFINITY;
#pragma unroll
    for(int k=0;k<4;k++)current=fmaxf(current,x[k]);
    current=wave_red(current,8,OpMax());
    if(!i)mx[b][head]=current;
  }
  bar();
#pragma unroll
  for(int j=0;j<rounds;j++){
    int b=wave+j*W;if(b>=count)continue;
    float M=-INFINITY;
#pragma unroll
    for(int z=0;z<2;z++){
      int k=(l&7)+8*z;
      if(k<b)M=fmaxf(M,mx[k][head]);
    }
    M=wave_red(M,8,OpMax());
    v4f x=saved[j];float current=mx[b][head];
    float next=fmaxf(M,current),z=0;
#pragma unroll
    for(int k=0;k<4;k++){x[k]=expf(x[k]-next);z+=x[k];}
    *(uint64_t*)&wt[b][head][i]=uint64_t(bf_pair(x[0],x[1]))|(uint64_t(bf_pair(x[2],x[3]))<<32);
    z=wave_red(z,8,OpAdd());
    if(!i){f[b][head]=b?expf(M-next):0.f;zs[b][head]=z;}
  }
  bar();
  if(wave<D/16){
    v4f acc{};
#pragma unroll 4
    for(int b=0;b<count;b++){
      auto x=transpose<D+Pad>(&keys[b][8*g+r/4][16*wave+4*(r%4)]);
      auto w=*(const v4i*)&wt[b][h][8*g];
      acc=mfma_bf(x,w,acc*f[b][h]);
    }
    if(r<8)for(int k=0;k<4;k++)put_dev(&S.fp[t][s][r][stripe*D+16*wave+4*g+k],f2u(acc[k]),c.tag);
  }
  if(!stripe && tid<8){
    float M=-INFINITY,z=0;
#pragma unroll 4
    for(int b=0;b<count;b++){M=fmaxf(M,mx[b][tid]);z=z*f[b][tid]+zs[b][tid];}
    put_dev(&S.fm[t][s][tid],f2u(M),c.tag);put_dev(&S.fz[t][s][tid],f2u(z),c.tag);
  }
}

template<int T> DEV void st_attn(const Ctx& c0,const AttnRun& e,AttnPre& p,AttnScratch& S,uint32_t* lds){
  const Ctx c=renew(c0);
  if(c.cta>=CTAS-QB_TILES){prefetch_uv<T>(c,p);prefetch_o(c,p);}
  scores<T>(c,e,S,lds);
  if constexpr(T==8){
    if(c.cta<16 && is_cycle1(c.slot)){
      bar();
      Ctx tail=c;tail.cta+=256;
      scores<T>(tail,e,S,lds);
    }
  }
  bar();
#if FOUR_ROTATE_PANEL
  // Different workgroups can load value keys while scores are in flight.
  // The tagged score and position loads still precede every use.
  Ctx pv=c;
  if constexpr(T==4)pv.cta^=128;
  if constexpr(T==1)pv.cta^=32;
  ordered_panel<T>(pv,e,S,lds);
#else
  ordered_panel<T>(c,e,S,lds);
#endif
  bar();
}
template<int T> DEV void st_uv(const Ctx& c0,const AttnPre& p,AttnScratch& S,uint32_t* lds){
  static_assert(T<=8);
  const Ctx c=renew(c0);
  int t,h,rt;
  if(!uv_task<T>(c.cta,t,h,rt))return;
  constexpr int N=T>4?2:1;
  const int base=t;
#pragma unroll
  for(int row=0;row<N;row++){
  t=base+row;if(t>=T)continue;
  float m=-INFINITY,ma[4],z[4];
  uint32_t first[8],second[4];
  poll<8>(first,c.tag,true,[&](int j){
    return j<4?&S.fm[t][j][h]:&S.fz[t][j-4][h];
  });
#pragma unroll
  for(int s=0;s<4;s++){
    ma[s]=u2f(first[s]);z[s]=u2f(first[s+4]);
    m=fmaxf(m,ma[s]);
  }
  // Positive length: the last split always contains a chunk.
  poll<4>(second,c.tag,true,[&](int s){
    return &S.fp[t][z[s]==0?3:s][h][c.tid];
  });
  float sum=0,a=0;
#pragma unroll
  for(int s=0;s<4;s++){
    if(z[s]==0)continue;
    float f=expf(ma[s]-m);
    sum+=f*z[s];a+=f*u2f(second[s]);
  }
  a/=sum;
  float b=__shfl_xor(a,1);
  if(!(c.tid&1))lds[row*256+c.tid/2]=bf_pair(a,b);
  }
  bar();
  auto* red=(v4f*)(lds+N*256);
  v4i q[4];
#pragma unroll
  for(int i=0;i<4;i++)q[i]=*(const v4i*)(lds+((c.lane&1)&&base+1<T&&N==2?256:0)+((c.wave&3)*4+i)*16+4*(c.lane>>4));
#pragma unroll 1
  for(int step=0;step<4;step++){
    if((c.wave&3)==step){
      const int id=(c.wave/4)*64+c.lane;
      v4f y{};
      if(step)y=red[id];
#pragma unroll
      for(int i=0;i<4;i++)y=mfma_bf(p.uv[i],q[i],y);
      red[id]=y;
    }
    bar();
  }
  if(c.wave<N && base+c.wave<T){
    t=base+c.wave;
    float o[4],mx=0;
    const int k=c.lane&7;
#pragma unroll
    for(int i=0;i<4;i++){
      o[i]=bf_round(red[16*k+c.wave][i]);
      mx=fmaxf(mx,fabsf(o[i]));
    }
    mx=wave_red(mx,8,OpMax());uint32_t code=mx_code(mx);float scale=mx_inv(code);
    uint32_t w=fp8x4(clamp8(o[0]*scale),clamp8(o[1]*scale),clamp8(o[2]*scale),clamp8(o[3]*scale));
    int group=h*8+rt;
    for(int rep=c.lane/8;rep<XREP;rep+=8){
      put_dev(&S.xo[rep][t][group*8+k],w,c.tag);
      if(!k)put_dev(&S.xos[rep][t][group],code,c.tag);
    }
  }
  bar();
}
// ---- o_proj: this rank's partial of 16 (or 32) output rows, pushed to every rank
#if FOUR_O_LDS
template <int T> DEV void st_o(const Ctx& c0, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  static_assert(O_TILES == 3 * QB_TILES);
  const int q = c0.cta - (CTAS - QB_TILES); if (q < 0) return;
  const Ctx c = renew(c0);
  uint32_t *x = lds, *xs = lds + T * OK / 4; float* red = (float*)(xs + T * OK / 32);
  // Stage the packed weights in shared memory. One wave consumes all
  // 16 K blocks of its 16-row output tile in the original order.
  constexpr int RS=256;
  constexpr int XA=T*(OK/4+OK/32);
  static_assert(XA+3*RS+3*16*64*9<=36864);
  auto* buf=(v4i*)(lds+XA+3*RS);
  uint32_t* code=lds+XA+3*RS+3*16*64*8;
#pragma unroll
  for(int j=0;j<3;j++){
#pragma unroll
    for(int i=0;i<2;i++){
      const int step=16*j+2*c.wave+i;
      buf[128*step+c.lane]=p.o[j].lo[i];
      buf[128*step+64+c.lane]=p.o[j].hi[i];
      code[64*step+c.lane]=p.o[j].s[i];
    }
  }
  fetch_x<OK,T>(&S.xo[c.cta%XREP][0][0],&S.xos[c.cta%XREP][0][0],x,xs,c.tid,c.tag);
  bar();STAMP(c,15);
  const int r=c.lane%16,token=r<T?r:T-1,group=c.lane/16;
  if(c.wave<3){
    const int tile=c.wave;
    v4f acc{};
#pragma unroll
    for(int step=0;step<16;step++){
      const int id=tile*16+step;
      const auto* ptr=x+token*(OK/4)+step*32+group*4;
      v8i v;v.lo=*(const v4i*)ptr;v.hi=*(const v4i*)(ptr+16);
      const int scale=xs[token*(OK/32)+step*4+group];
      v8i a;a.lo=buf[128*id+c.lane];a.hi=buf[128*id+64+c.lane];
      acc=__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a,v,acc,0,0,0,int(code[64*id+c.lane]),0,scale);
    }
    ((v4f*)red)[tile*64+c.lane]=acc;
  }
  bar();
  STAMP(c, 23);
  const int k = c.tid / (8 * T), u = c.tid % (8 * T);
  if (k < 3) { const int i = u & 7, t = u >> 3, row = (q + k * QB_TILES) * 16; const float* rd = red + k * RS;
    push_partial(c, 0, t, (row >> 1) + i, bf_pair(ordered_sum(rd, 2 * i, t), ordered_sum(rd, 2 * i + 1, t))); }
  bar();
}
#else
template <int T> DEV void st_o(const Ctx& c0, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  static_assert(O_TILES == 3 * QB_TILES);
  const int q = c0.cta - (CTAS - QB_TILES); if (q < 0) return;
  const Ctx c = renew(c0);
  uint32_t *x = lds, *xs = lds + T * OK / 4; float* red = (float*)(xs + T * OK / 32);
  fetch_x<OK, T>(&S.xo[c.cta % XREP][0][0], &S.xos[c.cta % XREP][0][0], x, xs, c.tid, c.tag);
  bar();
  STAMP(c, 15);
  const int r=c.lane%16,token=r<T?r:T-1,group=c.lane/16;
  v8i v[2];uint32_t scales[2];
#pragma unroll
  for(int i=0;i<2;i++){
    const int step=c.wave*2+i;
    const auto* ptr=x+token*(OK/4)+step*32+group*4;
    v[i].lo=*(const v4i*)ptr;
    v[i].hi=*(const v4i*)(ptr+16);
    scales[i]=xs[token*(OK/32)+step*4+group];
  }
#pragma unroll 8
  for(int wave=0;wave<8;wave++){
    if(c.wave==wave){
      v4f acc[3]{};
#pragma unroll
      for(int q=0;q<3;q++){
        auto* dst=(v4f*)(red+q*WAVES*256);
        if(wave)acc[q]=dst[c.lane];
      }
#pragma unroll
      for(int i=0;i<2;i++){
#pragma unroll
        for(int q=0;q<3;q++){
          v8i a;a.lo=p.o[q].lo[i];a.hi=p.o[q].hi[i];
          acc[q]=__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a,v[i],acc[q],0,0,0,int(p.o[q].s[i]),0,int(scales[i]));
        }
      }
#pragma unroll
      for(int q=0;q<3;q++){
        auto* dst=(v4f*)(red+q*WAVES*256);
        dst[c.lane]=acc[q];
      }
    }
    bar();
  }
  STAMP(c, 23);
  const int k = c.tid / (8 * T), u = c.tid % (8 * T);
  if (k < 3) { const int i = u & 7, t = u >> 3, row = (q + k * QB_TILES) * 16; const float* rd = red + k * WAVES * 256;
    push_partial(c, 0, t, (row >> 1) + i, bf_pair(ordered_sum(rd, 2 * i, t), ordered_sum(rd, 2 * i + 1, t))); }
  bar();
}
#endif
// SEL: this slot also runs the indexer's selection. Its own copy of the path: sharing one costs the normal path 100-250 register spills.
#ifdef AMARKS
#define AMARK(SEL, name) do { if constexpr (SEL) asm volatile("; @@ sel " name); else asm volatile("; @@ norm " name); } while (0)
#else
#define AMARK(SEL, name) do {} while (0)
#endif
template <int T, bool SEL> DEV void attention_path(const Ctx& c, const AttnRun& e, AttnPre& p, uint32_t* lds, const IxPre* ix = nullptr) {
  AttnScratch& S = e.as[c.slot & 1]; const bool q_side = c.cta >= CTAS - QB_TILES;
  AMARK(SEL, "st_qkv"); st_qkv<T>(c, e, p, S, lds); STAMP(c, 1);
  // two sides as two branches: what one side holds in registers is dead on the other (a wave has 256 registers, and every spill is on the critical path)
  if (q_side) { if constexpr (SEL) st_ixw<T>(c, *ix, S, lds);
    AMARK(SEL, "st_qb"); st_qb<T>(c, e, p, S, lds); STAMP(c, 3); AMARK(SEL, "st_uk"); st_uk<T>(c, p, S, lds); STAMP(c, 4); }
  else { if (!SEL) { AMARK(SEL, "attention_keys");  }
    AMARK(SEL, "st_kv"); st_kv<T>(c, e, p, S,lds); STAMP(c, 2); AMARK(SEL, "st_ixkey"); st_ixkey<T>(c, e, S);
    if constexpr (SEL) { AMARK(SEL, "st_ixq"); st_ixq<T>(c, e, *ix, S, lds); } else { AMARK(SEL, "prefetch_uv"); prefetch_uv<T>(c, p); } }     // idle until st_attn
  if constexpr (SEL) { AMARK(SEL, "st_ixtop"); st_ixtop<T>(c, e, S, lds); if (!q_side) { AMARK(SEL, "prefetch_uv"); prefetch_uv<T>(c, p); } }
  if (q_side || SEL) { AMARK(SEL, "attention_keys");  }      // on the q_b side: cold loads in front of st_qb's wait would delay everybody
  AMARK(SEL, "st_attn"); st_attn<T>(c, e, p, S, lds); STAMP(c, 5); AMARK(SEL, "st_uv"); st_uv<T>(c, p, S, lds); STAMP(c, 6); AMARK(SEL, "st_o"); st_o<T>(c, p, S, lds); STAMP(c, 7);
}
// One attention half slot. seam(ask) produces the slot's input and calls ask() at the moment the weight loads may be issued.
// The two paths have their own copy of prefetch + seam: MEASURED, with one shared copy the allocator keeps all prefetched weights (152 registers a
// lane) in scratch memory for BOTH paths and an ordinary slot takes 37 us instead of 28.
template <int T> DEV void attention(const Ctx& c, const AttnRun& e, AttnPre& p, uint32_t* lds) { attention_path<T, false>(c, e, p, lds); }   // old interface, <= 2048 tokens
template <int T, class Seam> DEV void attention_slot(const Ctx& c, const AttnRun& e, uint32_t* lds, Seam&& seam) {
#ifndef NO_SEL
  if (ix_select(e, T) && !e.share_back && full_slot(c.slot)) { AttnPre p; IxPre ix; AMARK(true, "pre"); seam([&]() __attribute__((device, always_inline)) { attention_prefetch<T>(c, e, p); index_prefetch<T>(c, ix); }); attention_path<T, true>(c, e, p, lds, &ix); return; }
#endif
  AttnPre p; AMARK(false, "pre"); seam([&]() __attribute__((device, always_inline)) { attention_prefetch<T>(c, e, p); }); attention_path<T, false>(c, e, p, lds);
}
