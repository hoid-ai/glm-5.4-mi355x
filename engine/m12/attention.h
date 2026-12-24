// attention.h : the attention half of one GLM-5.4 slot, on one rank of eight.
// hs[half 0] (normed MXFP8 input) -> q_a/kv_a -> norms, RoPE, KV insert -> q_b -> W_UK -> attention -> W_UV -> o_proj -> push.
// KV cache: BF16, [slot][position][576] = normed latent 512 | rotated rope 64.
// Two-bank slots (cycle 1): one softmax over the paired cycle-0 slot's rows and the slot's own last 128 rows.
// Works while every earlier position is selected (total length <= 2048), or with a top-k list per token (indexer stage).
#pragma once
#include "ops.h"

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
  pair_t part[MAX_T][NCH][LH][KVL / 2];                 // bf16 pairs, one chunk's weighted sum over exp(s - max)
  // UV workgroups on one chiplet poll the same head, one lane per chunk. Store chunks contiguously.
  pair_t pmax[MAX_T][LH][NCH], psum[MAX_T][LH][NCH];    // f32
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
DEV __bf16* kv_row(const AttnEnv& e, int slot, int pos) { return e.kv + (size_t(slot) * e.kv_len + pos) * KV_DIM; }

struct AttnPre {                                        // weights issued ahead of the input
  GemvW<6> a; GemvW<2> b; GemvW<2> o[3]; v4i uk[2]; v4i uv[4]; float nq[4]; float kc[2];
};
DEV bool full_slot(int slot);
DEV int qkv_tiles(const Ctx& c, const AttnEnv& e) { return e.ixk && !e.share_back && full_slot(c.slot) ? QKV_TILES + IDX_D / 16 : QKV_TILES; }   // full slots: 8 tiles of the indexer's wk
// q_a tiles on 0 .. 127. kv_a and wk on the last 44 workgroups: up to 4 rows these own no slice of the seam, so their weights are here before the slot's input,
// and they are done with it before their q_b tile starts. (On 128 .. 171, after a slice, the kv_a tile made them 3 us late for q_b, and st_attn waited for them.)
constexpr int KVT_CTA = CTAS - (QKV_TILES + IDX_D / 16 - QL / 16);
DEV int qkv_of(const Ctx& c, const AttnEnv& e) {          // the tile of this workgroup, or -1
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

template <int T> DEV void attention_prefetch(const Ctx& c0, const AttnEnv& e, AttnPre& p) {
  // Rows of older positions are read with plain loads, and a compute unit's L1 is not told about other units' writes. MEASURED: a rewritten row reads back
  // OLD until 32-64 KB of other loads have pushed it out; after an acquire never. Once a step is enough, because a row is never loaded in the slot that
  // writes it (attention_keys, st_ixtop) and is written once between two acquires. In every slot it would cost 9.6 us a slot.
  if (c0.slot == 0) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  const Ctx c = renew(c0);
  const LayerW& L = *c.L; int lane = c.lane, wave = c.wave, row;
  const int qt = qkv_of(c, e); const bool on = qt >= 0;
  MxW m = qkv_tile(L, on ? qt : 0, row);
  gemv_load<HID>(p.a, m, row, lane, wave, on);
  int qb = CTAS - 1 - c.cta;                            // q_b tasks start on the workgroups without a q_a tile
  gemv_load<QL>(p.b, L.q_b, qb * 16, lane, wave, qb < QB_TILES);
  if (qb < QB_TILES) for (int i = 0; i < 4; i++) p.nq[i] = glb(L.n_q)[4 * c.tid + i];
  if (c.cta >= KV_CTA && c.cta < KV_CTA + T) { const int i = c.tid;   // norm weights of the latent, or cos / sin of the rope part
    if (i < KVL / 2) { p.kc[0] = glb(L.n_kv)[2 * i]; p.kc[1] = glb(L.n_kv)[2 * i + 1]; }
    else { auto cs = glb(e.cos_sin) + size_t(e.p0 + c.cta - KV_CTA) * 64 + ((i - KVL / 2) & 31); p.kc[0] = cs[0]; p.kc[1] = cs[32]; } }
  if (qb < UK_TILES) for (int i = 0; i < 2; i++) { int h = qb >> 4, r = (qb & 15) * 32 + i * 16 + (lane & 15), k = (wave < 6 ? wave : 5) * 32 + 8 * (lane >> 4);
    p.uk[i] = *(GLB const v4i*)(glb(L.w_uk) + (size_t(h) * KVL + r) * QNOPE + k); }
}
// W_UV and o_proj weights, issued where a workgroup has nothing critical to wait for (loads complete in order: a poll queues behind them).
// o_proj sits on the q_b workgroups alone, 3 tiles each: they idle from st_uk to st_o, the others run the attention units.
template <int T> DEV void prefetch_uv(const Ctx& c0, AttnPre& p) {
  const Ctx c = renew(c0);
  const LayerW& L = *c.L; int lane = c.lane, wave = c.wave;
  int t, h, rt;
  if (uv_task<T>(c.cta, t, h, rt)) for (int i = 0; i < 4; i++) {
    int r = rt * 32 + (wave >> 2) * 16 + (lane & 15), k = ((wave & 3) * 4 + i) * 32 + 8 * (lane >> 4);
    p.uv[i] = *(GLB const v4i*)(glb(L.w_uv) + (size_t(h) * VH + r) * KVL + k); }
}
DEV void prefetch_o(const Ctx& c0, AttnPre& p) {        // a function of its own: else LLVM keeps these 54 registers live across st_qb
  const Ctx c = renew(c0); const LayerW& L = *c.L; int lane = c.lane, wave = c.wave;
  const int q = c.cta - (CTAS - QB_TILES);
  for (int k = 0; k < 3; k++) gemv_load<OK>(p.o[k], L.o, (q + k * QB_TILES) * 16, lane, wave, true);
}

// ---- q_a / kv_a
template <int T> DEV void st_qkv(const Ctx& c0, const AttnEnv& e, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  const Ctx c = renew(c0);
  const int tile = qkv_of(c, e); if (tile < 0) return;
  const HalfScratch& H = c.hs[2 * (c.slot & 1)];                 // 8 copies of the slot input: measured, 3-7 us slower
  uint32_t *x = lds, *xs = lds + T * HID / 4; float* red = (float*)(xs + T * HID / 32);
  fetch_x<HID, T>(&H.x8[0][0], &H.x8s[0][0], x, xs, c.tid, c.tag);
  bar();
  STAMP(c, 16);
  gemv_run<HID>(p.a, x, HID / 4, xs, HID / 32, T, c.lane, c.wave, red);
  bar();
  STAMP(c, 17);
  if (c.wave < (8 * T + 63) / 64) { int i = c.tid & 7, t = c.tid >> 3; float a = 0, b = 0; bool on = t < T;
    if (on) { a = bf_round(red_sum(red, 2 * i, t)); b = bf_round(red_sum(red, 2 * i + 1, t));
      #pragma unroll
      for (int k = 0; k < QREP; k++) put_dev(&S.qkv[k][t][tile * 8 + i], (f2u(a) >> 16) | f2u(b), c.tag); }
    float q = wave_red(a * a + b * b, 8, OpAdd());
    if (on && i == 0) {
      #pragma unroll
      for (int k = 0; k < QREP; k++) put_dev(&S.sq[k][t][tile], f2u(q), c.tag); } }
  bar();
}
// ---- kv: RMSNorm of the latent, RoPE of k, KV insert: one workgroup per token
template <int T> DEV void st_kv(const Ctx& c0, const AttnEnv& e, const AttnPre& p, AttnScratch& S) {
  if (c0.cta < KV_CTA || c0.cta >= KV_CTA + T) return;
  const Ctx c = renew(c0); if (c.wave > 4) return;                  // no barrier in here
  const int t = c.cta - KV_CTA, i = c.tid;
  uint32_t* kvp = (uint32_t*)kv_row(e, c.slot, e.p0 + t); const bool on = i < KV_DIM / 2;
  const float na = p.kc[0], nb = p.kc[1];
  // every lane also takes one of the 32 partial sums of squares; each wave adds them up for itself (lanes 0..31 and 32..63 hold the same 32)
  uint32_t v[2]; poll<2>(v, c.tag, true, [&](int q) { const int k = c.cta % QREP; return q ? &S.sq[k][t][QL / 16 + (c.lane & 31)] : &S.qkv[k][t][QL / 2 + (on ? i : 0)]; });
  float rk = 1.0f / sqrtf(wave_red(u2f(v[1]), 32, OpAdd()) / KVL + 1e-5f);
  if (on) { float a = bf_lo(v[0]), b = bf_hi(v[0]);
    if (i < KVL / 2) { a = a * rk * na; b = b * rk * nb; }
    else { float x = a * na - b * nb, y = a * nb + b * na; a = x; b = y; }
    uint32_t w = bf_pair(a, b); put_dev(&S.kvrow[t][i], w, c.tag);
    __scoped_atomic_store_n(glb(kvp + i), w, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); }
}
// RMSNorm + MXFP8 of all 2048 q values of every token -> LDS x, xs (g: 16 floats of scratch); ends with a barrier
template <int T> DEV void q_norm_mx(const Ctx& c, AttnScratch& S, const float (&nq)[4], uint32_t* x, uint32_t* xs, float* g) {
  // thread: rows 4 tid .. 4 tid + 3 of every token, and one partial sum of squares (wave 2 t + k: token t, sums 64 k ..)
  const int st = c.wave >> 1, k = c.cta % QREP;
  constexpr int NS = T > 4 ? 2 : 1;                       // more than 4 rows: a thread also takes a partial sum of token st + 4
  uint32_t v[2 * T + NS]; poll<2 * T + NS>(v, c.tag, true, [&](int i) { const int u = st + 4 * (i - 2 * T); return i < 2 * T ? &S.qkv[k][i >> 1][2 * c.tid + (i & 1)] : &S.sq[k][u < T ? u : 0][c.tid & 127]; });
  float q = wave_red(u2f(v[2 * T]), 64, OpAdd()); if (c.lane == 0) g[c.wave] = q;
  if constexpr (T > 4) { const float q2 = wave_red(u2f(v[2 * T + 1]), 64, OpAdd()); if (c.lane == 0) g[16 + c.wave] = q2; }
  bar();
  if (c.lane == 0 && c.wave < T) { const int o = c.wave < 4 ? 2 * c.wave : 16 + 2 * (c.wave - 4); g[8 + c.wave] = 1.0f / sqrtf((g[o] + g[o + 1]) / QL + 1e-5f); }
  bar();
  #pragma unroll
  for (int t = 0; t < T; t++) { float rq = g[8 + t], y[4] = {bf_lo(v[2 * t]), bf_hi(v[2 * t]), bf_lo(v[2 * t + 1]), bf_hi(v[2 * t + 1])}, m = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) { y[i] = bf_round(y[i] * rq * nq[i]); m = fmaxf(m, fabsf(y[i])); }
    m = wave_red(m, 8, OpMax()); uint32_t code = mx_code(m); float s = mx_inv(code);
    x[t * (QL / 4) + c.tid] = fp8x4(clamp8(y[0] * s), clamp8(y[1] * s), clamp8(y[2] * s), clamp8(y[3] * s));
    if ((c.tid & 7) == 0) xs[t * (QL / 32) + (c.tid >> 3)] = code; }
  bar();
}
// ---- q: RMSNorm + MXFP8 of all 2048 values (every q_b workgroup for itself: one hop less), q_b, RoPE of its last 64 dims
template <int T> DEV void st_qb(const Ctx& c0, const AttnEnv& e, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  const Ctx c = renew(c0);
  int tile = CTAS - 1 - c.cta; if (tile >= QB_TILES) return;
  uint32_t *x = lds, *xs = lds + T * QL / 4; float* red = (float*)(xs + T * QL / 32);
  float co, si; { int d = (tile & 15) * 16 + 2 * (c.tid & 7), t = (c.tid >> 3) % T; auto cs = glb(e.cos_sin) + size_t(e.p0 + t) * 64 + (((d - QNOPE) >> 1) & 31); co = cs[0]; si = cs[32]; }
  q_norm_mx<T>(c, S, p.nq, x, xs, red);
  STAMP(c, 20);
  gemv_run<QL>(p.b, x, QL / 4, xs, QL / 32, T, c.lane, c.wave, red);
  bar();
  STAMP(c, 21);
  if (c.tid < 8 * T) { int i = c.tid & 7, t = c.tid >> 3; int h = tile >> 4, d = (tile & 15) * 16 + 2 * i;
    float a = bf_round(red_sum(red, 2 * i, t)), b = bf_round(red_sum(red, 2 * i + 1, t));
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
  { v4f a = {0, 0, 0, 0}, b = {0, 0, 0, 0};
    if (c.wave < 6) { v4i q = *(const v4i*)(lds + t * QNOPE / 2 + c.wave * 16 + 4 * (c.lane >> 4)); a = mfma_bf(p.uk[0], q, a); b = mfma_bf(p.uk[1], q, b); }
    *(v4f*)(red + (c.wave * 64 + c.lane) * 4) = a; *(v4f*)(red + ((8 + c.wave) * 64 + c.lane) * 4) = b; }
  bar();
  if (c.tid < 16 * T) { int i = c.tid & 7, k = (c.tid >> 3) & 1, tt = c.tid >> 4; const float* rd = red + k * WAVES * 256;
    put_dev(&S.ql[tt][h][rt * 16 + k * 8 + i], bf_pair(red_sum(rd, 2 * i, tt), red_sum(rd, 2 * i + 1, tt)), c.tag); }
  bar();
}
// ---- one unit: token t, 64 keys, all 8 heads. LDS: K rows (bf16) at KEYS_AT (filled at slot start), q, scores at 0.
constexpr int MAX_OWN = MAX_T;                            // tokens of one step at most (own rows a unit can hold)
constexpr int KEYS_AT = 18432;                          // words; every stage before st_attn must stay below this
// unit u = token u % T, chunk: in two-bank slots the 2 window chunks come first (they sit on workgroups without a q_b tile; the last ones are empty below ~1900 tokens)
template <int T> DEV int unit_chunk(const Ctx& c, int u) { const int k = u / T; return is_cycle1(c.slot) ? (k + NCH_A) % NCH : k; }
struct KeyList { int kslot, first, cnt; const pair_t* tk; uint32_t tag; };
DEV KeyList key_list(const Ctx& c, const AttnEnv& e, int t, int ch) {
  if (e.share_back) { const int last = e.p0 - e.share_back; KeyList k; k.kslot = c.slot; k.first = ch * CK; k.tk = nullptr; k.tag = c.tag - uint32_t(c.slot - (SLOTS + 1));
    int n = ch < NCH_A ? (last + 1 < DSA_K ? last + 1 : DSA_K) : 0; if (last + 1 > DSA_K && e.list) k.tk = e.list + (size_t(GROUPS - 1) * MAX_T + e.share_row) * DSA_K;
    k.cnt = n - k.first; if (k.cnt > CK) k.cnt = CK; if (k.cnt < 0) k.cnt = 0; return k; }
  const int pos = e.p0 + t; const bool two = is_cycle1(c.slot); KeyList k; int n; k.tk = nullptr; k.tag = c.tag - uint32_t(c.slot - list_slot(c.slot));
  if (ch < NCH_A) { k.kslot = two ? c.slot - 28 : c.slot; k.first = ch * CK; n = pos + 1 < DSA_K ? pos + 1 : DSA_K;
                    if (pos + 1 > DSA_K && e.list) k.tk = e.list + (size_t(group_of(c.slot)) * MAX_T + t) * DSA_K; }
  else { k.kslot = c.slot; int lo = pos - SWA_W + 1; if (lo < 0) lo = 0; k.first = lo + (ch - NCH_A) * CK; n = two ? pos + 1 : 0; }
  k.cnt = n - k.first; if (k.cnt > CK) k.cnt = CK; if (k.cnt < 0) k.cnt = 0;
  return k; }
// stored rows of this workgroup's unit -> LDS, issued before the slot's input exists. This step's own rows come later, by mailbox.
template <int T> DEV void attention_keys(const Ctx& c0, const AttnEnv& e, uint32_t* lds) {
  const Ctx c = renew(c0);
  if (c.cta >= T * (is_cycle1(c.slot) ? NCH : NCH_A)) return;
  const KeyList L = key_list(c, e, c.cta % T, unit_chunk<T>(c, c.cta)); if (L.cnt <= 0) return;
  // 8 threads a row, 9 loads of 16 bytes each: one address a thread
  const int k = c.tid >> 3, j = (c.tid & 7) * 4; const bool on = k < L.cnt; int ps = on ? (L.tk ? int(get_dev(L.tk + L.first + k, L.tag)) : L.first + k) : 0;
  const bool own = on && ps >= e.p0 && L.kslot == c.slot; if (own) ps = 0;          // being written right now: a load would leave a stale line in the caches for a later slot
  GLB const v4i* r = (GLB const v4i*)glb((const v4i*)(kv_row(e, L.kslot, ps) + 2 * j)); v4i v[9]; v4i* o = (v4i*)(lds + KEYS_AT + k * 288 + j);
  #pragma unroll
  for (int i = 0; i < 9; i++) v[i] = r[i * 8];
  #pragma unroll
  for (int i = 0; i < 9; i++) if (!own) o[i * 8] = on ? v[i] : (v4i){0, 0, 0, 0};      // own rows: attn_unit writes them from OTHER threads, with no barrier in between
}
template <int T> DEV void attn_unit(const Ctx& c0, const AttnEnv& e, AttnPre& p, AttnScratch& S, int t, int ch, uint32_t* lds) {
  const Ctx c = renew(c0);
  const int tid = c.tid, lane = c.lane, wave = c.wave;
  uint32_t* kl = lds + KEYS_AT;                         // [64][KV_DIM / 2]
  uint32_t* ql = lds;                                   // [8][KV_DIM / 2]
  float* sc = (float*)(ql + LH * (KV_DIM / 2));         // [8 waves][64][4] partial scores
  float* pr = sc + WAVES * 256;                         // [8][64] probabilities
  const KeyList L = key_list(c, e, t, ch); const int cnt = L.cnt;
  if (cnt > 0) {
    // rows of this step (positions p0 .. p0 + t): at most MAX_T of them, 288 pairs each
    if (L.kslot == c.slot && (L.tk || L.first + cnt > e.p0)) {
      if (!L.tk) {                                      // consecutive positions: own row j is key p0 + j - first; 3 pairs a thread
        constexpr int N = ((MAX_OWN < 5 ? 4 : MAX_OWN) * 288 + THREADS - 1) / THREADS; const int j0 = L.first > e.p0 ? L.first - e.p0 : 0, n = (L.first + cnt - e.p0 - j0) * 288;
        uint32_t w[N]; const pair_t* src = &S.kvrow[j0][0]; uint32_t* dst = kl + (e.p0 + j0 - L.first) * 288;
        poll<N>(w, c.tag, tid < n, [&](int i) { const int u = tid + i * THREADS; return src + (u < n ? u : tid); });
        #pragma unroll
        for (int i = 0; i < N; i++) { const int u = tid + i * THREADS; if (u < n) dst[u] = w[i]; }
      } else {                                          // top-k list: own rows anywhere; 8 threads a key
        const int k = tid >> 3, ps = k < cnt ? int(get_dev(L.tk + L.first + k, L.tag)) : -1;
        // Issue a lane's entire slice in one poll, avoiding nine sequential checks.
        if (ps >= e.p0) { uint32_t w[36]; const int o = tid & 7;
          poll<36>(w, c.tag, true, [&](int i) { return &S.kvrow[ps - e.p0][o + i * 8]; });
          for (int i = 0; i < 36; i++) kl[k * 288 + o + i * 8] = w[i]; } } }
    STAMP(c, 10);
    // q: latent 256 words + rope 32 words, 8 heads = 2304 words
    { uint32_t v[5]; auto at = [&](int i) { int u = tid + i * THREADS; if (u >= 2304) u = tid; int h = u / 288, w = u % 288;
        return w < 256 ? &S.ql[t][h][w] : &S.q[t][h][QNOPE / 2 + w - 256]; };
      poll<5>(v, c.tag, true, at); for (int i = 0; i < 5; i++) { int u = tid + i * THREADS; if (u < 2304) ql[u] = v[i]; } }
    bar();
    STAMP(c, 11);
    if (c.cta >= CTAS - QB_TILES) { prefetch_uv<T>(c, p); prefetch_o(c, p); }
    // scores: key tile wave % 4 (16 keys), K half wave / 4 (9 of the 18 steps of 32 dims)
    int g = lane >> 4, r = lane & 15, kt = wave & 3, hd = r < LH ? r : LH - 1; v4f acc = {0, 0, 0, 0};
    for (int i = 0; i < 9; i++) { int o = ((wave >> 2) * 9 + i) * 16 + 4 * g;
      acc = mfma_bf(*(const v4i*)(kl + (kt * 16 + r) * 288 + o), *(const v4i*)(ql + hd * 288 + o), acc); }
    *(v4f*)(sc + (wave * 64 + lane) * 4) = acc;
    bar();
    // per head: thread = head * 64 + key
    int h = tid >> 6, k = tid & 63; float s = -INFINITY;
    if (k < cnt) { int w = k >> 4, kr = k & 15, at = (16 * (kr >> 2) + h) * 4 + (kr & 3); s = (sc[w * 256 + at] + sc[(w + 4) * 256 + at]) * (1.0f / 16.0f); }
    float m = wave_red(s, 64, OpMax()), pk = k < cnt ? expf(s - m) : 0.0f, z = wave_red(pk, 64, OpAdd());
    bar();
    ((uint16_t*)pr)[h * 64 + k] = uint16_t(bf_bits(pk));
    if (k == 0) { put_dev(&S.pmax[t][h][ch], f2u(m), c.tag); put_dev(&S.psum[t][h][ch], f2u(z), c.tag); }
    bar();
    STAMP(c, 12);
    // values: C[16 dims][heads] = V^T (dims x keys) * p; wave w takes dims 64 w .. in four 16-dim tiles, two key steps of 32
    const uint16_t* kv16 = (const uint16_t*)kl; const uint16_t* p16 = (const uint16_t*)pr;
    for (int q = 0; q < 4; q++) { v4f a2 = {0, 0, 0, 0}; int dim = wave * 64 + q * 16 + r;
      for (int ks = 0; ks < 2; ks++) { uint32_t a[4], b[4];
        for (int z2 = 0; z2 < 4; z2++) { int k0 = ks * 32 + g * 8 + 2 * z2;
          a[z2] = kv16[k0 * 576 + dim] | (uint32_t(kv16[(k0 + 1) * 576 + dim]) << 16);
          b[z2] = p16[hd * 64 + k0] | (uint32_t(p16[hd * 64 + k0 + 1]) << 16); }
        a2 = mfma_bf((v4i){int(a[0]), int(a[1]), int(a[2]), int(a[3])}, (v4i){int(b[0]), int(b[1]), int(b[2]), int(b[3])}, a2); }
      if (r < LH) { int d0 = wave * 64 + q * 16 + 4 * g; pair_t* o = &S.part[t][ch][r][d0 >> 1];
        put_dev(o, bf_pair(a2[0], a2[1]), c.tag); put_dev(o + 1, bf_pair(a2[2], a2[3]), c.tag); } }
  }
  bar();
}
template <int T> DEV void st_attn(const Ctx& c, const AttnEnv& e, AttnPre& p, AttnScratch& S, uint32_t* lds) {
  static_assert(T * NCH <= CTAS);                       // at most one unit a workgroup
  const int units = T * (is_cycle1(c.slot) ? NCH : NCH_A);
  if (c.cta < units && key_list(c, e, c.cta % T, unit_chunk<T>(c, c.cta)).cnt > 0) attn_unit<T>(c, e, p, S, c.cta % T, unit_chunk<T>(c, c.cta), lds);
  else { if (c.cta >= CTAS - QB_TILES) { prefetch_uv<T>(c, p); prefetch_o(c, p); }
    if (c.cta < units && c.tid < LH) { const int t = c.cta % T, ch = unit_chunk<T>(c, c.cta); put_dev(&S.pmax[t][c.tid][ch], f2u(-INFINITY), c.tag); put_dev(&S.psum[t][c.tid][ch], 0, c.tag); } }
}
// ---- merge the chunks of (token, head), W_UV for 32 output rows, MXFP8 of those 32
template <int T> DEV void st_uv2(const Ctx& c0, const AttnPre& p, AttnScratch& S, uint32_t* lds);
template <int T> DEV void st_uv(const Ctx& c0, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  if constexpr (T > 4) { st_uv2<T>(c0, p, S, lds); return; }
  const Ctx c = renew(c0);
  int t, h, rt; if (!uv_task<T>(c.cta, t, h, rt)) return;
  const int nch = is_cycle1(c.slot) ? NCH : NCH_A, tid = c.tid; float* f = (float*)lds;
  // one lane of wave 0 per chunk: weight = exp(max - M) / Z. (A loop over the chunks in every thread cost 8 us: dependent LDS reads.)
  if (c.wave == 0) { uint32_t v[2]; bool on = tid < nch; poll<2>(v, c.tag, on, [&](int i) { return i ? &S.psum[t][h][tid] : &S.pmax[t][h][tid]; });
    float z = on ? u2f(v[1]) : 0.0f, m = z > 0 ? u2f(v[0]) : -INFINITY, M = wave_red(m, 64, OpMax()), w = z > 0 ? expf(m - M) : 0.0f;
    float Z = wave_red(w * z, 64, OpAdd()), lv = wave_red(w > 0 ? float(tid) : -1.0f, 64, OpMax());
    f[tid] = w / Z; if (tid == 0) f[64] = lv; }
  bar();
  STAMP(c, 13);
  // thread tid: latent pair tid % 256 over the chunks of parity tid / 256
  int d = tid & 255, half = tid >> 8; float a = 0, b = 0;
  { constexpr int N = NCH / 2; float w[N]; uint32_t v[N]; int live = int(f[64]);
    #pragma unroll
    for (int i = 0; i < N; i++) w[i] = f[half + 2 * i];
    poll<N>(v, c.tag, true, [&](int i) { int k0 = w[i] > 0 ? half + 2 * i : live; return &S.part[t][k0][h][d]; });
    #pragma unroll
    for (int i = 0; i < N; i++) { a += w[i] * bf_lo(v[i]); b += w[i] * bf_hi(v[i]); } }
  STAMP(c, 14);
  float* acc = f + 128; acc[tid * 2] = a; acc[tid * 2 + 1] = b;
  bar();
  uint32_t* xl = lds + 128 + 1024;
  if (tid < 256) xl[tid] = bf_pair(acc[2 * tid] + acc[2 * (tid + 256)], acc[2 * tid + 1] + acc[2 * (tid + 256) + 1]);
  bar();
  float* red = (float*)(xl + 256); v4f y = {0, 0, 0, 0};
  { v4i q[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) q[i] = *(const v4i*)(xl + ((c.wave & 3) * 4 + i) * 16 + 4 * (c.lane >> 4));
    #pragma unroll
    for (int i = 0; i < 4; i++) y = mfma_bf(p.uv[i], q[i], y); }
  *(v4f*)(red + (c.wave * 64 + c.lane) * 4) = y;
  bar();
  STAMP(c, 24);
  if (c.wave == 0) { float o[4] = {0, 0, 0, 0}, m = 0; int q = c.lane & 7;            // 8 lanes x 4 rows = one 32-group
    for (int i = 0; i < 4; i++) { int r = q * 4 + i, w0 = (r >> 4) * 4, rr = r & 15;
      for (int w = 0; w < 4; w++) o[i] += red[((w0 + w) * 64 + 16 * (rr >> 2)) * 4 + (rr & 3)];
      o[i] = bf_round(o[i]); m = fmaxf(m, fabsf(o[i])); }
    m = wave_red(m, 8, OpMax()); uint32_t code = mx_code(m); float s = mx_inv(code);
    uint32_t w = fp8x4(clamp8(o[0] * s), clamp8(o[1] * s), clamp8(o[2] * s), clamp8(o[3] * s));
    int g = h * 8 + rt;
    // Each group of eight lanes computed the same eight packed words. Publish the replicas concurrently.
    for (int k = c.lane >> 3; k < XREP; k += 8) {
      put_dev(&S.xo[k][t][g * 8 + q], w, c.tag); if (!q) put_dev(&S.xos[k][t][g], code, c.tag); } }
  bar();
}
// More than 4 rows: the same for tokens t and t + 1 in one task (wave k of the first and last part works for token t + k); same maths and order as st_uv.
template <int T> DEV void st_uv2(const Ctx& c0, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  const Ctx c = renew(c0);
  int t, h, rt; if (!uv_task<T>(c.cta, t, h, rt)) return;
  const int nt = t + 1 < T ? 2 : 1, nch = is_cycle1(c.slot) ? NCH : NCH_A, tid = c.tid; float* f = (float*)lds;     // f[96 k + chunk], f[96 k + 64] = a live chunk
  if (c.wave < nt) { uint32_t v[2]; const int ln = c.lane, tt = t + c.wave; bool on = ln < nch; poll<2>(v, c.tag, on, [&](int i) { return i ? &S.psum[tt][h][ln] : &S.pmax[tt][h][ln]; });
    float z = on ? u2f(v[1]) : 0.0f, m = z > 0 ? u2f(v[0]) : -INFINITY, M = wave_red(m, 64, OpMax()), w = z > 0 ? expf(m - M) : 0.0f;
    float Z = wave_red(w * z, 64, OpAdd()), lv = wave_red(w > 0 ? float(ln) : -1.0f, 64, OpMax());
    f[96 * c.wave + ln] = w / Z; if (ln == 0) f[96 * c.wave + 64] = lv; }
  bar();
  const int d = tid & 255, half = tid >> 8; float* acc = f + 192; uint32_t* xl = lds + 192 + 2048;
  #pragma unroll
  for (int k = 0; k < 2; k++) if (k < nt) { float a = 0, b = 0; constexpr int N = NCH / 2; float w[N]; uint32_t v[N]; const int live = int(f[96 * k + 64]);
    #pragma unroll
    for (int i = 0; i < N; i++) w[i] = f[96 * k + half + 2 * i];
    poll<N>(v, c.tag, true, [&](int i) { int k0 = w[i] > 0 ? half + 2 * i : live; return &S.part[t + k][k0][h][d]; });
    #pragma unroll
    for (int i = 0; i < N; i++) { a += w[i] * bf_lo(v[i]); b += w[i] * bf_hi(v[i]); }
    acc[1024 * k + tid * 2] = a; acc[1024 * k + tid * 2 + 1] = b; }
  bar();
  { const int k = tid >> 8, i = tid & 255; if (k < nt) { const float* q = acc + 1024 * k; xl[tid] = bf_pair(q[2 * i] + q[2 * (i + 256)], q[2 * i + 1] + q[2 * (i + 256) + 1]); } else xl[tid] = 0; }
  bar();
  float* red = (float*)(xl + 512); v4f y = {0, 0, 0, 0};
  { v4i q[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) q[i] = *(const v4i*)(xl + (c.lane & 1) * 256 + ((c.wave & 3) * 4 + i) * 16 + 4 * (c.lane >> 4));
    #pragma unroll
    for (int i = 0; i < 4; i++) y = mfma_bf(p.uv[i], q[i], y); }
  *(v4f*)(red + (c.wave * 64 + c.lane) * 4) = y;
  bar();
  if (c.wave < nt) { float o[4] = {0, 0, 0, 0}, m = 0; int q = c.lane & 7;
    for (int i = 0; i < 4; i++) { int r = q * 4 + i, w0 = (r >> 4) * 4, rr = r & 15;
      for (int w = 0; w < 4; w++) o[i] += red[((w0 + w) * 64 + 16 * (rr >> 2) + c.wave) * 4 + (rr & 3)];
      o[i] = bf_round(o[i]); m = fmaxf(m, fabsf(o[i])); }
    m = wave_red(m, 8, OpMax()); uint32_t code = mx_code(m); float s = mx_inv(code);
    uint32_t w = fp8x4(clamp8(o[0] * s), clamp8(o[1] * s), clamp8(o[2] * s), clamp8(o[3] * s));
    int g = h * 8 + rt;
    // Each group of eight lanes computed the same eight packed words. Publish the replicas concurrently.
    for (int k = c.lane >> 3; k < XREP; k += 8) {
      put_dev(&S.xo[k][t + c.wave][g * 8 + q], w, c.tag); if (!q) put_dev(&S.xos[k][t + c.wave][g], code, c.tag); } }
  bar();
}
// ---- o_proj: this rank's partial of 16 (or 32) output rows, pushed to every rank
template <int T> DEV void st_o(const Ctx& c0, const AttnPre& p, AttnScratch& S, uint32_t* lds) {
  static_assert(O_TILES == 3 * QB_TILES);
  const int q = c0.cta - (CTAS - QB_TILES); if (q < 0) return;
  const Ctx c = renew(c0);
  uint32_t *x = lds, *xs = lds + T * OK / 4; float* red = (float*)(xs + T * OK / 32);
  fetch_x<OK, T>(&S.xo[c.cta % XREP][0][0], &S.xos[c.cta % XREP][0][0], x, xs, c.tid, c.tag);
  bar();
  STAMP(c, 15);
  #pragma unroll
  for (int k = 0; k < 3; k++) gemv_run<OK>(p.o[k], x, OK / 4, xs, OK / 32, T, c.lane, c.wave, red + k * WAVES * 256);
  bar();
  STAMP(c, 23);
  const int k = c.tid / (8 * T), u = c.tid % (8 * T);
  if (k < 3) { const int i = u & 7, t = u >> 3, row = (q + k * QB_TILES) * 16; const float* rd = red + k * WAVES * 256;
    push_partial(c, 0, t, (row >> 1) + i, bf_pair(red_sum(rd, 2 * i, t), red_sum(rd, 2 * i + 1, t))); }
  bar();
}
// SEL: this slot also runs the indexer's selection. Its own copy of the path: sharing one costs the normal path 100-250 register spills.
#ifdef AMARKS
#define AMARK(SEL, name) do { if constexpr (SEL) asm volatile("; @@ sel " name); else asm volatile("; @@ norm " name); } while (0)
#else
#define AMARK(SEL, name) do {} while (0)
#endif
template <int T, bool SEL> DEV void attention_path(const Ctx& c, const AttnEnv& e, AttnPre& p, uint32_t* lds, const IxPre* ix = nullptr) {
  AttnScratch& S = e.as[c.slot & 1]; const bool q_side = c.cta >= CTAS - QB_TILES;
  AMARK(SEL, "st_qkv"); st_qkv<T>(c, e, p, S, lds); STAMP(c, 1);
  // two sides as two branches: what one side holds in registers is dead on the other (a wave has 256 registers, and every spill is on the critical path)
  if (q_side) { if constexpr (SEL) st_ixw<T>(c, *ix, S, lds);
    AMARK(SEL, "st_qb"); st_qb<T>(c, e, p, S, lds); STAMP(c, 3); AMARK(SEL, "st_uk"); st_uk<T>(c, p, S, lds); STAMP(c, 4); }
  else { if (!SEL) { AMARK(SEL, "attention_keys"); attention_keys<T>(c, e, lds); }
    AMARK(SEL, "st_kv"); st_kv<T>(c, e, p, S); STAMP(c, 2); AMARK(SEL, "st_ixkey"); st_ixkey<T>(c, e, S);
    if constexpr (SEL) { AMARK(SEL, "st_ixq"); st_ixq<T>(c, e, *ix, S, lds); } else { AMARK(SEL, "prefetch_uv"); prefetch_uv<T>(c, p); } }     // idle until st_attn
  if constexpr (SEL) { AMARK(SEL, "st_ixtop"); st_ixtop<T>(c, e, S, lds); if (!q_side) { AMARK(SEL, "prefetch_uv"); prefetch_uv<T>(c, p); } }
  if (q_side || SEL) { AMARK(SEL, "attention_keys"); attention_keys<T>(c, e, lds); }      // on the q_b side: cold loads in front of st_qb's wait would delay everybody
  AMARK(SEL, "st_attn"); st_attn<T>(c, e, p, S, lds); STAMP(c, 5); AMARK(SEL, "st_uv"); st_uv<T>(c, p, S, lds); STAMP(c, 6); AMARK(SEL, "st_o"); st_o<T>(c, p, S, lds); STAMP(c, 7);
}
// One attention half slot. seam(ask) produces the slot's input and calls ask() at the moment the weight loads may be issued.
// The two paths have their own copy of prefetch + seam: MEASURED, with one shared copy the allocator keeps all prefetched weights (152 registers a
// lane) in scratch memory for BOTH paths and an ordinary slot takes 37 us instead of 28.
template <int T> DEV void attention(const Ctx& c, const AttnEnv& e, AttnPre& p, uint32_t* lds) { attention_path<T, false>(c, e, p, lds); }   // old interface, <= 2048 tokens
template <int T, class Seam> DEV void attention_slot(const Ctx& c, const AttnEnv& e, uint32_t* lds, Seam&& seam) {
#ifndef NO_SEL
  if (ix_select(e, T) && !e.share_back && full_slot(c.slot)) { AttnPre p; IxPre ix; AMARK(true, "pre"); seam([&]() __attribute__((device, always_inline)) { attention_prefetch<T>(c, e, p); index_prefetch<T>(c, ix); }); attention_path<T, true>(c, e, p, lds, &ix); return; }
#endif
  AttnPre p; AMARK(false, "pre"); seam([&]() __attribute__((device, always_inline)) { attention_prefetch<T>(c, e, p); }); attention_path<T, false>(c, e, p, lds);
}
