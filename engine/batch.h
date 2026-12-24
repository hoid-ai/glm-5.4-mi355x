// engine/batch.h: what one CALL of the batch engine is, and the shape of every buffer between two stages.

//
// THE CALL. N rows (16 .. 16384), any mix: prompt pieces of several users, rows of writers. Ordinary launches, one stream a GPU.
// OWNERS. Row i of the call belongs to GPU i / S, S = own rows a GPU = round_up(N, 8 * 16) / 8 (a multiple of 16; the tail is padding, row.pos = -1).
//   The HOST decides which token becomes which row: it deals the tokens to the GPUs in blocks of 16 neighbours, so that every GPU gets
//   early and late positions. Kernels never assume that row i + 1 is the next token.
//   Only the owner computes q_a, kv_a, index, all 64 heads, o, residual, loop gates, norms, router. Experts are split over the 8 GPUs as in m12.
// Prompt and decode rows share a layout. The scheduling path may differ.
// CANON. Version 1 follows m12's READER (prefill.h) wherever its adding order differs from m12's decode kernel (seam norm, beta), for
//   all rows, writers too: one arithmetic for a row, whatever else is in the call. Check: tokens + logit distance against decode, bits against the reader.
// BITS. Same rounding points as m12. o_proj = 8 parts of 2,048 columns, each rounded to bf16, added in rank order in f32. Sums over a token's
//   experts: up to 64 rows m12's decode order (experts ascending, f32), more rows m12's exact fixed-point sum.
// WEIGHTS. const LayerW& L (glm54.h) with OTHER SHAPES than m12: q_b [64 * 256][2048], o [8][6144][2048] (part, row, column), w_uk [64][512][192],
//   w_uv [64][256][512], every GPU the same; MlpW (mlp.h) = this GPU's 1/8 of every expert, as in m12.
#pragma once
#include "glm54.h"                                        // m12's constants, MxW, LayerW
constexpr int E2_MAXN = 16384, E2_MAXS = E2_MAXN / RANKS; // rows a call, own rows a GPU
constexpr int E2_GROUPS = 22;                             // slots that select (index key banks); the others use the list of the last one

// ---------------------------------------------------------------- the call, one copy on every GPU, written by the host before the first launch
struct Row2 {                                             // 16 bytes
  int32_t pos;                                            // position in the user's text; -1 = padding: compute nothing, publish zeros
  int32_t base;                                           // the user's rows in every KV bank and index bank start here: physical row = base + position
  uint32_t token;                                         // input token (first slot)
  uint32_t next;                                          // following token if known (draft layer), else ~0u
};
struct Call2 {
  int N, S, rank;                                         // rows with padding, own rows a GPU, this GPU
  int maxpos;                                             // largest position in the call: maxpos < 2048 -> no selection in any slot
  uint32_t tag;                                           // counts up by 256 a call
  const Row2* row;                                        // [N]; own rows are row + rank * S
  const int32_t *own_pos, *own_base;                      // [S] pos and base of own rows alone (rope, lists, attention); padding: pos -1, base 0
};
// KV: m12's own memory and format: bank b, physical row p: kv + (size_t(b) * kv_len + p) * 576, bf16 [512 latent normed][64 rope key]; 107 banks.
// Index keys: ixk + (size_t(g) * kv_len + p) * 128, bf16; 22 groups. A user = one contiguous section, so m12 / mu can take it over at any step;
// the host moves a section when it has to grow. EVERY GPU holds all rows. size_t in all address sums: 107 x 262,144 x 576 does not fit in 32 bits.

// ---------------------------------------------------------------- buffers of one GPU. own = [S] rows of this GPU, all = [N] rows of the call
struct Buf2 {
  // own rows, layer boundary (large and small row variants)
  __bf16 *res, *x0;                                       // [S][6144] residual, start of the loop pass
  float* beta;                                            // [S] loop gate
  __bf16* xbf;                                            // [S][6144] normed input, unquantised: router, index head weights
  uint8_t *x8, *x8s;                                      // [S][6144], [S][192] the same, MXFP8: input of q_a / kv_a / wk (attention half, stays local)
  // attention, own rows, all 64 heads
  __bf16* qkv;                                            // [S][2624] raw q_a (2048) then kv_a (512 + 64)
  __bf16* ixr;                                            // [S][128] raw wk output, selecting slots
  uint8_t *q8, *q8s;                                      // [S][2048], [S][64] normed q latent
  __bf16* q;                                              // [S][64][256] q_b output
  __bf16* qf;                                             // [S][64][576] query in latent space (512) + rotated 64
  __bf16 *iq; float* iw;                                  // [S][32][128], [S][32] index queries, head weights
  float* score; int score_stride;                         // [S][score_stride] scores of the user's rows 0 .. pos
  int32_t* list[E2_GROUPS];                               // [S][2048] positions (NOT physical), ascending; n = min(pos + 1, 2048) valid, rest unused
  __bf16* lat;                                            // [S][64][512]
  uint8_t *o8, *o8s;                                      // [S][16384], [S][512]
  __bf16* opart;                                          // [8][S][6144]: part p = columns 2048 p .., rounded to bf16
  // exchange (uncached, peer-mapped)
  __bf16* kvin;                                           // [N][576] new KV rows of all owners (each GPU stores them into its own bank before attention)
  __bf16* ikin;                                           // [N][128] new index keys, selecting slots only
  float* router_lg;                                       // [S][256] router scratch
  uint8_t *a8, *a8s;                                      // [N][6144], [N][192] experts' input of ALL rows
  uint32_t* ids; float* gam;                              // [N][8], [N][8] experts (ascending) and weights of ALL rows, 0 for padding
  __bf16* back;                                           // [8][S][6144]: part r = GPU r's experts' partial for my own rows
  // experts, all rows
  uint8_t *mid, *mids;                                    // [picks][256], [picks][8]; pick = running number, tokens of one expert next to each other
  __bf16* part;                                           // [N][6144] my partial of all rows, or written straight into back of the owners
};
// ---------------------------------------------------------------- one slot, in order. (w) = waits for the other GPUs
//  1 seam_a    (back or embedding, res)            -> res, x8, x8s, xbf    residual, loop gates at slots 26 / 54 / 82, norm n_in
//  2 qkva      (x8)                                -> qkv [, wk -> ikin of all]
//  3 qkv_norm  (qkv)                               -> q8, q8s; kvin of ALL GPUs
//  4 kv_store  (w: kvin, ikin of all owners)       -> KV bank, index bank
//  5 q_b + uk  (q8)                                -> q, qf   [selecting slots: iq, iw]
//  6 score, top (iq, iw, index bank)               -> list[g]              selecting slots, only if maxpos >= 2048; shorter rows: list = 0 .. pos
//  7 attention (qf, list, KV bank [, own last 128])-> lat
//  8 uv, o     (lat)                               -> o8, opart
//  9 seam_m    (opart, res)                        -> res, xbf, x8 -> a8, a8s of ALL GPUs   norm n_post
// 10 router    (xbf)                               -> ids, gam of ALL GPUs   (dense layers 0-2: none)
// 11 groups    (w: ids, gam, a8)                   -> tokens by expert
// 12 gate/up, 13 down                              -> back of the owner
// (w: back) -> next slot
// After slot 105: final norm on own rows; head only for rows that need a token; draft layer: KV rows for prompt rows, 3 rounds for writers.
//

//   12 (large), (up to 64 rows) | 13 | waits: wire::barrier(wire, call, slot, phase, stream), phase 0 before 4, 1 before 11, 2 before the
//   next slot | link test | host, loader, driver, slot test, server | head kernel
// CALLING STYLE: namespace ops { void stage(const Call2& c, const Buf2& b, <weights>, <slot facts>, hipStream_t st); } , device already current,
//   only launches inside: no wait, no allocation, no copy. Weights packed on the GPU once by ops::pack(...).
