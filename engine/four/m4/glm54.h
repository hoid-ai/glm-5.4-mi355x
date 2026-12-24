// glm54.h : shared contract for the one-launch-per-step GLM-5.4 decode engine (gfx950, HIP C++).
// The tagged-pair mailbox idea and the native MX MFMA use follow
// ROCm/ATOM and vLLM's deepseek_v41/amd/mono (MIT / Apache-2.0); code here is written for this engine.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

// ---------------------------------------------------------------- grid: 256 workgroups (one per CU) x 512 threads
constexpr int CTAS = 256, THREADS = 512, WAVES = 8, RANKS = 8;
// ---------------------------------------------------------------- model
constexpr int HID = 6144, QL = 2048, KVL = 512, KPE = 64, KV_DIM = 576;
constexpr int HEADS = 64, LH = HEADS / RANKS, QNOPE = 192, QPE = 64, QK = 256, VH = 256;
constexpr int MOE_I = 2048, MOE_IL = MOE_I / RANKS, DENSE_I = 12288, DENSE_IL = DENSE_I / RANKS;
constexpr int EXPERTS = 256, TOPE = 8, IDX_H = 32, IDX_D = 128, DSA_K = 2048, SWA_W = 128;
constexpr int STORED = 78, SLOTS = 106, VOCAB = 154880;
#ifndef MAX_ROWS
#define MAX_ROWS 7
#endif
// Several users in one step: rows 0 .. T - 1 belong to USERS users, T / USERS consecutive rows each. Every user has an own section of the KV arrays.
#ifndef USERS
#define USERS 1
#endif
constexpr int NU = USERS;
constexpr int MAX_T = MAX_ROWS;              // decode rows in the tuned build; the prefill build may use more
// slot -> stored layer: 0..25 prelude, 26..53 cycle 0, 54..81 cycle 1 (stored 26..53), 82..105 coda (stored 54..77)
__host__ __device__ constexpr int stored_layer(int s) { return s < 54 ? s : s - 28; }
__host__ __device__ constexpr bool is_cycle1(int s) { return s >= 54 && s < 82; }
__host__ __device__ constexpr bool is_region_entry(int s) { return s == 26 || s == 54 || s == 82; }

// ---------------------------------------------------------------- MXFP8 weight: row-major E4M3 [N][K] + UE8M0 [N][K/32]
struct MxW { const uint8_t* w; const uint8_t* s; };

struct LayerW {                       // one stored layer on one rank (TP8)
  MxW q_a, kv_a;                      // [2048][6144], [576][6144]            replicated
  MxW q_b;                            // [LH*256][2048]                       this rank's heads
  const __bf16 *w_uk, *w_uv;          // [LH][512][192], [LH][256][512]       from kv_b_proj, exact in bf16
  MxW o;                              // [6144][LH*256]                       this rank's input columns
  const float *n_in, *n_post, *n_q, *n_kv;   // RMSNorm weights: 6144, 6144, 2048, 512 (f32 copies of the bf16)
  MxW gate_up[EXPERTS + 1];           // per expert [2*MOE_IL][6144]: rows 0..255 gate, 256..511 up; [256] = shared
  MxW down[EXPERTS + 1];              // [6144][MOE_IL]
  const __bf16* router; const float* rbias;  // [256][6144], [256]
  MxW d_gate_up, d_down;              // dense layers 0..2: [2*DENSE_IL][6144], [6144][DENSE_IL]
  // indexer (stored layers with has_index)
  MxW ix_wk, ix_wq; const __bf16* ix_wp; const float *ix_kn_w, *ix_kn_b;
  int has_index, is_dense;
};

// ---------------------------------------------------------------- tagged pairs: (value, tag) in ONE aligned 8-byte store
// A value never needs a separate flag. tag = step * 256 + slot + 1, never 0, unique for 16 M steps.
typedef uint64_t pair_t;
// VRAM pointers that come out of structs are generic to the compiler, which then emits FLAT loads (they also occupy the LDS path).
// glb(p) says 'this is GPU memory', giving global_load / global_store.
#ifndef FLAT_PTRS
#define GLB __attribute__((address_space(1)))
#else
#define GLB
#endif
template <class X> __device__ __forceinline__ GLB X* glb(X* p) { return (GLB X*)p; }
#ifndef POLL_SLEEP
#define POLL_SLEEP 1                    // x 64 clocks between two tries
#endif
__device__ inline pair_t mk(uint32_t v, uint32_t tag) { return (pair_t(tag) << 32) | v; }
__device__ inline void put_dev(pair_t* p, uint32_t v, uint32_t tag) {
  __scoped_atomic_store_n(glb(p), mk(v, tag), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); }
__device__ inline void put_sys(pair_t* p, uint32_t v, uint32_t tag) {
  __scoped_atomic_store_n(glb(p), mk(v, tag), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM); }
__device__ inline uint32_t get_dev(const pair_t* p, uint32_t tag) {
  pair_t x; while (uint32_t((x = __scoped_atomic_load_n(glb(p), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) >> 32) != tag) __builtin_amdgcn_s_sleep(POLL_SLEEP);
  return uint32_t(x); }
__device__ inline uint32_t get_sys(const pair_t* p, uint32_t tag) {
  pair_t x; while (uint32_t((x = __scoped_atomic_load_n(glb(p), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)) >> 32) != tag) __builtin_amdgcn_s_sleep(POLL_SLEEP);
  return uint32_t(x); }

// ---------------------------------------------------------------- hand-over regions (this GPU, VRAM), one copy per slot parity.
// RULE: a region of parity p is written in slot s and read in slot s only. Every reader's result must be needed by slot s+1's
// output, so nobody can still be reading when slot s+2 overwrites it.
struct HalfScratch {                  // [0] = before attention, [1] = before the MLP
  pair_t x8[MAX_T][HID / 4];          // normed input, 4 E4M3 bytes per pair   (MXFP8, one scale per 32 columns)
  pair_t x8s[MAX_T][HID / 32];        // one UE8M0 code per pair (a 32-column slice can publish alone)
  pair_t xbf[MAX_T][HID / 2];         // the same normed input before quantising, bf16 pairs (router, indexer)
};
// ---------------------------------------------------------------- all-reduce mailbox, one per rank, uncached, peer-mapped
struct PeerBox { pair_t part[2 /*parity*/][2 /*0 attention, 1 mlp*/][RANKS /*src*/][MAX_T][HID / 2]; }; // bf16 pairs

struct Ctx {                          // built once per workgroup and thread; slot/tag move on
  int cta, tid, lane, wave, rank, T, slot; uint32_t tag;
  const LayerW* L; HalfScratch* hs;   // hs[2 * parity + half]
  PeerBox* const* peer;               // peer[r], mapped here
  PeerBox* px[RANKS];                 // the same pointers by value: call load_peers(c) once at kernel start (needs Ctx c{})
  uint64_t* tl;                       // time stamps of this workgroup (profiling builds only, -DTIMELINE)
};
// Output hook of both halves: columns (2*i, 2*i+1) of token t of this rank's partial sum -> every rank.
__device__ inline void load_peers(Ctx& c) {
  #pragma unroll
  for (int r = 0; r < RANKS; r++) c.px[r] = c.peer[r]; }
__device__ inline void push_partial(const Ctx& c, int half, int t, int i, uint32_t bf16_pair) {
  PeerBox* p[RANKS]; const bool v = c.px[0] != nullptr;   // all pointers first: chasing peer[r] inside the push loop costs a round trip per rank
  #pragma unroll
  for (int r = 0; r < RANKS; r++) p[r] = v ? c.px[r] : c.peer[r];
  #pragma unroll
  for (int r = 0; r < RANKS; r++) put_sys(&p[r]->part[c.slot & 1][half][c.rank][t][i], bf16_pair, c.tag); }

// ---------------------------------------------------------------- stages. Every workgroup calls every stage, in this order,
// for every slot; a stage gives workgroup `cta` its tasks and returns. Never wait for a LATER stage.
//   seam(half 0, slot)  : sum 8 partials of the previous mlp in rank order (f32 -> bf16), residual add, region gate,
//                              RMSNorm(n_in), MXFP8 -> hs[0]
//   attention(slot)     : hs[0] -> push_partial(half 0)
//   seam(half 1, slot)  : same with n_post, no region gate -> hs[1]
//   mlp(slot)           : hs[1] -> push_partial(half 1)
// then head + argmax + accept + MTP rounds (open).
