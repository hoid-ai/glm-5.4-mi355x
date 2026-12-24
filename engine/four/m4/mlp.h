// mlp.h : the MLP half of a GLM-5.4 layer (router + 8 routed experts + shared expert, or the dense MLP), gfx950.
// Called by every workgroup for every slot, between seam(half 1) and the next slot's seam(half 0).
// In : hs[2*parity+1] (x8, x8s, xbf).  Out: push_partial(half 1) of this rank's f32 sum rounded to bf16.
//
// Task plan (g = 32-column group of the 256 local intermediate columns, q = quarter of K = 6144):
//   router : 128 tasks (16 experts x 768 columns), workgroups 0..127
//   shared : 32 tasks (g, q), workgroups 128..159, at the same time as the router
//   route  : one task a token, workgroups 160..163
//   ug     : 32 tasks (g, q) an expert, so 8 experts are exactly one round of the 256 workgroups. The four q of one (g, expert)
//            are b, b+8, b+16, b+24: the same XCD if the dispatcher deals workgroups to XCDs round robin.
//            q = 0 sums the four partials, applies silu(gate) * up in f32, quantises to MXFP8 and publishes.
//   down   : every workgroup, 24 of the 6144 output rows, all experts of the step.
// Dense layers (local width 1536) run as 6 pseudo experts of width 256 with route weight 1 and no router.
#pragma once
#ifndef UGW_SAME
#define UGW_SAME 1                            // gate / up adds its four quarters of K in the same order whatever the number of experts: a row has the same bits alone and among others
#endif
#ifndef MLP_MARK
#define MLP_MARK(k)                           // test builds record a timestamp per workgroup here
#endif
#include "ops.h"
#include "mlp_router.h"

constexpr int UGM = MAX_T * TOPE;                       // most routed experts in one step (MAX_T * TOPE)
constexpr int SL = UGM + 1;                   // plus the shared one (kept last)
constexpr size_t UGW_B = 32 * 98304, UGS_B = 32 * 4096, DNW_B = 256 * 6144, DNS_B = 256 * 192;   // bytes an expert

struct MlpW {                                 // packed by m12/pack_mlp.h; expert e at base + e * stride, [256] = shared
  const uint8_t *ug_w, *ug_s, *dn_w, *dn_s;
  const __bf16* router; const float* rbias;   // router row-major [256][6144], as in the checkpoint
  int dense;
  const float* fx=nullptr;
  int lanes=0;                                  // 1: experts 0..5 are the dense MLP's column blocks
};

constexpr int NPICK = TOPE + 1;
struct MlpScratch {                           // one per slot parity
  RouterBox rb;                               // router logits, f32
  pair_t ugp[SL][8][3][64][MAX_T];            // q = 1..3 partials, f32
  pair_t mid[MAX_T][NPICK][64], midc[MAX_T][NPICK][8];   // token, its k-th pick (8 = shared): 256 E4M3 bytes, 8 UE8M0 codes
};

struct MlpLds {
  union {
    struct {
  uint32_t xw[MAX_T][HID / 4 + 4];            // x, E4M3 words (padded: tokens on different banks)
  uint8_t xs[MAX_T][HID / 32 + 8];
  alignas(16) float red[WAVES][64][4];                    // MFMA outputs of one task
#if UGW_SAME
  alignas(16) float redq[3][WAVES][64][4];                // quarters 1..3 of K when one workgroup takes more than one (mlp_ug_wide.h)
#endif
    };
    alignas(16) uint32_t router_x[MAX_T][HID/2];
  };
  float gamma[MAX_T][8], st[MAX_T];
  float lead[2][64][MAX_T], act[2][32][MAX_T];   // q = 0: summed gate / up and silu(gate) * up, per round
  RouterLds R;
  int uid[SL]; float uw[SL][MAX_T];           // experts of the step, route weight per token (0 = not picked)
  int uk[SL][MAX_T];                          // pick number of the expert for the token
  alignas(16) uint32_t mw[MAX_T * NPICK + 1][64];   // block token * NPICK + pick; the last block is zeros (code 127): lanes without a pick read it
  uint32_t mc[MAX_T * NPICK + 1][8];
  alignas(16) float ds[MAX_T * NPICK + 1][24];      // and write their result to the last one, which nobody reads
};

__device__ inline v4f mfma_mx(v4i alo, v4i ahi, v4i blo, v4i bhi, v4f c, uint32_t sa, uint32_t sb) {
  v8i a = {alo.x, alo.y, alo.z, alo.w, ahi.x, ahi.y, ahi.z, ahi.w}, b = {blo.x, blo.y, blo.z, blo.w, bhi.x, bhi.y, bhi.z, bhi.w};
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c, 0, 0, 0, sa, 0, sb); }
#ifndef MLP_SILU_BF
#define MLP_SILU_BF 0                         // 1: also round silu(gate) itself (vLLM DeepSeek mono kernel); 0: TokenSpeed GLM-5.4
#endif
// Rounding points as in the launch engines on AMD (READ in vLLM mono/stages/moe.py and TokenSpeed glm_loop/routed_up.py): gate and up
// become bf16 before the activation, and silu(gate) * up becomes bf16 before it is quantised for down.
DEV float swiglu(float g, float u) { g = bf_round(g); u = bf_round(u); float a = g / (1.0f + __expf(-g)); if (MLP_SILU_BF) a = bf_round(a); return bf_round(a * u); }
DEV void lbar() { __syncthreads(); }
// Batched poll: all N loads are issued back to back, then all tags are checked; one round trip instead of N. nullptr = not needed (0).
template <int N> __device__ inline void poll_dev(const pair_t* const (&p)[N], uint32_t (&v)[N], uint32_t tag) {
  for (;;) {
    pair_t x[N]; bool ok = true;
#pragma unroll
    for (int i = 0; i < N; i++) x[i] = p[i] ? __scoped_atomic_load_n(glb(p[i]), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) : mk(0, tag);
    for (int i = 0; i < N; i++) { ok &= uint32_t(x[i] >> 32) == tag; v[i] = uint32_t(x[i]); }
    if (ok) return;
    __builtin_amdgcn_s_sleep(1);
  }
}

// ---------------------------------------------------------------- x (MXFP8) into LDS
template <int TT> DEV void mlp_load_x(const Ctx& c0, MlpLds& L) {
  const Ctx c = renew(c0);
  const HalfScratch& h = c.hs[2 * (c.slot & 1) + 1];
  const pair_t* p[4 * TT]; uint32_t v[4 * TT];
  for (int t = 0; t < TT; t++) {
    for (int k = 0; k < 3; k++) p[4 * t + k] = t < TT ? &h.x8[t][c.tid + k * THREADS] : nullptr;
    p[4 * t + 3] = t < TT && c.tid < HID / 32 ? &h.x8s[t][c.tid] : nullptr;
  }
  poll_dev(p, v, c.tag);
  for (int t = 0; t < TT; t++) {
    for (int k = 0; k < 3; k++) L.xw[t][c.tid + k * THREADS] = v[4 * t + k];
    if (c.tid < HID / 32) L.xs[t][c.tid] = v[4 * t + 3];
  }
  lbar();
}

// ---------------------------------------------------------------- gate / up: task (g, q) of expert e
// Partials of 64 rows (gate 0..31, up 32..63) x T. q = 1..3 publish theirs, q = 0 keeps its own in L.lead[r] for mlp_mid.
struct UgIn { v4i lo[6], hi[6]; uint64_t sc; };
DEV void ug_fetch(const Ctx& c0, const MlpW& w, UgIn& d, size_t e, int task) {
  const Ctx c = renew(c0);
  auto* wp = glb((const v4i*)(w.ug_w + e * UGW_B + size_t(task) * 98304) + c.wave * 6 * 128 + c.lane);
#pragma unroll
  for (int i = 0; i < 6; i++) { d.lo[i] = wp[i * 128]; d.hi[i] = wp[i * 128 + 64]; }
  d.sc = glb((const uint64_t*)(w.ug_s + e * UGS_B + task * 4096))[c.wave * 64 + c.lane];
}
template <int TT> DEV void mlp_ug(const Ctx& c0, const UgIn& d, MlpScratch& s, MlpLds& L, int ms, int r, int g, int q) {
  const Ctx c = renew(c0);
  const int t = c.lane % 16, j = c.lane / 16, k0 = q * 12 + (c.wave & 1) * 6;
  v4f acc = {0, 0, 0, 0};
  for (int i = 0; i < 6; i++) {
    v4i bl = {0, 0, 0, 0}, bh = {0, 0, 0, 0}; uint32_t sb = 127;
    if (t < TT) { const int k = k0 + i; bl = *(const v4i*)&L.xw[t][k * 32 + 4 * j]; bh = *(const v4i*)&L.xw[t][k * 32 + 16 + 4 * j]; sb = L.xs[t][k * 4 + j]; }
    acc = mfma_mx(d.lo[i], d.hi[i], bl, bh, acc, uint32_t(d.sc >> (8 * i)) & 255, sb);
  }
  *(v4f*)L.red[c.wave][c.lane] = acc;
  lbar();
  if (c.tid < 64 * TT) {
    const int row = c.tid / TT, col = c.tid % TT, tl = row / 16, rr = row % 16, ln = (rr / 4) * 16 + col;
    const float v = L.red[2 * tl][ln][rr % 4] + L.red[2 * tl + 1][ln][rr % 4];
    if (q == 0) L.lead[r][row][col] = v;
    else if (ms == UGM || L.uk[ms][col] >= 0) put_dev(&s.ugp[ms][g][q - 1][row][col], f2u(v), c.tag);
  }
  lbar();
}

// q = 0 workgroups: add the three other quarters of all their rounds (one poll), silu(gate) * up in f32, MXFP8, publish.
template <int TT, int R> DEV void mlp_mid(const Ctx& c0, MlpScratch& s, MlpLds& L, const int (&ms)[R], int nr, int g) {
  const Ctx c = renew(c0);
  const int row = c.tid / TT, col = c.tid % TT;
  if (row < 64) {
    const pair_t* p[3 * R]; uint32_t u[3 * R]; bool on[R];
    for (int r = 0; r < R; r++) { on[r] = r < nr && (ms[r] == UGM || L.uk[ms[r]][col] >= 0);
      for (int i = 0; i < 3; i++) p[3 * r + i] = on[r] ? &s.ugp[ms[r]][g][i][row][col] : nullptr; }
    poll_dev(p, u, c.tag);
    for (int r = 0; r < nr; r++) if (on[r]) { float v = L.lead[r][row][col]; v=(v+u2f(u[3*r]))+(u2f(u[3*r+1])+u2f(u[3*r+2])); L.lead[r][row][col] = v; }
  }
  lbar();
  if (row < 32) for (int r = 0; r < nr; r++) { L.act[r][row][col] = swiglu(L.lead[r][row][col], L.lead[r][row + 32][col]); }
  lbar();
  const int wd = c.tid % 9, tk = c.tid / 9 % TT, r = c.tid / 9 / TT;
  if (r < nr && (ms[r] == UGM || L.uk[ms[r]][tk] >= 0)) {
    float am = 0; for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(L.act[r][i][tk]));
    const uint32_t code = mx_code(am); const float rc = mx_inv(code);
    uint32_t o = code;
    if (wd < 8) { float f[4]; for (int i = 0; i < 4; i++) f[i] = clamp8(L.act[r][4 * wd + i][tk] * rc); o = fp8x4(f[0], f[1], f[2], f[3]); }
    { const int k = ms[r] == UGM ? TOPE : L.uk[ms[r]][tk]; put_dev(wd < 8 ? &s.mid[tk][k][g * 8 + wd] : &s.midc[tk][k][g], o, c.tag); }
  }
  lbar();
}

#include "mlp_ug_wide.h"
// ---------------------------------------------------------------- down: rows 24 b .. + 24, all n experts of the table (shared last)
// unit = (expert slot, half): half 0 = 16 rows, half 1 = 8 rows; wave v takes units v, v + 8, ... A rolling window of DWIN units is
// in flight: unit i + DWIN is loaded right before unit i is multiplied. No branches around loads: a unit past the end reads a valid
// address and is not stored; lanes past row 8 of a half 1 re-read rows 0..7 and their output rows are not stored.
#ifndef DWIN_
#define DWIN_ 2
#endif
constexpr int DWIN = DWIN_;
template <int TT> struct DownW { static constexpr int N = (2 * (TT * TOPE + 1) + WAVES - 1) / WAVES; v4i a[N][4]; uint64_t sc[N]; };
template <int TT> DEV void down_unit(const Ctx& c, const MlpW& w, const MlpLds& L, DownW<TT>& d, int i, int n) {
  const int r = c.lane % 16, j = c.lane / 16; int un = c.wave + i * WAVES; un = un < 2 * n ? un : un & 1;
  const int half = un & 1, r2 = half ? r & 7 : r; const size_t e = L.uid[un / 2];
  auto* p = glb((const v4i*)(w.dn_w + e * DNW_B + c.cta * 6144) + (half ? 256 + (j * 8 + r2) * 4 : c.lane * 4));
#pragma unroll
  for(int k=0;k<4;k++){
    int row=c.cta*24+half*16+r2;
    const auto* base=glb((const v4i*)(w.dn_w+e*DNW_B));
    d.a[i][k]=w.lanes?base[(row/16)*256+k*64+j*16+row%16]:p[k];
  }
  d.sc[i] = *glb((const uint64_t*)(w.dn_s + e * DNS_B + c.cta * 192 + (half * 16 + r2) * 8));
}
template <int TT> DEV void down_load(const Ctx& c0, const MlpW& w, const MlpLds& L, DownW<TT>& d, int n) {
  const Ctx c = renew(c0);
#pragma unroll
  for (int i = 0; i < DWIN; i++) if (i < DownW<TT>::N) down_unit<TT>(c, w, L, d, i, n);
}
template <int TT> DEV void down_mids(const Ctx& c0, MlpScratch& s, MlpLds& L, bool dense) {   // every pick's 256 bytes and 8 codes into LDS
  const Ctx c = renew(c0);
  constexpr int NW = TT * NPICK * 64, NC = TT * NPICK * 8, B = (NW + THREADS - 1) / THREADS;
  constexpr int C=(NC+THREADS-1)/THREADS;  // T8 has 576 codes for 512 lanes
  const pair_t* p[B + C]; uint32_t v[B + C];
#pragma unroll
  for (int k = 0; k < B; k++) { const int i = c.tid + k * THREADS; p[k] = i < NW && !(dense && i / 64 % NPICK >= 6) ? &s.mid[0][0][0] + i : nullptr; }
#pragma unroll
  for(int k=0;k<C;k++){
    const int i=c.tid+k*THREADS;
    p[B+k]=i<NC && !(dense && i/8%NPICK>=6) ? &s.midc[0][0][0]+i : nullptr;
  }
  poll_dev(p, v, c.tag);
#pragma unroll
  for (int k = 0; k < B; k++) { const int i = c.tid + k * THREADS; if (i < NW) (&L.mw[0][0])[i] = v[k]; }
#pragma unroll
  for(int k=0;k<C;k++){
    const int i=c.tid+k*THREADS;
    if(i<NC)(&L.mc[0][0])[i]=v[B+k];
  }
  if (c.tid < 64) L.mw[MAX_T * NPICK][c.tid] = 0;
  if (c.tid < 8) L.mc[MAX_T * NPICK][c.tid] = 127;
  lbar();
  if(c.tid<8*TT){
    int t=c.tid/8,k=c.tid%8,ex=-1000;
#pragma unroll
    for(int i=0;i<2;i++){
      int pick=k+8*i;
      if(pick<(dense?6:9)){
        int power;
        (void)frexpf(dense||pick==8?1.f:L.gamma[t][pick],&power);
#pragma unroll
        for(int j=0;j<8;j++)ex=max(ex,int(L.mc[t*9+pick][j])-127+power);
      }
    }
#pragma unroll
    for(int i=4;i;i/=2)ex=max(ex,__shfl_xor(ex,i,8));
    if(!k)L.st[t]=ldexpf(1.f,-ex);
  }
  lbar();
}
// Where each unit's token column comes from and goes to; worked out while the intermediates are still on their way.
template <int TT> struct DownP { static constexpr int N = DownW<TT>::N; int in[N], out[N]; float rw[N]; };
template <int TT> DEV void down_prep(const Ctx& c0, const MlpLds& L, DownP<TT>& q, int n) {
  const Ctx c = renew(c0); const int r16 = c.lane % 16, j = c.lane / 16, t = r16 < TT ? r16 : 0; constexpr int Z = MAX_T * NPICK;
  int k[DownP<TT>::N]; float w[DownP<TT>::N];
#pragma unroll
  for (int i = 0; i < DownP<TT>::N; i++) { int un = c.wave + i * WAVES; un = un < 2 * n ? un : un & 1; k[i] = L.uk[un / 2][t]; w[i] = L.uw[un / 2][t]; }
#pragma unroll
  for (int i = 0; i < DownP<TT>::N; i++) { const int un = c.wave + i * WAVES, half = un & 1; const bool on = un < 2 * n && r16 < TT && k[i] >= 0;
    q.in[i] = on ? t * NPICK + k[i] : Z; q.out[i] = (on && !(half && j >= 2) ? q.in[i] : Z) * 24 + half * 16 + j * 4; q.rw[i] = w[i]; }
}
template <int TT> DEV void down_run(const Ctx& c0, const MlpW& w, MlpLds& L, DownW<TT>& d, const DownP<TT>& q, int n) {
  const Ctx c = renew(c0); const int j = c.lane / 16;
#pragma unroll
  for (int i = 0; i < DownW<TT>::N; i++) {
    if (i + DWIN < DownW<TT>::N) down_unit<TT>(c, w, L, d, i + DWIN, n);
    if (c.wave + i * WAVES >= 2 * n) continue;
    const v4i* b = (const v4i*)&L.mw[q.in[i]][4 * j]; const uint32_t* m = &L.mc[q.in[i]][j];
    const v4i b0 = b[0], b1 = b[4], b2 = b[8], b3 = b[12]; const uint32_t m0 = m[0], m1 = m[4];
    v4f acc = {0, 0, 0, 0};
    acc = mfma_mx(d.a[i][0], d.a[i][1], b0, b1, acc, uint32_t(d.sc[i] >> (8 * j)) & 255, m0);
    acc = mfma_mx(d.a[i][2], d.a[i][3], b2, b3, acc, uint32_t(d.sc[i] >> (8 * j + 32)) & 255, m1);
    if(q.in[i]<MAX_T*NPICK && !((c.wave&1)&&j>=2))
      *(v4f*)(&L.ds[q.in[i]][(c.wave&1)*16+j*4])=acc*(q.rw[i]*L.st[c.lane&15]);
  }
}
template <int TT> DEV void down_push(const Ctx& c0, MlpLds& L, bool dense,const float* fx) {               // a token's picks summed in ascending expert id, shared last
  const Ctx c = renew(c0);
  if (c.tid < 12 * TT) {
    #ifndef DOWN_SEQ
#define DOWN_SEQ 1                            // neighbouring threads store neighbouring words, so that a wave's stores to another GPU leave as whole lines
#endif
    const int i = DOWN_SEQ ? c.tid % 12 : c.tid / TT, t = DOWN_SEQ ? c.tid / 12 : c.tid % TT; int v0=0,v1=0; float fa=glb(fx)[c.cta*24+2*i],fb=glb(fx)[c.cta*24+2*i+1];
    float a[NPICK], b[NPICK];
#pragma unroll
    for (int k = 0; k < NPICK; k++) { a[k] = L.ds[t * NPICK + k][2 * i]; b[k] = L.ds[t * NPICK + k][2 * i + 1]; }     // all reads leave together
#pragma unroll
    for (int k = 0; k < NPICK; k++) if (k < 6 || !dense) { v0+=int(rintf(a[k]*fa));v1+=int(rintf(b[k]*fb)); }
    push_partial(c, 1, t, c.cta * 12 + i, bf_pair(float(v0)*((1.f/L.st[t])/fa),float(v1)*((1.f/L.st[t])/fb)));
  }
  lbar();
}

#ifndef SHARED_SU
#define SHARED_SU 7
#endif
#ifndef ROUTER_MM
#define ROUTER_MM 0
#endif
#ifndef MLP_PREDOWN
#define MLP_PREDOWN (TT == 1)                 // down weights leave before gate / up runs (registers) instead of after it
#endif
template <int TT> DEV void mlp(const Ctx& c, const MlpW& w, MlpScratch* sc2, MlpLds& L) {
  MlpScratch& s = sc2[c.slot & 1];
  const int g = c.cta % 8, q = c.cta / 8 % 4, su = c.cta / 32;
  constexpr int R = 2;                        // old path: the shared task, then at most one routed round (U <= 8)
  int ms[R] = {0, 0}, nr = 0, U;
  if (w.dense) {
    const Ctx k = renew(c); if (k.tid < 6) { L.uid[k.tid] = k.tid; for (int t = 0; t < TT; t++) { L.uw[k.tid][t] = 1; L.uk[k.tid][t] = k.tid; } }
    U = 6; mlp_load_x<TT>(c, L);
  } else {
    const bool sh = su == (TT == 1 ? 4 : SHARED_SU); UgIn d;     // 2+ rows: the workgroups that have a routed expert last, or none (fewer than 28 experts)
    if (sh) ug_fetch(c, w, d, EXPERTS, g * 4 + q);        // known from the start: in flight during router and x
    // The same sums in the same order for every row count, so that text with drafts is bit for bit the text without. mlp_router_mm is 0.6% faster at one row
    // but adds in another order: expert ties flipped, and one-row steps left the others from the first such tie on.
    m12_exact_router<TT>(c,w.router,s.rb,L.R,L.router_x);
    MLP_MARK(1);
    mlp_load_x<TT>(c, L);
    MLP_MARK(2);
    if (sh) { ms[0] = UGM; nr = 1; mlp_ug<TT>(c, d, s, L, UGM, 0, g, q); }
    MLP_MARK(3);
    U = mlp_table_local<TT>(c, w.rbias, s.rb, L.R, L);
  }
  const int n = U + (w.dense ? 0 : 1);
  MLP_MARK(4);
  DownW<TT> d;
  if (MLP_PREDOWN) down_load<TT>(c, w, L, d, n);
  if (TT == 1 || U <= 8) { if (su < U) { UgIn u; ug_fetch(c, w, u, L.uid[su], g * 4 + q); mlp_ug<TT>(c, u, s, L, su, nr, g, q); ms[nr++] = su; } }
  else mlp_ug_wide<TT>(c, w, s, L, U);
  if (!(MLP_PREDOWN)) down_load<TT>(c, w, L, d, n);
  if (q == 0 && nr) mlp_mid<TT>(c, s, L, ms, nr, g);
  MLP_MARK(5);
  DownP<TT> dp; down_prep<TT>(c, L, dp, n);
  down_mids<TT>(c, s, L, w.dense);
  MLP_MARK(6);
  down_run<TT>(c, w, L, d, dp, n);
  lbar();
  down_push<TT>(c, L, w.dense,w.fx);
  MLP_MARK(7);
}

static __global__ __launch_bounds__(512) void m12_bounds_k(float* z, MlpW host){
  __shared__ float stripe[32][16];
  int t=threadIdx.x, h=blockIdx.x*16+t%16;
  float maxv=0;
  MlpW w=host;
#pragma unroll
  for(int i=0;i<9;i++) {
    int e=t/16+32*i;
    if(e<(w.dense?6:257)){
      uint64_t code=glb((const uint64_t*)w.dn_s)[e*HID+h];
      float v=0;
#pragma unroll
      for(int g=0;g<8;g++) v+=u2f((uint32_t(code>>(g*8))&255)<<23);
      maxv=fmaxf(maxv,v);
    }
  }
  stripe[t/16][t%16]=maxv;
  __syncthreads();
  if(t<16) {
    float m=0;
#pragma unroll
    for(int i=0;i<32;i++)m=fmaxf(m,stripe[i][t]);
    int ex; (void)frexpf(m,&ex);
    z[h]=m>0?ldexpf(1.0f,4-ex):1.0f;
  }
}
inline void prepare_m12_fx(MlpW& w,float* dst,hipStream_t st){
  m12_bounds_k<<<384,512,0,st>>>(dst,w);
  w.fx=dst;
}
