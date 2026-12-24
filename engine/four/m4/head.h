// head.h: final norm -> LM head -> argmax over 8 ranks -> accept -> MTP draft rounds, inside the persistent launch.
// Greedy decoding: logits rounded to bf16, ties go to the lowest token id, greedy accept, the draft gets the
// already normed hidden state, enorm/hnorm then eh_proj, layer 78, shared_head.norm, same lm_head. The one-word (value key, column)
// argmax message is the idea of vLLM's ArgmaxGather (Apache-2.0); this code is new.
//
// Pseudo slots after the 106 real ones, D drafts, T = D + 1 rows (all stages of a slot in this order):
//   106                : seam(half 0, weights n_in = model.norm)  head_verify  mtp_eh(round 0)          [T rows]
//   107 + 2 m          : layer 78: seam(half 0, FRESH residual) attention seam(half 1) mlp              [T rows if m == 0, else 1]
//   108 + 2 m          : seam(half 0, n_in = shared_head.norm)  head_draft(m)  mtp_eh(round m + 1) if m + 1 < D
// Rows >= accepted of round 0 are junk; their KV rows (MTP bank, position p0 + t) are overwritten before anything attends to them.
// Draft row t: token A[t], hidden row t, KV position p0 + t. Round m >= 1: token d_m, position p0 + a - 1 + m.
#pragma once
template<int N> DEV uint32_t pick(const uint32_t (&a)[N], int u){uint32_t v=a[0];
#pragma unroll
 for(int i=1;i<N;i++)if(i==u)v=a[i];return v;}
#include "ops.h"

constexpr int V_LOC = VOCAB / RANKS;                    // 19360 rows of lm_head on this rank
constexpr int H_TILES = V_LOC / 16;                     // 1210 tiles of 16 rows, one per wave
constexpr int H_WPG = 5;                                // tiles a workgroup
constexpr int H_CTAS = (H_TILES + H_WPG - 1) / H_WPG;   // 242
constexpr int EH_K = 2 * HID / RANKS;                   // 1536 input columns of eh_proj a rank: ranks 0-3 enorm(emb), 4-7 hnorm(h)
constexpr int EH_TILES = HID / 16;                      // 384
constexpr int CTA_RED = MAX_T > 5 ? 242 : 244, CTA_COMMIT = 250, CTA_HN = 248;   // workgroups without a head tile: rank reduce [t], commit, hnorm [t]
static_assert(VOCAB % RANKS == 0 && V_LOC % 16 == 0 && V_LOC < 65536 && H_CTAS <= CTA_RED);
static_assert(CTA_RED + MAX_T <= CTA_COMMIT && CTA_HN + MAX_T <= CTAS);

constexpr float EXP_CAP = 70;                           // f32 holds 154880 x e^70
struct HeadBox {                                        // this GPU, device scope
  pair_t loc[MAX_T][H_CTAS];                            // best word of a workgroup
  pair_t tok[MAX_T];                                    // tokens for mtp_eh: A[t] at slot 106, d_m at slot 108 + 2 m
  pair_t acc;                                           // accepted count | stop << 8, tag of slot 106
  pair_t hss[MAX_T];                                    // sum of squares of a hidden row
  pair_t next[MAX_T];                                   // input tokens of the next step, tag of its slot 0
  pair_t ex[H_CTAS];                                    // sum of exp(logit) of a workgroup, one draft row
  pair_t rows;                                          // adaptive: after every draft, 0 = draft on, else the rows of the next step
};
struct ArgBox { pair_t w[MAX_T][RANKS]; pair_t ex[RANKS]; pair_t ab; };              // one per rank, uncached, peer-mapped
struct HostOut { pair_t n; pair_t tok[MAX_T]; pair_t pr[3*MAX_T-1]; };   // pr (only -DDRAFT_LOG): probability of the drafts made in this step, then the next step's rows        // pinned host ring [step % ring], tag = step + 1; n written last

struct HeadEnv {
  HeadBox* box; ArgBox* const* arg;                     // arg[r] = rank r's mailbox, mapped here
  const __bf16* head;                                   // [V_LOC][6144]
  const __bf16* eh;                                     // [6144][EH_K], this rank's input columns
  const __bf16* enormed;                                // ranks 0-3: [VOCAB][EH_K], enorm(embedding) in bf16, made at load time
  const float* hnorm;                                   // [6144]
  HostOut* host; int ring;                              // rank 0 only, else null
  int eos[3]; int fixed_count;  // zero for natural verification
  const uint32_t* abort;                                // rank 0 only: pinned host word, equal to abort_id = stop this request
  uint32_t abort_id;
};
struct HeadState {                                      // private to every thread
  uint32_t x[MAX_T], a_last[NU];                        // commit workgroup only: this step's input tokens, the last accepted token
  int left[NU];                                         // commit workgroup only: tokens still to generate
  int up[NU], plen[NU], ign[NU]; const uint32_t* prompt[NU];      // every workgroup: position of the user's first row (the slot loop adds the accepted count), prompt
};
// PROMPT = forced rows. While p0 + i < plen the input is prompt[p0 + i], so row t's next token is known for t < plen - p0 - 1 and is
// accepted without looking at the logits. A step whose next inputs are all known (all_known) needs no LM head for them and no draft
// rounds >= 1: the slot loop runs 106, 107 (draft layer KV), seam of 108 (it waits for 107's partials), then the next step.

DEV uint32_t arg_word(float v, uint32_t col) {          // order-preserving key of the bf16 value, then the lower column
  uint32_t b = bf_bits(v); if (b == 0x8000u) b = 0; b = (b & 0x8000u) ? (b ^ 0xffffu) : (b ^ 0x8000u); return (b << 16) | (0xffffu - col); }
DEV uint32_t slot_tag(const Ctx& c, int ds) { return c.tag + uint32_t(ds); }

// ---- logits of N rows (rows row0 .. row0 + N - 1 of hs.xbf), 5 waves = 5 tiles of 16 vocab rows, best word per row
template <int N, bool CONF = false> DEV void head_tiles(const Ctx& c0, const HeadEnv& e, const int (&row)[N], uint32_t* lds) {
  const Ctx c = renew(c0);
  if (c.cta >= H_CTAS) return;
  const HalfScratch& H = c.hs[2 * (c.slot & 1)]; uint32_t* x = lds; uint32_t* best = lds + N * HID / 2;
  const int tile = c.cta * H_WPG + c.wave, g = c.lane >> 4, r = c.lane & 15, t = r < N ? r : N - 1; const bool on = c.wave < H_WPG && tile < H_TILES;
  // Two sets of loads: one is multiplied while the next is on its way, so that the memory never waits for the multiplications.
  // MEASURED: -0.05 ms a step (1 GPU). Asking the first two before the input is awaited costs registers and loses.
#ifndef HEAD_DEPTH
#define HEAD_DEPTH 16
#endif
  constexpr int DEPTH = HEAD_DEPTH; v4i a[2][DEPTH]; const __bf16* p = e.head + size_t(on ? tile : 0)*16*HID+c.lane*8;
  auto ask = [&](int b, int k) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < DEPTH; i++) a[b][i] = *(const v4i*)(p + (k+i)*64*8); };
  { constexpr int PER = HID / 2 / THREADS; uint32_t v[N * PER]; poll<N * PER>(v, c.tag, true, [&](int i) { return &H.xbf[row[i / PER]][c.tid + i % PER * THREADS]; });
    #pragma unroll
    for (int i = 0; i < N * PER; i++) x[c.tid + i * THREADS] = v[i]; }
  bar();
  if (c.wave < H_WPG) {
    uint32_t w = 0; float z = 0;
    if (tile < H_TILES) {
      v4f acc = {0, 0, 0, 0}; static_assert(HID / 32 % (2 * DEPTH) == 0);
      ask(0, 0); ask(1, DEPTH);
      auto mul = [&](int b, int k) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < DEPTH; i++) acc = mfma_bf(a[b][i], *(const v4i*)(x + t * (HID / 2) + (k + i) * 16 + 4 * g), acc); };
      for (int k = 0; k < HID / 32; k += 2 * DEPTH) {
        const bool more = k + 2 * DEPTH < HID / 32;
        mul(0, k); if (more) ask(0, k + 2 * DEPTH);
        mul(1, k + DEPTH); if (more) ask(1, k + 3 * DEPTH);
      }
      for (int i = 0; i < 4; i++) { uint32_t q = arg_word(acc[i], tile * 16 + 4 * g + i); w = q > w ? q : w; if (CONF) z += expf(fminf(acc[i], EXP_CAP)); }
    }
    for (int o = 16; o < 64; o <<= 1) { uint32_t q = __builtin_amdgcn_ds_bpermute((c.lane ^ o) << 2, w); w = q > w ? q : w; if (CONF) z += u2f(__builtin_amdgcn_ds_bpermute((c.lane ^ o) << 2, f2u(z))); }
    if (c.lane < N) best[c.wave * N + c.lane] = w;
    if (CONF && c.lane == 0) best[H_WPG * N + c.wave] = f2u(z);
  }
  bar();
  if (c.tid < N) { uint32_t w = 0; for (int i = 0; i < H_WPG; i++) { uint32_t q = best[i * N + c.tid]; w = q > w ? q : w; }
    put_dev(&e.box->loc[c.tid][c.cta], w, c.tag); }
  if (CONF && c.tid == N) { float z = 0; for (int i = 0; i < H_WPG; i++) z += u2f(best[H_WPG * N + i]); put_dev(&e.box->ex[c.cta], f2u(z), c.tag); }
  bar();
}
// ---- best of this rank -> every rank
template <int N, bool CONF = false> DEV void head_reduce(const Ctx& c0, const HeadEnv& e, uint32_t* lds) {
  const Ctx c = renew(c0);
  if (CONF && c.cta == CTA_RED + N) {                   // the same for the sum of exp(logit); fixed order, so every rank gets the same bits
    static_assert(!CONF || N < MAX_T);
    const float z = wave_red(c.tid < H_CTAS ? u2f(get_dev(&e.box->ex[c.tid], c.tag)) : 0.0f, 64, OpAdd());
    if (c.lane == 0) lds[c.wave] = f2u(z);
    bar();
    if (c.tid < RANKS) { float s = 0; for (int i = 0; i < WAVES; i++) s += u2f(lds[i]); put_sys(&e.arg[c.tid]->ex[c.rank], f2u(s), c.tag); }
    bar(); return; }
  const int t = c.cta - CTA_RED; if (t < 0 || t >= N) return;
  uint32_t w = c.tid < H_CTAS ? get_dev(&e.box->loc[t][c.tid], c.tag) : 0;
  #pragma unroll
  for (int o = 1; o < 64; o <<= 1) { uint32_t q = lane_xor(w, o); w = q > w ? q : w; }
  if (c.lane == 0) lds[c.wave] = w;
  bar();
  if (c.tid < RANKS) { w = 0; for (int i = 0; i < WAVES; i++) w = lds[i] > w ? lds[i] : w;
    put_sys(&e.arg[c.tid]->w[t][c.rank], w, c.tag); }
  bar();
}
// ---- the token of row t: first rank with the largest value key. Called by one workgroup; tok[] is the same in all its threads.
template <int N, bool CONF = false> DEV void head_tokens(const Ctx& c0, const HeadEnv& e, uint32_t* lds, uint32_t (&tok)[N], float* prob = nullptr) {
  const Ctx c = renew(c0);
  if (CONF && c.tid >= N * RANKS && c.tid < N * RANKS + RANKS) lds[c.tid] = get_sys(&e.arg[c.rank]->ex[c.tid - N * RANKS], c.tag);
  if (c.tid < N * RANKS) lds[c.tid] = get_sys(&e.arg[c.rank]->w[c.tid / RANKS][c.tid % RANKS], c.tag);
  bar();
  for (int t = 0; t < N; t++) { uint32_t b = lds[t * RANKS], r = 0;
    for (int i = 1; i < RANKS; i++) { uint32_t q = lds[t * RANKS + i]; if ((q >> 16) > (b >> 16)) { b = q; r = i; } }
    tok[t] = r * V_LOC + (0xffffu - (b & 0xffffu));
    if (CONF) { float s = 0; for (int i = 0; i < RANKS; i++) s += u2f(lds[N * RANKS + i]); uint32_t k = b >> 16; k = k & 0x8000u ? k ^ 0x8000u : k ^ 0xffffu; *prob = expf(fminf(u2f(k << 16), EXP_CAP)) / s; } }
  bar();
}
DEV bool is_eos(const HeadEnv& e, bool ign, uint32_t t) { return !ign && (int(t) == e.eos[0] || int(t) == e.eos[1] || int(t) == e.eos[2]); }

// ---- slot 106: verify T rows, commit. acc[u] = accepted rows of user u, in every workgroup. stop: a user is finished or the host asked, the launch ends after this step's drafts.
// The host gets one word a step: 4 bits for one user = new tokens, bit 21 + u = user u is finished, bit 28 = the launch is over, bit 29 always. Its tokens: tok[u * R ..].
template <int T> DEV void head_verify(const Ctx& c0, const HeadEnv& e, HeadState& st, uint32_t step, uint32_t* lds, bool& stop, int (&acc)[NU]) {
  const Ctx c = renew(c0); constexpr int R = T / NU; static_assert(NU * R == T && R <= 8 && NU == 1);
  // rank 0 reads the host's stop word and tells every rank, so all ranks stop at the same step. Sent before the head: no wait.
  if (c.cta == CTA_COMMIT && c.rank == 0 && c.tid < RANKS) {
    // one lane's reading for all ranks (tid < RANKS is one wave): eight separate reads could differ while the host writes
    const uint32_t ab = __builtin_amdgcn_readfirstlane(uint32_t(e.abort && __scoped_atomic_load_n(e.abort, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) == e.abort_id));
    put_sys(&e.arg[c.tid]->ab, ab, c.tag); }
  int all[T];
  #pragma unroll
  for (int t = 0; t < T; t++) all[t] = t;
  head_tiles<T>(c, e, all, lds); head_reduce<T>(c, e, lds);
  if (c.cta == CTA_COMMIT) {
    uint32_t B[T]; head_tokens<T>(c, e, lds, B);
    if(!c.tid && e.host)for(int i=0;i<T;i++)put_sys(&e.host[step%e.ring].pr[i],B[i],step+1); uint32_t aw = 0, hw = 1u << 29; bool end = get_sys(&e.arg[c.rank]->ab, c.tag) != 0;
    #pragma unroll
    for (int u = 0; u < NU; u++) { uint32_t* A = B + u * R; static_assert(NU==1 && R>1); const int p0 = st.up[u], plen = st.plen[u]; constexpr int known = 0; // Decode-only. Host enforces plen=1, p0>=1.
      int a = 1; bool go = true;
      #pragma unroll
      for (int t = 1; t < R; t++) { go = go && (t - 1 < known || get_dev(e.box->next+t, step*256+1) == A[t - 1]); a += go; }
      // Synthetic AgentX only. Keep all raw target predictions in host.pr.
      // Feed the committed proposal IDs to MTP, followed by the target bonus.
      if ((R == 4 || R == 8) && e.fixed_count) {
        a = e.fixed_count;
        #pragma unroll
        for (int i = 0; i < (R == 4 ? 2 : 3); i++) if (i+1 < a)
          A[i] = get_dev(e.box->next+i+1, step*256+1);
      }
      if (a - known > st.left[u]) a = known + st.left[u];                              // never more than max_new generated tokens
      bool fin = false;
      #pragma unroll
      for (int i = 0; i < R; i++) if (!fin && i >= known && i < a && is_eos(e, st.ign[u], A[i])) { a = i + 1; fin = true; }
      const int gen = a > known ? a - known : 0; st.left[u] -= gen; fin |= st.left[u] == 0; uint32_t la = A[0];
      #pragma unroll
      for (int i = 1; i < R; i++) la = i == a - 1 ? A[i] : la;
      st.a_last[u] = la; const int q0 = p0 + a; uint32_t nx = la; if (R == 1 && q0 < plen) nx = st.prompt[u][q0];
      if (c.tid == 0) {
        #pragma unroll
        for (int t = 0; t < R; t++) { put_dev(&e.box->tok[u * R + t], A[t], c.tag); if (e.host && t >= known && t < a) put_sys(&(e.host + step % uint32_t(e.ring))->tok[u * R + t - known], A[t], step + 1); }
        if (R == 1) put_dev(&e.box->next[u], nx, slot_tag(c, 256 - SLOTS)); }

      aw |= uint32_t(a) << 3 * u; hw |= uint32_t(gen) << 3 * u | uint32_t(fin) << (21 + u); end |= fin; }
    if (end) { aw |= 1u << 28; hw |= 1u << 28; }
    if (c.tid == 0) { put_dev(&e.box->acc, aw, c.tag); if (e.host) put_sys(&(e.host + step % uint32_t(e.ring))->n, hw, step + 1); }
    bar();
  }
  const uint32_t v = get_dev(&e.box->acc, c.tag); stop = (v >> 28) & 1;
  #pragma unroll
  for (int u = 0; u < NU; u++) acc[u] = int(v >> 3 * u & 15u);
}
// ---- slot 108 + 2 m: draft token m + 1 of D of every user from row row[u]. The last one hands the next step its input tokens.
// st.up is already the NEXT step's first position here (the slot loop has added the accepted count).
template <int D> DEV void head_draft(const Ctx& c0, const HeadEnv& e, HeadState& st, uint32_t step, bool stop, int m, const int (&row)[NU], uint32_t* lds) {
  const Ctx c = renew(c0); constexpr int R = D + 1;
  head_tiles<NU>(c, e, row, lds); head_reduce<NU>(c, e, lds);
  if (c.cta != CTA_COMMIT) return;
  uint32_t d[NU]; head_tokens<NU>(c, e, lds, d); const bool last = m + 1 == D;
  #pragma unroll
  for (int u = 0; u < NU; u++) { if (st.up[u] + m + 1 < st.plen[u]) d[u] = st.prompt[u][st.up[u] + m + 1];
    static_assert(NU==1 && R>1);
    // Only the commit CTA needs the next proposal. Publish each draft
    // directly to the tagged row used by the next verification.
    if (!c.tid) {
      uint32_t tag=slot_tag(c,256-c.slot);
      put_dev(&e.box->next[m+1],d[u],tag);
      if(e.host)put_sys(&e.host[step%e.ring].pr[R+m],d[u],step+1);
      if(e.host && stop)put_sys(&e.host[step%e.ring].pr[2*R+m],d[u],step+1);
      if (!last) put_dev(&e.box->tok[u], d[u], c.tag);
      else {
        uint32_t x=st.up[u]<st.plen[u]?st.prompt[u][st.up[u]]:st.a_last[u];
        put_dev(&e.box->next[0],x,tag);
        if(e.host && stop)put_sys(&e.host[step%e.ring].pr[2*R-1],x,step+1);
      }
    }
  }
  bar();
}

// ---- eh_proj for N rows whose hidden state is hs.xbf[row0 ..]: this rank's partial over its 1536 input columns goes out as an
// ordinary MLP partial, so the next slot's seam does the sum over ranks (residual must start FRESH there).
template <int N> DEV void mtp_eh(const Ctx& c0, const HeadEnv& e, const int (&row)[N], uint32_t* lds) {
  const Ctx c = renew(c0);
  const HalfScratch& H = c.hs[2 * (c.slot & 1)]; const bool emb = c.rank < RANKS / 2;
  const int k0 = (c.rank % (RANKS / 2)) * EH_K;         // first column of the embedding or of the hidden state
  const int two = c.cta + CTAS < EH_TILES, tid = c.tid, g = c.lane >> 4, r = c.lane & 15, t = r < N ? r : N - 1;
  uint32_t* x = lds; float* red = (float*)(lds + N * EH_K / 2);
  if (!emb) { const int q = c.cta - CTA_HN;             // sum of squares of the hidden row, one workgroup a row
    if (q >= 0 && q < N) { uint32_t v[6]; float s = 0;
      poll<6>(v, c.tag, true, [&](int i) { return &H.xbf[(N==8?q:pick(row,q))][2*tid+i%2+(i/2)*2*THREADS]; });
      for (int i = 0; i < 6; i++) { float a = bf_lo(v[i]), b = bf_hi(v[i]); s+=a*a; s+=b*b; }
      s = wave_red(s, 64, OpAdd()); if (c.lane == 0) red[c.wave] = s;
      bar();
      if (tid == 0) { s = 0; for (int w = 0; w < WAVES; w++) s += red[w]; put_dev(&e.box->hss[q], f2u(s), c.tag); }
      bar(); } }
  constexpr int NW = N * EH_K / 2, PER = (NW + THREADS - 1) / THREADS;   // 768 words a row
  // 3 blocks of 512 words cover exactly 2 tokens. Only the middle
  // block compares the thread index. The other two resolve at compile time.
  auto row_word=[&](const uint32_t (&a)[N],int i) __attribute__((always_inline)){
    if constexpr(N==8) return a[2*(i/3)+(i%3==2)] + (i%3==1 && tid>=256 ? a[2*(i/3)+1]-a[2*(i/3)] : 0u);
    else return pick(a,(tid+i*THREADS)/(EH_K/2));
  };
  if (emb) {
    uint32_t tk[N]; poll<N>(tk, c.tag, true, [&](int i) { return &e.box->tok[i]; });
    uint32_t v[PER];
#pragma unroll
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u >= NW) u = tid;
      v[i] = *(const uint32_t*)(e.enormed + size_t(row_word(tk,i)) * EH_K + 2 * (u % (EH_K / 2))); }
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u < NW) x[u] = v[i]; }
  } else {
    float na[PER], nb[PER]; uint32_t v[PER], s2[N];
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; const float* n = e.hnorm + k0 + 2 * (u % (EH_K / 2)); na[i] = n[0]; nb[i] = n[1]; }
    poll<PER>(v, c.tag, true, [&](int i) { int u = tid + i * THREADS; if (u >= NW) u = tid; return &H.xbf[(N==8?u/(EH_K/2):pick(row, u / (EH_K / 2)))][k0 / 2 + u % (EH_K / 2)]; });
    poll<N>(s2, c.tag, true, [&](int i) { return &e.box->hss[i]; });
    #pragma unroll
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u >= NW) continue;
      const float q = 1.0f / sqrtf(u2f(row_word(s2,i)) / float(HID) + 1e-5f);
      x[u] = bf_pair(bf_lo(v[i]) * q * na[i], bf_hi(v[i]) * q * nb[i]); }
  }
  bar();
  const int tile=c.cta+CTAS*c.wave;
  if(tile<EH_TILES){
    v4f y{};
#pragma unroll 8
    for(int k=0;k<EH_K/32;k++){
      const v4i a=glb((const v4i*)e.eh)[(tile*(EH_K/32)+k)*64+c.lane];
      const v4i b=*(const v4i*)(x+t*(EH_K/2)+k*16+4*g);
      y=mfma_bf(a,b,y);
    }
    if(r<N)for(int j=0;j<2;j++)push_partial(c,1,r,tile*8+2*g+j,bf_pair(y[2*j],y[2*j+1]));
  }
  bar();
}
