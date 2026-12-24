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
#include "ops.h"

constexpr int V_LOC = VOCAB / RANKS;                    // 19360 rows of lm_head on this rank
constexpr int H_TILES = V_LOC / 16;                     // 1210 tiles of 16 rows, one per wave
constexpr int H_WPG = 5;                                // tiles a workgroup
constexpr int H_CTAS = (H_TILES + H_WPG - 1) / H_WPG;   // 242
constexpr int EH_K = 2 * HID / RANKS;                   // 1536 input columns of eh_proj a rank: ranks 0-3 enorm(emb), 4-7 hnorm(h)
constexpr int EH_TILES = HID / 16;                      // 384
constexpr int CTA_RED = MAX_T > 5 ? 242 : 244, CTA_COMMIT = MAX_T > 5 ? 249 : 250, CTA_HN = MAX_T > 5 ? 249 : 251;   // workgroups without a head tile: rank reduce [t], commit, hnorm [t]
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
struct HostOut { pair_t n; pair_t tok[MAX_T]; pair_t pr[MAX_T]; };   // pr (only -DDRAFT_LOG): probability of the drafts made in this step, then the next step's rows        // pinned host ring [step % ring], tag = step + 1; n written last

struct HeadEnv {
  HeadBox* box; ArgBox* const* arg;                     // arg[r] = rank r's mailbox, mapped here
  const __bf16* head;                                   // [V_LOC][6144]
  const __bf16* eh;                                     // [6144][EH_K], this rank's input columns
  const __bf16* enormed;                                // ranks 0-3: [VOCAB][EH_K], enorm(embedding) in bf16, made at load time
  const float* hnorm;                                   // [6144]
  HostOut* host; int ring;                              // rank 0 only, else null
  int eos[3]; int ignore_eos;
  const uint32_t* abort;                                // rank 0 only: pinned host word, equal to abort_id = stop this request
  uint32_t abort_id;
};
struct HeadState {                                      // private to every thread
  uint32_t x[MAX_T], a_last;                            // commit workgroup only: this step's input tokens
  float price[MAX_T];                                   // cost of a step of r + 1 rows in tokens (see head_rows)
  float pr[MAX_T];                                      // commit workgroup only: softmax probability of draft m
  int rows;                                             // adaptive: rows of the next step
  int left;                                             // commit workgroup only: tokens still to generate
  int p0, plen; const uint32_t* prompt;                 // every workgroup: position of row 0 (the slot loop adds the accepted count), prompt
};
// PROMPT = forced rows. While p0 + i < plen the input is prompt[p0 + i], so row t's next token is known for t < plen - p0 - 1 and is
// accepted without looking at the logits. A step whose next inputs are all known (all_known) needs no LM head for them and no draft
// rounds >= 1: the slot loop runs 106, 107 (draft layer KV), seam of 108 (it waits for 107's partials), then the next step.

DEV uint32_t arg_word(float v, uint32_t col) {          // order-preserving key of the bf16 value, then the lower column
  uint32_t b = bf_bits(v); if (b == 0x8000u) b = 0; b = (b & 0x8000u) ? (b ^ 0xffffu) : (b ^ 0x8000u); return (b << 16) | (0xffffu - col); }
DEV uint32_t slot_tag(const Ctx& c, int ds) { return c.tag + uint32_t(ds); }

// ---- logits of N rows (rows row0 .. row0 + N - 1 of hs.xbf), 5 waves = 5 tiles of 16 vocab rows, best word per row
template <int N, bool CONF = false> DEV void head_tiles(const Ctx& c0, const HeadEnv& e, int row0, uint32_t* lds) {
  const Ctx c = renew(c0);
  if (c.cta >= H_CTAS) return;
  const HalfScratch& H = c.hs[2 * (c.slot & 1)]; uint32_t* x = lds; uint32_t* best = lds + N * HID / 2;
  const int tile = c.cta * H_WPG + c.wave, g = c.lane >> 4, r = c.lane & 15, t = r < N ? r : N - 1; const bool on = c.wave < H_WPG && tile < H_TILES;
  // Two sets of loads: one is multiplied while the next is on its way, so that the memory never waits for the multiplications.
  // MEASURED: -0.05 ms a step (1 GPU). Asking the first two before the input is awaited costs registers and loses.
#ifndef HEAD_DEPTH
#define HEAD_DEPTH 16
#endif
  constexpr int DEPTH = HEAD_DEPTH; v4i a[2][DEPTH]; const __bf16* p = e.head + size_t((on ? tile : 0) * 16 + r) * HID + 8 * g;
  auto ask = [&](int b, int k) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < DEPTH; i++) a[b][i] = *(const v4i*)(p + (k + i) * 32); };
  pairs_to_lds<N * HID / 2 / THREADS>(&H.xbf[row0][0], x, N * HID / 2, c.tid, c.tag);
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
DEV bool is_eos(const HeadEnv& e, uint32_t t) { return !e.ignore_eos && (int(t) == e.eos[0] || int(t) == e.eos[1] || int(t) == e.eos[2]); }

// ---- slot 106: verify T rows, commit. Returns the accepted count, in every workgroup. stop: the request is finished.
// all_known: every input token of the next step comes from the prompt (they are already published).
template <int T> DEV int head_verify(const Ctx& c0, const HeadEnv& e, HeadState& st, uint32_t step, uint32_t* lds, bool& stop, bool& all_known) {
  const Ctx c = renew(c0);
  const int kn = st.plen - st.p0 - 1, known = kn < 0 ? 0 : kn > T ? T : kn;      // rows whose next token is in the prompt
  // rank 0 reads the host's stop word and tells every rank, so all ranks stop at the same step. Sent before the head: no wait.
  if (c.cta == CTA_COMMIT && c.rank == 0 && c.tid < RANKS) {
    // one lane's reading for all ranks (tid < RANKS is one wave): eight separate reads could differ while the host writes
    const uint32_t ab = __builtin_amdgcn_readfirstlane(uint32_t(e.abort && __scoped_atomic_load_n(e.abort, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) == e.abort_id));
    put_sys(&e.arg[c.tid]->ab, ab, c.tag); }
  if (known < T) { head_tiles<T>(c, e, 0, lds); head_reduce<T>(c, e, lds); }
  if (c.cta == CTA_COMMIT) {
    uint32_t A[T]; if (known < T) head_tokens<T>(c, e, lds, A);
    for (int t = 0; t < known; t++) A[t] = st.prompt[st.p0 + t + 1];
    int a = 1; while (a < T && (a - 1 < known || st.x[a] == A[a - 1])) a++;
    if (a - known > st.left) a = known + st.left;       // never more than max_new generated tokens
    bool fin = false; for (int i = known; i < a; i++) if (is_eos(e, A[i])) { a = i + 1; fin = true; }
    const int gen = a > known ? a - known : 0; st.left -= gen; fin |= st.left == 0; fin |= get_sys(&e.arg[c.rank]->ab, c.tag) != 0; st.a_last = A[a - 1];
    const int q0 = st.p0 + a; const bool ak = !fin && q0 + T - 1 < st.plen;
    if (c.tid == 0) {
      for (int t = 0; t < T; t++) put_dev(&e.box->tok[t], A[t], c.tag);
      put_dev(&e.box->acc, uint32_t(a) | (fin ? 256u : 0u) | (ak ? 512u : 0u), c.tag);
      if (T == 1 || ak) for (int t = 0; t < T; t++) put_dev(&e.box->next[t], q0 + t < st.plen ? st.prompt[q0 + t] : st.a_last, slot_tag(c, 256 - SLOTS));
      if (e.host && gen) { HostOut* h = e.host + step % uint32_t(e.ring);        // every word carries its own tag
        for (int t = 0; t < gen; t++) put_sys(&h->tok[t], A[known + t], step + 1);
        put_sys(&h->n, uint32_t(gen) | (fin ? 256u : 0u), step + 1); }
    }
    if (T == 1) st.x[0] = st.a_last;
    if (ak) for (int t = 0; t < T; t++) st.x[t] = st.prompt[q0 + t];
    bar();
  }
  const uint32_t v = get_dev(&e.box->acc, c.tag); stop = (v >> 8) & 1; all_known = (v >> 9) & 1; return int(v & 255u);
}
// ---- how many rows is the next step worth? r rows accept 1 + p1 + p1 p2 + ... tokens (p = the draft layer's own softmax probability of each draft) and
// cost price[r - 1]: take the r with the largest difference. The price is the cost of the time in tokens at the speed one expects anyway, so this
// maximises tokens per second, not tokens per step. The text cannot change: every row is still verified.
// n drafts are made. Returns 0 when one more could still pay (it would, were it certain), so hopeless rounds are not run.
template <int D> DEV uint32_t head_rows(const HeadState& st, int n) {
  uint32_t r = 1; float gain = 1, p = 1, best = 1 - st.price[0];
  for (int i = 1; i <= n; i++) { p *= st.pr[i - 1]; gain += p; const float v = gain - st.price[i];
    if (v > best || st.p0 + i < st.plen) { best = v; r = i + 1; } }                     // rows of the prompt are always taken
  for (int i = n + 1; i <= D; i++) if (gain + float(i - n) * p - st.price[i] > best || st.p0 + i < st.plen) return 0;
  return r; }
// ---- slot 108 + 2 m: draft token m + 1 of D from row `row`. The last one hands the next step its input tokens.
// st.p0 is already the NEXT step's first position here (the slot loop has added the accepted count).
template <int D, bool ADAPT = false> DEV void head_draft(const Ctx& c0, const HeadEnv& e, HeadState& st, int m, int row, uint32_t* lds) {
  const Ctx c = renew(c0);
  head_tiles<1, ADAPT>(c, e, row, lds); head_reduce<1, ADAPT>(c, e, lds);
  if (c.cta != CTA_COMMIT) return;
  uint32_t d[1]; float pr = 1; head_tokens<1, ADAPT>(c, e, lds, d, &pr);
  if (st.p0 + m + 1 < st.plen) { d[0] = st.prompt[st.p0 + m + 1]; pr = 1; }
  if (ADAPT) st.pr[m] = pr;
  st.x[m + 1] = d[0];
  const uint32_t rows = ADAPT ? head_rows<D>(st, m + 1) : 0; const bool last = m + 1 == D || rows;
  if (c.tid == 0) {
    if (!last) put_dev(&e.box->tok[0], d[0], c.tag);
    else { const uint32_t nt = slot_tag(c, 256 - c.slot); put_dev(&e.box->next[0], st.a_last, nt);
      for (int i = 1; i <= D; i++) put_dev(&e.box->next[i], st.x[i], nt);
#ifdef DRAFT_LOG
        if (e.host) { const uint32_t step = (c.tag - 1 - c.slot) >> 8; HostOut* h = e.host + step % uint32_t(e.ring); for (int i = 0; i < D; i++) put_sys(&h->pr[i], i <= m ? f2u(st.pr[i]) : 0u, step + 1); put_sys(&h->pr[D], rows, step + 1); }
#endif
    }
    if (ADAPT) put_dev(&e.box->rows, rows, c.tag);
  }
  bar();
  if (last) st.x[0] = st.a_last;
}

// ---- eh_proj for N rows whose hidden state is hs.xbf[row0 ..]: this rank's partial over its 1536 input columns goes out as an
// ordinary MLP partial, so the next slot's seam does the sum over ranks (residual must start FRESH there).
template <int N> DEV void mtp_eh(const Ctx& c0, const HeadEnv& e, int row0, uint32_t* lds) {
  const Ctx c = renew(c0);
  const HalfScratch& H = c.hs[2 * (c.slot & 1)]; const bool emb = c.rank < RANKS / 2;
  const int k0 = (c.rank % (RANKS / 2)) * EH_K;         // first column of the embedding or of the hidden state
  const int two = c.cta + CTAS < EH_TILES, tid = c.tid, g = c.lane >> 4, r = c.lane & 15, t = r < N ? r : N - 1;
  uint32_t* x = lds; float* red = (float*)(lds + N * EH_K / 2);
  if (!emb) { const int q = c.cta - CTA_HN;             // sum of squares of the hidden row, one workgroup a row
    if (q >= 0 && q < N) { uint32_t v[6]; float s = 0;
      poll<6>(v, c.tag, true, [&](int i) { return &H.xbf[row0 + q][tid + i * THREADS]; });
      for (int i = 0; i < 6; i++) { float a = bf_lo(v[i]), b = bf_hi(v[i]); s += a * a + b * b; }
      s = wave_red(s, 64, OpAdd()); if (c.lane == 0) red[c.wave] = s;
      bar();
      if (tid == 0) { s = 0; for (int w = 0; w < WAVES; w++) s += red[w]; put_dev(&e.box->hss[q], f2u(s), c.tag); }
      bar(); } }
  // weights of one or two 16-row tiles: 6 of the 48 steps of 32 columns a wave, issued before the input is polled
  constexpr int ST = EH_K / 32 / WAVES; v4i w0[ST], w1[ST];
  for (int i = 0; i < ST; i++) { const size_t k = size_t(c.wave * ST + i) * 32 + 8 * g;
    w0[i] = *(const v4i*)(e.eh + size_t(c.cta * 16 + r) * EH_K + k);
    if (two) w1[i] = *(const v4i*)(e.eh + size_t((c.cta + CTAS) * 16 + r) * EH_K + k); }
  constexpr int NW = N * EH_K / 2, PER = (NW + THREADS - 1) / THREADS;   // 768 words a row
  if (emb) {
    uint32_t tk[N]; poll<N>(tk, c.tag, true, [&](int i) { return &e.box->tok[i]; });
    uint32_t v[PER];
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u >= NW) u = tid;
      v[i] = *(const uint32_t*)(e.enormed + size_t(tk[u / (EH_K / 2)]) * EH_K + 2 * (u % (EH_K / 2))); }
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u < NW) x[u] = v[i]; }
  } else {
    float na[PER], nb[PER]; uint32_t v[PER], s2[N];
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; const float* n = e.hnorm + k0 + 2 * (u % (EH_K / 2)); na[i] = n[0]; nb[i] = n[1]; }
    poll<PER>(v, c.tag, true, [&](int i) { int u = tid + i * THREADS; if (u >= NW) u = tid; return &H.xbf[row0 + u / (EH_K / 2)][k0 / 2 + u % (EH_K / 2)]; });
    poll<N>(s2, c.tag, true, [&](int i) { return &e.box->hss[i]; });
    for (int i = 0; i < PER; i++) { int u = tid + i * THREADS; if (u >= NW) continue;
      const float q = 1.0f / sqrtf(u2f(s2[u / (EH_K / 2)]) / float(HID) + 1e-5f);
      x[u] = bf_pair(bf_lo(v[i]) * q * na[i], bf_hi(v[i]) * q * nb[i]); }
  }
  bar();
  v4f y0 = {0, 0, 0, 0}, y1 = {0, 0, 0, 0};
  for (int i = 0; i < ST; i++) { const v4i b = *(const v4i*)(x + t * (EH_K / 2) + (c.wave * ST + i) * 16 + 4 * g);
    y0 = mfma_bf(w0[i], b, y0); if (two) y1 = mfma_bf(w1[i], b, y1); }
  *(v4f*)(red + (c.wave * 64 + c.lane) * 4) = y0; if (two) *(v4f*)(red + WAVES * 256 + (c.wave * 64 + c.lane) * 4) = y1;
  bar();
  const int k = tid / (8 * N), u = tid % (8 * N);
  if (k <= two) { const int i = u & 7, q = u >> 3; const float* rd = red + k * WAVES * 256;
    push_partial(c, 1, q, (c.cta + k * CTAS) * 8 + i, bf_pair(red_sum(rd, 2 * i, q), red_sum(rd, 2 * i + 1, q))); }
  bar();
}
