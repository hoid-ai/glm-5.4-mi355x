namespace four {
#if defined(ENGINE_TL)
#define MARK(stage) do { if (c.tl && c.tid == 0 && (stage) < 12) c.tl[28 + (stage)] = __builtin_amdgcn_s_memrealtime(); } while (0)
#elif defined(ENGINE_MARK)
#define MARK(stage) do { if (c.tid == 0) __scoped_atomic_store_n(A.mark + c.cta, uint64_t(step) << 32 | uint64_t(c.slot) << 8 | (stage), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM); } while (0)
#else
#define MARK(stage) do { } while (0)
#endif
template <class X> DEV X uni(X v) { static_assert(sizeof(X) == 4); return __builtin_bit_cast(X, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v))); }

__shared__ StageLds g_s; __shared__ SeamLds g_r;
// The launch arguments, read again from the argument segment. Some 100 scalar registers of pointers do not fit in the register file beside the stages; held
// over the whole loop they are spilled into vector registers, which every row count's copy of the loop then misses. ARGS_AGAIN 0: held, 1: per step, 2: per slot.
#ifndef ARGS_AGAIN
#define ARGS_AGAIN 1
#endif
DEV const EngineArgs& args_again() { auto p = __builtin_amdgcn_kernarg_segment_ptr(); asm volatile("" : "+s"(p)); return *(const EngineArgs*)p; }
// Order in which a workgroup stores its partial sums to the 8 GPUs. All in the same order = everybody's first store goes over the links of GPU 0.
#ifndef PX_ROT
#define PX_ROT 2
#endif
DEV int px_at(const Ctx& c, int r) { const int w = __builtin_amdgcn_readfirstlane(c.wave); return PX_ROT == 0 ? r : (r + c.rank + (PX_ROT == 1 ? c.cta : PX_ROT == 2 ? c.cta >> 3 : c.cta + w)) & 7; }
DEV void args_ctx(Ctx& c, const EngineArgs& A) { c.hs = A.hs; c.peer = A.peer; for (int r = 0; r < RANKS; r++) c.px[r] = A.px[px_at(c, r)]; }

// One layer on R rows: slot c.slot (parity, tags), stored layer l, KV bank `bank`, first position p0.
template <int R, bool LONG> DEV void layer_slot(Ctx& c, const EngineArgs& A0, uint32_t step, int l, int bank, const int (&up)[NU], bool fresh, const int (&srow)[NU], int share_back = 0) {
#if ARGS_AGAIN == 2
  const EngineArgs& A = args_again(); args_ctx(c, A);
#else
  const EngineArgs& A = A0;
#endif
  constexpr int SP = R * SL_N > CTAS ? 2 : 1; AttnRun e; (AttnEnv&)e = A.attn; e.share_back = LONG ? share_back : 0;
  #pragma unroll
  for (int u = 0; u < NU; u++) { e.up[u] = up[u]; e.ub[u] = A.q.ub[u]; e.srow[u] = srow[u]; }
  e.kv += (ptrdiff_t(bank) - c.slot) * ptrdiff_t(e.kv_len) * KV_DIM;     // stages index banks by c.slot
  c.T = R; c.L = A.layer + l;
  MARK(1);
  if constexpr (LONG) attention_slot<R>(c, e, g_s.w, [&](auto ask) __attribute__((device, always_inline)) { seam<SP>(c, 0, A.seam, g_r, fresh, ask); MARK(3); });
  else { AttnPre p; seam<SP>(c, 0, A.seam, g_r, fresh, [&]() __attribute__((device, always_inline)) { attention_prefetch<R>(c, e, p); }); MARK(3); attention<R>(c, e, p, g_s.w); }
  MARK(4); seam<SP>(c, 1, A.seam, g_r);
  MARK(5); { const MlpW w = A.mlp[l]; mlp<R>(c, w, A.ms, g_s.m); }
  MARK(6);
}

// LONG: contexts above 2048 tokens (writes index keys, top-2048 selection), 1.5% slower at T = 4. A server set up for long contexts uses it for EVERY
// request: rows decoded by the short kernel have no index keys, so they could not be reused by a later long request.
// One step: T rows = NU users x R rows, D = R - 1 draft rounds after it. Returns false when the launch is over.
template <int T, bool LONG> DEV bool step_rows(Ctx& c, const EngineArgs& A0, HeadState& st, uint32_t step) {
#if ARGS_AGAIN
  const EngineArgs& A = args_again(); args_ctx(c, A);
#else
  const EngineArgs& A = A0;
#endif
  constexpr int SP = T * SL_N > CTAS ? 2 : 1, R = T / NU, D = R - 1;
  const uint32_t t0 = step * 256 + 1; auto at = [&](int slot) __attribute__((device, always_inline)) { c.slot = slot; c.tag = t0 + slot;
#ifdef ENGINE_TL
    c.tl = step == A.q.step0 + 20 ? A.mark + CTAS + (size_t(slot) * CTAS + c.cta) * TLN : nullptr;
#endif
  };
  bool stop = false; int a[NU], none[NU], row[NU], pos[NU], srow[NU];
  #pragma unroll
  for (int u = 0; u < NU; u++) a[u] = none[u] = 0;
  // slot 107 (draft layer on all rows) shares the loop body with the model's layers: one copy of the code
  for (int s = 0; s < (D ? SLOTS + 2 : SLOTS + 1); s++) {
    at(s);
    if (s != SLOTS) { layer_slot<T, LONG>(c, A, step, s < SLOTS ? stored_layer(s) : STORED, s < SLOTS ? s : SLOTS, st.up, s > SLOTS, none); continue; }
    c.T = T; c.L = A.norm_final; seam<SP>(c, 0, A.seam, g_r); __syncthreads();
    MARK(7); head_verify<T>(c, A.head, st, step, g_s.w, stop, a); stop = uni(int(stop));
    #pragma unroll
    for (int u = 0; u < NU; u++) { a[u] = uni(a[u]); st.left[u] = uni(st.left[u]); st.a_last[u] = uni(st.a_last[u]); }
    if (stop && !D) return false;
    if (D) { MARK(8); int all[T];
      #pragma unroll
      for (int t = 0; t < T; t++) all[t] = t;
      mtp_eh<T>(c, A.head, all, g_s.w); }
  }
  #pragma unroll
  for (int u = 0; u < NU; u++) st.up[u] += a[u];
  if constexpr (D > 0) {
    for (int m = 0; m < D; m++) {
      at(SLOTS + 2 + 2 * m);
      #pragma unroll
      for (int u = 0; u < NU; u++) { row[u] = m ? u : u * R + a[u] - 1; pos[u] = st.up[u] + m; srow[u] = u * R + a[u] - 1; }
      c.T = m ? NU : T; c.L = A.norm_mtp; MARK(9); seam<SP>(c, 0, A.seam, g_r); __syncthreads();
      MARK(10); head_draft<D>(c, A.head, st, step, stop, m, row, g_s.w);
      if (m + 1 == D) break;
      MARK(11); mtp_eh<NU>(c, A.head, row, g_s.w);
      at(SLOTS + 3 + 2 * m); layer_slot<NU, LONG>(c, A, step, STORED, SLOTS, pos, true, srow, m + 1);     // LONG: reads slot 107's list of the user's last accepted row
    }
  }
  return !stop;
}
template <int T, bool LONG> __global__ __launch_bounds__(THREADS) void engine_k(EngineArgs A) {
  constexpr int R = T / NU;
  Ctx c{}; c.cta = blockIdx.x; c.tid = threadIdx.x; c.lane = c.tid & 63; c.wave = c.tid >> 6; c.rank = A.rank; c.hs = A.hs; c.peer = A.peer; c.tl = nullptr;
  for (int r = 0; r < RANKS; r++) c.px[r] = A.px[px_at(c, r)];
  HeadState st;
  #pragma unroll
  for (int u = 0; u < NU; u++) { st.up[u] = A.q.up[u]; st.plen[u] = A.q.plen[u]; st.prompt[u] = A.q.prompt[u]; st.left[u] = A.q.max_new[u]; st.ign[u] = A.q.ign[u]; st.a_last[u] = 0;
    #pragma unroll
    for (int t = 0; t < R; t++) { const int i = st.up[u] + t; const uint32_t x = uni(st.prompt[u][i < st.plen[u] ? i : st.plen[u] - 1]), h = A.q.x[u * R + t]; st.x[u * R + t] = h == ~0u ? x : h; } }    // past the prompt: any token, it is verified like a draft
  uint32_t step = A.q.step0;
  if (c.cta == 0)
    #pragma unroll
    for (int t = 0; t < T; t++) if (c.tid == t) put_dev(&A.head.box->next[t], st.x[t], step * 256 + 1);
  while (step_rows<T, LONG>(c, A, st, step)) step++;
  c.slot = 0; MARK(255);
}

}
