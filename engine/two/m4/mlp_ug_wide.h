// mlp_ug_wide.h : gate / up of all routed experts in ONE round when a step has more than 8 distinct experts (called from mlp.h).
// task = (expert slot u, 32-column group g, part of K). More than 16 experts: whole K, no partial hop. 9..16: K in two halves, one hop.
// The weights of one (expert, g) are four consecutive runs [q][wave 8][step 6][half 2][lane 64][16 B], read as a
// stream: the loads of step i + UGW_WIN leave right before the MFMA of step i. Included by mlp.h after mlp_mid.
#pragma once
#ifndef UGW_WIN
#define UGW_WIN 8                             // steps in flight a wave, 8 vgprs a step
#endif
DEV void ugw_fence() { asm volatile("" ::: "memory"); }     // keeps LLVM from hoisting the whole stream to the top

// Where quarter q (counted inside the task) of K leaves its sums.
DEV auto ugw_quarter(MlpLds& L, int q) -> v4f (*)[64] {
#if UGW_SAME
  if (q) return (v4f (*)[64])&L.redq[q - 1][0][0][0];
#endif
  return (v4f (*)[64])&L.red[0][0][0]; }
// Partial of part `pt` of P: acc per lane, waves 2 tile + K half.
template <int TT, int P> DEV void ugw_stream(const Ctx& c0, const MlpW& w, MlpLds& L, size_t e, int g, int pt) {
  const Ctx c = renew(c0);
  constexpr int QN = 4 / P, N = 6 * QN, W = UGW_WIN < N ? UGW_WIN : N;
  auto* base = glb((const v4i*)(w.ug_w + e * UGW_B + size_t(g * 4 + pt * QN) * 98304) + c.wave * 768 + c.lane);
  auto* sb = glb((const uint64_t*)(w.ug_s + e * UGS_B + size_t(g * 4 + pt * QN) * 4096) + c.wave * 64 + c.lane);
  const int t = c.lane % 16, j = c.lane / 16, k0 = pt * QN * 12 + (c.wave & 1) * 6;
  uint64_t sc[QN]; v4i lo[N], hi[N];
#pragma unroll
  for (int q = 0; q < QN; q++) sc[q] = sb[q * 512];
  auto fetch = [&](int i) { auto* p = base + (i / 6) * 6144 + (i % 6) * 128; lo[i] = p[0]; hi[i] = p[64]; };
#pragma unroll
  for (int i = 0; i < W; i++) fetch(i);
  v4f acc = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < N; i++) {
    if (UGW_SAME && i && i % 6 == 0) { ugw_quarter(L, i / 6 - 1)[c.wave][c.lane] = acc; acc = {0, 0, 0, 0}; }
    ugw_fence();
    if (i + W < N) fetch(i + W);
    ugw_fence();
    const int k = k0 + (i / 6) * 12 + i % 6;
    v4i bl = {0, 0, 0, 0}, bh = {0, 0, 0, 0}; uint32_t xs = 127;
    if (t < TT) { bl = *(const v4i*)&L.xw[t][k * 32 + 4 * j]; bh = *(const v4i*)&L.xw[t][k * 32 + 16 + 4 * j]; xs = L.xs[t][k * 4 + j]; }
    acc = mfma_mx(lo[i], hi[i], bl, bh, acc, uint32_t(sc[i / 6] >> (8 * (i % 6))) & 255, xs);
  }
  ugw_quarter(L, UGW_SAME ? QN - 1 : 0)[c.wave][c.lane] = acc;
  lbar();
}

template <int TT, int P> DEV void ugw_task(const Ctx& c0, const MlpW& w, MlpScratch& s, MlpLds& L, int u, int g, int pt) {
  ugw_stream<TT, P>(c0, w, L, L.uid[u], g, pt);
  const Ctx c = renew(c0);
  float (&lead)[64][MAX_T] = L.lead[1]; float (&act)[32][MAX_T] = L.act[1];     // [0] still holds the shared expert's sums
  if (c.tid < 64 * TT) {
    const int row = c.tid / TT, col = c.tid % TT, tl = row / 16, rr = row % 16, ln = (rr / 4) * 16 + col;
    if (L.uk[u][col] >= 0) {
      constexpr int QN = UGW_SAME ? 4 / P : 1, NP = UGW_SAME ? 4 : P;
      auto part = [&](int q) { auto* a = ugw_quarter(L, q); return ((const float*)&a[2 * tl][ln])[rr % 4] + ((const float*)&a[2 * tl + 1][ln])[rr % 4]; };
      float v = part(0);
      if (P > 1 && pt) {
        #pragma unroll
        for (int q = 0; q < QN; q++) put_dev(&s.ugp[u][g][pt * QN + q - 1][row][col], f2u(q ? part(q) : v), c.tag); }
      else {
        static_assert(UGW_SAME && NP==4);
        float quartet[4]={v};
#pragma unroll
        for(int q=1;q<QN;q++)quartet[q]=part(q);
#pragma unroll
        for(int q=QN;q<4;q++)quartet[q]=u2f(get_dev(&s.ugp[u][g][q-1][row][col],c.tag));
        v=(v+quartet[1])+(quartet[2]+quartet[3]); lead[row][col] = v; }
    }
  }
  lbar();
  if (P > 1 && pt) return;
  if (c.tid < 32 * TT) { const int row = c.tid / TT, col = c.tid % TT; act[row][col] = swiglu(lead[row][col], lead[row + 32][col]); }
  lbar();
  const int wd = c.tid % 9, tk = c.tid / 9;
  if (tk < TT && L.uk[u][tk] >= 0) {
    float am = 0; for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(act[i][tk]));
    const uint32_t code = mx_code(am); const float rc = mx_inv(code);
    uint32_t o = code;
    if (wd < 8) { float f[4]; for (int i = 0; i < 4; i++) f[i] = clamp8(act[4 * wd + i][tk] * rc); o = fp8x4(f[0], f[1], f[2], f[3]); }
    put_dev(wd < 8 ? &s.mid[tk][L.uk[u][tk]][g * 8 + wd] : &s.midc[tk][L.uk[u][tk]][g], o, c.tag);
  }
  lbar();
}

// Every workgroup calls it; needs U > 8 (at most 16 experts split K in two, more take it whole).
template <int TT> DEV void mlp_ug_wide(const Ctx& c, const MlpW& w, MlpScratch& s, MlpLds& L, int U) {
  const int g = c.cta % 8;
  if (U <= 16) { const int u = c.cta / 16; if (u < U) ugw_task<TT, 2>(c, w, s, L, u, g, c.cta / 8 % 2); }
  else {
    const int u = c.cta / 8; if (u < U) ugw_task<TT, 1>(c, w, s, L, u, g, 0);
    if constexpr (TT > 4) {                     // more than 32 experts: the few left over are split along K, so that all 256 workgroups share them
      const int M = U - CTAS / 8;
      if (M > 0) {
        if (M <= 8)       { const int v = c.cta / 32; if (v < M) ugw_task<TT, 4>(c, w, s, L, CTAS / 8 + v, g, c.cta / 8 % 4); }
        else if (M <= 16) { const int v = c.cta / 16; if (v < M) ugw_task<TT, 2>(c, w, s, L, CTAS / 8 + v, g, c.cta / 8 % 2); }
        else              { const int v = c.cta / 8;  if (v < M) ugw_task<TT, 1>(c, w, s, L, CTAS / 8 + v, g, 0); }
      }
    }
  }
}
