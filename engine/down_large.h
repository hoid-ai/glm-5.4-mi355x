// large expert kernels for 65..16384 rows. GLM 5.4, gfx950.
// Gate/up derived from the reader. Down and fixed-point arithmetic use the same layout.
// Call only after rout::groups. Keep its scratch intact until after both calls.
// b.part aliases 4 MiB of scratch. Mid rows are sorted by expert then token,
// not t*9+k as in the small kernel. Emit each rank's BF16 contribution directly
// to the owning rank. The caller issues the following barrier in stream order.
#pragma once
#include "expert_down_fixed.h"
#include "rout_groups.h"
namespace down {
namespace rd {
constexpr int PF_E=257, PM_N=1024, PF_TS=48;
// Down reads scales, route weight and token number in one 16-byte load.
struct alignas(16) Hdr {uint64_t sc; float wt; uint32_t tk;};
// One list per 1024-row band. Each nonempty expert needs ceil(n/48)
// entries. Sum <= 257 + 1024*9/48. Global pick offsets fit in 18 bits.
// Layout: expert in bits 32..40, row count in 18..23, pick offset in 0..17.
static_assert(E2_MAXN<=16384 && PM_N==1024 && PF_TS==48);
using Item=uint64_t;
struct Job { Item detail[464]; int count; };
struct Scratch {
  Job schedule[16];
  Hdr meta[9*E2_MAXN];
  int32_t emax[E2_MAXN];
  uint32_t next[8][16];
};
static_assert(sizeof(Scratch)<=4*1024*1024);
struct Read {
  Scratch* s;
  uint8_t* mid; // [16][N*9][16B], feature tile, expert-sorted pick, byte
  const float* gam;
  const Slots* slots;
  rout::Work work;
  int stripes, pitch;
};
inline Read args(const Call2& c, const Buf2& b, const Slots* slots) {
  return {(Scratch*)b.part, b.mid,
          b.gam, slots, rout::work(c,b), (c.N+63)/64,c.N*9};
}
DEV Ctx pf_ctx() { Ctx c{}; c.cta = blockIdx.x; c.tid = threadIdx.x; c.lane = c.tid & 63; c.wave = __builtin_amdgcn_readfirstlane(c.tid >> 6); return c; }
DEV int pf_perm(int i) { return i < EXPERTS ? (i & 31) * 8 + (i >> 5) : i; }       // places 32 d .. 32 d + 31: the experts of die d

// exclusive prefix over e = 0..257 of val(m, e), M <= 4 independent sums, results by put(m, e, sum); val must be cheap
template <int M, class V, class P> DEV void prefix_rd(const Ctx& c, int (&g)[4][17], V val, P put) {
  if (c.tid < M * 17) { const int m = c.tid / 17, k = c.tid % 17; int v[16], n = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = k * 16 + i < PF_E ? val(m, k * 16 + i) : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) n += v[i];
    g[m][k] = n; }
  lbar();
  for (int x = c.tid; x < M * (PF_E + 1); x += THREADS) { const int m = x / (PF_E + 1), e = x % (PF_E + 1), k = e / 16; int v[16], u[17], n = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = i < e % 16 ? val(m, k * 16 + i) : 0;
#pragma unroll
    for (int i = 0; i < 17; i++) u[i] = i < k ? g[m][i] : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) n += v[i];
#pragma unroll
    for (int i = 0; i < 17; i++) n += u[i];
    put(m, e, n); }
  lbar();
}
// Gate/up. Each workgroup owns 64 input rows and half of one expert's
// features. A pair of waves computes a full quantization group. Shared
// token tiles are consumed by all eight waves. Preserve the original tree
// of 8 groups of 6 MFMA, including pairwise rounding inside each half.
constexpr int UT = 64, UTB = UT / 16;
struct Ug2Lds { int cn[PF_E], off[PF_E], ts[PF_E+1], g[4][17]; int tok[UT]; float maxv[8][UT]; alignas(16) v4i T[4][UTB][2][64]; uint8_t S[UTB][16][208]; };
template <int B, bool NT> DEV void pf_ug2(const Ctx& c0, const MlpW& w, const uint8_t* x8, const uint8_t* x8s, Ug2Lds& L, Read A, int e, int at, int n, int go) {
  const Ctx c = renew(c0); const int g = go + c.wave/2, sub=c.wave%2, r = c.lane & 15, j = c.lane >> 4, lr = c.lane >> 2, lc = c.lane & 3;
  auto* wb = glb((const v4i*)(w.ug_w + size_t(e) * UGW_B + size_t(g) * 4 * 98304)) + c.lane; auto* sb = glb((const uint64_t*)(w.ug_s + size_t(e) * UGS_B + size_t(g) * 4 * 4096)) + c.lane;
  const bool mine = c.wave < B; const int tt = L.tok[16 * (c.wave % 4) + lr]; auto* xp = glb((const v4i*)(x8 + size_t(tt) * HID)) + lc + (c.wave/4)*8;
  if (mine) { auto* z = glb((const v4i*)(x8s + size_t(tt) * (HID / 32))) + lc; v4i v[3];
#pragma unroll
    for (int i = 0; i < 3; i++) v[i] = z[4 * i];
#pragma unroll
    for (int i = 0; i < 3; i++) *(v4i*)&L.S[c.wave][lr][64 * i + 16 * lc] = v[i]; }
  v4f acc[2][B], odd[2][B]={}, pair[2][B]={}, half[2][B]={};
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int b = 0; b < B; b++) acc[m][b] = v4f{0, 0, 0, 0};
  struct Wt { v4i lo[2], hi[2]; }; Wt P, Q; v4i t0, t1; uint64_t sc[2], sn[2];
  auto read_w = [&](int i){ if constexpr (NT) return __builtin_nontemporal_load(wb+i); else return wb[i]; };
  auto loadw = [&](Wt& d, int k) { const int o = (k / 12) * 6144 + (k / 6 & 1) * 768 + (k % 6) * 128;
#pragma unroll
    for (int m = 0; m < 2; m++) { d.lo[m] = read_w(o + (2*m+sub) * 1536); d.hi[m] = read_w(o + (2*m+sub) * 1536 + 64); } };
  auto loads = [&](uint64_t (&d)[2], int k) { const int o = (k / 12) * 512 + (k / 6 & 1) * 64;
#pragma unroll
    for (int m = 0; m < 2; m++) d[m] = sb[o + (2*m+sub) * 128]; };
  loadw(Q, 0); loads(sn, 0); { t0 = xp[0]; t1 = xp[4]; }
  #pragma clang loop unroll(disable)
  for (int group = 0; group < 8; group++) {
#pragma unroll
    for (int m=0;m<2;m++)
#pragma unroll
      for(int b=0;b<B;b++) acc[m][b]=v4f{0,0,0,0};
#pragma unroll
    for(int u=0;u<6;u++){ const int k=group*6+u; P = Q; if (k % 6 == 0)
#pragma unroll
      for (int m = 0; m < 2; m++) sc[m] = sn[m];
    // The lower four waves transpose the first step, the upper four the next.
    // XOR is self-inverse on the row bits. Two ping-pong pairs provide
    // one producer barrier instead of two and preserve the exact K order.
    if((u&1)==0 && c.wave%4<B) {
      const int z=(k&2)+c.wave/4;
      L.T[z][c.wave%4][0][(lc*16 + lr) ^ (lc << 1)]=t0; L.T[z][c.wave%4][1][(lc*16 + lr) ^ (lc << 1)]=t1;
      if(k<46){t0=xp[8*(k+2)]; t1=xp[8*(k+2)+4];}
    }
    if(k<47){loadw(Q,k+1);if(u==4 && k<42)loads(sn,k+2);}
    if(!(u&1))lbar();
    const int sh = 8 * (k % 6);
#pragma unroll
    for (int b = 0; b < B; b++) { const v4i bl = L.T[k&3][b][0][c.lane ^ (j << 1)], bh = L.T[k&3][b][1][c.lane ^ (j << 1)]; const uint32_t xs = L.S[b][r][4 * k + j];
#pragma unroll
      for (int m = 0; m < 2; m++) acc[m][b] = mfma_mx(P.lo[m], P.hi[m], bl, bh, acc[m][b], uint32_t(sc[m] >> sh) & 255, xs); } }
#pragma unroll
    for(int m=0;m<2;m++)
#pragma unroll
      for(int b=0;b<B;b++){
        if(!(group&1)) odd[m][b]=acc[m][b];
        else {
          acc[m][b]+=odd[m][b];
          if(!(group&2))pair[m][b]=acc[m][b];
          else {
            acc[m][b]+=pair[m][b];
            if(!(group&4))half[m][b]=acc[m][b];
            else acc[m][b]+=half[m][b];
          }
        }
      }
  }
  // Adjacent waves cover the two halves of a 32-channel quantization group.
  float act[B][4];
#pragma unroll
  for(int b=0;b<B;b++) {
    float am=0;
#pragma unroll
    for(int h=0;h<4;h++){
      act[b][h]=swiglu(acc[0][b][h],acc[1][b][h]);
      am=fmaxf(am,fabsf(act[b][h]));
    }
    am=fmaxf(am,u2f(__builtin_amdgcn_ds_bpermute((c.lane^16)*4,f2u(am))));
    am=fmaxf(am,u2f(__builtin_amdgcn_ds_bpermute((c.lane^32)*4,f2u(am))));
    if(j==0)L.maxv[c.wave][16*b+r]=am;
  }
  lbar();
#pragma unroll
  for(int b=0;b<B;b++){
    const int p=16*b+r;
    if(p<n){
      const float am=fmaxf(L.maxv[c.wave][p],L.maxv[c.wave^1][p]);
      const uint32_t code=mx_code(am);
      const float rc=mx_inv(code);
      *glb((uint32_t*)&A.mid[((g*2+sub)*A.pitch + at+p)*16+4*j])=
        fp8x4(clamp8(act[b][0]*rc),clamp8(act[b][1]*rc),clamp8(act[b][2]*rc),clamp8(act[b][3]*rc));
      if(j==0&&sub==0) { const int t = L.tok[p]; const float gm = w.dense || e == EXPERTS ? 1.0f : glb(A.gam)[t*8 + glb(A.slots->pick)[at+p]%9]; glb((uint8_t*)&A.s->meta[at+p].sc)[g]=code; if (g == 0) { glb(A.s->meta)[at+p].tk=t; glb(A.s->meta)[at+p].wt=gm; }
        int ex; (void)frexpf(gm, &ex); __scoped_atomic_fetch_max(glb(A.s->emax) + t, int(code) - 127 + ex, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); } } }
  lbar();
}

static __global__ void clear(Scratch* s,int N,const Row2* row) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<N) s->emax[i]=row[i].pos>=0?-1000:0;
  if(i<8) s->next[i][0]=0;
}

// The last workgroups of gate/up prepare the lists for down. They read
// only grouping data. Gate/up and the lists write disjoint fields.
static_assert(PF_E + PM_N * NPICK / PF_TS + 8 <= 464);
DEV void make_schedule(Read A){
  const Ctx c=pf_ctx();
  const int band=c.cta-CTAS;
  __shared__ struct {
    int cn[PF_E],bp[PF_E],ts[PF_E+1],g[4][17];
  } L;
  if(c.tid<PF_E) {
    int e=c.tid;
    auto* offs=glb(A.work.stripe)+e*A.stripes;
    const int begin=offs[band*16];
    const int end=(band+1)*16 < A.stripes ? offs[(band+1)*16] : glb(A.work.pre->count)[e];
    L.bp[e]=glb(A.work.pre->start)[e]+begin;
    L.cn[e]=end-begin;
  }
  lbar(); prefix_rd<1>(c, L.g, [&](int, int e) { return (L.cn[e] + PF_TS - 1) / PF_TS; }, [&](int, int e, int v) { L.ts[e] = v; });

  Job& job=A.s->schedule[band];
  if(c.tid==0)job.count=L.ts[PF_E];
  if(c.tid<PF_E){
    const int e=c.tid;
    int n=L.cn[e],p=L.bp[e];
    for(int k=L.ts[e];n>0;n-=PF_TS,p+=PF_TS,k++)
      job.detail[k]=(Item(e)<<32)|(min(n,PF_TS)<<18)|p;
  }
}
template<bool Select> static __global__ __launch_bounds__(512) void ug_k(const MlpW* wp, const uint8_t* x8, const uint8_t* x8s, Read A) {
  if(blockIdx.x>=CTAS) {
    make_schedule(A);
    return;
  }
  __shared__ Ug2Lds L;
  __shared__ int job;
  const Ctx c=pf_ctx();
  const MlpW w=*wp;
  if(c.tid<PF_E) {
    L.cn[c.tid]=glb(A.work.pre->count)[c.tid];
    L.off[c.tid]=glb(A.work.pre->start)[c.tid];
  }
  lbar();
  prefix_rd<1>(c,L.g,[&](int,int e){return (L.cn[pf_perm(e)]+UT-1)/UT;},[&](int,int e,int v){L.ts[e]=v;});
  const int nsh=(L.cn[256]+UT-1)/UT;
  for (int far = 0; far < 8;) {
    const int die = (c.cta + far) & 7, sd = (nsh + 7 - die) / 8;                               // the die's sets of the shared expert: die, die + 8, ..
    if (c.tid == 0) job = __scoped_atomic_fetch_add(&A.s->next[die][0], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    lbar(); const int go=(__builtin_amdgcn_readfirstlane(job)&1)*4, jb=__builtin_amdgcn_readfirstlane(job)/2, T0 = L.ts[32 * die], T1 = L.ts[32 * die + 32]; if (jb >= sd + (T1 - T0)) { far++; lbar(); continue; }
    int e = EXPERTS, k = die + 8 * jb;
    if (jb >= sd) { const int ks = T0 + jb - sd; int lo = 32 * die, hi = 32 * die + 32; while (hi - lo > 1) { const int m = (lo + hi) / 2; if (L.ts[m] <= ks) lo = m; else hi = m; } e = pf_perm(lo); k = ks - L.ts[lo]; }

    const int p0=k*UT, n=min(L.cn[e]-p0,UT), at=L.off[e]+p0;
    if(c.tid<UT) L.tok[c.tid]=glb(A.slots->pick)[at+(c.tid<n?c.tid:0)]/9;
    lbar();
    // When the weight set is wide and an expert occupies one row tile,
    // its gate weights have no immediate reuse. Keep hot and shared tiles cached.
    const bool nt=Select && L.ts[256]>=192 && L.cn[e]<=UT && e<EXPERTS;
    // Only two panels are live in a short final tile. Their matching
    // producer waves write T above. The workgroup still meets every barrier.
    static_assert(UTB==4);
    if(n<=32){
      if(nt)pf_ug2<2,true>(c,w,x8,x8s,L,A,e,at,n,go);
      else pf_ug2<2,false>(c,w,x8,x8s,L,A,e,at,n,go);
    }else{
      if(nt)pf_ug2<UTB,true>(c,w,x8,x8s,L,A,e,at,n,go);
      else pf_ug2<UTB,false>(c,w,x8,x8s,L,A,e,at,n,go);
    }

  }
}
// ---------------------------------------------------------------- 4. down: workgroup b = 32 output features for up to 1024 tokens
// wave = every 8th set (expert, up to 48 of its tokens), both row tiles (16 + 16), so weights and intermediates pass the L1 cache once. The sums of a
// (token, row) come from several waves in any order: they are kept in int32 fixed point, where the order cannot change the bits. The scale is a power of
// two from bounds that always hold: |weight x intermediate| < 512 2^emax[t], |d| <= 448 2^(scale), 32 columns a scale, at most 9 experts a token.
constexpr int PF_SETS = PF_E + PM_N * NPICK / PF_TS + 8;
// Two sums share one int64 (high x 2^32 + low, exact), and the layout spreads the 64 lanes of an add over the LDS banks..
constexpr int DP_RD=2;
DEV int dn_at(int t, int g, int h) { return (h * 8 + g) * PM_N + ((t + 4 * g) & (PM_N - 1)); }                 // token, row group of 4 (0..7), pair
struct DnLds {
  alignas(8) int64_t out[PM_N * 16];
  float st[PM_N], rd[WAVES][32], fx[32];
  Item detail[464];
};
struct PfDnW { v4i a[4], h[4]; uint8_t sa[2], sh[2]; int A, n, p; };          // sa, sh, sb: only the two scale bytes this lane needs. pf_down_k sits at 256 VGPRs: check 'VGPRs Spill: 0' after any change, 21 spills cost 90 us
struct PfDnX { v4i b[4]; uint8_t sb[2]; float g; int t; };
// One launch for all bands of 1,024 tokens. Workgroup b runs on die b % 8: the nb bands of the same 32 output rows sit on one die at the same time, so the rows' weights
// may be reused from the same L2 cache.
template<bool Packed> static __global__ __launch_bounds__(512) void large_k(const MlpW* wp, int N, Read A, Destination dst, int S, int rank, int nb,const fixed::Bounds* prepared) {
  __shared__ DnLds L; Ctx c = pf_ctx(); const MlpW w = *wp;
  // Rotate band order per source rank. The shift is constant for each
  // output tile, so its blocks still visit every band exactly once.
  const int kb = c.cta >> 3;
  c.cta = (c.cta & 7) + 8 * (kb / nb);
  const bool spread = N <= 4096;
  const int shift = spread ? ((rank * nb >> 3)) : 0;
  const int band = (kb + shift) % nb;
  N = min(N - band * PM_N, PM_N);
  const Scratch* s=A.s;

  // The existing workgroup barrier below publishes L.detail to all waves.
  const Job& job=s->schedule[band];
  const int ns=job.count;
  if(c.tid<ns)L.detail[c.tid]=job.detail[c.tid];
  const int r = c.lane & 15, j = c.lane >> 4; const int ne = w.dense ? 6 : PF_E;
  for (int i = c.tid; i < PM_N * 16; i += THREADS) L.out[i] = 0;
  for (int i = c.tid; i < N; i += THREADS) L.st[i] = ldexpf(1.0f, -glb(s->emax)[band * PM_N + i]);
  if (prepared) {
    if (c.tid < 32) L.fx[c.tid] = glb(prepared->fx)[c.cta * 32 + c.tid];
  } else {
    // row bound: the largest sum of the 8 scales of a row over all experts; wave k takes every 8th expert, lanes 0..31 one row each
    { float m = 0; if (c.lane < 32) for (int e = c.wave; e < ne; e += WAVES) { const uint64_t q = glb((const uint64_t*)(w.dn_s + size_t(e) * DNS_B + c.cta * 256))[c.lane]; float v = 0;
  #pragma unroll
        for (int i = 0; i < 8; i++) v += u2f((uint32_t(q >> (8 * i)) & 255) << 23);
        m = fmaxf(m, v); } if (c.lane < 32) L.rd[c.wave][c.lane] = m; }
    lbar();
    if (c.tid < 32) { float m = 0;
  #pragma unroll
      for (int i = 0; i < WAVES; i++) m = fmaxf(m, L.rd[i][c.tid]);
      int ex; (void)frexpf(m, &ex); L.fx[c.tid] = m > 0 ? ldexpf(1.0f, 31 - 9 - 9 - 5 - 4 - ex) : 1.0f; }              // 448 -> 9 bits twice, 32 columns -> 5, 9 experts -> 4
  }
  lbar();

  // There are 32 outputs per CTA, but existing weights use groups of 24
  // packed as 16+8. Map both 16-feature loads to those original groups.
  auto at=[&](int x) {
    int row=c.cta*32+x;
    int r24=row%24;
    return row/24*384+(r24<16?(j*16+r24)*4:256+(j*8+r24-16)*4);
  };
  int ra=Packed ? c.cta*512+c.lane : at(r), rh=Packed ? ra+256 : at(16+r);
  auto loadw = [&](PfDnW& J, int k) {
    const Item item=L.detail[k];
    const size_t e=item>>32;
    J.n=(item>>18)&63;
    J.p=item&262143;
    J.A = (J.n + 15) / 16; auto* q = glb((const v4i*)(w.dn_w + e * DNW_B)); auto* z = glb((const uint64_t*)(w.dn_s + e * DNS_B + c.cta * 256));
#pragma unroll
    for (int i = 0; i < 4; i++) { J.a[i] = q[ra + i*(Packed?64:1)]; J.h[i] = q[rh + i*(Packed?64:1)]; }
    const auto sa=z[r]>>(8*j),sh=z[16+r]>>(8*j);J.sa[0]=sa;J.sa[1]=sa>>32;J.sh[0]=sh;J.sh[1]=sh>>32;};
  auto loadx = [&](PfDnX& X, const PfDnW& J, int a) { const int i = 16 * a + r, p = J.p + (i < J.n ? i : 0); auto* m = glb((const v4i*)A.mid) + j*A.pitch+p;
#pragma unroll
    for (int k = 0; k < 4; k++) X.b[k] = m[4*k*A.pitch];
    v4i h=glb((const v4i*)s->meta)[p];
    X.sb[0]=uint32_t(h[0])>>(8*j); X.sb[1]=uint32_t(h[1])>>(8*j);
    X.g=u2f(h[2]); X.t=h[3]-band*PM_N; };
  auto loads = [&](PfDnW& J, PfDnX (&X)[PF_TS / 16], int k) { loadw(J, k);
#pragma unroll
    for (int a = 0; a < PF_TS / 16; a++) if (a < J.A) loadx(X[a], J, a); };
  if (c.wave < ns) { PfDnW J, K[DP_RD - 1]; PfDnX X[PF_TS / 16], Y[DP_RD - 1][PF_TS / 16]; loads(J, X, c.wave);
#pragma unroll
    for (int d = 0; d < DP_RD - 2; d++) if (c.wave + (d + 1) * WAVES < ns) loads(K[d], Y[d], c.wave + (d + 1) * WAVES);
    for (int k = c.wave; k < ns; k += WAVES) { const bool more = k + WAVES < ns; if (k + (DP_RD - 1) * WAVES < ns) loads(K[DP_RD - 2], Y[DP_RD - 2], k + (DP_RD - 1) * WAVES);
#pragma unroll
      for (int a = 0; a < PF_TS / 16; a++) if (a < J.A) { const PfDnX& x = X[a]; v4f u = {0, 0, 0, 0}, v = {0, 0, 0, 0};
#pragma unroll
        for (int st = 0; st < 2; st++) { const uint32_t cb = x.sb[st]; u = mfma_mx(J.a[2 * st], J.a[2 * st + 1], x.b[2 * st], x.b[2 * st + 1], u, uint32_t(J.sa[st]), cb);
          v = mfma_mx(J.h[2 * st], J.h[2 * st + 1], x.b[2 * st], x.b[2 * st + 1], v, uint32_t(J.sh[st]), cb); }
        if (16 * a + r < J.n) { const float g = x.g * L.st[x.t];
#pragma unroll
          for (int h = 0; h < 2; h++) { auto two = [&](const v4f& y, const float* f) { return int64_t(int(rintf(y[2 * h + 1] * g * f[2 * h + 1]))) * (int64_t(1) << 32) + int64_t(int(rintf(y[2 * h] * g * f[2 * h]))); };
            __scoped_atomic_fetch_add(&L.out[dn_at(x.t, j, h)], two(u, L.fx + 4 * j), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); __scoped_atomic_fetch_add(&L.out[dn_at(x.t, 4 + j, h)], two(v, L.fx + 16 + 4 * j), __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); } } }
      if (more) { J = K[0];
#pragma unroll
        for (int a = 0; a < PF_TS / 16; a++) if(a<J.A) X[a] = Y[0][a];
#pragma unroll
        for (int d = 0; d < DP_RD - 2; d++) { K[d] = K[d + 1];
#pragma unroll
          for (int a = 0; a < PF_TS / 16; a++) Y[d][a] = Y[d + 1][a]; } } } }
  lbar();

  // One aligned 16-byte write per eight BF16 features.
  // Disperse stores across owners. Every wave handles 16 of each 128
  // rows. Shifts by whole 128-row groups preserve its rows in full
  // groups. Other bands use one cyclic permutation for the whole block.
  const int source = rank + c.cta;
  const int offset = !spread ? 0 : (N % 128 == 0)
      ? (128 * ((source + c.wave) & 7)) % N
      : (S * (source & 7)) % N;
  for(int i=c.tid;i<N*4;i+=THREADS){
    const int row = i/4 + offset;
    const int t = row >= N ? row - N : row;
    const int g=i%4, tok=band*PM_N+t, owner=tok/S;
    const float q=1.0f/L.st[t];
    v4i r;
#pragma unroll
    for(int v=0;v<4;v++){
      const int k=g*8+2*v;
      const int64_t z=L.out[dn_at(t,k>>2,k>>1&1)];
      const int lo=int(z),hi=int((z-lo)>>32);
      r[v]=bf_pair(float(lo)*(q/L.fx[k]),float(hi)*(q/L.fx[k+1]));
    }
    glb((v4i*)dst.ptr[owner])[(rank*S+tok-owner*S)*(HID/8)+c.cta*4+g]=r;
  }
}
} // rd
inline void gate_up_large(const Call2& c,const Buf2& b,const MlpW* w,const Slots* slots,hipStream_t st,bool sparse=false) {
  auto A=rd::args(c,b,slots);
  rd::clear<<<(c.N+255)/256,256,0,st>>>(A.s,c.N,c.row);
  const int grid=CTAS+(c.N+1023)/1024;
  if(sparse && c.N<=1536)rd::ug_k<true><<<grid,512,0,st>>>(w,b.a8,b.a8s,A);
  else rd::ug_k<false><<<grid,512,0,st>>>(w,b.a8,b.a8s,A);
}
template<bool Packed=false,class Wire> inline void down_large(const Call2& c,const Buf2& b,const MlpW* w,const Slots* slots,
                                            const Wire& wire,hipStream_t st,const fixed::Bounds* prepared=nullptr) {
  Destination dst;
  for(int d=0;d<RANKS;d++)dst.ptr[d]=wire.peer[d].back;
  const int nb=(c.N+rd::PM_N-1)/rd::PM_N;
  rd::large_k<Packed><<<192*nb,512,0,st>>>(w,c.N,rd::args(c,b,slots),dst,c.S,c.rank,nb,prepared);
}
} // down
