#ifndef E2_GROUP8
#define E2_GROUP8 0
#endif
// engine/gate_ug.h: stage 12, gate / up of the experts for a call of 1 .. 64 rows (tokens of any users); at most 1,024 sets (32 rounds of 32 a die; 64 rows need <= 293). Every (expert, up to 16 of its rows) = a SET.
// In : x8 [T][6144] E4M3, x8s [T][192] scale codes; Slots, 1..16 rows a set, no empty set. Out: mid[row * 9 + k][256] E4M3, midc[row * 9 + k][8] (k = 8: shared expert).
// Bits: = pf_ug_k (m12's READER). m12's decode kernel adds in another order.
// Arithmetic order = pf_ug_k (m12's reader): same bits. Weights: packed stream of mlp.h.
// The 256 workgroups each own 32 columns of an expert. Give each group
// about the same number of sets so a final partial round occupies more CUs.
// For 33 sets use 17 slots in two rounds, instead of one 32-slot round plus
// one nearly empty round. All eight waves preserve the original K grouping.
#pragma once
#include "batch.h"
#include "rout_groups.h"
#include "mlp.h"                                                                    // m12: MlpW, mfma_mx, swiglu, mx_code
#include "expert_routes.h"                                                            // struct Slots { slot_count; slot[] = expert | n << 9 | offset << 14; pick[] = row * 9 + k }
#pragma clang fp contract(off)
namespace gate {
constexpr int UR_SLOTS = sizeof(Slots::slot) / 4;
#ifndef UR_W
#define UR_W 2                                                                      // steps of weights a batch; 6 steps a wave
#endif
static_assert(6 % UR_W == 0, "a wave owns 6 steps");
struct UrLds { uint32_t s[40]; uint32_t p[40][16]; alignas(16) float red[8][4][64][4];  };
struct UrW { v4i lo[UR_W][4], hi[UR_W][4]; };
template <int Dummy = 0,bool Joint=false> __global__ __launch_bounds__(THREADS) void ug_rows_k(const MlpW* wp, const uint8_t* x8, const uint8_t* x8s, const Slots* U, uint8_t (*mid)[256], uint8_t (*midc)[8],int N=0,const Row2* row=nullptr,const uint32_t* ids=nullptr,Slots* publish=nullptr) {
  __shared__ UrLds L; Ctx c{}; c.cta = blockIdx.x; c.tid = threadIdx.x; c.lane = c.tid & 63; c.wave = __builtin_amdgcn_readfirstlane(c.tid >> 6); const MlpW w = *wp;
  __shared__ rout::LocalSlots local;
  if constexpr(Joint)rout::make_groups<true,true>(N,row,ids,&local,w.dense,{},publish);
  const int all=Joint ? local.slot_count : glb(U)->slot_count;
  const int i0=all<=24 ? c.cta/8 : c.cta%32;
  const int g=all<=24 ? c.cta%8 : c.cta/32;
  const int rounds=max(1,(all+31)/32);
  const int per=(all+rounds-1)/rounds;
  if(i0>=per)return;
  // my sets: one more hop (slot, then its picks), 16 threads a set; 512 threads = 32 rounds = 1,024 sets

  { const int k = c.tid >> 4, u = k * per + i0; uint32_t v = 0; if (u < UR_SLOTS && u < all) { v = Joint ? local.slot[u] : glb(U->slot)[u]; const int i = c.tid & 15, n = v >> 9 & 31, o = v >> 14; L.p[k][i] = i < n ? (Joint ? local.pick[o+i] : glb(U->pick)[o+i]) : 0; } if ((c.tid & 15) == 0) L.s[k] = v; }
  lbar();
  const int nset = all, r = c.lane & 15, j = c.lane >> 4, q = c.wave >> 1, h = c.wave & 1; if (i0 >= nset) return;
  auto wbase = [&](int k) { return glb((const v4i*)(w.ug_w + size_t(L.s[k] & 511) * UGW_B + size_t(g) * 4 * 98304)) + q * 6144 + h * 768 + c.lane; };
  auto fetch = [&](UrW& P, GLB const v4i* b, int s0) {
#pragma unroll
    for (int k = 0; k < UR_W; k++)
#pragma unroll
      for (int m = 0; m < 4; m++) { P.lo[k][m] = __builtin_nontemporal_load(b+m * 1536 + (s0 + k) * 128); P.hi[k][m] = __builtin_nontemporal_load(b+m * 1536 + (s0 + k) * 128 + 64); } };
  UrW P; auto* b = wbase(0); fetch(P, b, 0);
  for (int k = 0; k * per + i0 < nset; k++) {
    const bool more = (k + 1) * per + i0 < nset; const int sv = __builtin_amdgcn_readfirstlane(int(L.s[k])), n = sv >> 9 & 31, e = sv & 511;
    const int t = L.p[k][r < n ? r : 0] / 9; v4i bl[6], bh[6]; uint64_t sc[4], xs = 0; v4f acc[4]; uint32_t v[6];
    { auto* sb = glb((const uint64_t*)(w.ug_s + size_t(e) * UGS_B + size_t(g) * 4 * 4096)) + q * 512 + h * 64 + c.lane;
#pragma unroll
      for (int m = 0; m < 4; m++) { sc[m] = sb[m * 128]; acc[m] = v4f{0, 0, 0, 0}; } }
    { auto* xp = glb((const v4i*)(x8 + size_t(t) * HID + (2 * q + h) * 768)) + j; auto* z = glb((const uint32_t*)(x8s + size_t(t) * (HID / 32) + (2 * q + h) * 24));
#pragma unroll
      for (int i = 0; i < 6; i++) { bl[i] = xp[i * 8]; bh[i] = xp[i * 8 + 4]; v[i] = z[i]; } }
#pragma unroll
    for (int i = 0; i < 6; i++) xs |= uint64_t(v[i] >> (8 * j) & 255) << (8 * i);
    auto* nb = more ? wbase(k + 1) : b;
#pragma unroll
    for (int s0 = 0; s0 < 6; s0 += UR_W) { UrW Q;
      if (s0 + UR_W < 6) fetch(Q, b, s0 + UR_W); else if (more) fetch(Q, nb, 0);
#pragma unroll
      for (int d = 0; d < UR_W; d++)
#pragma unroll
        for (int m = 0; m < 4; m++) acc[m] = mfma_mx(P.lo[d][m], P.hi[d][m], bl[s0 + d], bh[s0 + d], acc[m], uint32_t(sc[m] >> (8 * (s0 + d))) & 255, uint32_t(xs >> (8 * (s0 + d))) & 255);
      if (s0 + UR_W < 6 || more) P = Q; }
    b = nb;
#pragma unroll
    for(int m=0;m<4;m++) *(v4f*)L.red[c.wave][m][c.lane]=acc[m];
    lbar();
    // Eight neighboring lanes own one 32-value quantization group.
    // The active mask always includes every lane of a participating group.
    if(c.tid<8*n){
      const int p=c.tid>>3,wd=c.tid&7,tl=wd>>2,ln=(wd&3)*16+p,to=L.p[k][p];
      auto sum4=[&](int m){auto X=[&](int i){return *(v4f*)L.red[i][m][ln];};
        return ((X(0)+X(1))+(X(2)+X(3))) + ((X(4)+X(5))+(X(6)+X(7)));};
      v4f g4=sum4(tl), u4=sum4(tl+2);
      float f[4],am=0;
#pragma unroll
      for(int i=0;i<4;i++){f[i]=swiglu(g4[i],u4[i]);am=fmaxf(am,fabsf(f[i]));}
#pragma unroll
      for(int x=1;x<8;x*=2)am=fmaxf(am,u2f(__builtin_amdgcn_ds_bpermute((c.lane^x)*4,f2u(am))));
      uint32_t code=mx_code(am);float rc=mx_inv(code);
      glb((uint32_t*)&mid[to][g*32])[wd]=fp8x4(clamp8(f[0]*rc),clamp8(f[1]*rc),clamp8(f[2]*rc),clamp8(f[3]*rc));
      if(wd==0)glb(&midc[to][0])[g]=code;
    }
    lbar(); }
}
// w: this layer's MlpW in GPU memory. In: b.a8, b.a8s, slots. Out: b.mid[row * 9 + k][256], b.mids[row * 9 + k][8].
inline void gate_up(const Call2& c, const Buf2& b, const MlpW* w, const Slots* slots, hipStream_t st) {
  (void)c; ug_rows_k<><<<256, THREADS, 0, st>>>(w, b.a8, b.a8s, slots, (uint8_t (*)[256])b.mid, (uint8_t (*)[8])b.mids); }
// N<=64 only. The caller has already synchronized the router outputs.
}
namespace ug8 {// One wave handles the 64 candidate edges in an 8-row call.
// Eight ballots identify equal routed experts without 256 atomic bins.
// A stable first-lane order replaces expert order. Reduction still uses
// the original token and expert position, never the slot ordinal.
template<class T>
__device__ __forceinline__ void group8(const Row2* row,const uint32_t* ids,T* dst,bool dense,Slots* pub) {
  const int lane=threadIdx.x;
  if(lane<64){
    const int r=lane/8,k=lane%8;
    bool live=glb(row)[r].pos>=0, keep=live&&(!dense||k<6);
    int e=keep?(dense?k:int(glb(ids)[lane])):0;
    uint64_t peers=__builtin_amdgcn_ballot_w64(keep);
#pragma unroll
    for(int b=0;b<8;b++){
      bool bit=(e>>b)&1;
      uint64_t set=__builtin_amdgcn_ballot_w64(bit);
      peers&=bit?set:~set;
    }
    uint64_t prior=(uint64_t(1)<<lane)-1;
    int idx=__builtin_popcountll(peers&prior);
    bool lead=keep&&idx==0;
    uint64_t starts=__builtin_amdgcn_ballot_w64(lead);
    int n=lead?__builtin_popcountll(peers):0;
    unsigned end=rout::scan64(n,lane);
    uint32_t own=end-n;
    int start=__builtin_amdgcn_ds_bpermute(4*__builtin_ctzll(peers|(!keep)),own);
    int count=__builtin_popcountll(starts);
    uint64_t shared=__builtin_amdgcn_ballot_w64(live&&!dense&&!k);
    int total=__builtin_amdgcn_ds_bpermute(63*4,end);
    if(lane==0){
      int all=count+int(shared!=0);
      dst->slot_count=all;
      if(!blockIdx.x)glb(pub)->slot_count=all;
      if(shared){
        uint32_t v=256|(__builtin_popcountll(shared)<<9)|(total<<14);
        dst->slot[count]=v;
        if(!blockIdx.x)glb(pub->slot)[count]=v;
      }
    }
    if(lead){
      int loc=__builtin_popcountll(prior&starts);
      uint32_t v=e|(n<<9)|(own<<14);
      dst->slot[loc]=v;
      if(!blockIdx.x)glb(pub->slot)[loc]=v;
    }
    if(keep){
      dst->pick[start+idx]=9*r+k;
      if(!blockIdx.x)glb(pub->pick)[start+idx]=9*r+k;
    }
    if(live&&!dense&&!k){
      int off=total+__builtin_popcountll(prior&shared);
      dst->pick[off]=9*r+8;
      if(!blockIdx.x)glb(pub->pick)[off]=9*r+8;
    }
  }
  __syncthreads();
}

constexpr int UR_SLOTS = sizeof(Slots::slot) / 4;
#ifndef UR_W
#define UR_W 2                                                                      // steps of weights a batch; 6 steps a wave
#endif
static_assert(6 % UR_W == 0, "a wave owns 6 steps");
// Opt-in for the fused grouping path. Keep a single buffer when reading
// the separate global schedule. Arithmetic and output layout are unchanged.
#ifndef E2_GATE2
#define E2_GATE2 0
#endif
template<bool Pipe> struct UrLds {
  uint32_t s[Pipe ? 1 : 40], p[Pipe ? 1 : 40][16];
  alignas(16) float red[Pipe ? 2 : 1][8][4][64][4];
};
struct UrW { v4i lo[UR_W][4], hi[UR_W][4]; };
template <int Dummy = 0,bool Joint=false> __global__ __launch_bounds__(THREADS) void ug_rows_k(const MlpW* wp, const uint8_t* x8, const uint8_t* x8s, const Slots* U, uint8_t (*mid)[256], uint8_t (*midc)[8],int N=0,const Row2* row=nullptr,const uint32_t* ids=nullptr,Slots* publish=nullptr) {
  constexpr bool Pipe = Joint;
  __shared__ UrLds<Pipe> L;
  Ctx c{}; c.cta = blockIdx.x; c.tid = threadIdx.x; c.lane = c.tid & 63;
  // Permute the eight K ranges, keeping their logical reduction index.
  c.wave = __builtin_amdgcn_readfirstlane((c.tid >> 6) ^ (Pipe ? (c.cta & 7) : 0));
  const MlpW w = *wp;
  struct Compact {uint32_t slot_count,slot[129],pick[144];};
  __shared__ Compact local;
  if constexpr(Joint)group8(row,ids,&local,w.dense,publish);
  const int all=Joint ? local.slot_count : glb(U)->slot_count;
  const int i0=all<=24 ? c.cta/8 : c.cta%32;
  const int g=all<=24 ? c.cta%8 : c.cta/32;
  const int rounds=max(1,(all+31)/32);
  const int per=(all+rounds-1)/rounds;
  if(i0>=per)return;
  // Joint already publishes all slots and picks to shared memory.
  if constexpr (!Pipe) {
    int k = c.tid >> 4, u = k * per + i0;
    uint32_t v = 0;
    if (u < UR_SLOTS && u < all) {
      v = Joint ? local.slot[u] : glb(U->slot)[u];
      int i = c.tid & 15, n = v >> 9 & 31, o = v >> 14;
      L.p[k][i] = i < n ? (Joint ? local.pick[o+i] : glb(U->pick)[o+i]) : 0;
    }
    if ((c.tid & 15) == 0) L.s[k] = v;
    lbar();
  }
  auto slot = [&](int k) {
    if constexpr (Pipe) return local.slot[k*per+i0];
    else return L.s[k];
  };
  auto pick = [&](int k, int sv, int i) {
    if constexpr (Pipe) return local.pick[(sv>>14)+i];
    else return L.p[k][i];
  };
  const int nset = all, r = c.lane & 15, j = c.lane >> 4, q = c.wave >> 1, h = c.wave & 1; if (i0 >= nset) return;
  auto wbase = [&](int k) { return glb((const v4i*)(w.ug_w + size_t(slot(k) & 511) * UGW_B + size_t(g) * 4 * 98304)) + q * 6144 + h * 768 + c.lane; };
  auto fetch = [&](UrW& P, GLB const v4i* b, int s0) {
#pragma unroll
    for (int k = 0; k < UR_W; k++)
#pragma unroll
      for (int m = 0; m < 4; m++) { P.lo[k][m] = __builtin_nontemporal_load(b+m * 1536 + (s0 + k) * 128); P.hi[k][m] = __builtin_nontemporal_load(b+m * 1536 + (s0 + k) * 128 + 64); } };
  UrW P; auto* b = wbase(0); fetch(P, b, 0);
  for (int k = 0; k * per + i0 < nset; k++) {
    const bool more = (k + 1) * per + i0 < nset; const int sv = __builtin_amdgcn_readfirstlane(int(slot(k))), n = sv >> 9 & 31, e = sv & 511;
    const int t = pick(k,sv,r < n ? r : 0) / 9; v4i bl[6], bh[6]; uint64_t sc[4], xs = 0; v4f acc[4]; uint32_t v[6];
    { auto* sb = glb((const uint64_t*)(w.ug_s + size_t(e) * UGS_B + size_t(g) * 4 * 4096)) + q * 512 + h * 64 + c.lane;
#pragma unroll
      for (int m = 0; m < 4; m++) { sc[m] = sb[m * 128]; acc[m] = v4f{0, 0, 0, 0}; } }
    { auto* xp = glb((const v4i*)(x8 + size_t(t) * HID + (2 * q + h) * 768)) + j; auto* z = glb((const uint32_t*)(x8s + size_t(t) * (HID / 32) + (2 * q + h) * 24));
#pragma unroll
      for (int i = 0; i < 6; i++) { bl[i] = xp[i * 8]; bh[i] = xp[i * 8 + 4]; v[i] = z[i]; } }
#pragma unroll
    for (int i = 0; i < 6; i++) xs |= uint64_t(v[i] >> (8 * j) & 255) << (8 * i);
    auto* nb = more ? wbase(k + 1) : b;
#pragma unroll
    for (int s0 = 0; s0 < 6; s0 += UR_W) { UrW Q;
      if (s0 + UR_W < 6) fetch(Q, b, s0 + UR_W); else if (more) fetch(Q, nb, 0);
#pragma unroll
      for (int d = 0; d < UR_W; d++)
#pragma unroll
        for (int m = 0; m < 4; m++) acc[m] = mfma_mx(P.lo[d][m], P.hi[d][m], bl[s0 + d], bh[s0 + d], acc[m], uint32_t(sc[m] >> (8 * (s0 + d))) & 255, uint32_t(xs >> (8 * (s0 + d))) & 255);
      if (s0 + UR_W < 6 || more) P = Q; }
    b = nb;
#pragma unroll
    for(int m=0;m<4;m++) *(v4f*)L.red[Pipe ? (k&1) : 0][c.wave][m][c.lane]=acc[m];
    lbar();
    // Eight neighboring lanes own one 32-value quantization group.
    // The active mask always includes every lane of a participating group.
    if(c.tid<8*n){
      const int p=c.tid>>3,wd=c.tid&7,tl=wd>>2,ln=(wd&3)*16+p,to=pick(k,sv,p);
      auto sum4=[&](int m){auto X=[&](int i){return *(v4f*)L.red[Pipe ? (k&1) : 0][i][m][ln];};
        return ((X(0)+X(1))+(X(2)+X(3))) + ((X(4)+X(5))+(X(6)+X(7)));};
      v4f g4=sum4(tl), u4=sum4(tl+2);
      float f[4],am=0;
#pragma unroll
      for(int i=0;i<4;i++){f[i]=swiglu(g4[i],u4[i]);am=fmaxf(am,fabsf(f[i]));}
#pragma unroll
      for(int x=1;x<8;x*=2)am=fmaxf(am,u2f(__builtin_amdgcn_ds_bpermute((c.lane^x)*4,f2u(am))));
      uint32_t code=mx_code(am);float rc=mx_inv(code);
      glb((uint32_t*)&mid[to][g*32])[wd]=fp8x4(clamp8(f[0]*rc),clamp8(f[1]*rc),clamp8(f[2]*rc),clamp8(f[3]*rc));
      if(wd==0)glb(&midc[to][0])[g]=code;
    }
    // Pipe alternates reduction buffers. The next post-store barrier is
    // also a fence for these reads before the same buffer is reused at k+2.
    if constexpr (!Pipe) lbar();
  }
}
// w: this layer's MlpW in GPU memory. In: b.a8, b.a8s, slots. Out: b.mid[row * 9 + k][256], b.mids[row * 9 + k][8].
inline void gate_up(const Call2& c, const Buf2& b, const MlpW* w, const Slots* slots, hipStream_t st) {
  (void)c; ug_rows_k<><<<256, THREADS, 0, st>>>(w, b.a8, b.a8s, slots, (uint8_t (*)[256])b.mid, (uint8_t (*)[8])b.mids); }
// N<=64 only. The caller has already synchronized the router outputs.
inline void group_gate(const Call2& c,const Buf2& b,const MlpW* w,Slots* slots,hipStream_t st){
  ug_rows_k<0,true><<<CTAS,THREADS,0,st>>>(w,b.a8,b.a8s,nullptr,(uint8_t (*)[256])b.mid,
      (uint8_t (*)[8])b.mids,c.N,c.row,b.ids,slots);
}
}   // namespace ug8

namespace gate {
inline void group_gate(const Call2& c,const Buf2& b,const MlpW* w,Slots* slots,hipStream_t st){
  if(E2_GROUP8 && c.N==8)return ug8::group_gate(c,b,w,slots,st);
  ug_rows_k<0,true><<<CTAS,THREADS,0,st>>>(w,b.a8,b.a8s,nullptr,(uint8_t (*)[256])b.mid,
      (uint8_t (*)[8])b.mids,c.N,c.row,b.ids,slots);
}
}   // namespace
