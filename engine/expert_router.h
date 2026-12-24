
// Router for engine2. The reduction and top-8 tie rules follow m12 pf_mlp.h.
// Raw BF16 weights [256][6144]. No temporary mailbox and no cross-CTA polling.
// Call on the same stream as wire::barrier(phase=1) before consuming the picks.
#pragma once
#include "batch.h"
#include "peer_exchange.h"
#include "mlp_router.h"
namespace rout {
template<bool Packed> __global__ __launch_bounds__(256)
void pack_matrix(const __bf16* a, __bf16* b, int n) {
  const int p=blockIdx.x*256+threadIdx.x, t=p/(HID*2)*16+p%16;
  const int k=p/64%(HID/32)*32+(p/16%4)*8;
  if (t<n) glb((v4i*)b)[p]=*glb((const v4i*)(a+t*HID+k));
}
template<int Stream,int Tiles,int Packed>
__device__ __forceinline__ void logits_block(int S, const __bf16* w, const __bf16* x, float* out) {
  static_assert(96%Stream==0 && 16%Tiles==0);
  const int lane=threadIdx.x%64, r=lane%16, j=lane/16, wave=threadIdx.x/64, h=wave%2;
  const int e0=(blockIdx.x*Tiles+wave/2)*16, t0=blockIdx.y*16;
  const int k0=h*3072+j*8, row=min(t0+r,S-1);
  auto a=glb((const v4i*)w + (Packed ? e0*768+h*6144+lane : (e0+r)*768+k0/8));
  auto b=glb((const v4i*)x + (Packed==2 ? t0*768+h*6144+lane : row*768+k0/8));
  constexpr int sa=Packed?64:4, sb=Packed==2?64:4;
  v4f acc={0,0,0,0}; v4i wa[Stream], xb[Stream];
#pragma unroll
  for (int i=0;i<Stream;i++) { wa[i]=a[sa*i]; xb[i]=b[sb*i]; }
#pragma unroll 1
  for(int q=0;q<96;q+=Stream){
    v4i na[Stream], nb[Stream];
    if(q+Stream<96) {
#pragma unroll
      for(int i=0;i<Stream;i++){na[i]=a[sa*(q+Stream+i)];nb[i]=b[sb*(q+Stream+i)];}
    }
#pragma unroll
    for(int i=0;i<Stream;i++)acc=mfma_bf(wa[i],xb[i],acc);
    if(q+Stream<96){
#pragma unroll
      for(int i=0;i<Stream;i++){wa[i]=na[i];xb[i]=nb[i];}
    }
  }
  __shared__ v4f red[Tiles][64];
  if(h) red[wave/2][lane]=acc;
  bar();
  if(!h && t0+r<S)*glb((v4f*)(out+(t0+r)*256+e0+4*j))=acc+red[wave/2][lane];
}
template<int Stream=8, int Tiles=1, int Packed=0> __global__ __launch_bounds__(128*Tiles)
void logits(int S, const __bf16* w, const __bf16* x, float* out) {
  logits_block<Stream,Tiles,Packed>(S,w,x,out);
}
struct Fan { uint32_t* ids[RANKS]; float* gam[RANKS]; };
inline Fan targets(const Call2& c, const Wire2& wire){
  Fan dst;
  for(int d=0;d<RANKS;d++){
    dst.ids[d]=wire.peer[d].ids+c.rank*c.S*8;
    dst.gam[d]=wire.peer[d].gam+c.rank*c.S*8;
  }
  return dst;
}
// Count keys above this lane by exchanging all XOR partners. For each
// distance the highest changed bit says which lane has the lower ID.
// Use a strict comparison against k-1 to include equal keys at lower IDs.
template<int I,int N> DEV int higher(uint32_t k,uint32_t other,int lane){
  constexpr int h=1<<(31-__builtin_clz(unsigned(I)));
  const uint32_t v=__builtin_amdgcn_ds_swizzle(I<32?k:other,31|((I&31)<<10));
  const int contributes=v > k-uint32_t((lane&h)!=0);
  if constexpr(I+1==N)return contributes;
  else return contributes+higher<I+1,N>(k,other,lane);
}
template<int N> DEV uint64_t ranked8(uint32_t k){
  static_assert(N==32 || N==64);
  const int lane=threadIdx.x&63;
  uint32_t other=0;
  if constexpr(N==64)other=__builtin_amdgcn_ds_bpermute((lane^32)*4,k);
  // k=0 wraps k-1 to UINT_MAX, so add back all lower IDs.
  int rank=higher<1,N>(k,other,lane) + (k==0 ? lane : 0);
  return __builtin_amdgcn_ballot_w64(rank<8 && lane<N);
}
struct NoNotify { __device__ __forceinline__ void operator()() const {} };
template<bool Fanout=true,class Done=NoNotify,bool Merge=false> __global__ __launch_bounds__(512)
void pick(int S, const float* lg, const float* bias, const int32_t* pos, Fan dst, Done done={},float* merged=nullptr) {
  const int tid=threadIdx.x, lane=tid%64, h=tid/256, e=tid%256, t=blockIdx.x*2+h;
  __shared__ uint32_t ck[2][32],ce[2][32]; __shared__ float cs[2][32];
  float score=0;
  if constexpr(Merge){
    if(t<S){
      const int i=t*256+e;
      score=glb(lg)[i]+glb(lg)[i+S*256];
      glb(merged)[i]=score;
    }
  }
  const bool live=t<S && glb(pos)[t]>=0;
  if(live){
    if constexpr(!Merge)score=glb(lg)[t*256+e];
    float p=1.f/(1.f+__expf(-score));
    const uint32_t key=order_key(p+glb(bias)[e]);
    const uint64_t m=ranked8<64>(key);
    if(m>>lane&1){
      int a=e/64*8+mask_index(m);
      ck[h][a]=key;ce[h][a]=e;cs[h][a]=p;
    }
  }
  bar();
  if(e<64 && t<S){
    uint32_t id=0; float wt=0;
    if(live){
      int i=lane&31;
      uint64_t m=ranked8<32>(ck[h][i]);
      bool on=(m>>lane)&1;
      float v=on ? cs[h][i]:0.f;
      float g=v/wave_red(v,64,OpAdd())*2.5f;
      if(on){id=ce[h][i];wt=g;}
      if(on){
        const int offset=t*8+mask_index(m);
#pragma unroll
        for(int d=0;d<(Fanout?RANKS:1);d++){glb(dst.ids[d])[offset]=id;glb(dst.gam[d])[offset]=wt;}
      }
    } else if(lane<8){
#pragma unroll
      for(int d=0;d<(Fanout?RANKS:1);d++){glb(dst.ids[d])[t*8+lane]=0;glb(dst.gam[d])[t*8+lane]=0;}
    }
  }
  done();
}
inline void router(const Call2& c,const Buf2& b,const LayerW& w,const Wire2& wire,hipStream_t st) {
  logits<8,1,0><<<dim3(16,(c.S+15)/16),128,0,st>>>(c.S,w.router,b.xbf,b.router_lg);
  pick<<<(c.S+1)/2,512,0,st>>>(c.S,b.router_lg,w.rbias,c.own_pos,targets(c,wire));
}
}
#include "rout_groups.h"
