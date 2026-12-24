#pragma once
#include "expert_router.h"
namespace rout {
// Narrow packed rows only. Each CTA owns exactly one job. Both jobs read
// seam_m_packed outputs. No cross-CTA dependency or completion flag.
// One wave computes the same 96 BF16 steps as one half of logits_block.
// Distribute the halves across CUs. The following pick adds them in order.
// Scratch in b.part is free after B0 and before C. Shape [2][S][256].
DEV void half_logits(int S,const __bf16* w,const __bf16* x,float* halves){
  constexpr int D=24,B=8;
  const int lane=threadIdx.x, r=lane&15, j=lane>>4;
  const int half=blockIdx.x&1, first=(blockIdx.x>>1)*16;
  const auto* a=glb((const v4i*)w + first*768 + half*6144 + lane);
  // Each group of 16 lanes supplies a different K slice. For rows
  // beyond S, reuse its first live row to avoid loading unused lines.
  // MFMA output row r only consumes inputs with lane % 16 == r.
  const int idx=r<S ? lane : j*16;
  const auto* b=glb((const v4i*)x + half*6144 + idx);
  v4f acc{};
  v4i wa[D],xb[D];
#pragma unroll
  for(int i=0;i<D;i++){wa[i]=a[64*i];xb[i]=b[64*i];}
#pragma unroll
  for(int i=0;i<96;i++){
    const auto u=wa[i%D],v=xb[i%D];
    if(i+D<96){wa[i%D]=a[64*(i+D)];xb[i%D]=b[64*(i+D)];}
    acc=mfma_bf(u,v,acc);
    if((i+1)%B==0)__builtin_amdgcn_sched_barrier(0);
  }
  if(r<S)*glb((v4f*)(halves+(half*S+r)*256+first+4*j))=acc;
}
static __global__ __launch_bounds__(128)
void publish(int S,const __bf16* w,const __bf16* x,float* halves,int rank,
                   const uint8_t* v,const uint8_t* s,wire::Destinations dst){
  if(blockIdx.x<32){
    if(threadIdx.x<64)half_logits(S,w,x,halves);
  }else wire::fan_m_block<1,128,false>(blockIdx.x-32,rank,S,v,s,dst);
}
template<class Done=NoNotify>
inline void route_publish(const Call2& c,const Buf2& b,const LayerW& w,
                          const Wire2& wire,const __bf16* packed,hipStream_t st,Done done={}){
  const int tiles=(c.S*((HID+HID/32)/16)+127)/128;
  auto* halves=reinterpret_cast<float*>(b.part);
  publish<<<32+tiles*RANKS,128,0,st>>>(c.S,packed,b.xbf,halves,c.rank,
                                       b.x8,b.x8s,wire::destinations(wire));
  pick<true,Done,true><<<(c.S+1)/2,512,0,st>>>(c.S,halves,w.rbias,c.own_pos,targets(c,wire),done,b.router_lg);
}
// Once per MoE layer before using router_packed: allocate EXPERTS*HID
// BF16 elements in packed. Leave raw weights in LayerW untouched for m12.
inline void pack(const LayerW& w, __bf16* packed, hipStream_t st) {
  pack_matrix<true><<<EXPERTS*HID/8/256,256,0,st>>>(w.router,packed,EXPERTS);
}
// Requires seam_m_packed and xbf capacity 16*ceil(S/16)*HID if packed_x.
// All modes return identical logits and IDs/weights on finite inputs.
inline void router_packed(const Call2& c, const Buf2& b, const LayerW& w,
                          const Wire2& wire, const __bf16* packed,
                          bool packed_x, hipStream_t st) {
  dim3 grid(16,(c.S+15)/16);
  if(packed_x) {
    if(c.S<=256)logits<16,1,2><<<grid,128,0,st>>>(c.S,packed,b.xbf,b.router_lg);
    else logits<12,1,2><<<grid,128,0,st>>>(c.S,packed,b.xbf,b.router_lg);
  } else logits<8,1,1><<<grid,128,0,st>>>(c.S,packed,b.xbf,b.router_lg);
  pick<<<(c.S+1)/2,512,0,st>>>(c.S,b.router_lg,w.rbias,c.own_pos,targets(c,wire));
}
}
