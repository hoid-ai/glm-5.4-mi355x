#pragma once
#include "rout_packed.h"
namespace wire {
// y selects 16 owner rows as in router_packed. X jobs 0..15 write the
// packed logits. All others fan out each activation + scale exactly once
// to every rank; excess jobs return on the vector bound.
template<int Stream, bool Vector>
__global__ __launch_bounds__(128)
void distribute(int S,const __bf16* w,const __bf16* x,float* out,int rank,
                const uint8_t* v,const uint8_t* s,Destinations dst){
  constexpr int Run=4;
  if(blockIdx.x<16)rout::logits_block<Stream,1,2>(S,w,x,out);
  else {
    // Per 16 rows: 6,336 vectors, at most 13 sets of 4 x 128,
    // each replicated to all 8 destinations. A CTA handles one
    // destination. Compute indices globally and skip the tail.
    constexpr int peers=RANKS;
    const int j=blockIdx.y*104+blockIdx.x-16;
    const int line=j/peers;
    const int from=rank+line+j%peers;
    const int count=S*(HID/16),nscales=S*(HID/32/16);
    #pragma unroll
    for(int l=0;l<Run;l++){
      int i=(line*Run+l)*128+threadIdx.x;
      if(i>=count+nscales)continue;
      bool scale=i>=count;
      i-=scale?count:0;
      const Words a=*glb(reinterpret_cast<const Words*>(scale?s:v)+i);
      int pos=(scale?nscales:count)*rank+i;
      const int r=from%RANKS;
      auto* p=glb(reinterpret_cast<uint64_t*>(scale?dst.s[r]:dst.v[r])+2*pos);
      if constexpr(Vector)*reinterpret_cast<GLB Words*>(p)=a;
      else {
        __scoped_atomic_store_n(p,a[0],__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(p+1,a[1],__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
      }
    }
  }
}
inline void route_wide(const Call2& c,const Buf2& b,const LayerW& w,
                       const Wire2& wire,const __bf16* packed,hipStream_t st){
  static_assert(HID==6144 && RANKS==8);
  const dim3 grid(16+104,(c.S+15)/16);
  auto go=[&](auto fn){
    fn<<<grid,128,0,st>>>(c.S,packed,b.xbf,b.router_lg,c.rank,b.x8,b.x8s,destinations(wire));
  };
  if(c.S<128)go(distribute<16,true>);
  else go(distribute<8,true>);
  rout::pick<<<(c.S+1)/2,512,0,st>>>(c.S,b.router_lg,w.rbias,c.own_pos,rout::targets(c,wire));
}
}
