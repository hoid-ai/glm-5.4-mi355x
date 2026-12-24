// 1..64-row down projection for engine2. AMD gfx950.
// Same packed weights as mlp.h. Slots encode actual picks only.
// Each CTA covers 24 features x all rows. One wave loads one expert tile once
// for up to 16 selected rows. Both the 16 and the 8 feature halves use the
// same activation. LDS has one writer per (row,pick,feature) and no atomics.
// X8 is not needed here. mid/mids are indexed by 9*row+pick even for dense.
// Launch the wire barrier on this stream after the last remote write kernel.
#pragma once
#include "mlp.h"
#include "batch.h"
#include "expert_routes.h"

namespace down {

struct Destination { __bf16* ptr[RANKS]; };
struct Tile {
  v4i a[4], h[4], x[4];
  uint64_t sa, sh, sx;
  int pick;
  float weight;
};
struct DownShared {
  uint32_t slot[320], pick[576];
  int count, valid[64];
  float weight[512];
  v4f part[64 * 9 * 6];
};

DEV Tile fetch(const MlpW& w, const uint8_t* mid, const uint8_t* mids,
               const DownShared& sm, int index, int tile, int lane) {
  const int r=lane&15, j=lane>>4;
  const uint32_t u=sm.slot[index];
  const int n=(u>>9)&31, offset=u>>14;
  const size_t expert=u&511;
  const int p=sm.pick[offset+(r<n?r:0)], k=p%9;
  auto* a=glb((const v4i*)(w.dn_w+expert*DNW_B+tile*6144));
  auto* s=glb((const uint64_t*)(w.dn_s+expert*DNS_B+tile*192));
  auto* x=glb((const v4i*)(mid+p*256));
  Tile d;
  d.pick=r<n?p:-1;
  d.weight=w.dense||k==8?1.0f:sm.weight[(p/9)*8+k];
  d.sa=s[r]>>(8*j);
  d.sh=s[16+(r&7)]>>(8*j);
  d.sx=glb((const uint64_t*)mids)[p]>>(8*j);
#pragma unroll
  for(int m=0;m<4;m++){
    d.a[m]=a[lane*4+m];
    d.h[m]=a[256+(j*8+(r&7))*4+m];
    d.x[m]=x[4*m+j];
  }
  return d;
}

DEV void project(const Tile& d, DownShared& sm, int j) {
  v4f a={}, h={};
#pragma unroll
  for(int i=0;i<2;i++){
    uint32_t sa=(d.sa>>(32*i))&255, sh=(d.sh>>(32*i))&255, sx=(d.sx>>(32*i))&255;
    a=mfma_mx(d.a[i*2],d.a[i*2+1],d.x[i*2],d.x[i*2+1],a,sa,sx);
    h=mfma_mx(d.h[i*2],d.h[i*2+1],d.x[i*2],d.x[i*2+1],h,sh,sx);
  }
  if(d.pick>=0){
    sm.part[d.pick*6+j]=a*d.weight;
    if(j<2) sm.part[d.pick*6+4+j]=h*d.weight;
  }
}

template<int Unroll>
static __global__ __launch_bounds__(512) void down_k(int N, int S, int rank, const Row2* row,
        const uint8_t* mid, const uint8_t* mids, const float* gamma,
        const MlpW* weights, const Slots* slots, Destination outputs) {
  __shared__ DownShared sm;
  const int t=threadIdx.x, tile=blockIdx.x;
  const MlpW w=*weights;
  // At most 257 nonempty experts plus one extra set per 16 rows.
  if(t==0) sm.count=glb(slots)->slot_count;
  if(t<320) sm.slot[t]=glb(slots->slot)[t];
  if(t<N) sm.valid[t]=glb(row)[t].pos>=0;
  if(!w.dense && t<N*8) sm.weight[t]=glb(gamma)[t];
  for(int p=t;p<N*9;p+=512) sm.pick[p]=glb(slots->pick)[p];
  __syncthreads();
  const int n=__builtin_amdgcn_readfirstlane(sm.count);
  for(int i=t/64;i<n;i+=Unroll*8) {
    Tile d[Unroll];
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) d[u]=fetch(w,mid,mids,sm,i+u*8,tile,t%64);
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) project(d[u],sm,(t%64)/16);
  }
  __syncthreads();
  if(t<6*N){
    const int token=t/6, j=t%6;
    v4f y={};
    if(sm.valid[token]){
#pragma unroll
      for(int k=0;k<9;k++)
        if(k<6||!w.dense)y+=sm.part[(token*9+k)*6+j];
    }
    const int dst=token/S;
    auto* out=glb((uint32_t*)outputs.ptr[dst])+
              ((rank*S+token-dst*S)*HID+tile*24+j*4)/2;
    out[0]=bf_pair(y[0],y[1]);
    out[1]=bf_pair(y[2],y[3]);
  }
}

// Pass Wire2, N=8*S including padding, 0<N<=64, rank in 0..7. The caller owns launch-error checks.
template<class Wire> inline void down(const Call2& c, const Buf2& b, const MlpW* w, const Slots* slots,
                 const Wire& wire, hipStream_t stream) {
  Destination dst;
  for(int d=0;d<8;d++)dst.ptr[d]=wire.peer[d].back;
  down_k<2><<<256,512,0,stream>>>(c.N,c.S,c.rank,c.row,b.mid,b.mids,b.gam,w,slots,dst);
}
}
