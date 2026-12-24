// Exact small-row variant of expert_down.h, using the same fixed-point
// rounding as pf_down_k. No per-row padding elements are read. Scratch in b.part.
// Must use after ::gate_up (position = token * 9 + pick).
#pragma once
#include "expert_down.h"
namespace down {
namespace fixed {
struct Bounds { float fx[HID]; };

// One workgroup per 16 output features. 32 independent expert stripes.
// The scale order of each sum is that of pf_down_k. Max over stripes is exact.
static __global__ __launch_bounds__(512) void bounds_k(const MlpW* wp, Bounds* z, MlpW host){
  __shared__ float stripe[32][16];
  int t=threadIdx.x, h=blockIdx.x*16+t%16;
  float maxv=0;
  MlpW w=wp?*wp:host;
#pragma unroll
  for(int i=0;i<9;i++) {
    int e=t/16+32*i;
    if(e<(w.dense?6:257)){
      uint64_t code=glb((const uint64_t*)w.dn_s)[e*HID+h];
      float v=0;
#pragma unroll
      for(int g=0;g<8;g++) v+=u2f((uint32_t(code>>(g*8))&255)<<23);
      maxv=fmaxf(maxv,v);
    }
  }
  stripe[t/16][t%16]=maxv;
  __syncthreads();
  if(t<16) {
    float m=0;
#pragma unroll
    for(int i=0;i<32;i++)m=fmaxf(m,stripe[i][t]);
    int ex; (void)frexpf(m,&ex);
    z->fx[h]=m>0?ldexpf(1.0f,4-ex):1.0f;
  }
}
struct Scale { float st[64]; float fx[24]; };
DEV void project(const Tile& d, DownShared& sm, int j, const Scale& scale) {
  v4f a={}, h={};
#pragma unroll
  for(int i=0;i<2;i++){
    uint32_t sa=(d.sa>>(32*i))&255, sh=(d.sh>>(32*i))&255, sx=(d.sx>>(32*i))&255;
    a=mfma_mx(d.a[i*2],d.a[i*2+1],d.x[i*2],d.x[i*2+1],a,sa,sx);
    h=mfma_mx(d.h[i*2],d.h[i*2+1],d.x[i*2],d.x[i*2+1],h,sh,sx);
  }
  if(d.pick>=0){
    float g=d.weight*scale.st[d.pick/9]; sm.part[d.pick*6+j]=a*g;
    if(j<2) sm.part[d.pick*6+4+j]=h*g;
  }
}

template<int Unroll>
static __global__ __launch_bounds__(512) void down_k(int N, int S, int rank, const Row2* row,
        const uint8_t* mid, const uint8_t* mids, const float* gamma,
        const MlpW* weights, const Slots* slots, Destination outputs, const Bounds* z) {
  __shared__ DownShared sm; __shared__ Scale scale;
  const int t=threadIdx.x, tile=blockIdx.x;
  const MlpW w=*weights;
  // At most 257 nonempty experts plus one extra set per 16 rows.
  if(t==0) sm.count=glb(slots)->slot_count;
  if(t<320) sm.slot[t]=glb(slots->slot)[t];
  if(t<N) sm.valid[t]=glb(row)[t].pos>=0;
  if(!w.dense && t<N*8) sm.weight[t]=glb(gamma)[t];
  for(int p=t;p<N*9;p+=512) sm.pick[p]=glb(slots->pick)[p];
  __syncthreads();
  if(t<24)scale.fx[t]=z->fx[tile*24+t];
  // Eight lanes a token. The last lane covers both pick 7 and the shared expert.
  if(t<N*8){
    const int r=t/8;
    int ex=-1000;
#pragma unroll
    for(int it=0;it<2;it++) {
      int k=(t%8)+8*it;
      if(sm.valid[r] && k<(w.dense?6:9)) {
        uint64_t codes=glb((const uint64_t*)mids)[9*r+k];
        float gm=w.dense||k==8?1.0f:sm.weight[r*8+k];
        int power; (void)frexpf(gm,&power);
#pragma unroll
        for(int j=0;j<8;j++)ex=max(ex,int((codes>>(8*j))&255)-127+power);
      }
    }
#pragma unroll
    for(int k=4;k;k/=2)ex=max(ex,__shfl_xor(ex,k,8));
    if(!(t%8))scale.st[r]=sm.valid[r]?ldexpf(1.0f,-ex):1.0f;
  }
  __syncthreads();
  const int n=__builtin_amdgcn_readfirstlane(sm.count);
  for(int i=t/64;i<n;i+=Unroll*8) {
    Tile d[Unroll];
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) d[u]=fetch(w,mid,mids,sm,i+u*8,tile,t%64);
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) project(d[u],sm,(t%64)/16,scale);
  }
  __syncthreads();
  if(t<6*N){
    const int token=t/6, j=t%6;
    v4f y={};
    if(sm.valid[token]){
#pragma unroll
      for(int v=0;v<4;v++){
        int sum=0;
        float fx=scale.fx[j*4+v];
#pragma unroll
        for(int k=0;k<9;k++)if(k<6||!w.dense)
          sum+=int(rintf(sm.part[(token*9+k)*6+j][v]*fx));
        y[v]=float(sum)*((1.0f/scale.st[token])/fx);
      }
    }
    const int dst=token/S;
    auto* out=glb((uint32_t*)outputs.ptr[dst])+
              ((rank*S+token-dst*S)*HID+tile*24+j*4)/2;
    out[0]=bf_pair(y[0],y[1]);
    out[1]=bf_pair(y[2],y[3]);
  }
}

} // namespace fixed
// Optional. Run after weights load, once for each (stored layer, TP rank).
// Never reuse after a model swap. Pass nullptr at dispatch if unavailable.
inline void prepare_bound(const MlpW& w,fixed::Bounds* z,hipStream_t st) {
  fixed::bounds_k<<<384,512,0,st>>>(nullptr,z,w);
}
// Pass Wire2, N=8*S including padding, 0<N<=64, rank in 0..7. The caller owns launch-error checks.
template<class Wire> inline void down_fixed(const Call2& c, const Buf2& b, const MlpW* w, const Slots* slots,
                 const Wire& wire, hipStream_t stream, const fixed::Bounds* prepared=nullptr) {
  Destination dst;
  for(int d=0;d<8;d++)dst.ptr[d]=wire.peer[d].back;
  auto z=(fixed::Bounds*)b.part;
  if(!prepared) fixed::bounds_k<<<384,512,0,stream>>>(w,z,MlpW{});
  fixed::down_k<2><<<256,512,0,stream>>>(c.N,c.S,c.rank,c.row,b.mid,b.mids,b.gam,w,slots,dst,prepared?prepared:z);
}
}
