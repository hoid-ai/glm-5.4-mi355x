#ifndef E2_SMALL_DOWN
#define E2_SMALL_DOWN 0
#endif
// In-place conversion from existing 24-output tiles to
// contiguous 16-feature tiles. Must only run once per allocation, after model
// load, before the packed down path. All intermediate bytes are local.
#pragma once
#include "expert_down_fixed.h"
namespace down::lanes {
using fixed::Bounds;
static __global__ void pack_dn(v4i* w) {
  __shared__ v4i old[768];
  int t=threadIdx.x;
  v4i* block=w+blockIdx.x*768;
#pragma unroll
  for(int i=0;i<3;i++)old[i*256+t]=block[i*256+t];
  __syncthreads();
#pragma unroll
  for(int i=0;i<3;i++){
    const int row=i*16+(t&15), r=row%24, j=(t>>4)&3, k=t>>6;
    const int at=row/24*384 + (r<16?(j*16+r)*4:256+(j*8+r-16)*4);
    block[i*256+t]=old[at+k];
  }
}
inline void pack_once(const MlpW& w,hipStream_t st) {
  const int experts=w.dense?6:257;
  pack_dn<<<experts*(HID/48),256,0,st>>>(
    reinterpret_cast<v4i*>(const_cast<uint8_t*>(w.dn_w)));
}
// 192 workgroups. Each wave computes 16 + 16 columns for up to 16 rows.
// Per-pick writes are unique. The fixed-point sum and BF16 rounding are
// unchanged from down::down_fixed. Metadata and scales use original indexing.
struct WideShared {
  uint32_t slot[320], pick[576];
  int count, valid[64];
  float weight[512];
  v4f part[64 * 9 * 8];
};

DEV Tile fetch_wide(const MlpW& w, const uint8_t* mid, const uint8_t* mids,
               const WideShared& sm, int index, int tile, int lane) {
  const int r=lane&15, j=lane>>4;
  const uint32_t u=sm.slot[index];
  const int n=(u>>9)&31, offset=u>>14;
  const size_t expert=u&511;
  const int p=sm.pick[offset+(r<n?r:0)], k=p%9;
  auto* a=glb((const v4i*)(w.dn_w+expert*DNW_B));
  auto* s=glb((const uint64_t*)(w.dn_s+expert*DNS_B+tile*256));
  auto* x=glb((const v4i*)(mid+p*256));
  Tile d;
  d.pick=r<n?p:-1;
  d.weight=w.dense||k==8?1.0f:sm.weight[(p/9)*8+k];
  d.sa=s[r]>>(8*j);
  d.sh=s[16+r]>>(8*j);
  d.sx=glb((const uint64_t*)mids)[p]>>(8*j);
#pragma unroll
  for(int m=0;m<4;m++){
    d.a[m]=__builtin_nontemporal_load(a+tile*512+lane+m*64);
    d.h[m]=__builtin_nontemporal_load(a+tile*512+lane+256+m*64);
    d.x[m]=x[4*m+j];
  }
  return d;
}

struct Scale { float st[64]; float fx[32]; };
DEV void project(const Tile& d, WideShared& sm, int j, const Scale& scale) {
  v4f a={}, h={};
#pragma unroll
  for(int i=0;i<2;i++){
    uint32_t sa=(d.sa>>(32*i))&255, sh=(d.sh>>(32*i))&255, sx=(d.sx>>(32*i))&255;
    a=mfma_mx(d.a[i*2],d.a[i*2+1],d.x[i*2],d.x[i*2+1],a,sa,sx);
    h=mfma_mx(d.h[i*2],d.h[i*2+1],d.x[i*2],d.x[i*2+1],h,sh,sx);
  }
  if(d.pick>=0){
    float g=d.weight*scale.st[d.pick/9]; sm.part[d.pick*8+j]=a*g;
    sm.part[d.pick*8+4+j]=h*g;
  }
}

template<int Unroll>
static __global__ __launch_bounds__(512) void down_k(int N, int S, int rank, const Row2* row,
        const uint8_t* mid, const uint8_t* mids, const float* gamma,
        const MlpW* weights, const Slots* slots, Destination outputs, const Bounds* z) {
  __shared__ WideShared sm; __shared__ Scale scale;
  const int t=threadIdx.x, tile=blockIdx.x;
  const MlpW w=*weights;
  // At most 257 nonempty experts plus one extra set per 16 rows.
  if(t==0) sm.count=glb(slots)->slot_count;
  if(t<320) sm.slot[t]=glb(slots->slot)[t];
  if(t<N) sm.valid[t]=glb(row)[t].pos>=0;
  if(!w.dense && t<N*8) sm.weight[t]=glb(gamma)[t];
  for(int p=t;p<N*9;p+=512) sm.pick[p]=glb(slots->pick)[p];
  if(t<32)scale.fx[t]=z->fx[tile*32+t];
  // Eight lanes a token. The first lane also covers the shared expert.
  if(t<N*8){
    const int r=t/8;
    int ex=-1000;
#pragma unroll
    for(int it=0;it<2;it++) {
      int k=(t%8)+8*it;
      if(glb(row)[r].pos>=0 && k<(w.dense?6:9)) {
        uint64_t codes=glb((const uint64_t*)mids)[9*r+k];
        float gm=w.dense||k==8?1.0f:glb(gamma)[r*8+k];
        int power; (void)frexpf(gm,&power);
#pragma unroll
        for(int j=0;j<8;j++)ex=max(ex,int((codes>>(8*j))&255)-127+power);
      }
    }
#pragma unroll
    for(int k=4;k;k/=2)ex=max(ex,__shfl_xor(ex,k,8));
    if(!(t%8))scale.st[r]=glb(row)[r].pos>=0?ldexpf(1.0f,-ex):1.0f;
  }
  __syncthreads();
  const int n=__builtin_amdgcn_readfirstlane(sm.count);
  for(int i=t/64;i<n;i+=Unroll*8) {
    Tile d[Unroll];
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) d[u]=fetch_wide(w,mid,mids,sm,i+u*8,tile,t%64);
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) project(d[u],sm,(t%64)/16,scale);
  }
  __syncthreads();
  if(t<8*N){
    const int token=t/8, j=t%8;
    v4f y={};
    if(sm.valid[token]){
#pragma unroll
      for(int v=0;v<4;v++){
        int sum=0;
        float fx=scale.fx[j*4+v];
#pragma unroll
        for(int k=0;k<9;k++)if(k<6||!w.dense)
          sum+=int(rintf(sm.part[(token*9+k)*8+j][v]*fx));
        y[v]=float(sum)*((1.0f/scale.st[token])/fx);
      }
    }
    const int dst=token/S;
    auto* out=glb((uint32_t*)outputs.ptr[dst])+
              ((rank*S+token-dst*S)*HID+tile*32+j*4)/2;
    out[0]=bf_pair(y[0],y[1]);
    out[1]=bf_pair(y[2],y[3]);
  }
}


namespace small {
struct WideShared {
  uint64_t codes[16*9];
  uint32_t slot[129], pick[144];
  int count, valid[16];
  float weight[128];
  v4f part[16 * 9 * 8];
};

DEV Tile fetch_wide(const MlpW& w, const uint8_t* mid, const uint8_t* mids,
               const WideShared& sm, int index, int tile, int lane) {
  const int r=lane&15, j=lane>>4;
  const uint32_t u=sm.slot[index];
  const int n=(u>>9)&31, offset=u>>14;
  const size_t expert=u&511;
  const int p=sm.pick[offset+(r<n?r:0)], k=p%9;
  auto* a=glb((const v4i*)(w.dn_w+expert*DNW_B));
  auto* s=glb((const uint64_t*)(w.dn_s+expert*DNS_B+tile*256));
  auto* x=glb((const v4i*)(mid+p*256));
  Tile d;
  d.pick=r<n?p:-1;
  d.weight=w.dense||k==8?1.0f:sm.weight[(p/9)*8+k];
  d.sa=s[r]>>(8*j);
  d.sh=s[16+r]>>(8*j);
  d.sx=sm.codes[p]>>(8*j);
#pragma unroll
  for(int m=0;m<4;m++){
    d.a[m]=__builtin_nontemporal_load(a+tile*512+lane+m*64);
    d.h[m]=__builtin_nontemporal_load(a+tile*512+lane+256+m*64);
    d.x[m]=x[4*m+j];
  }
  return d;
}

struct Scale { float st[16]; float fx[32]; };
DEV void project(const Tile& d, WideShared& sm, int j, const Scale& scale) {
  v4f a={}, h={};
#pragma unroll
  for(int i=0;i<2;i++){
    uint32_t sa=(d.sa>>(32*i))&255, sh=(d.sh>>(32*i))&255, sx=(d.sx>>(32*i))&255;
    a=mfma_mx(d.a[i*2],d.a[i*2+1],d.x[i*2],d.x[i*2+1],a,sa,sx);
    h=mfma_mx(d.h[i*2],d.h[i*2+1],d.x[i*2],d.x[i*2+1],h,sh,sx);
  }
  if(d.pick>=0){
    float g=d.weight*scale.st[d.pick/9]; sm.part[d.pick*8+j]=a*g;
    sm.part[d.pick*8+4+j]=h*g;
  }
}

template<int Unroll>
static __global__ __launch_bounds__(512) void down_k(int N, int S, int rank, const Row2* row,
        const uint8_t* mid, const uint8_t* mids, const float* gamma,
        const MlpW* weights, const Slots* slots, Destination outputs, const Bounds* z) {
  __shared__ WideShared sm; __shared__ Scale scale;
  const int t=threadIdx.x, tile=blockIdx.x;
  const MlpW w=*weights;
  // At most 257 nonempty experts plus one extra set per 16 rows.
  if(t==0) sm.count=glb(slots)->slot_count;
  if(t<129) sm.slot[t]=glb(slots->slot)[t];
  if(t<N) sm.valid[t]=glb(row)[t].pos>=0;
  if(!w.dense && t<N*8) sm.weight[t]=glb(gamma)[t];
  for(int p=t;p<N*9;p+=512) sm.pick[p]=glb(slots->pick)[p];
  if(t<32)scale.fx[t]=z->fx[tile*32+t];
  // Eight lanes a token. The first lane also covers the shared expert.
  if(t<N*8){
    const int r=t/8;
    int ex=-1000;
#pragma unroll
    for(int it=0;it<2;it++) {
      int k=(t%8)+8*it;
      if(glb(row)[r].pos>=0 && k<(w.dense?6:9)) {
        uint64_t codes=glb((const uint64_t*)mids)[9*r+k];
        sm.codes[9*r+k]=codes;
        float gm=w.dense||k==8?1.0f:glb(gamma)[r*8+k];
        int power; (void)frexpf(gm,&power);
#pragma unroll
        for(int j=0;j<8;j++)ex=max(ex,int((codes>>(8*j))&255)-127+power);
      }
    }
#pragma unroll
    for(int k=4;k;k/=2)ex=max(ex,__shfl_xor(ex,k,8));
    if(!(t%8))scale.st[r]=glb(row)[r].pos>=0?ldexpf(1.0f,-ex):1.0f;
  }
  __syncthreads();
  const int n=__builtin_amdgcn_readfirstlane(sm.count);
  for(int i=t/64;i<n;i+=Unroll*8) {
    Tile d[Unroll];
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) d[u]=fetch_wide(w,mid,mids,sm,i+u*8,tile,t%64);
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) project(d[u],sm,(t%64)/16,scale);
  }
  __syncthreads();
  if(t<8*N){
    const int token=t/8, j=t%8;
    v4f y={};
    if(sm.valid[token]){
#pragma unroll
      for(int v=0;v<4;v++){
        int sum=0;
        float fx=scale.fx[j*4+v];
#pragma unroll
        for(int k=0;k<9;k++)if(k<6||!w.dense)
          sum+=int(rintf(sm.part[(token*9+k)*8+j][v]*fx));
        y[v]=float(sum)*((1.0f/scale.st[token])/fx);
      }
    }
    const int dst=token/S;
    auto* out=glb((uint32_t*)outputs.ptr[dst])+
              ((rank*S+token-dst*S)*HID+tile*32+j*4)/2;
    out[0]=bf_pair(y[0],y[1]);
    out[1]=bf_pair(y[2],y[3]);
  }
}


}
template<class Wire> inline void down(const Call2& c,const Buf2& b,const MlpW* w,const Slots* slots,
                                      const Wire& wire,hipStream_t stream,const Bounds* z) {
  Destination dst;
  for(int d=0;d<8;d++)dst.ptr[d]=wire.peer[d].back;
  if(E2_SMALL_DOWN && c.N<=16)small::down_k<2><<<192,512,0,stream>>>(c.N,c.S,c.rank,c.row,b.mid,b.mids,b.gam,w,slots,dst,z);
  else down::lanes::down_k<2><<<192,512,0,stream>>>(c.N,c.S,c.rank,c.row,b.mid,b.mids,b.gam,w,slots,dst,z);
}
} // namespace down::lanes
