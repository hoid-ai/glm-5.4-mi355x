#pragma once
#include "tail_seam.h"
#include "peer_exchange.h"
namespace tail {
// two-step normalization. Match the eight logical waves and
// rounding tree of boundary<8,false,true>. A single wave per block
// gives independent stripes of an ordinary narrow target row.
template<int Waves>
__global__ void split_partial(Args a,float* sums){
  static_assert(Waves==1);
  int t=blockIdx.x/(8/Waves);
  int tid=threadIdx.x+blockIdx.x%(8/Waves)*(Waves*64);
  int at=t*words+tid,lane=tid&63,wave=tid>>6;
  float ss=0;
  auto* residual=(uint64_t*)a.res;
  const auto* src=(const uint64_t*)a.input+at;
  if(a.pos[t]<0){
    for(int k=0;k<3;k++){
      residual[at+k*THREADS]=0;
      ((uint64_t*)a.x0)[at+k*THREADS]=0;
    }
    if(!tid)a.beta[t]=0;
  }else{
#pragma unroll
    for(int k=0;k<3;k++){
      int w=at+k*THREADS;
      float prev[4],x[4];
      unpack(residual[w],prev);
      unpack(src[k*THREADS],x);
#pragma unroll
      for(int r=1;r<8;r++){
        float v[4];unpack(src[r*a.stride*words+k*THREADS],v);
        for(int i=0;i<4;i++)x[i]+=v[i];
      }
      for(int i=0;i<4;i++){x[i]=bf_round(bf_round(x[i])+prev[i]);ss+=x[i]*x[i];}
      residual[w]=pack(x);
    }
    ss=wave_red(ss,64,OpAdd());
  }
  if(!lane)sums[t*8+wave]=ss;
}

// Four blocks replicate each 512-word slice to all eight ranks in
// pairs. Only one writes the local activations. Even padding blocks
// participate in the release protocol and must write positive zero.
__global__ void split_fan(Args a,const float* sums,int rank,wire::Destinations d,wire::Notify done){
  constexpr int Threads=512,Copies=2;
  int block=blockIdx.x/(8/Copies);
  int w=block*Threads+threadIdx.x;
  int t=w/words;
  const bool live=a.pos[t]>=0;
  float mean=0;
#pragma unroll
  for(int i=0;i<8;i++)mean+=sums[t*8+i];
  mean/=float(HID);
  const float inv=1.f/sqrtf(mean+1.e-5f);
  float v[4],am=0;
  unpack(((uint64_t*)a.res)[w],v);
#pragma unroll
  for(int i=0;i<4;i++){
    v[i]=bf_round(v[i]*inv*a.nw[(w%words)*4+i]);
    am=fmaxf(am,fabsf(v[i]));
  }
  uint32_t code=live?mx_code(wave_red(am,8,OpMax())):0;
  float rc=mx_inv(code);
  uint32_t z=live?fp8x4(clamp8(v[0]*rc),clamp8(v[1]*rc),clamp8(v[2]*rc),clamp8(v[3]*rc)):0;
  if(blockIdx.x%(8/Copies)==0){
    ((uint64_t*)a.xbf)[w]=live ? pack(v) : 0;
    ((uint32_t*)a.x8)[w]=z;
    if(!(w&7))a.x8s[w/8]=code;
  }
  using V=uint32_t __attribute__((ext_vector_type(4)));
  V packed{z,__shfl_down(z,1,64),__shfl_down(z,2,64),__shfl_down(z,3,64)};
  int offset=rank*a.stride*words+w;
  uint32_t sc=code;
#pragma unroll
  for(int i=1;i<4;i++)sc|=__shfl_down(code,i*8,64)<<(i*8);
#pragma unroll
  for(int k=0;k<Copies;k++){
    int r=(rank+block+blockIdx.x%(8/Copies)+k*(8/Copies))%8;
    if(!(w&3))glb((V*)d.v[r])[offset/4]=packed;
    if(!(w&31))glb((uint32_t*)d.s[r])[offset/32]=sc;
  }
  done();
}
}
