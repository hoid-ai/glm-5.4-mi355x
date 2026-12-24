#pragma once
#include "tail_seam.h"
#include "peer_exchange.h"
namespace tail {
template<bool multi>
static __global__ __launch_bounds__(512)
void merged(Args a,const __bf16* prev,int rank,wire::Destinations d,wire::Notify done){
#pragma clang fp contract(off)
  // One CTA owns one complete output copy on one peer. All CTAs
  // read the same residual, so write the updated value into a spare row.
  const int t=multi?blockIdx.x/8:0,peer=blockIdx.x%8,tid=threadIdx.x,lane=tid&63;
  const int dest=multi?(rank^peer):((rank+peer)&7);
  const bool live=a.pos[t]>=0;
  const int at=t*words+tid;
  const auto* src=(const uint64_t*)a.input+at;
  float x[3][4],ss=0;
  // Each CTA posts all seven arrival stamps. The origin never depends
  // on another unseen local block being scheduled. Phase 3 is dedicated.
  {
    if(tid<8&&tid!=rank){
      auto* tx=glb(done.f.inbox[tid]+24+rank);
      __scoped_atomic_store_n(tx,done.id,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
      while(__scoped_atomic_load_n(glb(done.f.inbox[rank]+24+tid),__ATOMIC_ACQUIRE,__MEMORY_SCOPE_SYSTEM)!=done.id)__builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
  }
#pragma unroll
  for(int k=0;k<3;k++){
    const int w=at+k*512;
    unpack(src[k*512],x[k]);
#pragma unroll
    for(int r=1;r<8;r++){
      float u[4];unpack(src[r*a.stride*words+k*512],u);
      for(int i=0;i<4;i++)x[k][i]+=u[i];
    }
    float add[4];unpack(((const uint64_t*)prev)[w],add);
    for(int i=0;i<4;i++){
      x[k][i]=live?bf_round(bf_round(x[k][i])+add[i]):0.f;
      ss+=x[k][i]*x[k][i];
    }
    if(!peer){
      ((uint64_t*)a.res)[w]=pack(x[k]);
      if(!live){((uint64_t*)a.x0)[w]=0;if(!tid&&!k)a.beta[t]=0;}
    }
  }
  __shared__ float red[8];
  ss=wave_red(ss,64,OpAdd());
  if(!lane)red[tid/64]=ss;
  bar();
  float mean=0;
  for(int i=0;i<8;i++)mean+=red[i];
  mean/=float(HID);
  const float inv=1.f/sqrtf(mean+1.e-5f);
#pragma unroll
  for(int k=0;k<3;k++){
    const int w=at+k*512;
    float am=0;
    for(int i=0;i<4;i++){
      x[k][i]=bf_round(x[k][i]*inv*a.nw[(w%words)*4+i]);
      am=fmaxf(am,fabsf(x[k][i]));
    }
    uint32_t code=live?mx_code(wave_red(am,8,OpMax())):0;
    float rc=mx_inv(code);
    uint32_t z=live?fp8x4(clamp8(x[k][0]*rc),clamp8(x[k][1]*rc),clamp8(x[k][2]*rc),clamp8(x[k][3]*rc)):0;
    if(!peer){
      ((uint64_t*)a.xbf)[w]=live?pack(x[k]):0;
      ((uint32_t*)a.x8)[w]=z;
      if(!(w&7))a.x8s[w/8]=code;
    }
    using V=uint32_t __attribute__((ext_vector_type(4)));
    V packed{z,__shfl_down(z,1,64),__shfl_down(z,2,64),__shfl_down(z,3,64)};
    int offset=rank*a.stride*words+w;
    uint32_t sc=code;
#pragma unroll
    for(int i=1;i<4;i++)sc|=__shfl_down(code,i*8,64)<<(8*i);
    if(!(w&3))glb((V*)d.v[dest])[offset/4]=packed;
    if(!(w&31))glb((uint32_t*)d.s[dest])[offset/32]=sc;
  }
  // Complete phase zero per peer. B0's phase two always follows before
  // reusing these words. Phase 0 for row zero, phases 4..7 for rows
  // one through four. Each workgroup exchanges with its reciprocal peer
  // at the same group ordinal on that peer.
  const int offset_flags=t?8*(3+t):0;
  __syncthreads();
  if(!tid&&dest!=rank){
    __scoped_atomic_store_n(glb(done.f.inbox[dest]+offset_flags+rank),done.id,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
    while(__scoped_atomic_load_n(glb(done.f.inbox[rank]+offset_flags+dest),__ATOMIC_ACQUIRE,__MEMORY_SCOPE_SYSTEM)!=done.id)
      __builtin_amdgcn_s_sleep(1);
  }
}
}
