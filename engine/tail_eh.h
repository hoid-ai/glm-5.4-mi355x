// For chained drafts after the first only. Reuse full gathered rows
// retained from the previous head. Each rank produces one original K shard.
#pragma once
#ifndef E2_SHARD_EH
#define E2_SHARD_EH 0
#endif
#if E2_SHARD_EH
#include <stdexcept>
namespace tail::shared_eh {
struct To {__bf16* out[8];};
constexpr int Width=inner/4;
static_assert(HID==6144 && inner==1536 && THREADS==512);

// en uses the precomputed inverse from the embedding; the other four peers
// reconstruct hnorm from the exact reduction on the previous gathered hidden.
template<bool HNorm> static __global__ void form(const __bf16* packed,const __bf16* embedding,
      const float* inv,const float* norm,const Row2* rows,const int* heads,__bf16* x,int part){
#pragma clang fp contract(off)
  const int t=blockIdx.x, tid=threadIdx.x;
  auto y=reinterpret_cast<uint64_t*>(x+size_t(t)*inner);
  if constexpr(!HNorm){
    if(tid>=Width)return;
    const uint32_t id=rows[heads[t]].next;
    if(id>=VOCAB)__builtin_trap();
    const auto es=glb(reinterpret_cast<const uint64_t*>(embedding+size_t(id)*HID));
    const int i=part*Width+tid;
    float z[4];
    unpack(es[i],z);
    for(int j=0;j<4;j++)z[j]=z[j]*inv[id]*norm[4*i+j];
    y[tid]=pack(z);
  }else{
    const auto hs=glb(reinterpret_cast<const uint64_t*>(packed));
    __shared__ float wave[WAVES];
    float v[3][4], ss=0;
#pragma unroll
    for(int k=0;k<3;k++){
      int i=tid+k*THREADS;
      unpack(hs[(i/2*16+t)*2+(i&1)],v[k]);
      for(int j=0;j<4;j++)ss+=v[k][j]*v[k][j];
    }
    ss=wave_red(ss,64,OpAdd());
    if(!(tid&63))wave[tid/64]=ss;
    bar();
    ss=0;
    for(int j=0;j<WAVES;j++)ss+=wave[j];
    float gain=1.f/sqrtf(ss/HID+1.e-5f);
#pragma unroll
    for(int k=0;k<3;k++){
      int i=tid+k*THREADS;
      if(i>=part*Width&&i<(part+1)*Width){
        for(int j=0;j<4;j++)v[k][j]=v[k][j]*gain*norm[4*i+j];
        y[i-part*Width]=pack(v[k]);
      }
    }
  }
}
template<int D,class Done>
static __global__ __launch_bounds__(64) void project(const v4i* x,const v4i* w,To dst,
         int s,const int* heads,int n,int rank,Done done){
  const int lane=threadIdx.x,r=lane%16,g=lane/16,col=blockIdx.x*16;
  constexpr int steps=inner/32;
  static_assert(steps%D==0);
  const int row=r<n?r:0;
  v4f z{};
  auto* wp=glb(w)+((rank*(HID/16)+blockIdx.x)*steps)*64+lane;
  auto* xp=glb(x)+row*steps*4+g;
  #pragma unroll 1
  for(int k=0;k<steps;k+=D){
    v4i a[D],b[D];
    #pragma unroll
    for(int i=0;i<D;i++){a[i]=wp[(k+i)*64];b[i]=xp[(k+i)*4];}
    #pragma unroll
    for(int i=0;i<D;i++)z=mfma_bf(a[i],b[i],z);
  }
  if(r<n){
    const int h=heads[r];
    float y[4]={z[0],z[1],z[2],z[3]};
    *glb(reinterpret_cast<uint64_t*>(dst.out[h/s]+(rank*s+h%s)*HID+col+g*4))=pack(y);
  }
  done();
}
// Four waves per CTA issue one completion, and prefetch 24 panels.
#ifndef E2_EH_PIPE
#define E2_EH_PIPE 0
#endif
#if E2_EH_PIPE
template<int D,int Waves,bool NT,bool Pipe,class Done>
static __global__ __launch_bounds__(64*Waves) void fused_proj(const v4i* x,const v4i* w,To dst,
         int s,const int* heads,int n,int rank,Done done){
  const int lane=threadIdx.x%64,r=lane%16,g=lane/16,tile=blockIdx.x*Waves+threadIdx.x/64,col=tile*16;
  constexpr int steps=inner/32;
  static_assert(steps%D==0);
  const int row=r<n?r:0;
  v4f z{};
  auto* wp=glb(w)+((rank*(HID/16)+tile)*steps)*64+lane;
  auto* xp=glb(x)+row*steps*4+g;
  auto aw=[&](int i){if constexpr(NT)return __builtin_nontemporal_load(wp+i*64);else return wp[i*64];};
  if constexpr(Pipe){
    v4i a[D],b[D];
    #pragma unroll
    for(int i=0;i<D;i++){a[i]=aw(i);b[i]=xp[i*4];}
    #pragma unroll
    for(int i=0;i<steps;i++){
      auto A=a[i%D],B=b[i%D];
      if(i+D<steps){a[i%D]=aw(i+D);b[i%D]=xp[(i+D)*4];}
      z=mfma_bf(A,B,z);
      if((i+1)%8==0)__builtin_amdgcn_sched_barrier(0);
    }
  }else{
    #pragma unroll 1
    for(int k=0;k<steps;k+=D){
      v4i a[D],b[D];
      #pragma unroll
      for(int i=0;i<D;i++){a[i]=aw(k+i);b[i]=xp[(k+i)*4];}
      #pragma unroll
      for(int i=0;i<D;i++)z=mfma_bf(a[i],b[i],z);
    }
  }
  if(r<n){
    const int h=heads[r];
    float y[4]={z[0],z[1],z[2],z[3]};
    *glb(reinterpret_cast<uint64_t*>(dst.out[h/s]+(rank*s+h%s)*HID+col+g*4))=pack(y);
  }
  done();
}
#endif
// t.ehx capacity >= 1 x (2*HID), hence at least 8 x inner.
template<int D>
inline void run(Gpu2& q,const Tail& t,const int* heads,int n){
  const auto& c=q.c;const auto& b=q.b;const auto& m=*q.m;auto st=q.st;
  if (!(n<=8&&n>0&&c.S<=8&&q.narrow()&&q.reuse_list&&b.opart==q.peer_o)) throw std::runtime_error("bad chained head layout");
  if(c.rank<4)
    form<false><<<n,THREADS,0,st>>>(nullptr,m.embed,m.einv,m.enorm,c.row,heads,t.ehx,c.rank);
  else
    form<true><<<n,THREADS,0,st>>>(t.x,nullptr,nullptr,m.hnorm,c.row,heads,t.ehx,c.rank-4);
  To dst{};
  for(int r=0;r<8;r++)dst.out[r]=q.peer[r]->peer_o;
  wire::Notify done{wire::flags(q.wire()),c.rank,wire::stamp(c.tag,301),q.arrival_count};
  for(auto& p:done.f.inbox)p+=2*RANKS;
#if E2_EH_PIPE
  fused_proj<24,4,true,true><<<HID/64,256,0,st>>>(reinterpret_cast<const v4i*>(t.ehx),reinterpret_cast<const v4i*>(m.eh_packed),dst,c.S,heads,n,c.rank,done);
#else
  project<D><<<HID/16,64,0,st>>>(reinterpret_cast<const v4i*>(t.ehx),reinterpret_cast<const v4i*>(m.eh_packed),dst,c.S,heads,n,c.rank,done);
#endif
  Args a{b.opart,c.S,b.res,b.x0,b.beta,m.layer[STORED].L.n_in,b.xbf,b.x8,b.x8s,
          nullptr,0.f,false,true,c.own_pos};
  launch(a,c.S,8,st);
}
}
#endif
