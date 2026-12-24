#pragma once
#ifndef E2_MEGALDS
#define E2_MEGALDS 65536
#endif
#include "types.h"
namespace mega {
struct Index {unsigned x;};
DEV Index refresh_thread(){unsigned v=threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
asm volatile("" : "+v"(v));
#endif
return {v};}
DEV Index refresh_cta(){unsigned v=blockIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
asm volatile("" : "+s"(v));
#endif
return {v};}
}
#define threadIdx ::mega::refresh_thread()
#define blockIdx ::mega::refresh_cta()
#include "drain.h"
#include "ix.h"
#include "attention_v3.h"
#include "expert_back.h"
namespace mega {
template<bool post> DEV void seam(const State& d,const Layer& l,uint32_t* sm){
  const auto& c=d.c;
  const auto& b=d.b;
  const auto* source=post?d.tagged_o[c.rank]:d.tagged_back[c.rank];
  const uint32_t mark=epoch(d,l)-(post?0:1);
  if(blockIdx.x<c.S){
    if constexpr(post){
      tail::Args a{b.opart,c.S,b.res,b.x0,b.beta,l.w.n_post,b.xbf,b.x8,b.x8s,nullptr,0.f,false,false,c.own_pos};
      if(l.router)tail::mega_boundary<8,true,true>(a,sm,source,mark);
      else tail::mega_boundary<8,false,true>(a,sm,source,mark);
    }else{
      tail::Args a{l.embed?l.embed:b.back,c.S,b.res,b.x0,b.beta,l.w.n_in,b.xbf,b.x8,b.x8s,
            l.gate,l.bias,l.s==54||l.s==82,l.embed!=nullptr,c.own_pos,l.embed?c.row+c.rank*c.S:nullptr};
      if(l.embed)tail::mega_boundary<1>(a,sm,source,mark);
      else if(l.gate||a.close)tail::mega_boundary<8>(a,sm,source,mark);
      else tail::mega_boundary<8,false,true>(a,sm,source,mark);
    }
  }
  const uint64_t tick=uint64_t(epoch(d,l))*2+post;
  const int bx=blockIdx.x,t=threadIdx.x,rank=c.rank;
  const bool route=post&&l.router;
  uint64_t* flags=d.ixmail;
  if(bx<c.S)att::publish(flags+bx,tick);
  if((route&&bx<32)||((unsigned)(bx-32)<8u))att::wait_tiles(flags,c.S,tick);
  if(route&&bx<32){
    if(t<64)rout::half_logits(c.S,l.router,b.xbf,(float*)b.part);
    att::publish(flags+8+bx,tick);
  }else if((unsigned)(bx-32)<8u){
    const int dest=(bx-32+rank)&7;
    auto send=[&](uint8_t* dst,const uint8_t* src,int count){
      auto* base=glb((uint64_t*)dst+rank*count);
      auto* x=glb((const uint64_t*)src);
      for(int i=t;i<count;i+=512)
        __scoped_atomic_store_n(base+i,x[i],__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
    };
    send(d.wire.peer[dest].a8,b.x8,c.S*HID/8);
    send(d.wire.peer[dest].a8s,b.x8s,c.S*HID/256);
    __syncthreads();
    if(!t)__scoped_atomic_store_n(glb(d.ready[dest]+8+post*8+rank),tick,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
  }
  if(route&&bx==0){
    att::wait_tiles(flags+8,32,tick);
    rout::Fan fan{};
#pragma unroll
    for(int i=0;i<8;i++){fan.ids[i]=d.wire.peer[i].ids+rank*c.S*8;fan.gam[i]=d.wire.peer[i].gam+rank*c.S*8;}
    rout::mega_pick<true,rout::NoNotify,true>(sm,c.S,(float*)b.part,l.w.rbias,c.own_pos,fan,rout::NoNotify{},b.router_lg);
    __syncthreads();
    if(t<8)__scoped_atomic_store_n(glb(d.ready[t]+24+rank),tick,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
  }
  if(t<(route?16:8)){
    auto* p=glb(d.ready[rank]+8+post*8+t);
    while(__scoped_atomic_load_n(p,__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM)<tick)
      __builtin_amdgcn_s_sleep(12);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
  }
  __syncthreads();
}
template<class T> DEV const T& fresh(const T& v){
#if defined(__HIP_DEVICE_COMPILE__)
  uintptr_t x=uintptr_t(&v);
  asm volatile("" : "+s"(x));
  return *(const T*)x;
#else
  return v;
#endif
}
__global__ __launch_bounds__(512) void decode(State raw,const Layer* layers,int first,int count){
  extern __shared__ __align__(16) uint32_t sm[];
  for(int s=first;s<first+count;s++){
    // kernel arg 0 is the exact by-value State
#if defined(__HIP_DEVICE_COMPILE__)
    uintptr_t ptr=uintptr_t(__builtin_amdgcn_kernarg_segment_ptr());
    asm volatile("" : "+s"(ptr));
    const State& d=*reinterpret_cast<const State*>(ptr);
#else
    const State& d=raw;
#endif
    const Layer& l=layers[s];
    seam<false>(fresh(d),fresh(l),sm);
    attention(fresh(d),fresh(l),sm);
    seam<true>(fresh(d),fresh(l),sm);
    experts(fresh(d),fresh(l),sm,s+1<first+count);
    if(s+1==first+count)exchange(fresh(d));
  }
}
#undef threadIdx
#undef blockIdx
inline bool supports(int N,int hmax){return (N==8||N==16);}
struct Plan {
  State state{};
  Layer* layers=nullptr;
  int cu=0,active=0;
  void init(Gpu2& q,const MlpW* device,int n=SLOTS){
    int dev=0,ok=0;
    E2CK(hipGetDevice(&dev));
    E2CK(hipDeviceGetAttribute(&ok,hipDeviceAttributeCooperativeLaunch,dev));
    E2CK(hipDeviceGetAttribute(&cu,hipDeviceAttributeMultiprocessorCount,dev));
    E2CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,decode,512,E2_MEGALDS));
    if(!ok || active*cu<256)throw std::runtime_error("insufficient cooperative capacity");
    state.ready[q.rank]=e2_dev<uint64_t>(32,true);
    state.tagged_back[q.rank]=e2_dev<pair_t>(16*3072,true);
    state.tagged_o[q.rank]=e2_dev<pair_t>(16*3072,true);
    state.attbuf=e2_dev<uint64_t>(1<<21);
    state.ixmail=e2_dev<uint64_t>(8*(16384+2048));
    state.tagmid=e2_dev<pair_t>(16*9*72);
    std::vector<Layer> tmp(n);
    for(int s=0;s<n;s++){
      auto& l=tmp[s];l.s=s;l.w=q.packed_layer(s);
      l.dw=device+stored_layer(s);l.z=q.bounds+stored_layer(s);
      l.a=attn_data(q,s);
      if(!s)l.embed=q.m->embed;
      if(s==26||s==54){l.gate=q.m->gate_w[s==54];l.bias=q.m->gate_b[s==54];}
      l.router=q.route_w(s);
      if(!l.router&&!l.w.is_dense)throw std::runtime_error("mega requires packed router");
    }
    layers=e2_up(tmp.data(),tmp.size());
  }
  void link(int r,const Plan& other){state.ready[r]=other.state.ready[r];state.tagged_back[r]=other.state.tagged_back[r];state.tagged_o[r]=other.state.tagged_o[r];}
  void run(Gpu2& q,int first=0,int count=SLOTS){
    if(state.base_epoch>0xfffffe00u)throw std::runtime_error("mega needs fresh tag space");
    state.base_epoch+=128u;
    state.c=q.c;state.view=q.view;state.b=q.b;state.wire=q.wire();
    state.slots=q.slots;state.reuse_list=q.reuse_list;
    void* args[]={&state,&layers,&first,&count};
    E2CK(hipLaunchCooperativeKernel((void*)decode,dim3(256),dim3(512),args,E2_MEGALDS,q.st));
  }
};
}
