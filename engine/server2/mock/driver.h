#pragma once
#include "batch.h"
#include <cassert>
#include <cstring>
#include <vector>
#include <string>
#include <atomic>
#include <barrier>
#include <algorithm>
#include <thread>
using __bf16=uint16_t;
using hipStream_t=int;
constexpr int hipHostMallocCoherent=1;
int hipHostMalloc(void** p,size_t n,int flags){assert(flags==1);*p=new char[n]{};return 0;}
static thread_local int gpu=-1;
static std::barrier<> gate(8);
constexpr int hipStreamNonBlocking=0,hipErrorPeerAccessAlreadyEnabled=1;
constexpr int hipMemcpyHostToDevice=0, hipMemcpyDeviceToDevice=1, hipMemcpyDeviceToHost=2;
#define E2CK(x) do {assert((x)==0);}while(0)
int hipSetDevice(int r){gpu=r;return 0;}
int hipGetDeviceCount(int* p){*p=8;return 0;}
int hipDeviceCanAccessPeer(int* p,int r,int j){assert(gpu==r && r!=j);*p=1;return 0;}
int hipDeviceEnablePeerAccess(int r,int){assert(gpu!=r);return 0;}
int hipGetLastError(){return 0;}
int hipDeviceSynchronize(){return 0;}
int hipStreamCreateWithFlags(int* p,int){*p=gpu;return 0;}
int hipStreamSynchronize(int s){assert(s==gpu);return 0;}
int hipMemcpy(void* d,const void* s,size_t n,int){memcpy(d,s,n);return 0;}
int hipMemcpy2DAsync(void* d,size_t dp,const void* s,size_t sp,size_t n,size_t h,int mode,int stream){
  assert(mode==1 && gpu==stream && n<=sp && n<=dp);
  for(size_t j=0;j<h;j++)memcpy((char*)d+j*dp,(char*)s+j*sp,n);
  return 0;
}
template<class T>T* e2_dev(size_t n){return new T[n]{};}
template<class T>T* e2_up(const T* x,size_t n){auto p=e2_dev<T>(n);std::copy(x,x+n,p);return p;}
namespace glm{struct Ckpt{Ckpt(const std::string&) {}};}
struct MlpW{int rank,layer;};
struct Layer2{MlpW m[8];};
struct Model2{Layer2 layer[79];};
struct E2Packed{void prepare_inplace(Model2&,int,int,bool=false){}};
void e2_load(Model2& m,glm::Ckpt&,int,int r,int,int,int,bool){
  assert(gpu==r);for(int l=0;l<=78;l++)m.layer[l].m[r]={r,l};
}
struct Buf2{int last;};
// Test-only. Validate head protocol selection, event tags and phase offsets.
// Do not model GPU memory visibility with a CPU barrier.
namespace wire {
struct Flags{uint64_t* inbox[8];};
static uint64_t words[8][24];
inline Flags flags(int rank){
  assert(rank==gpu);
  Flags f{};
  for(int r=0;r<8;r++)f.inbox[r]=words[r];
  return f;
}
inline uint64_t stamp(uint32_t tag,int slot){
  return (uint64_t(tag)<<32)|(uint32_t(slot)+1u);
}
struct Notify{
  Flags f;
  int rank;
  uint64_t id;
  uint32_t* count;
  void check(Call2 c,int phase,int n) const {
    assert(rank==gpu&&c.rank==gpu&&id==stamp(c.tag,300));
    assert(count&&*count==0&&n>=1&&n<=16);
    for(int r=0;r<8;r++)assert(f.inbox[r]==words[r]+phase*8);
    gate.arrive_and_wait();
  }
};
}
struct Gpu2{
  Gpu2* peer[8];
  int fast;
  bool fused_handoff=false;
  uint32_t arrivals=0;
  uint32_t* arrival_count=&arrivals;
  int wire(){assert(fused_handoff);return c.rank;}
  Call2 c{};
  Buf2 b{};
  hipStream_t st;
  E2Packed* packed;
  __bf16 *kv,*ixk;
  std::vector<int> visible;
  std::vector<Row2> rows;
  void init(Model2*,int r,int s,int,int layers,int groups,int kvlen){
    assert(gpu==r);st=s;c.rank=r;
    kv=e2_dev<__bf16>(kvlen*layers*KV_DIM);
    ixk=e2_dev<__bf16>(kvlen*groups*IDX_D);
  }
  void set_call(const std::vector<Row2>& v,uint32_t tag,const int* visibility){
    assert(gpu==c.rank && tag>c.tag);
    rows=v;c.N=v.size();c.tag=tag;
    if(!visibility)visible.clear();
    for(unsigned j=0;j<v.size();j++){
      if(!visibility)visible.push_back(v[j].pos);
      else if(v[j].pos>=0)assert(visibility[j]==visible[j] && v[j].pos>visibility[j]);
    }
    b.last=-1;
  }
  void slot(int step,const MlpW* m,bool draft=false) {
    assert(gpu==c.rank && m->rank==gpu && m->layer==stored_layer(step));
    assert((draft&&step==SLOTS&&b.last==-1)||(!draft&&b.last+1==step));
    b.last=step;
    if(step==0||step==SLOTS){
      for(int j=0;j<8;j++)assert(peer[j]->c.tag==c.tag && peer[j]->fused_handoff==fused_handoff);
      gate.arrive_and_wait();
    }
  }
  void handoff(int id,int phase){
    assert(id==300 && (phase==0||phase==1));
    gate.arrive_and_wait();
  }
};
