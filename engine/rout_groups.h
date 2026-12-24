// Stage 11. Stable expert lists from ALL ids after the phase-1 barrier.
// One CTA for the common <=64 case. Otherwise four parallel launches. For
// larger N the router's temporary logits can be overwritten, dense layers too.
#pragma once
#include "batch.h"
#include "expert_routes.h"
namespace rout {
struct Prefix {
  uint32_t count[257], start[257], first[257];
};
struct Work {
  Prefix* pre;
  uint32_t* stripe; // [expert][ceil(N/64)], counts -> offsets by expert
  uint32_t* order;  // [N*9] expert and row rank within the stripe; 0 = unused
};
__device__ __forceinline__ uint32_t scan64(uint32_t x,int lane){
#pragma unroll
  for(int s=1;s<64;s*=2){
    uint32_t v=__builtin_amdgcn_ds_bpermute(((lane-s)&63)*4,x);
    if(lane>=s)x+=v;
  }
  return x;
}
// Prefix across 257 experts. High 14 bits count sets (<=9456). Low 18
// count picks (<=147456). tid 256 appends the shared expert, possibly empty.
template<class Dest> __device__ __forceinline__ void prefix(int n, int tid,uint32_t* wave_total,
                                       Dest* dst, uint32_t* start, uint32_t* first){
  const int wave=tid/64;
  uint32_t v=n+(((n+15)/16)<<18), sum=0;
  if(tid<256){
    sum=scan64(v,tid%64);
    if(tid%64==63)wave_total[wave]=sum;
    sum-=v;
  }
  __syncthreads();
  if(tid<=256){
#pragma unroll
    for(int w=0;w<4;w++)if(w<wave)sum+=wave_total[w];
    start[tid]=sum&0x3ffff;
    first[tid]=sum>>18;
    if(tid==256)dst->slot_count=(sum+v)>>18;
  }
}
// With at most 64 input rows there are at most 257 nonempty experts,
// plus at most 36 sets from complete blocks of 16. Never truncate a pick.
struct LocalSlots {uint32_t slot_count,slot[320],pick[576];};
template<bool Small,bool Joint,class Dest>
__device__ __forceinline__ void make_groups(int N,const Row2* row,const uint32_t* ids,
                                            Dest* dst,bool dense,Work temp,Slots* publish){
  const int tid=threadIdx.x, z=Joint?0:blockIdx.x, local=tid/8, t=z*64+local, k=tid%8;
  const bool live=t<N && glb(row)[t].pos>=0;
  const bool selected=live && (!dense || k<6);
  int e=selected ? (dense?k:glb(ids)[t*8+k]):0;
  __shared__ uint32_t mask[257][2];
  mask[tid/2][tid%2]=0;
  // Wave 0 supplies the shared expert; on dense layers no such picks.
  if(tid<64){
    int r=z*64+tid;
    uint64_t shared=__builtin_amdgcn_ballot_w64(!dense && r<N && glb(row)[r].pos>=0);
    if(tid<2)mask[256][tid]=uint32_t(shared>>(tid*32));
  }
  __syncthreads();
  unsigned bit=1u<<(local%32);
  if(selected)atomicOr(&mask[e][local/32],bit);
  __syncthreads();
  int n=tid<=256?__builtin_popcount(mask[tid][0])+__builtin_popcount(mask[tid][1]):0;
  int p=(local>=32?__builtin_popcount(mask[e][0]):0)+__builtin_popcount(mask[e][local/32]&(bit-1));
  if constexpr(Small){
    __shared__ uint32_t total[4], start[257], first[257];
    prefix(n,tid,total,dst,start,first);
    __syncthreads();
    if(tid<=256)for(int i=0;i<n;i+=16)
      dst->slot[first[tid]+i/16]=tid | (min(16,n-i)<<9) | ((start[tid]+i)<<14);
    if(selected)dst->pick[start[e]+p]=t*9+k;
    if(!k && live && !dense){
      int a=(local>=32?__builtin_popcount(mask[256][0]):0)+__builtin_popcount(mask[256][local/32]&(bit-1));
      dst->pick[start[256]+a]=t*9+8;
    }
    if constexpr(Joint){
      // Every workgroup consumes its own local list. One copy is needed
      // globally for down, which runs after the entire fused grid.
      __syncthreads();
      if(blockIdx.x==0){
        if(tid==0)glb(publish)->slot_count=dst->slot_count;
        if(tid<dst->slot_count)glb(publish->slot)[tid]=dst->slot[tid];
        int nr=start[256]+__builtin_popcount(mask[256][0])+__builtin_popcount(mask[256][1]);
        for(int i=tid;i<nr;i+=512)glb(publish->pick)[i]=dst->pick[i];
      }
    }
  } else {
    if(tid<=256)glb(temp.stripe)[tid*gridDim.x+z]=n;
    if(t<N){
      glb(temp.order)[t*9+k]=selected?1+e+(p<<9):0;
      if(!k){
        int a=(local>=32?__builtin_popcount(mask[256][0]):0)+__builtin_popcount(mask[256][local/32]&(bit-1));
        glb(temp.order)[t*9+8]=live&&!dense?257+(a<<9):0;
      }
    }
  }
}
template<bool Small>
__global__ __launch_bounds__(512) void masks(int N,const Row2* row,const uint32_t* ids,
                                             Slots* dst,bool dense,Work temp){
  make_groups<Small,false>(N,row,ids,dst,dense,temp,nullptr);
}
static __global__ __launch_bounds__(256) void offsets(Work w,int stripes){
  const int e=blockIdx.x, tid=threadIdx.x, lane=tid%64, wave=tid/64;
  __shared__ uint32_t total[4];
  auto a=glb(w.stripe)+e*stripes;
  uint32_t n=tid<stripes?a[tid]:0;
  uint32_t p=scan64(n,lane);
  if(lane==63)total[wave]=p;
  __syncthreads();
#pragma unroll
  for(int i=0;i<4;i++)if(i<wave)p+=total[i];
  if(tid<stripes)a[tid]=p-n;
  if(tid==255)glb(w.pre->count)[e]=p;
}
static __global__ __launch_bounds__(512) void bases(Prefix* pre, Slots* dst){
  __shared__ uint32_t total[4];
  int tid=threadIdx.x;
  prefix(tid<=256?pre->count[tid]:0,tid,total,dst,pre->start,pre->first);
}
static __global__ __launch_bounds__(256) void scatter(Work w,int N,int stripes,Slots* dst){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=N*9)return;
  uint32_t v=glb(w.order)[i]; if(!v)return; --v;
  int e=v&511, p=(v>>9)+glb(w.stripe)[e*stripes+i/(9*64)];
  int o=glb(w.pre->start)[e]+p;
  glb(dst->pick)[o]=i;
  if(!(p&15))glb(dst->slot)[glb(w.pre->first)[e]+p/16]=e|(min(16,int(glb(w.pre->count)[e])-p)<<9)|(uint32_t(o)<<14);
}
// Host-side view into the grouping results for large batches only (N > 64).
// Contents live until this GPU starts the next router. stripe[e*z+r] is
// the number of e's picks BEFORE row 64*r, where z=ceil(N/64), 0<=r<z.
inline Work work(const Call2& c, const Buf2& b) {
  const int z=(c.N+63)/64;
  // At N>=65, 3084 + 1028*ceil(N/64) + 36*N <= 128*N <= 1024*S.
  auto p=(Prefix*)b.router_lg;
  auto t=(uint32_t*)(p+1);
  return Work{p,t,t+z*257};
}
inline void groups(const Call2& c, const Buf2& b, Slots* out, bool dense, hipStream_t st) {
  static_assert(E2_MAXN<=16384 && RANKS==8);
  if(c.N<=64){
    masks<true><<<1,512,0,st>>>(c.N,c.row,b.ids,out,dense,Work{});
    return;
  }
  const int z=(c.N+63)/64;
  Work w=work(c,b);
  masks<false><<<z,512,0,st>>>(c.N,c.row,b.ids,out,dense,w);
  offsets<<<257,256,0,st>>>(w,z);
  bases<<<1,512,0,st>>>(w.pre,out);
  scatter<<<(9*c.N+255)/256,256,0,st>>>(w,c.N,z,out);
}
}
