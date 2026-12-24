// Engine2 final norm, sharded greedy head and MTP input. No implicit host waits.
// Credits: tiled head packing, m12 head.h and
// prefill.h, ArgmaxGather concept in vLLM (Apache 2.0).
#pragma once
#include "tail_seam.h"
#include "weights.h"
#include <type_traits>

namespace tail {
constexpr int local_vocab=VOCAB/RANKS, tiles=local_vocab/16, inner=2*HID/RANKS;
static_assert(VOCAB%RANKS==0 && local_vocab%16==0 && local_vocab<65536 && inner==1536);
struct Tail {
  __bf16 *x=nullptr;         // peer mapped, packed [ceil(cap/16),192,4,16,8]
  uint32_t *arg=nullptr;     // peer mapped [cap][8], quantized key + local index
  uint32_t *part=nullptr;    // [cap][tiles]
  uint32_t *tokens=nullptr;  // [cap], replicated on each rank
  __bf16 *ehx=nullptr;       // [maxS][2*HID] concat(enorm,hnorm)
  int cap=0;
};
struct Ports { Tail peer[RANKS]; };
inline void init(Tail& t,int maxS,int cap) {
  if(cap<=0 || maxS<=0 || cap>E2_MAXN || maxS>E2_MAXS) throw std::invalid_argument("bad tail capacity");
  t.cap=cap;
  t.x=e2_dev<__bf16>(size_t((cap+15)/16*16)*HID,true);
  t.arg=e2_dev<uint32_t>(cap*RANKS,true);
  t.part=e2_dev<uint32_t>(cap*tiles);
  t.tokens=e2_dev<uint32_t>(cap);
  t.ehx=e2_dev<__bf16>(size_t(maxS)*2*HID);
}
inline void finish(const Call2& c,const Buf2& b,const Model2& m,hipStream_t st,bool mtp=false) {
  // The last MLP still owes its rank reduction and residual add.
  Args a{b.back,c.S,b.res,b.x0,b.beta,mtp?m.n_mtp:m.n_final,b.xbf,nullptr,nullptr,
         nullptr,0.f,false,false,c.own_pos};
  launch(a,c.S,8,st);
}
// Same device rows[n] per rank (indices into Call2::row, no padding). The owner
// sends its row to every TP shard. Each 16-byte word has exactly one writer.
struct NoTailNotify { DEV void operator()() const {} };
template<class Done=NoTailNotify>
static __global__ void send_hidden(int rank,int s,const __bf16* x,Ports ports,const int* rows,Done done={}) {
  // A flattened grid counts every CTA once in wire::Notify. Even ranks
  // with zero live rows participate in the exchange.
  constexpr bool flat=!std::is_same_v<Done,NoTailNotify>;
  int out=flat?blockIdx.x/RANKS:blockIdx.x, src=rows[out]-rank*s;
  if(src>=0 && src<s){
    int peer=((flat?blockIdx.x:blockIdx.y)+rank)%RANKS;
    auto dst=glb(reinterpret_cast<v4i*>(ports.peer[peer].x));
    auto data=glb(reinterpret_cast<const v4i*>(x+size_t(src)*HID));
    for(int j=threadIdx.x;j<HID/8;j+=blockDim.x)
      dst[((out/16)*(HID/8)+j)*16+(out&15)]=data[j];
  }
  done();
}
template<class Done=NoTailNotify>
inline void gather(const Call2& c,const Buf2& b,const Ports& p,const int* rows,int n,hipStream_t st,Done done={}) {
  const dim3 grid=std::is_same_v<Done,NoTailNotify>?dim3(n,RANKS):dim3(n*RANKS);
  if(n>0) send_hidden<Done><<<grid,256,0,st>>>(c.rank,c.S,b.xbf,p,rows,done);
}
// Use b.part as scratch only after the final MLP. One wave
// computes each partial sum. Normalization and gather share the next launch.
#ifndef E2_FINAL_SPLIT
#define E2_FINAL_SPLIT 0
#endif
#if E2_FINAL_SPLIT
// two-step normalization. Match the eight logical waves and
// rounding tree of boundary<8,false,true>. A single wave per block
// gives independent stripes of an ordinary narrow target row.
template<int Waves>
__global__ void final_partial(Args a,float* sums){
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

// Output projection preparation. Each block handles a contiguous stripe of
// input components. Peer groups are disjoint, even for duplicate head IDs.
template<int Thread,int Dest,class Done>
__global__ __launch_bounds__(Thread) void finish_publish(Args a,const float* sums,
                  int rank,Ports ports,const int* heads,int n,Done done){
#pragma clang fp contract(off)
  constexpr int groups=8/Dest, stripes=HID/(8*Thread);
  static_assert(HID%(8*Thread)==0 && 8%Dest==0);
  int block=blockIdx.x/groups, group=blockIdx.x%groups;
  int t=block/stripes, j=Thread*(block%stripes)+threadIdx.x;
  int src=t*(HID/8)+j;
  bool live=a.pos[t]>=0;
  float mean=0;
  #pragma unroll
  for(int r=0;r<8;r++)mean+=sums[t*8+r];
  const float inv=1.f/sqrtf(mean/float(HID)+1.e-5f);
  auto data=glb((const v4i*)a.res)[src];
  v4i y{};
  if(live){
    #pragma unroll
    for(int i=0;i<4;i++){
      float u=bf_lo(uint32_t(data[i]))*inv*a.nw[j*8+2*i];
      float v=bf_hi(uint32_t(data[i]))*inv*a.nw[j*8+2*i+1];
      y[i]=bf_pair(u,v);
    }
  }
  if(!group)glb((v4i*)a.xbf)[src]=y;
  for(int k=0;k<n;k++){
    if(heads[k]==rank*a.stride+t){
      #pragma unroll
      for(int d=0;d<Dest;d++){
        const int peer=(rank+group+groups*d)&7;
        glb((v4i*)ports.peer[peer].x)[16*j+k]=y;
      }
    }
  }
  done();
}
template<int Thread,int Dest,class Done>
inline void final_exchange(const Call2& c,const Buf2& b,const Model2& m,hipStream_t st,
                          bool mtp,Ports ports,const int* heads,int n,Done done){
  Args a{b.back,c.S,b.res,b.x0,b.beta,mtp?m.n_mtp:m.n_final,b.xbf,nullptr,nullptr,
         nullptr,0.f,false,false,c.own_pos};
  auto* sums=reinterpret_cast<float*>(b.part);
  final_partial<1><<<8*c.S,64,0,st>>>(a,sums);
  finish_publish<Thread,Dest><<<c.S*(HID/(8*Thread))*(8/Dest),Thread,0,st>>>(a,sums,c.rank,ports,heads,n,done);
}
#endif
// Exact m12 arg_word: order BF16 scores, signed zeros tie, then smaller local ID.
DEV uint32_t best_word(float x,uint32_t i) {
  uint32_t b=bf_bits(x);
  if(b==0x8000u) b=0;
  return ((b^((b&0x8000u)?0xffffu:0x8000u))<<16) | (0xffffu-i);
}
static __global__ __launch_bounds__(64) void project(const v4i* w,const v4i* x,uint32_t* part,int n) {
  const int lane=threadIdx.x, group=lane/16, row=blockIdx.y*16+lane%16, tile=blockIdx.x;
  v4f acc{};
  // Only live rows contribute output. The rest of the wave participates
  // in every MFMA but reuses the first live X row of the same K group.
  // Keep 24 future panels in registers and issue batches of eight. This
  // streams the one-use shard without evicting the repeated X panels.
  constexpr int D=24, steps=HID/32;
  static_assert(steps==192);
  const int idx=row<n ? lane : group*16;
  auto readw=[&](int i){
    return __builtin_nontemporal_load(glb(w)+(tile*steps+i)*64+lane);
  };
  auto readx=[&](int i){return glb(x)[(blockIdx.y*steps+i)*64+idx];};
  v4i a[D],b[D];
  #pragma unroll
  for(int i=0;i<D;i++){a[i]=readw(i);b[i]=readx(i);}
  #pragma unroll
  for(int i=0;i<steps;i++){
    const v4i u=a[i%D],y=b[i%D];
    if(i+D<steps){a[i%D]=readw(i+D);b[i%D]=readx(i+D);}
    acc=mfma_bf(u,y,acc);
    if((i+1)%8==0)__builtin_amdgcn_sched_barrier(0);
  }
  uint32_t v=0;
  for(int j=0;j<4;j++) v=max(v,best_word(acc[j],tile*16+4*group+j));
  v=max(v,__shfl_xor(v,16));
  v=max(v,__shfl_xor(v,32));
  if(!group && row<n) part[row*tiles+tile]=v;
}
// Two vocabulary tiles per wave share their input vectors. Reuse the
// weights across two or four 16-row panels. An absent final panel reads
// the first live panel in its block and is never written. The accumulation
// order and the unsigned key for ties are identical to project().
template<int YT> static __global__ __launch_bounds__(64) void project2(const v4i* w,const v4i* x,uint32_t* part,int n) {
  constexpr int XT=2,step=8;
  static_assert(tiles%XT==0 && HID%(32*step)==0);
  static_assert(YT==2 || YT==4);
  const int lane=threadIdx.x, group=lane/16, tile=blockIdx.x*XT;
  const int y=blockIdx.y*YT, row=16*y+lane%16;
  v4f acc[XT][YT]={};
  #pragma unroll 1
  for(int k=0;k<HID/32;k+=step) {
    v4i a[step][XT], b[step][YT];
    #pragma unroll
    for(int i=0;i<step;i++){
      #pragma unroll
      for(int z=0;z<XT;z++)a[i][z]=glb(w)[((tile+z)*(HID/32)+k+i)*64+lane];
      #pragma unroll
      for(int t=0;t<YT;t++){
        int q=((y+t)*16>=n)?y:y+t;
        b[i][t]=glb(x)[(q*(HID/32)+k+i)*64+lane];
      }
    }
    #pragma unroll
    for(int i=0;i<step;i++)
      #pragma unroll
      for(int z=0;z<XT;z++)
        #pragma unroll
        for(int t=0;t<YT;t++)acc[z][t]=mfma_bf(a[i][z],b[i][t],acc[z][t]);
  }
  #pragma unroll
  for(int z=0;z<XT;z++)
    #pragma unroll
    for(int t=0;t<YT;t++){
      uint32_t v=0;
      for(int j=0;j<4;j++)v=max(v,best_word(acc[z][t][j],(tile+z)*16+4*group+j));
      v=max(v,__shfl_xor(v,16));
      v=max(v,__shfl_xor(v,32));
      if(!group && (row+16*t)<n)part[(row+16*t)*tiles+tile+z]=v;
    }
}
#if E2_LOSSLESS_HEAD
// Two four-byte words contain high-byte deltas with bits 0,1,2,7
// in each byte. Rotating the second word left by four at load time
// fills exactly the free bits. Recover both and interleave low bytes.
namespace compact {
using U=uint32_t;
using U2=unsigned __attribute__((ext_vector_type(2)));

struct Pack {U2 lo;U meta;};

DEV v4i expand(Pack p){
 U h0=(p.meta&0x87878787u)+0x36363636u;
 U h1=(((p.meta>>4)|(p.meta<<28))&0x87878787u)+0x36363636u;
 return v4i{int(__builtin_amdgcn_perm(h0,p.lo.x,0x05010400u)),
            int(__builtin_amdgcn_perm(h0,p.lo.x,0x07030602u)),
            int(__builtin_amdgcn_perm(h1,p.lo.y,0x05010400u)),
            int(__builtin_amdgcn_perm(h1,p.lo.y,0x07030602u))};
}


static __global__ __launch_bounds__(64) void mixed(Head12 h,const v4i* x,U* part,int n){
  const int lane=threadIdx.x, group=lane/16, row=lane%16, tile=blockIdx.x;
  const v4i ids=glb((const v4i*)h.ids)[tile*4+group];
  constexpr int D=24, steps=HID/32;
  const int idx=row<n ? lane : group*16;
  auto readx=[&](int i){return glb(x)[i*64+idx];};
  v4f acc{};
  auto run=[&](auto readw,auto unpack){
    using T=decltype(readw(0));
    T a[D];
    v4i b[D];
    #pragma unroll
    for(int i=0;i<D;i++){a[i]=readw(i);b[i]=readx(i);}
    #pragma unroll
    for(int i=0;i<steps;i++){
      const T u=a[i%D];
      const v4i y=b[i%D];
      if(i+D<steps){a[i%D]=readw(i+D);b[i%D]=readx(i+D);}
      acc=mfma_bf(unpack(u),y,acc);
      if((i+1)%8==0)__builtin_amdgcn_sched_barrier(0);
    }
  };
  if(tile<h.cut){
    run([&](int i){
      int p=(tile*steps+i)*64+lane;
      return Pack{__builtin_nontemporal_load(glb((const U2*)h.lo)+p),
                  __builtin_nontemporal_load(glb(h.hi)+p)};
    },[](Pack p){return expand(p);});
  }else{
    run([&](int i){
      int p=((tile-h.cut)*steps+i)*64+lane;
      return __builtin_nontemporal_load(glb((const v4i*)h.raw)+p);
    },[](v4i v){return v;});
  }
  U v=0;
  for(int j=0;j<4;j++)v=max(v,best_word(acc[j],ids[j]));
  v=max(v,__shfl_xor(v,16));
  v=max(v,__shfl_xor(v,32));
  if(!group&&row<n)part[row*tiles+tile]=v;
}
} // namespace compact
#endif
template<class Done=NoTailNotify>
static __global__ void reduce_tiles(int rank,Ports ports,Done done={}) {
  __shared__ uint32_t local[4];
  const int tid=threadIdx.x, row=blockIdx.x;
  uint32_t w=0;
  for(int i=tid;i<tiles;i+=256) w=max(w,ports.peer[rank].part[row*tiles+i]);
  for(int j=1;j<64;j*=2) w=max(w,__shfl_xor(w,j));
  if(!(tid&63)) local[tid>>6]=w;
  bar();
  if(tid<RANKS) {
    w=0;
    for(int i=0;i<4;i++) w=max(w,local[i]);
    glb(ports.peer[tid].arg)[row*RANKS+rank]=w;
  }
  done();
}
// Supply a completion or place a system barrier after gather and head.
template<class Done=NoTailNotify>
inline void head(const Call2& c,const Model2& m,const Ports& p,int n,hipStream_t st,Done done={}) {
  if(n<=0) return;
  auto t=p.peer[c.rank];
  auto* w=reinterpret_cast<const v4i*>(m.head_shard[c.rank]);
  auto* x=reinterpret_cast<const v4i*>(t.x);
#if E2_LOSSLESS_HEAD
  auto h=m.compact[c.rank];
  if(n<=16 && h.ids)compact::mixed<<<tiles,64,0,st>>>(h,x,t.part,n);
  else
#endif
  if(n<=16)project<<<dim3(tiles,1),64,0,st>>>(w,x,t.part,n);
  else if(n<=32)project2<2><<<dim3(tiles/2,1),64,0,st>>>(w,x,t.part,n);
  else project2<4><<<dim3(tiles/2,(n+63)/64),64,0,st>>>(w,x,t.part,n);
  reduce_tiles<Done><<<n,256,0,st>>>(c.rank,p,done);
}
static __global__ void choose(Tail t,int n,uint32_t* host) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  auto a=glb(t.arg)+i*RANKS;
  uint32_t best=a[0], rank=0;
  for(int r=1;r<RANKS;r++) {
    auto v=a[r];
    if((v>>16)>(best>>16)) {rank=r; best=v;}
  }
  const auto id=rank*local_vocab+0xffffu-(best&0xffffu);
  t.tokens[i]=id; if(host)host[i]=id;
}
inline void tokens(const Call2& c,const Ports& p,int n,hipStream_t st,uint32_t* host=nullptr) {
  if(n>0) choose<<<(n+63)/64,64,0,st>>>(p.peer[c.rank],n,host);
}

// Exactly pf_eh's hnorm on the *already normalized* hidden row. enorm uses
// the host's exact inverse RMS. A live row requires a known next token.
static __global__ void form_input(const __bf16* hidden,const __bf16* embedding,
                                 const float* inv,const float* en,const float* hn,
                                 const Row2* rows,const uint32_t* next,__bf16* x) {
#pragma clang fp contract(off)
  int t=blockIdx.x, tid=threadIdx.x;
  auto y=reinterpret_cast<uint64_t*>(x+size_t(t)*2*HID);
  if(rows[t].pos<0) {
    for(int i=tid;i<2*words;i+=THREADS) y[i]=0;
    return;
  }
  const uint32_t id=next?next[t]:rows[t].next;
  if(id>=VOCAB) __builtin_trap();
  const auto hs=reinterpret_cast<const uint64_t*>(hidden+size_t(t)*HID);
  const auto es=reinterpret_cast<const uint64_t*>(embedding+size_t(id)*HID);
  __shared__ float wave[WAVES];
  float v[3][4], ss=0;
  for(int k=0;k<3;k++) {
    const int i=tid+k*THREADS;
    float z[4];
    unpack(es[i],z);
    unpack(hs[i],v[k]);
    for(int j=0;j<4;j++) {
      ss+=v[k][j]*v[k][j];
      z[j]=z[j]*inv[id]*en[4*i+j];
    }
    y[i]=pack(z);
  }
  ss=wave_red(ss,64,OpAdd());
  if(!(tid&63)) wave[tid/64]=ss;
  bar();
  ss=0;
  for(int j=0;j<WAVES;j++) ss+=wave[j];
  float gain=1.f/sqrtf(ss/HID+1.e-5f);
  for(int k=0;k<3;k++) {
    const int i=tid+k*THREADS;
    for(int j=0;j<4;j++) v[k][j]=v[k][j]*gain*hn[4*i+j];
    y[words+i]=pack(v[k]);
  }
}
// The eight K slices remain separate until after BF16 rounding, like
// pf_gemm_bf<EH_K> and pf_sum. They fit the idle opart scratch.
template<int Y,int X>
__global__ __launch_bounds__(64) void eh_project(const v4i* x,const v4i* w,__bf16* out,int s) {
  const int lane=threadIdx.x,r=lane%16,g=lane/16;
  const int t=blockIdx.y*16*Y+r, col=blockIdx.x*16*X, shard=blockIdx.z;
  v4f acc[Y][X]{};
  constexpr int steps=inner/32;
  #pragma unroll 4
  for(int k=0;k<steps;k++) {
    v4i a[X],b[Y];
    #pragma unroll
    for(int i=0;i<X;i++) {
      a[i]=glb(w)[((shard*(HID/16)+col/16+i)*steps+k)*64+lane];
    }
    #pragma unroll
    for(int j=0;j<Y;j++) {
      int row=t+16*j;
      b[j]=glb(x)[(row<s?row:0)*(2*HID/8)+shard*(inner/8)+4*k+g];
    }
    #pragma unroll
    for(int j=0;j<Y;j++)
      #pragma unroll
      for(int i=0;i<X;i++) acc[j][i]=mfma_bf(a[i],b[j],acc[j][i]);
  }
  #pragma unroll
  for(int j=0;j<Y;j++) {
    int row=t+16*j;
    if(row>=s)continue;
    #pragma unroll
    for(int i=0;i<X;i++) {
      v4f q=acc[j][i];
      float z[4]={q[0],q[1],q[2],q[3]};
      *glb(reinterpret_cast<uint64_t*>(out+size_t(shard*s+row)*HID+col+i*16+g*4))=pack(z);
    }
  }
}
template<int Y,int X> inline void project_input(const Tail& t,const Model2& m,const Buf2& b,int s,hipStream_t st) {
  dim3 grid(HID/(16*X),(s+16*Y-1)/(16*Y),RANKS);
  eh_project<Y,X><<<grid,64,0,st>>>(reinterpret_cast<const v4i*>(t.ehx),
        reinterpret_cast<const v4i*>(m.eh_packed),b.opart,s);
}
// next is null for Row2.next, otherwise device uint32_t[S]. c.row and
// c.own_pos must agree. Preserve owner, index and b.xbf from finish().
inline void draft(const Call2& c,const Buf2& b,const Model2& m,const Tail& t,
                  const uint32_t* next,hipStream_t st) {
  if(c.S<=0) return;
  form_input<<<c.S,THREADS,0,st>>>(b.xbf,m.embed,m.einv,m.enorm,m.hnorm,
                                   c.row+c.rank*c.S,next,t.ehx);
  if(c.S<=16) project_input<1,2>(t,m,b,c.S,st);
  else project_input<4,4>(t,m,b,c.S,st);
  Args a{b.opart,c.S,b.res,b.x0,b.beta,m.layer[STORED].L.n_in,b.xbf,b.x8,b.x8s,
         nullptr,0.f,false,true,c.own_pos};
  launch(a,c.S,8,st);
}
} // namespace tail
