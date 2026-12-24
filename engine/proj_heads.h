#pragma once
#include "head_projection.h"
#include "query_value.h"
#include "topk_ix.h"

// Narrow split-head path for N=8*S with 1<=S<=8. Stages 2-6 on every GPU
// after the input fan-out. Arithmetic is m12 pf_qkv / pf_ixk, with
// a direct scatter to the right local bank instead of a separate exchange.
namespace proj {
// Each wave covers one independent index-key row. Extra CTAs share the
// norm8 grid but return as a whole before norm8's block reduction.
static __device__ __forceinline__ void ix_row(int t,const Row2* rows,const __bf16* ixr,
    const float* w,const float* bias,const float* cs,__bf16* keys) {
#pragma clang fp contract(off)
  const int l=threadIdx.x%64, d=2*l, pos=rows[t].pos;
  if(pos<0)return;
  const uint32_t v=((const uint32_t*)(ixr+size_t(t)*IDX_D))[l];
  float a=bf_lo(v),b=bf_hi(v);
  const float m=wave_red(a+b,64,OpAdd())/IDX_D;
  a-=m; b-=m;
  const float r=1.f/sqrtf(wave_red(a*a+b*b,64,OpAdd())/IDX_D+1e-6f);
  a=a*r*w[d]+bias[d];b=b*r*w[d+1]+bias[d+1];
  if(l<32) {
    const auto tab=cs+size_t(pos)*64;
    const float c=tab[l],s=tab[32+l],re=a*c-b*s,im=a*s+b*c;
    a=re;b=im;
  }
  ((uint32_t*)(keys+(size_t(rows[t].base)+pos)*IDX_D))[l]=bf_pair(a,b);
}

template<bool Index=false>
static __global__ __launch_bounds__(512) void norm8(const Row2* rows,const __bf16* qkv,
    uint8_t* q8,uint8_t* q8s,const float* nq,const float* nkv,const float* cs,__bf16* bank,
    int n=0,const __bf16* ixr=nullptr,const float* iw=nullptr,const float* ib=nullptr,__bf16* keys=nullptr) {
#pragma clang fp contract(off)
  const int t=blockIdx.x, tid=threadIdx.x, lane=tid%64, wave=tid/64;
  if constexpr(Index){
    if(t>=n){
      int id=(t-n)*8+wave;
      if(id<n)ix_row(id,rows,ixr,iw,ib,cs,keys);
      return;
    }
  }
  const auto pos=rows[t].pos;
  const size_t qi=size_t(t)*QL+4*tid;
  if(pos<0) {
    *(uint32_t*)(q8+qi)=0;
    if(tid%8==0) q8s[qi/32]=0;
    return;
  }
  const auto x=qkv+size_t(t)*(QL+KV_DIM);
  const uint64_t bits=((const uint64_t*)x)[tid];
  float q[4]={bf_lo(uint32_t(bits)),bf_hi(uint32_t(bits)),bf_lo(bits>>32),bf_hi(bits>>32)};
  const float l=float(x[QL+tid]);
  __shared__ float red[2][8];
  float ss=0;
#pragma unroll
  for(int j=0;j<4;j++) ss+=q[j]*q[j];
  ss=wave_red(ss,64,OpAdd());
  const float sl=wave_red(l*l,64,OpAdd());
  if(lane==0){ red[0][wave]=ss; red[1][wave]=sl; }
  __syncthreads();
  float a=0,b=0;
#pragma unroll
  for(int i=0;i<8;i++){ a+=red[0][i]; b+=red[1][i]; }
  a=1.f/sqrtf(a/QL+1e-5f); b=1.f/sqrtf(b/KVL+1e-5f);
  float m=0;
#pragma unroll
  for(int j=0;j<4;j++){q[j]=bf_round(q[j]*a*nq[4*tid+j]);m=fmaxf(m,fabsf(q[j]));}
  m=wave_red(m,8,OpMax());
  const uint32_t code=mx_code(m);
  const float s=mx_inv(code);
  *(uint32_t*)(q8+qi)=fp8x4(clamp8(q[0]*s),clamp8(q[1]*s),clamp8(q[2]*s),clamp8(q[3]*s));
  if(tid%8==0)q8s[qi/32]=uint8_t(code);
  auto row=bank+(size_t(rows[t].base)+pos)*KV_DIM;
  ((uint16_t*)row)[tid]=uint16_t(bf_bits(l*b*nkv[tid]));
  if(tid<32) {
    const float re=float(x[QL+KVL+2*tid]),im=float(x[QL+KVL+2*tid+1]);
    const auto tab=cs+size_t(pos)*64;
    const float co=tab[tid],si=tab[32+tid];
    ((uint32_t*)(row+KVL))[tid]=bf_pair(re*co-im*si,re*si+im*co);
  }
}

static __global__ __launch_bounds__(64) void ixnorm8(const Row2* rows,const __bf16* ixr,
    const float* w,const float* bias,const float* cs,__bf16* keys) {
  ix_row(blockIdx.x,rows,ixr,w,bias,cs,keys);
}

// Both arrays point into uncached, peer-mapped memory on each destination.
// list[r] points to the current group's full list base, not its owner slice.
// The driver orders each exchange with a system-scope barrier before use.
struct Ports8 { int32_t* list[8]; __bf16* opart[8]; };

template<bool Lists>
__global__ __launch_bounds__(128) void send8(int rank,int S,const uint64_t* src,Ports8 dst) {
  constexpr int bytes=Lists?DSA_K*4:HID*2;
  constexpr int words=bytes/8;
  const int peer=blockIdx.y;
  if constexpr(Lists) if(peer==rank) return; // already placed by index()
  const int i=blockIdx.x*128+threadIdx.x;
  if(i>=S*words)return;
  auto* base=Lists?(uint64_t*)dst.list[peer]:(uint64_t*)dst.opart[peer];
  const uint64_t value=src[(Lists?0:peer*S*words)+i];
  __scoped_atomic_store_n(glb(base+rank*S*words+i),value,__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
}

// The 16 trailing waves use owner hidden rows to compute the eight
// partial sums for each index weight. They do not depend on qb8 output.
// Store them in latent scratch until uk_index8 finishes the reduction.
template<bool OWN> static __global__ __launch_bounds__(64)
void qb_weights(const uint8_t* x,const uint8_t* xs,Work j,int rank,
                const __bf16* bf,const __bf16* wp,float* tmp){
  int block=int(blockIdx.x)-int(gridDim.x-16);
  if(block<0)skinny_body<2048,16,1,OWN>(x,xs,j,rank);
  else ix2::detail::weight(block,j.S/8,bf,wp,tmp);
}

template<bool OWN> static __global__ __launch_bounds__(128)
void dual_weights(const uint8_t* x,const uint8_t* xs,Work j,int rank,
                const __bf16* bf,const __bf16* wp,float* tmp){
  int block=int(blockIdx.x)-int(gridDim.x-16);
  if(block<0)skinny_body<2048,8,2,OWN>(x,xs,j,rank);
  else if(threadIdx.x<64)ix2::detail::weight(block,j.S/8,bf,wp,tmp);
}

// The UK and index projections both read qb8 outputs. Their destinations
// are disjoint. Use the same 64-thread grid to feed both on narrow calls.
static __global__ __launch_bounds__(64)
void uk_index8(int n,const Row2* rows,const __bf16* q,const __bf16* w,__bf16* qf,
               const int* pos,float* iw,__bf16* iq,float* tmp,const float* cs) {
  constexpr int uk=LH*KVL/16+8*LH;
  if(blockIdx.x<uk) {
    ukvm::project_body<true,1,1,LH>(q,w,nullptr,qf,nullptr,nullptr,n,rows,cs);
    return;
  }
  int block=(blockIdx.x-uk)+blockIdx.y*(gridDim.x-uk);
  const int S=n/8;
  if(block<16*S)ix2::detail::rotate(block,pos,iq,cs);
  else ix2::detail::finish_row((block-16*S)*2+threadIdx.x/32,S,pos,tmp,iw);
}

inline void project8(const Call2& c,const Buf2& b,const LayerW& L,const float* cs,
                     __bf16* kv,__bf16* ixkey,bool selects,int g,const Ports8& dst,hipStream_t st) {
  // b.a8,a8s now contain all N inputs. Before overwriting with the next
  // exchange every rank must have completed the output exchange barrier.
  Buf2 all=b;
  all.x8=b.a8;all.x8s=b.a8s;
  qkva8(c,all,L,selects,st);
  if(selects)
    norm8<true><<<c.N+(c.N+7)/8,512,0,st>>>(c.row,b.qkv,b.q8,b.q8s,L.n_q,L.n_kv,cs,kv,
        c.N,b.ixr,L.ix_kn_w,L.ix_kn_b,ixkey);
  else
    norm8<false><<<c.N,512,0,st>>>(c.row,b.qkv,b.q8,b.q8s,L.n_q,L.n_kv,cs,kv);
  const bool index=selects && c.maxpos>=DSA_K;
  if(!index){
    qb8(c,b,L,false,st);
    ukvm::uk8(c,b,L.w_uk,cs,st);
  }else{
    // All ranks have all new keys. Only the owner computes each list.
    Buf2 mine=b;
    mine.iq+=size_t(c.rank)*c.S*IDX_H*IDX_D;
    mine.list[g]+=size_t(c.rank)*c.S*DSA_K;
    constexpr int uk=LH*KVL/16+8*LH;
    const int y=(c.N+15)/16,x=uk+(16*c.S+(c.S+1)/2+y-1)/y;
    Work j{{{rank_panel(L.q_b,c.rank,2048),b.q,2048,2048},{L.ix_wq,b.iq,4096,4096},{}},nullptr,c.N,c.row};
    auto* tmp=reinterpret_cast<float*>(mine.lat);
    if(c.N<=16&&E2_DUAL)dual_weights<false><<<384+16,128,0,st>>>(b.q8,b.q8s,j,c.rank,b.xbf,L.ix_wp,tmp);
    else if(c.N<=16)qb_weights<false><<<384+16,64,0,st>>>(b.q8,b.q8s,j,c.rank,b.xbf,L.ix_wp,tmp);
    else qb_weights<true><<<256+128*y+16,64,0,st>>>(b.q8,b.q8s,j,c.rank,b.xbf,L.ix_wp,tmp);
    const auto* w=L.w_uk+c.rank*LH*KVL*QNOPE;
    uk_index8<<<dim3(x,y),64,0,st>>>(c.N,c.row,b.q,w,b.qf,c.own_pos,b.iw,mine.iq,tmp,cs);
    ix2::index(c,mine,L,cs,ixkey,g,st,true);
    send8<true><<<dim3(c.S*DSA_K/2/128,8),128,0,st>>>(c.rank,c.S,
        (const uint64_t*)mine.list[g],dst);
  }
}

// The panel for token t belongs to peer t/S, at [sender,t%S,col].
// As in send8, the driver must order peer reads after the system barrier.
struct PeerStore {
  Ports8 dst;
  int rank,S;
  __device__ __forceinline__ void operator()(Product,int token,int col,uint64_t word) const {
    const unsigned peer=unsigned(token)/unsigned(S);
    const int home=token+(rank-int(peer))*S;
    auto* address=(uint64_t*)(dst.opart[peer]+home*HID+col);
    __scoped_atomic_store_n(glb(address),word,__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
  }
};

// Requires the local UV projection in b.o8 and b.o8s.
// The caller supplies b.part[N][6144] as scratch, distinct from b.opart.
inline void transmit8(const Call2& c,const Buf2& b,const LayerW& L,const Ports8& dst,hipStream_t st) {
  if(c.N<=48){
    Work j{{{rank_panel(L.o,c.rank,HID),nullptr,HID,HID},{},{}},nullptr,c.N,c.row};
    const dim3 grid(HID/16,(c.N+15)/16);
    if(c.N<=16 && E2_DUAL)skinny<2048,8,2><<<grid,128,0,st>>>(b.o8,b.o8s,j,c.rank,PeerStore{dst,c.rank,c.S});
    else skinny<2048,16,1><<<grid,64,0,st>>>(b.o8,b.o8s,j,c.rank,PeerStore{dst,c.rank,c.S});
    return;
  }
  Buf2 tmp=b;
  tmp.opart=b.part;
  o8(c,tmp,L,st);
  send8<false><<<dim3(c.S*HID/4/128,8),128,0,st>>>(c.rank,c.S,
      (const uint64_t*)b.part,dst);
}
inline void finish8(const Call2& c,const Buf2& b,const LayerW& L,const Ports8& dst,hipStream_t st) {
  ukvm::uv8(c,b,L.w_uv,st);
  transmit8(c,b,L,dst,st);
}
} // namespace proj
