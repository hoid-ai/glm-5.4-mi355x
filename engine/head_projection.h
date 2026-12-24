#pragma once
#include "batch.h"

// Byte-exact permutation of official MXFP8 weights. The compute sequence is
// the m12 reader, including each per-rank BF16 round of the output projection.
// Packed W groups [row/16][k/128][half][lane][16 bytes], S groups
// [row/16][k/512][lane][4 scales]. Each lane handles four consecutive
// 128-column steps for row lane%16 and scale group lane/16.
namespace proj {
#ifndef E2_DUAL
#define E2_DUAL 1
#endif
using I4 = int __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
template<class T>
__device__ __forceinline__ __attribute__((address_space(1))) const T* global_ptr(const T* p) {
  return (const __attribute__((address_space(1))) T*)p;
}

__device__ __forceinline__ uint32_t bf(float v) {
  uint32_t u=__builtin_bit_cast(uint32_t,v);
  return (u+0x7fffu+((u>>16)&1u))>>16;
}

__device__ __forceinline__ uint64_t round4(F4 v) {
  return uint64_t(bf(v.x)|(bf(v.y)<<16)) | (uint64_t(bf(v.z)|(bf(v.w)<<16))<<32);
}

template<int K> __global__ void repack(MxW src,uint8_t* p,uint8_t* ps) {
  const int t=threadIdx.x, row=16*blockIdx.y+(t&15),g=t>>4, step=4*blockIdx.x;
  uint32_t scales=0;
#pragma unroll
  for(int d=0;d<4;++d) {
    auto from=src.w+row*K+(step+d)*128+16*g;
    auto to=p+blockIdx.y*(16*K)+(step+d)*2048+t*16;
    *(I4*)to=*(const I4*)from;
    *(I4*)(to+1024)=*(const I4*)(from+64);
    scales|=uint32_t(src.s[row*(K/32)+4*(step+d)+g])<<(8*d);
  }
  *(uint32_t*)(ps+blockIdx.y*(16*K/32)+64*step+4*t)=scales;
}

// One-time, same-sized, nonaliasing buffers. rows multiple of 16. For O,
// concatenate all 8 original weight panels along rows, K=2048, rows=8*6144.
inline void pack(MxW src,MxW dst,int rows,int K,hipStream_t st) {
  const dim3 grid(K/512,rows/16);
  if(K==6144) repack<6144><<<grid,64,0,st>>>(src,const_cast<uint8_t*>(dst.w),const_cast<uint8_t*>(dst.s));
  else if(K==2048) repack<2048><<<grid,64,0,st>>>(src,const_cast<uint8_t*>(dst.w),const_cast<uint8_t*>(dst.s));
  else __builtin_trap();
}

struct Product { MxW m; __bf16* y; int rows, stride; };
struct Work { Product p[3]; const int32_t* pos; int S; const Row2* row=nullptr; };
__device__ __forceinline__ bool pad(const Work& j,int token) {
  return (j.row ? j.row[token].pos : j.pos[token])<0;
}

__device__ __forceinline__ Product select_product(const Work& j,int& row) {
  if(row<j.p[0].rows) return j.p[0];
  row-=j.p[0].rows;
  if(row<j.p[1].rows) return j.p[1];
  row-=j.p[1].rows;
  return j.p[2];
}

// Skinny products. U waves prefetch independent contiguous K segments.
// For U>1 they relay the running FP32 accumulator through LDS. A separate
// split-K reduction would reorder adds. For U=1 handoff is optimized away.
struct LocalStore {
  __device__ __forceinline__ void operator()(Product o,int token,int col,uint64_t word) const {
    *(uint64_t*)(o.y+token*o.stride+col)=word;
  }
};
template<int K,int D,int U,bool OWN=false,class Store=LocalStore>
__device__ __forceinline__ void skinny_body(const uint8_t* x,const uint8_t* xs,Work j,int rank=0,Store store={}) {
  constexpr int P=K/128;
  static_assert(P%(D*U)==0 && D%4==0 && (U==1 || U*D==P));
  const int wave=threadIdx.x/64, t=threadIdx.x%64, g=t/16, r=t%16;
  int token=blockIdx.y*16+r, row=blockIdx.x*16;
  if constexpr(OWN){
    if(blockIdx.x<256){
      row+=2048;
      token=rank*(j.S/8)+r;
      j.S=(rank+1)*(j.S/8);
    }else{
      row=(blockIdx.x%128)*16;
      token=((blockIdx.x-256)/128)*16+r;
    }
  }
  const Product o=select_product(j,row);
  const auto w=o.m.w+row*K+16*t;
  const auto s=o.m.s+row*(K/32)+4*t;
  const int safe=token<j.S ? token : 0;
  x+=safe*K+16*g;
  xs+=safe*(K/32);
  F4 c={};
  __shared__ F4 handoff[64];
#pragma unroll 1
  for(int k=0;k<P;k+=U*D) {
    const int base=k+wave*D;
    I8 a[D],b[D];
    uint32_t sa[D/4]; I4 sb[D/4];
#pragma unroll
    for(int h=0;h<D/4;h++) {
      sa[h]=*(const uint32_t*)global_ptr(s+64*base+256*h);
      sb[h]=*(const I4*)global_ptr(xs+4*base+16*h);
    }
#pragma unroll
    for(int d=0;d<D;d++) {
      a[d].lo=*(const I4*)global_ptr(w+2048*(base+d));
      a[d].hi=*(const I4*)global_ptr(w+2048*(base+d)+1024);
      b[d].lo=*(const I4*)global_ptr(x+128*(base+d));
      b[d].hi=*(const I4*)global_ptr(x+128*(base+d)+64);
    }
    if constexpr(U>1) asm volatile("" ::: "memory");
    for(int i=0;i<U;i++) {
      if(wave==i) {
        if(i>0)c=handoff[t];
#pragma unroll
        for(int d=0;d<D;d++)
          c=__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a[d],b[d],c,0,0,0,
               int(sa[d/4]>>(8*(d%4))),0,int(uint32_t(sb[d/4][d%4])>>(8*g)));
        if(i<U-1) handoff[t]=c;
      }
      if constexpr(U>1) __syncthreads();
    }
  }
  if(wave==U-1 && token<j.S)
    store(o,token,row+4*g,pad(j,token)?0:round4(c));
}
template<int K,int D,int U,bool OWN=false,class Store=LocalStore>
__global__ __launch_bounds__(64*U) void skinny(const uint8_t* x,const uint8_t* xs,Work j,int rank=0,Store store={}) {
  skinny_body<K,D,U,OWN>(x,xs,j,rank,store);
}

// A groups of output channels by B groups of 16 tokens. Z distinct,
// contiguous O panels read one slice each from an interleaved activation.
template<int K,int A,int B,int Z,bool packed=false>
__global__ __launch_bounds__(64) void bulk(const uint8_t* x,const uint8_t* xs,Work j) {
  const int t=threadIdx.x, g=t/16, r=t%16, z=blockIdx.z, t0=blockIdx.y*16*B+r;
  int row=blockIdx.x*16*A;
  const Product o=select_product(j,row);
  const auto w=o.m.w+(z*o.rows+row)*K+16*t;
  const auto s=o.m.s+(z*o.rows+row)*(K/32)+4*t;
  F4 acc[A][B]={};
  // Packed path is instantiated only for grids without a token tail.
  int tok[B];
#pragma unroll
  for(int b=0;b<B;++b) tok[b]=packed ? ((t0+b*16-r)*Z+z*16):((t0+b*16<j.S?t0+b*16:0)*Z+z);
  for(int st=0;st<K/128;st+=4){
    I4 sb[B];uint32_t sd[B],sa[A];
#pragma unroll
    for(int a=0;a<A;a++) sa[a]=*(const uint32_t*)global_ptr(s+16*a*(K/32)+64*st);
#pragma unroll
    for(int b=0;b<B;b++) {
      if constexpr(packed) sd[b]=*(const uint32_t*)global_ptr(xs+tok[b]*(K/32)+64*st+4*t);
      else sb[b]=*(const I4*)global_ptr(xs+tok[b]*(K/32)+4*st);
    }
#pragma unroll
    for(int d=0;d<4;d++){
      I8 left[A],right[B];
#pragma unroll
      for(int a=0;a<A;a++){
        auto q=w+16*a*K+(st+d)*2048;
        left[a].lo=*(const I4*)global_ptr(q);
        left[a].hi=*(const I4*)global_ptr(q+1024);
      }
#pragma unroll
      for(int b=0;b<B;b++){
        auto q=x+tok[b]*K+(packed?((st+d)*2048+16*t):((st+d)*128+16*g));
        right[b].lo=*(const I4*)global_ptr(q);
        right[b].hi=*(const I4*)global_ptr(q+(packed?1024:64));
      }
#pragma unroll
      for(int a=0;a<A;a++)
#pragma unroll
        for(int b=0;b<B;b++)
          acc[a][b]=__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(left[a],right[b],acc[a][b],
              0,0,0,int(sa[a]>>(8*d)),0,(packed?int(sd[b]>>(8*d)):int(uint32_t(sb[b][d])>>(8*g))));
    }
  }
#pragma unroll
  for(int b=0;b<B;b++) {
    int token=t0+16*b;
    if(token<j.S) {
      bool invalid=pad(j,token);
#pragma unroll
      for(int a=0;a<A;a++)
        *(uint64_t*)(o.y+(z*j.S+token)*o.stride+row+16*a+4*g)=invalid?0:round4(acc[a][b]);
    }
  }
}

template<int K,int A,int B,int Z=1>
inline void launch(const uint8_t* x,const uint8_t* s,const Work& j,hipStream_t st) {
  int rows=j.p[0].rows+j.p[1].rows+j.p[2].rows;
  bulk<K,A,B,Z><<<dim3(rows/(16*A),(j.S+16*B-1)/(16*B),Z),64,0,st>>>(x,s,j);
}

inline void qkva(const Call2& c,const Buf2& b,const LayerW& l,bool index,hipStream_t st) {
  Work j{{{l.q_a,b.qkv,2048,2624},{l.kv_a,b.qkv+2048,576,2624},{}},c.own_pos,c.S};
  if(index) j.p[2]={l.ix_wk,b.ixr,128,128};
  const dim3 grid((2624+(index?128:0))/16,(c.S+15)/16);
  if(c.S<=32) skinny<6144,8,6><<<grid,384,0,st>>>(b.x8,b.x8s,j);
  else if(c.S<=192) skinny<6144,8,1><<<grid,64,0,st>>>(b.x8,b.x8s,j);
  else if(c.S<=640) launch<6144,2,2>(b.x8,b.x8s,j,st);
  else if(c.S<=1536) launch<6144,4,2>(b.x8,b.x8s,j,st);
  else launch<6144,4,4>(b.x8,b.x8s,j,st);
}

inline void qb(const Call2& c,const Buf2& b,const LayerW& l,bool index,hipStream_t st) {
  Work j{{{l.q_b,b.q,16384,16384},{},{}},c.own_pos,c.S};
  if(index) j.p[1]={l.ix_wq,b.iq,4096,4096};
  const dim3 grid((16384+(index?4096:0))/16,(c.S+15)/16);
  if(c.S<=16) skinny<2048,16,1><<<grid,64,0,st>>>(b.q8,b.q8s,j);
  else if(c.S<=32) launch<2048,2,1>(b.q8,b.q8s,j,st);
  else if(c.S<=64) launch<2048,2,2>(b.q8,b.q8s,j,st);
  else if(c.S<=192) launch<2048,4,2>(b.q8,b.q8s,j,st);
  else if(c.S<=512) launch<2048,4,4>(b.q8,b.q8s,j,st);
  else launch<2048,8,4>(b.q8,b.q8s,j,st);
}

// For aligned large batches the activation panel is as strided as an
// unpacked weight. Permute 16-token blocks for the matching operand.
// Only touches b.q after UK and attention have consumed the query.
template<int K,int Z> __global__ void repack_x(const uint8_t* w,const uint8_t* s,uint8_t* p,uint8_t* ps) {
  const int t=threadIdx.x, row=16*blockIdx.y+(t&15),g=t>>4, step=4*blockIdx.x;
  int z=blockIdx.z;
  uint32_t scales=0;
  for(int d=0;d<4;++d) {
    auto src=w+(row*Z+z)*K+(step+d)*128+16*g;
    auto dst=p+(blockIdx.y*Z+z)*(16*K)+(step+d)*2048+t*16;
    *(I4*)dst=*(const I4*)src;
    *(I4*)(dst+1024)=*(const I4*)(src+64);
    scales|=uint32_t(s[(row*Z+z)*(K/32)+4*(step+d)+g])<<(8*d);
  }
  *(uint32_t*)(ps+(blockIdx.y*Z+z)*(16*K/32)+64*step+4*t)=scales;
}

inline void o(const Call2& c,const Buf2& b,const LayerW& l,hipStream_t st) {
  Work j{{{l.o,b.opart,6144,6144},{},{}},c.own_pos,c.S};
  if(c.S>=512 && c.S%64==0 && b.q) {
    // Dead [S][16384] BF16 query storage fits MXFP8 input plus scales.
    auto* x=reinterpret_cast<uint8_t*>(b.q);
    auto* s=x+size_t(c.S)*16384;
    repack_x<2048,8><<<dim3(4,c.S/16,8),64,0,st>>>(b.o8,b.o8s,x,s);
    bulk<2048,6,4,8,true><<<dim3(64,c.S/64,8),64,0,st>>>(x,s,j);
  }
  else if(c.S<=16) launch<2048,2,1,8>(b.o8,b.o8s,j,st);
  else if(c.S<=32) launch<2048,4,2,8>(b.o8,b.o8s,j,st);
  else if(c.S<=192) launch<2048,4,4,8>(b.o8,b.o8s,j,st);
  else launch<2048,8,4,8>(b.o8,b.o8s,j,st);
}

// Up to 64 global tokens, all replicated. The caller supplies contiguous
// [N,...] buffers and c.row. Compute only this rank's eight heads and leave
// one [N,6144] BF16 contribution in opart for the caller to send home.
inline MxW rank_panel(MxW m,int rank,int rows) {
  const size_t off=size_t(rank)*rows*2048;
  return {m.w+off,m.s+off/32};
}
inline void qkva8(const Call2& c,const Buf2& b,const LayerW& l,bool index,hipStream_t st) {
  Work j{{{l.q_a,b.qkv,2048,2624},{l.kv_a,b.qkv+2048,576,2624},{}},nullptr,c.N,c.row};
  if(index) j.p[2]={l.ix_wk,b.ixr,128,128};
  dim3 grid((2624+(index?128:0))/16,(c.N+15)/16);
  if(c.N<=32) skinny<6144,8,6><<<grid,384,0,st>>>(b.x8,b.x8s,j);
  else skinny<6144,12,4><<<grid,256,0,st>>>(b.x8,b.x8s,j);
}
inline void qb8(const Call2& c,const Buf2& b,const LayerW& l,bool index,hipStream_t st) {
  Work j{{{rank_panel(l.q_b,c.rank,2048),b.q,2048,2048},{},{}},nullptr,c.N,c.row};
  if(index) j.p[1]={l.ix_wq,b.iq,4096,4096};
  if(index && c.N>16){
    skinny<2048,16,1,true><<<256+128*((c.N+15)/16),64,0,st>>>(b.q8,b.q8s,j,c.rank);
    return;
  }
  dim3 grid((2048+(index?4096:0))/16,(c.N+15)/16);
  if(c.N<=16 && E2_DUAL)skinny<2048,8,2><<<grid,128,0,st>>>(b.q8,b.q8s,j);
  else skinny<2048,16,1><<<grid,64,0,st>>>(b.q8,b.q8s,j);
}
inline void o8(const Call2& c,const Buf2& b,const LayerW& l,hipStream_t st) {
  Work j{{{rank_panel(l.o,c.rank,6144),b.opart,6144,6144},{},{}},nullptr,c.N,c.row};
  dim3 grid(6144/16,(c.N+15)/16);
  if(c.N<=32) skinny<2048,16,1><<<grid,64,0,st>>>(b.o8,b.o8s,j);
  else launch<2048,2,1>(b.o8,b.o8s,j,st);
}
} // namespace proj
