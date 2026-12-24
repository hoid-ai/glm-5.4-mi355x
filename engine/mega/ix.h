#pragma once
// Include after mega/types.h. 512 threads per CTA, 64 KiB aligned LDS.
// The caller has rotated IQ and reduced IW. The owner writes only its
// contiguous part of the list. Its caller sends the lists after index().
namespace mega {
DEV void index_score(const State& d,const Layer& l,uint32_t* sm,int row,int k0){
  using namespace ix2::detail;
  const int tid=threadIdx.x,wave=tid/64;
  const int n=d.c.own_pos[row]+1;
  if(n<=DSA_K || k0>=n)return;
  const int lane=tid%64,r=lane%16,g=lane/16;
  auto slab=reinterpret_cast<f4 (*)[8][64]>(sm);
  const __bf16* iq=d.b.iq+size_t(d.c.rank)*d.c.S*IDX_H*IDX_D;
  const __bf16* keys=l.a.ixkey;
  const int* base=d.c.own_base;
  const float* iw=d.b.iw;
  float* score=d.b.score;
  const int stride=d.b.score_stride;
  i4 a[2][4],b[4][4];
#pragma unroll
  for(int h=0;h<2;h++)
#pragma unroll
    for(int i=0;i<4;i++)a[h][i]=*reinterpret_cast<const i4*>(
        iq+((row*32+h*16+r)*128+i*32+g*8));
#pragma unroll
  for(int j=0;j<4;j++){
    int k=k0+j*16+r;
#pragma unroll
    for(int i=0;i<4;i++)b[j][i]=*reinterpret_cast<const i4*>(
        keys+(size_t(base[row])+(k<n?k:0))*128+i*32+g*8);
  }
  f4 weights[8];
#pragma unroll
  for(int i=0;i<8;i++)weights[i]=reinterpret_cast<const f4*>(iw+row*32)[i];
#pragma unroll
  for(int j=0;j<4;j++)
#pragma unroll
    for(int h=0;h<2;h++){
      f4 y={};
#pragma unroll
      for(int i=0;i<4;i++)y=dot32(a[h][i],b[j][i],y);
      slab[wave][h*4+g][j*16+r]=y;
    }
  __syncwarp();
  float sum=0;
#pragma unroll
  for(int i=0;i<8;i++){
    f4 y=slab[wave][i][lane];
#pragma unroll
    for(int j=0;j<4;j++)sum+=fmaxf(y[j],0.f)*weights[i][j];
  }
  if(k0+lane<n)score[size_t(row)*stride+k0+lane]=sum;
}
DEV void index(const State& d,const Layer& l,uint32_t* sm){
  using namespace topksel;
  static_assert(DSA_K==K && T==512 && sizeof(Shared<4096>)<=65536);
  const int S=d.c.S;
  const int jobs=S*((d.c.maxpos+64)/64);
  for(int j=blockIdx.x*W+threadIdx.x/64;j<jobs;j+=gridDim.x*W){
    index_score(d,l,sm,j%S,(j/S)*64);
    __syncwarp();
  }
  sync(d);
  const int row=blockIdx.x;
  if(row<S){
    const int n=d.c.own_pos[row]+1;
    int* out=d.b.list[l.a.group]+(d.c.rank*S+row)*K;
    if(n<=K){
      for(int i=threadIdx.x;i<K;i+=T)out[i]=i<n?i:-1;
    }else{
      auto& sh=*reinterpret_cast<Shared<4096>*>(sm);
      auto* sc=d.b.score+size_t(row)*d.b.score_stride;
      u32 cur,need=K;
      choose<0>(sh,nullptr,sc,n,cur,need);
      emit<0,false>(sh,nullptr,nullptr,sc,n,cur,need,out);
    }
  }
  sync(d);
}
}
