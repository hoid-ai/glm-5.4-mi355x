#pragma once
// Include after mega/types.h. 512 threads per CTA, 64 KiB aligned LDS.
// The caller has rotated IQ and reduced IW. The owner writes only its
// contiguous part of the list. Its caller sends the lists after index().
namespace mega {
DEV void index_pair(const State& d,const Layer& l,uint32_t* sm,int row,int k0,pair_t* mail,uint32_t tag){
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
  if(k0+lane<n){
#ifdef IX_DEBUG_SCORES
    score[size_t(row)*stride+k0+lane]=sum;
#endif
    put_dev(mail+row*16384+k0+lane,__builtin_bit_cast(uint32_t,sum),tag);
  }
}

template<int P> DEV void take_tagged(uint32_t* sm,int n,const pair_t* slot,uint32_t tag,int* out){
  using namespace topksel;
  u32 keys[P];
  const int t=threadIdx.x;
  constexpr int B=16;
#pragma unroll
  for(int base=0;base<P;base+=B){
    pair_t words[B];
    for(;;){
#pragma unroll
      for(int i=0;i<B;i++){
        int j=(base+i)*T+t;
        words[i]=j<n?__scoped_atomic_load_n(glb(slot+j),__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE):mk(0,tag);
      }
      uint32_t bad=0;
#pragma unroll
      for(int i=0;i<B;i++)bad|=uint32_t(words[i]>>32)^tag;
      if(!bad)break;
      __builtin_amdgcn_s_sleep(1);
    }
#pragma unroll
    for(int i=0;i<B;i++){
      int j=(base+i)*T+t;
      keys[base+i]=j<n?key(__builtin_bit_cast(float,uint32_t(words[i]))):0;
    }
  }
  auto& sh=*reinterpret_cast<Shared<4096>*>(sm);
  u32 cur,need=K;
  choose<P>(sh,keys,nullptr,n,cur,need);
  emit<P,false>(sh,keys,nullptr,nullptr,n,cur,need,out);
}
DEV void index_tagged(const State& d,const Layer& l,uint32_t* sm,pair_t* mail,uint32_t tag){
  using namespace topksel;
  const int S=d.c.S;
  const int jobs=S*((d.c.maxpos+64)/64);
  for(int j=blockIdx.x+(threadIdx.x/64)*gridDim.x;j<jobs;j+=gridDim.x*W){
    index_pair(d,l,sm,j%S,(j/S)*64,mail,tag);
    __syncwarp();
  }
  __syncthreads();
  const int row=blockIdx.x,t=threadIdx.x;
  auto* tx=mail+8*16384;
  if(row<S){
    const int n=d.c.own_pos[row]+1;
    int* out=reinterpret_cast<int*>(sm+4352);
    if(n<=K){
      for(int i=t;i<K;i+=T)out[i]=i<n?i:-1;
    }else if(n<=8192){
      take_tagged<16>(sm,n,mail+row*16384,tag,out);
    }else{
      take_tagged<32>(sm,n,mail+row*16384,tag,out);
    }
    __syncthreads();
    int* dst=d.b.list[l.a.group]+(d.c.rank*S+row)*K;

    for(int j=t;j<K;j+=T){
      dst[j]=out[j];
      put_dev(tx+row*K+j,uint32_t(out[j]),tag);
    }
  }
  const int p=blockIdx.x/(2*S),off=(blockIdx.x%(2*S))*T+t;
  if(p<8 && p!=d.c.rank){
    uint64_t a=get_dev(tx+2*off,tag),b=get_dev(tx+2*off+1,tag);
    auto* target=reinterpret_cast<uint64_t*>(l.a.ports.list[p])+d.c.rank*S*(K/2)+off;
    __scoped_atomic_store_n(glb(target),a|(b<<32),__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
  }
}
}
