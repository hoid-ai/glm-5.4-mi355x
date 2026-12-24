#pragma once
// GLM-5.4 E2 stage 6. Canonical readers' arithmetic from m12.
#include "batch.h"
namespace ix2 {
namespace detail {
using i4 = int __attribute__((ext_vector_type(4)));
using f4 = float __attribute__((ext_vector_type(4)));
using bf8 = __bf16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f4 dot32(i4 a,i4 b,f4 c){
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
    __builtin_bit_cast(bf8,a),__builtin_bit_cast(bf8,b),c,0,0,0);
}
__device__ __forceinline__ uint32_t bf(float x){
  uint32_t u=__builtin_bit_cast(uint32_t,x);
  return (u+0x7fffu+((u>>16)&1u))>>16;
}
__device__ __forceinline__ void rotate(int j,const int* pos,__bf16* iq,const float* cs){
    const int lane=threadIdx.x;
    int i=lane%32,row=j/16,h=(j%16)*2+lane/32;
    if(pos[row]<0)return;
    auto* p=reinterpret_cast<uint32_t*>(iq+(row*32+h)*128)+i;
    float a=__builtin_bit_cast(float,*p<<16);
    float b=__builtin_bit_cast(float,*p&0xffff0000u);
    const float* t=cs+size_t(pos[row])*64+i;
    *p=bf(a*t[0]-b*t[32]) | (bf(a*t[32]+b*t[0])<<16);
 }
__device__ __forceinline__ void weight(int cta,int S,const __bf16* x,const __bf16* wp,float* tmp){
  const int lane=threadIdx.x,r=lane%16,g=lane/16;
  int t=cta/16*16+r,k=(cta/8)%2,w=cta%8;
  f4 sum={};
#pragma unroll
  for(int i=0;i<24;i++){
    int col=32*(w+i*8)+8*g;
    i4 a=*reinterpret_cast<const i4*>(wp+(16*k+r)*HID+col);
    i4 b=t<S?*reinterpret_cast<const i4*>(x+t*HID+col):i4{};
    sum=dot32(a,b,sum);
  }
  if(t<S)*reinterpret_cast<f4*>(tmp+(w*S+t)*32+k*16+g*4)=sum;
}
__device__ __forceinline__
void partial_body(int cta,int S,const int* pos,const __bf16* x,const __bf16* wp,
             __bf16* iq,float* tmp,const float* cs){
  const int blocks=16*((S+15)/16);
  if(cta>=blocks)rotate(cta-blocks,pos,iq,cs);
  else weight(cta,S,x,wp,tmp);
}
__global__ __launch_bounds__(64)
void partial(int S,const int* pos,const __bf16* x,const __bf16* wp,
             __bf16* iq,float* tmp,const float* cs){
  partial_body(blockIdx.x,S,pos,x,wp,iq,tmp,cs);
}
__device__ __forceinline__ void finish_row(int row,int S,const int* pos,const float* tmp,float* iw){
  const int h=threadIdx.x%32;
  if(row>=S)return;
  float sum=0;
#pragma unroll
  for(int w=0;w<8;w++)sum+=tmp[(w*S+row)*32+h];
  iw[row*32+h]=pos[row]<0?0:sum;
}
__global__ __launch_bounds__(256)
void finish_w(int S,const int* pos,const float* tmp,float* iw){
  finish_row(blockIdx.x*8+threadIdx.x/32,S,pos,tmp,iw);
}
__global__ __launch_bounds__(512)
void prepare(int S,const int* pos,const __bf16* x,const __bf16* wp,
             __bf16* iq,float* iw,const float* cs){
  const int tid=threadIdx.x, wave=tid/64, lane=tid%64, g=lane/16, r=lane%16;
  const int blocks=(S+15)/16;
  if(blockIdx.x>=blocks){
    int row=(blockIdx.x-blocks)/2;
    if(pos[row]<0)return;
    const int h=(blockIdx.x-blocks)%2*16+tid/32,i=tid%32;
    auto* p=reinterpret_cast<uint32_t*>(iq+(row*32+h)*128)+i;
    float a=__builtin_bit_cast(float,*p<<16);
    float b=__builtin_bit_cast(float,*p&0xffff0000u);
    const float* t=cs+size_t(pos[row])*64+i;
    *p=bf(a*t[0]-b*t[32]) | (bf(a*t[32]+b*t[0])<<16);
    return;
  }
  __shared__ alignas(16) float red[8][64][8];
  int t0=blockIdx.x*16;
  f4 y[2]={{0,0,0,0},{0,0,0,0}};
  for(int i=wave;i<HID/32;i+=8){
    i4 b=(t0+r<S)?*reinterpret_cast<const i4*>(x+(t0+r)*HID+i*32+g*8):i4{};
    for(int k=0;k<2;k++)
      y[k]=dot32(*reinterpret_cast<const i4*>(wp+(16*k+r)*HID+i*32+g*8),b,y[k]);
  }
  *reinterpret_cast<f4*>(&red[wave][lane][0])=y[0];
  *reinterpret_cast<f4*>(&red[wave][lane][4])=y[1];
  __syncthreads();
  int t=tid/32,h=tid%32,l=16*((h%16)/4)+t,k=h/16*4+h%4;
  float sum=0;
  for(int w=0;w<8;w++)sum+=red[w][l][k];
  if(t0+t<S)iw[(t0+t)*32+h]=pos[t0+t]<0?0:sum;
}

// A wave scores 64 keys for one query. MFMA returns four heads per
// position. LDS transposes these groups so each lane sums heads in
// ascending order, preserving the reader's rounding exactly.
template<int NW> __global__ __launch_bounds__(64*NW)
void small_score(const int* pos,const int* base,const __bf16* keys,
                 const __bf16* iq,const float* iw,float* score,int stride){
  const int row=blockIdx.y,n=pos[row]+1,tid=threadIdx.x,wave=tid/64;
  int k0=blockIdx.x*(64*NW)+wave*64;
  if(n<=2048||k0>=n)return; // whole-wave return
  const int lane=tid%64,r=lane%16,g=lane/16;
  __shared__ f4 slab[NW][8][64];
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

// 16 queries x 1024 keys. Reuse Q across all bases represented in this
// tile. Most reader tiles have only one. Load only live keys, and write
// only the causal prefix for rows with the same base as these keys.
__global__ __launch_bounds__(512)
void reader_score(int S,const int* pos,const int* base,const __bf16* keys,
                  const __bf16* iq,const float* iw,float* score,int stride){
  constexpr int J=8;
  const int tid=threadIdx.x,lane=tid%64,wave=tid/64,g=lane/16,r=lane%16;
  const int row=blockIdx.x*16+r, tile=blockIdx.y*1024;
  const int n=row<S?pos[row]+1:0, home=n?base[row]:0;
  unsigned active=__ballot(n>2048 && n>tile)&65535u;
  if(!active)return;
  __shared__ alignas(16) struct { i4 q[32][4][64]; float w[32][16]; } Q;
#pragma unroll
  for(int j=0;j<4;j++){
    int h=wave*4+j;
    if(g==0)Q.w[h][r]=n?iw[row*32+h]:0;
#pragma unroll
    for(int i=0;i<4;i++)
      Q.q[h][i][lane]=n?*reinterpret_cast<const i4*>(iq+(row*32+h)*128+i*32+g*8):i4{};
  }
  __syncthreads();
  while(active){
    int match=__shfl(home,__ffs(active)-1);
    active &= ~unsigned(__ballot(home==match));
    int limit=home==match?n:0;
#pragma unroll
    for(int step=8;step;step/=2){
      int other=__shfl_xor(limit,step);
      limit=other>limit?other:limit;
    }
    const int k0=tile+wave*16*J;
    if(k0>=limit)continue;
    i4 a[J][4]; f4 sum[J]={};
#pragma unroll
    for(int j=0;j<J;j++){
      int k=k0+j*16+r;
#pragma unroll
      for(int i=0;i<4;i++)a[j][i]=*reinterpret_cast<const i4*>(
          keys+(size_t(match)+(k<limit?k:0))*128+i*32+g*8);
    }
    for(int h=0;h<32;h++){
      float w=Q.w[h][r];
#pragma unroll
      for(int j=0;j<J;j++){
        f4 y={};
#pragma unroll
        for(int i=0;i<4;i++)y=dot32(a[j][i],Q.q[h][i][lane],y);
#pragma unroll
        for(int i=0;i<4;i++)sum[j][i]+=fmaxf(y[i],0.f)*w;
      }
    }
    if(home==match && n>2048){
#pragma unroll
      for(int j=0;j<J;j++){
        int k=k0+j*16+4*g;
        float* dst=score+size_t(row)*stride;
        if(k+3<n && stride%4==0)*reinterpret_cast<f4*>(dst+k)=sum[j];
        else for(int i=0;i<4;i++)if(k+i<n)dst[k+i]=sum[j][i];
      }
    }
  }
}
} // detail
} // ix2
// Exact, ascending top-2048, earliest equal score first. Only the cutoff used
// for shortlisting is sampled. Full selection retries any insufficient slab.
namespace topksel {
using u32=uint32_t;
using u64=unsigned long long;
constexpr int K=2048,T=512,W=T/64;
__device__ __forceinline__ u32 key(float f){
  u32 b=__builtin_bit_cast(u32, f+0.f);
  return b^(u32(int32_t(b)>>31)|0x80000000u);
}
__device__ __forceinline__ u32 scan(u32 x,int lane){
#pragma unroll
  for(int s=1;s<64;s*=2){
    u32 t=__shfl_up(x,s);
    if(lane>=s)x+=t;
  }
  return x;
}
constexpr int PERWAVE=768;
template<int MEM> struct Shared{
  u32 mem[MEM];
  u32 waves[W],cutoff,ties,valid;
};

template<int PER,int MEM>
__device__ __forceinline__ void choose(Shared<MEM>& sh,const u32* keys, const float* sc, int n, u32& cur, u32& need){

  const int t=threadIdx.x, lane=t%64,wave=t/64;
  u32* hist=sh.mem;
  cur=0;
#pragma unroll
  for(int step=0;step<4;step++){
    const int BANK=step==0?8:step==1?4:2;
    int shift=24-step*8;
    for(int i=t;i<256*BANK;i+=T)hist[i]=0;
    __syncthreads();
    auto add=[&](u32 v){
      const u32 bin=(v>>shift)&255;
      if(v && ((v>>shift)>>8)==cur)atomicAdd(&hist[bin*BANK+t%BANK],1u);
    };
    if constexpr(PER){
#pragma unroll
      for(int i=0;i<PER;i++)add(keys[i]);
    }else{
      for(int i=t;i<n;i+=T)add(key(sc[i]));
    }
    __syncthreads();
    u32 sum=0;
    if(t<256){
#pragma unroll
      for(int j=0;j<BANK;j++)sum+=hist[(255-t)*BANK+j];
    }
    u32 local=scan(sum,lane);
    if(lane==63)sh.waves[wave]=local;
    __syncthreads();
    u32 base=0;
#pragma unroll
    for(int j=0;j<4;j++)base+=(j<wave)?sh.waves[j]:0;
    if(base+local>=need && base+local-sum<need){
      sh.cutoff=(cur<<8)|(255-t); sh.ties=need-(base+local-sum);
      if(step==2)sh.valid=base+local==need;
    }
    __syncthreads();
    cur=sh.cutoff; need=sh.ties;
    // If the entire prefix bin qualifies, a conservative floor at its
    // lowest possible key is exact. Keep all equal candidates. Skip zero
    // to exclude padding. Pivots can conservatively shortlist extra items.
    const bool done=step==2 && cur && sh.valid;
    __syncthreads();
    if(done){cur<<=8;return;}
  }
}

template<int PER,bool MAP,int MEM>
__device__ __forceinline__ void emit(Shared<MEM>& sh, const u32* keys, const u32* indices,
                                     const float* sc, int n, u32 cur,u32 need,int* out){
  // Prefix records hold (#equal << 12) + #greater. At most 2047 greater.
  constexpr int MAX=PER?PER*T:262144, GROUP=(MAX/64+T-1)/T;
  const int t=threadIdx.x,lane=t%64,wave=t/64;
  u32* counts=sh.mem;
  for(int j=t;j<GROUP*T;j+=T)counts[j]=0;
  __syncthreads();
  const int rounds=PER?PER:(n+T-1)/T;
  for(int i=0;i<rounds;i++){
    const int pos=i*T+t;
    const u32 k=PER?keys[i]:(pos<n?key(sc[pos]):0);
    const u64 gt=__ballot(k>cur),eq=__ballot(k==cur);
    if(lane==0)counts[i*W+wave]=__popcll(gt)+(__popcll(eq)<<12);
  }
  __syncthreads();
  u32 c[GROUP],total=0;
#pragma unroll
  for(int i=0;i<GROUP;i++){c[i]=counts[t*GROUP+i];total+=c[i];}
  const u32 local=scan(total,lane);
  if(lane==63)sh.waves[wave]=local;
  __syncthreads();
  u32 start=local-total;
#pragma unroll
  for(int i=0;i<W;i++)start+=(i<wave)?sh.waves[i]:0;
#pragma unroll
  for(int i=0;i<GROUP;i++){counts[t*GROUP+i]=start;start+=c[i];}
  __syncthreads();
  const u64 lower=(1ull<<lane)-1;
  for(int i=0;i<rounds;i++){
    const int pos=i*T+t;
    const u32 k=PER?keys[i]:(pos<n?key(sc[pos]):0);
    const u64 gt=__ballot(k>cur),eq=__ballot(k==cur);
    const u32 before=counts[i*W+wave];
    const u32 eq0=(before>>12)+__popcll(eq&lower);
    const u32 gt0=(before&4095)+__popcll(gt&lower);
    if(k>cur || (k==cur && eq0<need))out[gt0+(eq0<need?eq0:need)]=MAP?indices[i]:pos;
  }
}

template<int CAP> __global__ __launch_bounds__(T)
void select(const float* scores,int32_t* list,size_t stride,const int32_t* positions){
  __shared__ Shared<CAP?4096:2*W*PERWAVE> sh;
  const int t=threadIdx.x, row=blockIdx.x,lane=t%64,wave=t/64,n=positions[row]+1;
  const float* sc=scores+row*stride; int* out=list+size_t(row)*K;
  if(n<=K){
    for(int i=t;i<K;i+=T)out[i]=i<n?i:-1;
    return;
  }
  u32 cur,need=K;
  if constexpr(CAP){
    u32 keys[CAP/T];
#pragma unroll
    for(int i=0;i<CAP/T;i++)keys[i]=i*T+t<n?key(sc[i*T+t]):0;
    choose<CAP/T>(sh,keys,sc,n,cur,need);
    emit<CAP/T,false>(sh,keys,nullptr,sc,n,cur,need,out);
  } else {
    constexpr int NP=8, SAMPLE=NP*T, LIMIT=PERWAVE*W, P=LIMIT/T;
    if(n>6144){
      u32 sample[NP];
#pragma unroll
      for(int i=0;i<NP;i++)sample[i]=key(sc[(u32(i*T+t)*n)/SAMPLE]);
      need=(SAMPLE*3584u+n-1)/n;
      choose<NP>(sh,sample,sc,n,cur,need);
      // Reserve whole 64-item chunks for each wave on demand.
      constexpr int B=LIMIT/64;
      __shared__ u32 order[B],local[W][B];
      if(!t)sh.valid=0;
      __syncthreads();
      const int span=((n+T-1)/T)*64;
      u32 total=0,block=0;
      for(int i=wave*span+lane;i<(wave+1)*span;i+=64){
        u32 v=i<n?key(sc[i]):0;
        u64 mask=__ballot(v>=cur);
        u32 next=total+__popcll(mask);
        u32 prev=block;
        if(((next+63)>>6)!=((total+63)>>6)){
          if(lane==0){
            block=atomicAdd(&sh.valid,1u);
            if(block<B)local[wave][(next-1)>>6]=block;
          }
          block=__shfl(block,0);
        }
        u32 idx=total+__popcll(mask&((1ull<<lane)-1));
        u32 slot=(((idx>>6)==((next-1)>>6)?block:prev)<<6)+(idx&63);
        if(v>=cur && slot<LIMIT){
          sh.mem[slot]=v;
          sh.mem[LIMIT+slot]=i;
        }
        total=next;
      }
      if(lane==0)sh.waves[wave]=total;
      __syncthreads();
      u32 all=0,base=0;
#pragma unroll
      for(int j=0;j<W;j++){
        u32 count=sh.waves[j];
        all+=count;
        if(j<wave)base+=(count+63)>>6;
      }
      const u32 chunks=sh.valid;
      if(all>=K && chunks<=B){
        if((total&63) && lane>=(total&63)){
          sh.mem[block*64+lane]=0;
          sh.mem[LIMIT+block*64+lane]=0;
        }
        for(int j=lane;j<((total+63)>>6);j+=64)order[base+j]=local[wave][j];
        __syncthreads();
        u32 keys[P],pos[P];
#pragma unroll
        for(int i=0;i<P;i++){
          int j=i*W+wave;
          int slot=j<chunks?order[j]*64+lane:0;
          keys[i]=j<chunks?sh.mem[slot]:0;
          pos[i]=j<chunks?sh.mem[LIMIT+slot]:0;
        }
        __syncthreads();
        need=K;
        choose<P>(sh,keys,sc,n,cur,need);
        emit<P,true>(sh,keys,pos,sc,n,cur,need,out);
        return;
      }
      __syncthreads();
    }
    need=K;
    choose<0>(sh,nullptr,sc,n,cur,need);
    emit<0,false>(sh,nullptr,nullptr,sc,n,cur,need,out);
  }
}

// Adapt RadiK's shared buffer + burst write idea to an ordered,
// bounded slab per wave. Any overflow sends the entire row to radix.
constexpr int STRIPES=64, WIDTH=96, LIMIT=STRIPES*WIDTH, MAX_SPAN=4096;
struct Scratch{
  u32 cut,total,used[STRIPES],offset[STRIPES];
  u32 v[STRIPES*WIDTH],p[STRIPES*WIDTH];
};
__global__ void pivot(const float* scores,size_t stride,const int* positions,Scratch* buf){
  __shared__ Shared<4096> sh;
  const int t=threadIdx.x, row=blockIdx.x, n=positions[row]+1;
  if(n<=K)return;
  const float* sc=scores+row*stride;
  u32 sample[8],cur,need=(4096*3584u+n-1)/n;
#pragma unroll
  for(int j=0;j<8;j++)sample[j]=key(sc[(u32(j*T+t)*n)/4096]);
  if(need>4096)need=4096;
  choose<8>(sh,sample,sc,n,cur,need);
  if(!t){buf[row].cut=cur;buf[row].total=0;}
}
__global__ void shortlist(const float* scores,size_t stride,const int* positions,Scratch* tmp){
  const int t=threadIdx.x, row=blockIdx.y,n=positions[row]+1;
  if(n<=K)return;
  const float* sc=scores+row*stride;
  Scratch& dst=tmp[row];

  const int lane=t%64,stripe=blockIdx.x;
  const int span=((n+STRIPES*64-1)/(STRIPES*64))*64;
  u32 cur=dst.cut,total=0;
  __shared__ u32 k[MAX_SPAN],p[MAX_SPAN];
#pragma unroll 1
  for(int i=stripe*span+lane;i<(stripe+1)*span;i+=64){
    u32 v=i<n?key(sc[i]):0;
    u64 mask=__ballot(v>=cur);
    u32 idx=total+__popcll(mask&((1ull<<lane)-1));
    if(v>=cur){
      k[idx]=v;
      p[idx]=(stripe<<24)|i;
    }
    total+=__popcll(mask);
  }
  __syncwarp();
  u32 off=0;
  if(!lane){
    off=atomicAdd(&dst.total,total);
    dst.used[stripe]=total;
    dst.offset[stripe]=off;
  }
  off=__shfl(off,0);
  if(off+total<=LIMIT){
    for(int i=lane;i<total;i+=64){
      dst.v[off+i]=k[i];
      dst.p[off+i]=p[i];
    }
  }
}
__global__ __launch_bounds__(T)
void finish(const float* scores,int* list,size_t stride,const int* positions,const Scratch* tmp){
  __shared__ Shared<2*LIMIT> sh;
  const int t=threadIdx.x,row=blockIdx.x,n=positions[row]+1,lane=t%64;
  int* out=list+size_t(row)*K;
  if(n<=K){
    for(int i=t;i<K;i+=T)out[i]=i<n?i:-1;
    return;
  }
  const float* sc=scores+row*stride;
  const Scratch& src=tmp[row];
  const u32 num=src.used[lane];
  u32 cur,need=K;

  u32 total=src.total;
  if(total>=K && total<=LIMIT){
    static_assert(LIMIT%T==0);
    constexpr int P=LIMIT/T;
    u32 keys[P],pos[P];
    const u32 delta=scan(num,lane)-num-src.offset[lane];
#pragma unroll
    for(int i=0;i<P;i++){
      int j=i*T+t;
      u32 item=j<total?src.p[j]:0;
      u32 dst=j+__shfl(delta,item>>24);
      if(j<total){
        sh.mem[dst]=src.v[j];
        sh.mem[dst+LIMIT]=item&0x00ffffff;
      }
    }
    __syncthreads();
#pragma unroll
    for(int i=0;i<P;i++){
      int j=i*T+t;
      keys[i]=j<total?sh.mem[j]:0;
      pos[i]=j<total?sh.mem[j+LIMIT]:0;
    }
    __syncthreads();
    choose<P>(sh,keys,sc,n,cur,need);
    emit<P,true>(sh,keys,pos,sc,n,cur,need,out);
  } else {
    choose<0>(sh,nullptr,sc,n,cur,need);
    emit<0,false>(sh,nullptr,nullptr,sc,n,cur,need,out);
  }
}

inline void launch(const float* scores,int32_t* list,size_t stride,const int32_t* positions,int maxlen,int rows,hipStream_t st,void* temp){
  if(!rows)return;
  if(maxlen<=8192)select<8192><<<rows,T,0,st>>>(scores,list,stride,positions);
  else if(maxlen<=16384)select<16384><<<rows,T,0,st>>>(scores,list,stride,positions);
  else if(temp && maxlen>16384 && rows<=64){
    auto* buf=static_cast<Scratch*>(temp);
    pivot<<<rows,T,0,st>>>(scores,stride,positions,buf);
    shortlist<<<dim3(STRIPES,rows),64,0,st>>>(scores,stride,positions,buf);
    finish<<<rows,T,0,st>>>(scores,list,stride,positions,buf);
  }else select<0><<<rows,T,0,st>>>(scores,list,stride,positions);
}
}
namespace ix2 {
inline void index(const Call2& c,const Buf2& b,const LayerW& L,const float* cs,
                  const __bf16* ixkeys,int group,hipStream_t st,bool weights_ready=false){
  static_assert(sizeof(topksel::Scratch)<=64*512*sizeof(__bf16));
  const int S=c.S,n=c.maxpos+1;
  if(!S)return;
  if(n>DSA_K){
    if(S<=32){
      auto tmp=reinterpret_cast<float*>(b.lat);
      if(!weights_ready){
        detail::partial<<<((S+15)/16+S)*16,64,0,st>>>(S,c.own_pos,b.xbf,L.ix_wp,b.iq,tmp,cs);
        detail::finish_w<<<(S+7)/8,256,0,st>>>(S,c.own_pos,tmp,b.iw);
      }
    }else detail::prepare<<<(S+15)/16+2*S,512,0,st>>>(S,c.own_pos,b.xbf,L.ix_wp,b.iq,b.iw,cs);
    if(S<=32)
      detail::small_score<4><<<dim3((n+255)/256,S),256,0,st>>>(
          c.own_pos,c.own_base,ixkeys,b.iq,b.iw,b.score,b.score_stride);
    else
      detail::reader_score<<<dim3((S+15)/16,(n+1023)/1024),512,0,st>>>(
          S,c.own_pos,c.own_base,ixkeys,b.iq,b.iw,b.score,b.score_stride);
  }
  topksel::launch(b.score,b.list[group],b.score_stride,c.own_pos,n,S,st,b.lat);
}
}
