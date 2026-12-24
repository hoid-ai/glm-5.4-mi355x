#pragma once
#include "types.h"
#include "ix_tagged.h"
// math. projections and norm, UK, split attention
// attention, and native LDS transpose plus score maxima from proj.
// Each helper on one logical tile receives explicit logical block IDs.
// All inter-CTA dependencies use cooperative sync. All peer exchanges
// use the system-scope release/acquire protocol in types.h.
namespace mega {
DEV void index(const State&,const Layer&,uint32_t*);
namespace att {
using ukvm::Part;
// One attbuf allocation per rank. The host supplies unique, nonzero
// epochs before each invocation. The caller must include at least one
// cross-rank exchange between attention calls for scratch reuse.
// The QKV path embeds the generation in each payload as in m12. The
// larger arrays publish their generation once per complete tile.
struct Tags {
  uint64_t qkv[16][1312];
  uint64_t ixrot[32],ixw[16],ik[2],iw;
  uint64_t ixkey[8],norm[16],qb[96],uk[40],score[272],panel[256],uv[128];
};
static_assert(sizeof(Tags)<(16u<<20)-1152*1024);
DEV Tags& tags(const State& d){return *(Tags*)d.attbuf;}
DEV void publish(uint64_t* flag,uint64_t epoch){
  __syncthreads();
  if(!threadIdx.x)__scoped_atomic_store_n(glb(flag),epoch,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
}
DEV void await(uint64_t* flag,uint64_t epoch){
  while(__scoped_atomic_load_n(glb(flag),__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE)!=epoch)
    __builtin_amdgcn_s_sleep(12);
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
}
DEV void wait_tiles(uint64_t* flag,int n,uint64_t epoch){
  if(threadIdx.x<n)await(flag+threadIdx.x,epoch);
  __syncthreads();
}
DEV void put_pair(uint64_t* p,uint32_t value,uint64_t epoch){
  __scoped_atomic_store_n(glb(p),(epoch<<32)|uint64_t(value),__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
}
DEV uint32_t get_pair(const uint64_t* p,uint64_t epoch){
  uint64_t x;
  for(;;){
    x=__scoped_atomic_load_n(glb(p),__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
    if(uint32_t(x>>32)==uint32_t(epoch))break;
    __builtin_amdgcn_s_sleep(8);
  }
  return uint32_t(x);
}

using proj::ix_row;
constexpr int SPLITS=4;
// The two 2048-wide products run four tiles per CTA. QKV uses six
// waves on one tile. Relay the FP32 accumulator to preserve K order.
template<int K,bool Output=false>
DEV void project(uint64_t epoch,uint32_t* sm,const State& d,const Layer& layer){
#pragma clang fp contract(off)
  constexpr int U=K==6144?6:2, tiles=8/U;
  using namespace proj;
  const auto& c=d.c;const auto& b=d.b;const auto& L=layer.w;
  const int wave=threadIdx.x/64, t=threadIdx.x%64, g=t/16,r=t%16;
  const int part=wave%U,sub=wave/U;
  const int tile=blockIdx.x*tiles+sub;
  const bool selecting=layer.a.selects&&!d.reuse_list;
  const int count=Output?384:K==6144?(selecting?172:164):
      ((selecting&&c.maxpos>=DSA_K)?384:128);
  const bool valid=tile<count && sub<tiles;
  if(int(blockIdx.x)*tiles>=count)return;
  const int row=(valid?tile:0)*16;
  int outrow=row,stride=K==6144?2624:2048;
  MxW m;__bf16* dst;
  const uint8_t *x,*xs;
  if constexpr(Output){
    x=b.o8;xs=b.o8s;dst=nullptr;m=L.o;outrow+=c.rank*HID;
  }else if constexpr(K==6144){
    x=b.a8;xs=b.a8s;dst=b.qkv;
    if(row<2048)m=L.q_a;
    else if(row<2624){m=L.kv_a;outrow-=2048;}
    else {m=L.ix_wk;dst=b.ixr;stride=128;outrow-=2624;}
  }else{
    x=b.q8;xs=b.q8s;
    if(row<2048){m=L.q_b;outrow+=c.rank*2048;dst=b.q;}
    else {m=L.ix_wq;dst=b.iq;outrow-=2048;stride=4096;}
  }
  const int token=r<c.N?r:0;
  const auto* w=m.w+outrow*K+16*t+part*8*2048;
  const auto* s=m.s+outrow*(K/32)+4*t+part*8*64;
  x+=token*K+16*g+part*8*128;xs+=token*(K/32)+part*32;
  I8 a[8],v[8];I4 sx[2];uint32_t sw[2];
#pragma unroll
  for(int j=0;j<2;j++){
    sw[j]=*(const uint32_t*)global_ptr(s+256*j);
    sx[j]=*(const I4*)global_ptr(xs+16*j);
  }
#pragma unroll
  for(int j=0;j<8;j++){
    a[j].lo=*(const I4*)global_ptr(w+2048*j);
    a[j].hi=*(const I4*)global_ptr(w+2048*j+1024);
    v[j].lo=*(const I4*)global_ptr(x+128*j);
    v[j].hi=*(const I4*)global_ptr(x+128*j+64);
  }
  F4 acc{};
  auto* temp=(F4*)sm+sub*64;
  asm volatile("" ::: "memory");
#pragma unroll 1
  for(int u=0;u<U;u++){
    if(valid&&u==part){
      if(u)acc=temp[t];
#pragma unroll
      for(int j=0;j<8;j++)
        acc=__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a[j],v[j],acc,0,0,0,
          int(sw[j/4]>>(8*(j%4))),0,int(uint32_t(sx[j/4][j%4])>>(8*g)));
      if(u<U-1)temp[t]=acc;
    }
    __syncthreads();
  }
  if(valid && part==U-1 && r<c.N){
    const int off=(K==6144?(row<2624?row:row-2624):(row<2048?row:row-2048));
    const uint64_t word=c.row[r].pos<0?0:round4(acc);
    if constexpr(Output){
      const int peer=r/c.S;
      auto* addr=d.tagged_o[peer]+((c.rank*c.S+r%c.S)*HID+row+4*g)/2;
      put_sys(addr,uint32_t(word),uint32_t(epoch));
      put_sys(addr+1,uint32_t(word>>32),uint32_t(epoch));
    }else if(K==6144 && row<2624){
      auto* pair=tags(d).qkv[r]+(off+4*g)/2;
      put_pair(pair,uint32_t(word),epoch);
      put_pair(pair+1,uint32_t(word>>32),epoch);
    }else *(uint64_t*)(dst+r*stride+off+4*g)=word;
  }
}

DEV void uk(const State& d,const Layer& layer,int tile){
#pragma clang fp contract(off)
  const auto& c=d.c;const auto& b=d.b;
  const int l=threadIdx.x%64,r=l%16,g=l/16;
  if(tile>=256){
    if(tile>=320)return;
    const int a=2*(tile-256)+l/32,t=a/8,h=a%8,i=l%32;
    if(t>=c.N)return;
    int p=c.row[t].pos;
    uint32_t val=0;
    if(p>=0){
      auto pair=((const uint32_t*)(b.q+(t*LH+h)*QK+QNOPE))[i];
      float x=bf_lo(pair),y=bf_hi(pair);
      auto cs=layer.a.cs+size_t(p)*64+i;
      val=bf_pair(x*cs[0]-y*cs[32],x*cs[32]+y*cs[0]);
    }
    ((uint32_t*)(b.qf+(t*LH+h)*KV_DIM+KVL))[i]=val;
    return;
  }
  const int h=tile/32;
  const auto* w=layer.w.w_uk+c.rank*LH*KVL*QNOPE;
  const bool valid=r<c.N&&c.row[r].pos>=0;
  const int offset=((valid?r:0)*LH+h)*QK;
  v4f acc{};
#pragma unroll
  for(int j=0;j<6;j++){
    auto a=((const v4i*)glb(w))[(tile*6+j)*64+l];
    auto x=*(const v4i*)glb(b.q+offset+j*32+g*8);
    acc=mfma_bf(a,x,acc);
  }
  if(r<c.N)
    *(uint64_t*)(b.qf+(r*LH+h)*KV_DIM+(tile%32)*16+g*4)=valid?proj::round4(acc):0;
}
template<bool Index=false>
DEV void norm8(Tags& tag,uint64_t epoch,uint32_t* sm,const Row2* rows,const __bf16* qkv,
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
  const auto x=tag.qkv[t];
  const uint64_t bits=get_pair(x+2*tid,epoch)|(uint64_t(get_pair(x+2*tid+1,epoch))<<32);
  float q[4]={bf_lo(uint32_t(bits)),bf_hi(uint32_t(bits)),bf_lo(bits>>32),bf_hi(bits>>32)};
  const uint32_t lv=get_pair(x+(QL+tid)/2,epoch);
  const float l=(tid&1)?bf_hi(lv):bf_lo(lv);
  auto* red=(float(*)[8])sm;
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
    const uint32_t kv=get_pair(x+(QL+KVL)/2+tid,epoch);
    const float re=bf_lo(kv),im=bf_hi(kv);
    const auto tab=cs+size_t(pos)*64;
    const float co=tab[tid],si=tab[32+tid];
    ((uint32_t*)(row+KVL))[tid]=bf_pair(re*co-im*si,re*si+im*co);
  }
}

using B4=__bf16 __attribute__((ext_vector_type(4)));
using X2=int __attribute__((ext_vector_type(2)));
template<int Stride>
__device__ __forceinline__ v4i transpose(__bf16* p) {
  auto addr=(__attribute__((address_space(3))) B4*)p;
  v4i v;
  v.lo=__builtin_bit_cast(X2,__builtin_amdgcn_ds_read_tr16_b64_v4bf16(addr));
  v.hi=__builtin_bit_cast(X2,__builtin_amdgcn_ds_read_tr16_b64_v4bf16(addr+Stride));
  return v;
}
struct alignas(16) Sc { float x[8][32]; float m[8][2]; };
static_assert(sizeof(Sc)*68+sizeof(Part)*4<sizeof(Part)*16);
DEV void sparse_score16(int rowid,int colid,const Row2* row,const __bf16* qf,const __bf16* ka,const __bf16* kb,const int* list,Sc* out){
#pragma clang fp contract(off)
  int t=rowid,b=colid,j=b*16, l=threadIdx.x%64,g=l/16,r=l%16,h=r%8;
  int p=row[t].pos;
  if(p<0)return;
  int n=min(p+1,DSA_K),nb=kb?min(p+1,SWA_W):0,all=n+nb;
  if(j>=((all+31)/32)*32)return;
  int k=j+r<all?j+r:0;
  int id=k<n?(p<DSA_K?k:list[t*DSA_K+k]):p-nb+1+k-n;
  auto* v=(const v4i*)glb((k<n?ka:kb)+size_t(row[t].base+id)*KV_DIM);
  auto* q=(const v4i*)glb(qf+(t*8+h)*KV_DIM);
  v4f a{};
#pragma unroll
  for(int i=0;i<18;i++)a=mfma_bf(v[4*i+g],q[4*i+g],a);
  a*=1.f/16.f;
  float maximum=-INFINITY;
#pragma unroll
  for(int i=0;i<4;i++){
    if(j+4*g+i>=all)a[i]=-INFINITY;
    maximum=fmaxf(maximum,a[i]);
  }
  maximum=fmaxf(maximum,__shfl_xor(maximum,16));
  maximum=fmaxf(maximum,__shfl_xor(maximum,32));
  if(r<8)*(v4f*)&out[t*68+b/2].x[r][16*(b&1)+4*g]=a;
  if(l<8)out[t*68+b/2].m[r][b&1]=maximum;
}
template<int D,int W,int Pad,int Group>
DEV void sparse_panel(uint32_t* sm,int tile,int N,const Row2* row,const __bf16* ka,const __bf16* kb,const int* list,Sc* scores,Part* parts){
#pragma clang fp contract(off)
  constexpr int B=17;
  const int t=tile%N,s=tile/N%4,stripe=tile/(N*4),tid=threadIdx.x,wave=tid/64;
  const int l=tid%64,r=l%16,h=r%8,g=l/16,head=l/8,i=4*(l%8);
  const int p=row[t].pos;
  if(p<0)return;
  const int n=min(DSA_K,p+1),nb=kb?min(SWA_W,p+1):0,all=n+nb,chunks=(all+31)/32;
  const int first=chunks*s/4,count=chunks*(s+1)/4-first;
  auto& out=parts[t*4+s];
  if(!count){if(!stripe && tid<8){out.M[tid]=-INFINITY;out.z[tid]=0;}return;}
  struct Storage {
    alignas(16) __bf16 keys[B][32][D+Pad],wt[B][8][32];
    float mx[B][8],f[B][8],zs[B][8];
  };
  static_assert(sizeof(Storage)<=65536);
  auto& tmp=*(Storage*)sm;
  auto& keys=tmp.keys;auto& wt=tmp.wt;
  auto& mx=tmp.mx;auto& f=tmp.f;auto& zs=tmp.zs;
  constexpr int rounds=(B+W-1)/W;
  auto gather=[&](int j){
    static_assert(D%(8*Group)==0);
    constexpr int R=64/Group;
    const v4i* v[32/R];
#pragma unroll
    for(int q=0;q<32/R;q++){
      int index=(first+j)*32+q*R+l/Group;
      if(index>=all)index=0;
      int id=index<n?(p<DSA_K?index:list[t*DSA_K+index]):p-nb+1+index-n;
      v[q]=(const v4i*)glb((index<n?ka:kb)+size_t(row[t].base+id)*KV_DIM+stripe*D);
    }
#pragma unroll
    for(int q=0;q<32/R;q++){
      auto* dst=(v4i*)keys[j][q*R+l/Group];
#pragma unroll
      for(int i=0;i<D/(8*Group);i++)dst[i*Group+l%Group]=*glb(v[q]+i*Group+l%Group);
    }
  };
#pragma unroll
  for(int j=0;j<rounds;j++){
    int b=wave+j*W;if(b>=count)continue;
    // At most 16 earlier groups. Each lane covers two, with the
    // canonical mask and no change to the order of denominator or PV.
    float M=-INFINITY;
#pragma unroll
    for(int z=0;z<2;z++){
      int k=(l&7)+8*z;
      if(k<b){
        auto& q=scores[t*68+first+k];
        auto pair=*(const float2*)q.m[head];
        M=fmaxf(M,fmaxf(pair.x,pair.y));
      }
    }
    M=wave_red(M,8,OpMax());
    auto x=*(const v4f*)&scores[t*68+first+b].x[head][i];
    float current=-INFINITY;
#pragma unroll
    for(int k=0;k<4;k++)current=fmaxf(current,x[k]);
    current=wave_red(current,8,OpMax());
    if(!i)mx[b][head]=current;
    float next=fmaxf(M,current),z=0;
    gather(b);
#pragma unroll
    for(int k=0;k<4;k++){x[k]=expf(x[k]-next);z+=x[k];}
    *(uint64_t*)&wt[b][head][i]=uint64_t(bf_pair(x[0],x[1]))|(uint64_t(bf_pair(x[2],x[3]))<<32);
    z=wave_red(z,8,OpAdd());
    if(!i){f[b][head]=b?expf(M-next):0.f;zs[b][head]=z;}
  }
  bar();
  if(wave<D/16){
    v4f acc{};
#pragma unroll 4
    for(int b=0;b<count;b++){
      auto x=transpose<D+Pad>(&keys[b][8*g+r/4][16*wave+4*(r%4)]);
      auto w=*(const v4i*)&wt[b][h][8*g];
      acc=mfma_bf(x,w,acc*f[b][h]);
    }
    if(r<8)*(v4f*)&out.o[r][stripe*D+16*wave+4*g]=acc;
  }
  if(!stripe && tid<8){
    float M=-INFINITY,z=0;
#pragma unroll 4
    for(int b=0;b<count;b++){M=fmaxf(M,mx[b][tid]);z=z*f[b][tid]+zs[b][tid];}
    out.M[tid]=M;out.z[tid]=z;
  }
}
template<int R,int G=1>
DEV void join_uv8(uint32_t* sm,int bx,int by,const Row2* rows,const Part* parts,const __bf16* weight,
              uint8_t* o8,uint8_t* o8s,int n){
#pragma clang fp contract(off)
  static_assert((G==1 || G==2) && G*2<=R);
  static_assert((R==4 || R==8 || R==16) && KVL==512 && VH==256 && SPLITS==4);
  const int wave=threadIdx.x/64, l=threadIdx.x%64, r=l%16, g=l/16;
  constexpr int width=32*G;
  const int h=bx/(VH/width), col=(bx%(VH/width))*width;
  const int first=by*R;
  auto* tile=(v4i(*)[65])sm;
  auto* upper=(v4f(*)[64])(tile+R);
  v4i w[16];
  if(wave<2*G){
#pragma unroll
    for(int j=0;j<16;j++)
      w[j]=((const v4i*)glb(weight))[(((h*VH+col)/16+wave)*16+j)*64+l];
  }
  const int row=first+wave;
  v4i q{};
  if(row<n && rows[row].pos>=0){
    const auto* p=parts+row*SPLITS;
    v4f x{},y{};
    float z=0,m=-INFINITY;
#pragma unroll
    for(int s=0;s<SPLITS;s++)m=fmaxf(m,p[s].M[h]);
#pragma unroll
    for(int s=0;s<SPLITS;s++){
      if(p[s].z[h]==0)continue;
      auto* a=(const v4f*)(&p[s].o[h][l*8]);
      float f=expf(p[s].M[h]-m);
      z+=f*p[s].z[h];x+=f*a[0];y+=f*a[1];
    }
    x/=z;y/=z;
    q=v4i{int(bf_pair(x[0],x[1])),int(bf_pair(x[2],x[3])),
          int(bf_pair(y[0],y[1])),int(bf_pair(y[2],y[3]))};
  }
  tile[wave][l]=q;
  __syncthreads();
  v4f a{};
  if(wave<2*G){
#pragma unroll
    for(int j=0;j<16;j++)a=mfma_bf(w[j],tile[r%R][4*j+g],a);
    if(wave&1)upper[wave/2][l]=a;
  }
  __syncthreads();
  if((wave&1)||wave>=2*G)return;
  v4f b=upper[wave/2][l];
  float v[8],m=0;
#pragma unroll
  for(int i=0;i<8;i++){
    v[i]=bf_round(i<4?a[i%4]:b[i%4]);
    m=fmaxf(m,fabsf(v[i]));
  }
  m=fmaxf(m,__shfl_xor(m,16));m=fmaxf(m,__shfl_xor(m,32));
  unsigned code=mx_code(m);
  float scale=mx_inv(code);
  int t=first+r;
  if(r>=R || t>=n)return;
  int off=(t*LH+h)*VH+col+wave*16;
  bool valid=rows[t].pos>=0;
#pragma unroll
  for(int j=0;j<8;j+=4){
    auto z=fp8x4(clamp8(v[j]*scale),clamp8(v[j+1]*scale),clamp8(v[j+2]*scale),clamp8(v[j+3]*scale));
    ((uint32_t*)(o8+off))[g+j]=valid?z:0;
  }
  if(!g)o8s[off/32]=valid?uint8_t(code):0;
}
DEV void front(const State& d,const Layer& l,uint32_t* sm){
  const int bx=blockIdx.x,tid=threadIdx.x;
  const auto& c=d.c;const auto& b=d.b;const auto& a=l.a;const auto& w=l.w;
  const bool sel=a.selects&&!d.reuse_list;
  const bool pick=sel && c.maxpos>=DSA_K;
  auto& tag=tags(d);
  const uint64_t epoch=mega::epoch(d,l);
  project<6144>(epoch,sm,d,l);
  if(sel && bx>=164 && bx<172)publish(tag.ixkey+bx-164,epoch);
  if(sel && bx>=c.N && bx<c.N+(c.N+7)/8)wait_tiles(tag.ixkey,8,epoch);
  if(sel){
    if(bx<c.N+(c.N+7)/8)
      norm8<true>(tag,epoch,sm,c.row,b.qkv,b.q8,b.q8s,w.n_q,w.n_kv,a.cs,a.kv,c.N,b.ixr,w.ix_kn_w,w.ix_kn_b,a.ixkey);
  }else if(bx<c.N)
    norm8<false>(tag,epoch,sm,c.row,b.qkv,b.q8,b.q8s,w.n_q,w.n_kv,a.cs,a.kv);
  if(sel && bx>=c.N && bx<c.N+(c.N+7)/8)publish(tag.ik+bx-c.N,epoch);
  if(bx<c.N)publish(tag.norm+bx,epoch);
  if(bx<(pick?96:32))wait_tiles(tag.norm,c.N,epoch);
  auto* tmp=reinterpret_cast<float*>(b.lat);
  project<2048>(epoch,sm,d,l);
  if(bx<(pick?96:32))publish(tag.qb+bx,epoch);
  if(pick && bx>=96 && bx<112 && tid<64)
    ix2::detail::weight(bx-96,c.S,b.xbf,w.ix_wp,tmp);
  if(pick && bx>=96 && bx<112)publish(tag.ixw+bx-96,epoch);
  if(bx<32)wait_tiles(tag.qb+4*(bx/4),3,epoch);
  else if(bx<40)wait_tiles(tag.qb,32,epoch);
  uk(d,l,8*bx+tid/64);
  if(bx<40)publish(tag.uk+bx,epoch);
  if(pick && bx>=40 && bx<40+16*c.S){
    const int j=bx-40;
    wait_tiles(tag.qb+32+4*(j%16),4,epoch);
    if(tid<64)ix2::detail::rotate(j,c.own_pos,b.iq+size_t(c.rank)*c.S*IDX_H*IDX_D,a.cs);
    publish(tag.ixrot+j,epoch);
  }
  if(pick && bx==40+16*c.S){
    wait_tiles(tag.ixw,16,epoch);
    if(tid<64)ix2::detail::finish_row(tid/32,c.S,c.own_pos,tmp,b.iw);
    publish(&tag.iw,epoch);
  }
  if(pick){
    if(tid==0)await(&tag.iw,epoch);
    if(tid>0 && tid<=c.S)await(tag.ik+tid-1,epoch);
    if(tid>=32 && tid<32+16*c.S)await(tag.ixrot+tid-32,epoch);
    __syncthreads();
  }
}
DEV void send_lists(const State& d,const Layer& l){
  const int bx=blockIdx.x;
  const int dest=bx/4;
  if(dest>=8||dest==d.c.rank)return;
  const int i=(bx%4)*512+threadIdx.x;
  if(i>=d.c.S*(DSA_K/2))return;
  const int off=d.c.rank*d.c.S*(DSA_K/2)+i;
  auto* target=(uint64_t*)l.a.ports.list[dest]+off;
  uint64_t v=((const uint64_t*)d.b.list[l.a.group])[off];
  __scoped_atomic_store_n(glb(target),v,__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
}
DEV void back(const State& d,const Layer& l,uint32_t* sm){
  const int bx=blockIdx.x,tid=threadIdx.x;
  const auto& c=d.view;const auto& b=d.b;const auto& a=l.a;
  const auto* ka=a.src;const auto* kb=a.src==a.kv?nullptr:a.kv;
  const auto* list=c.maxpos>=DSA_K?b.list[a.group]:nullptr;
  auto* sc=reinterpret_cast<Sc*>(a.parts+SPLITS*c.N);
  auto& tag=tags(d);
  uint64_t epoch=mega::epoch(d,l);
  const int score_tiles=c.N*17;
  if(bx<score_tiles)wait_tiles(tag.uk,40,epoch);
  for(int j=bx;j<score_tiles;j+=int(gridDim.x)){
    int i=j*8+tid/64;
    sparse_score16(i%c.N,i/c.N,c.row,b.qf,ka,kb,list,sc);
    publish(tag.score+j,epoch);
  }
  // Each panel for one row shares a partition, changing only stripe.
  // 256 is a multiple of N*4. Consequently all iterations require
  // exactly the same 16-key score tiles.
  const int t=bx%c.N,s=bx/c.N%4,p=c.row[t].pos;
  if(p>=0){
    int n=min(p+1,DSA_K)+(kb?min(p+1,SWA_W):0);
    int chunks=(n+31)/32,first=chunks*s/4,end=chunks*(s+1)/4;
    if(tid<2*(end-first))await(tag.score+((first*2+tid)*c.N+t)/8,epoch);
  }
  __syncthreads();
  for(int i=bx;i<c.N*64;i+=int(gridDim.x)){
    sparse_panel<32,8,8,4>(sm,i,c.N,c.row,ka,kb,list,sc,a.parts);
    __syncthreads();
  }
  publish(tag.panel+bx,epoch);
  if(bx<c.N*8){
    wait_tiles(tag.panel,256,epoch);
    join_uv8<8,1>(sm,bx%64,bx/64,c.row,a.parts,l.w.w_uv+c.rank*LH*VH*KVL,b.o8,b.o8s,c.N);
    publish(tag.uv+bx,epoch);
  }
  if(bx<96)wait_tiles(tag.uv,c.N*8,epoch);
  project<2048,true>(epoch,sm,d,l);
}
DEV void selection(const State& d,const Layer& l,uint32_t* sm){
  uint64_t epoch=mega::epoch(d,l);
  if(d.c.maxpos<16384 && epoch<0x100000000ull){
    index_tagged(d,l,sm,d.attbuf+2097152-147456,uint32_t(epoch));
  }else{
    index(d,l,sm);
    send_lists(d,l);
  }
}
} // namespace att
DEV void attention(const State& d,const Layer& l,uint32_t* sm){
  att::front(d,l,sm);
  if(l.a.selects && !d.reuse_list && d.c.maxpos>=DSA_K){
    att::selection(d,l,sm);
    exchange(d);
  }
  att::back(d,l,sm);
  __syncthreads();
}
} // namespace mega
