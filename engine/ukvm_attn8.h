#pragma once
// E2_PANEL enables native LDS transpose, score maxima and grouped UV.
// Disable at compile time to retain the original attention implementation.
#ifndef E2_PANEL
#define E2_PANEL 1
#endif
#if E2_PANEL
// Split attention for eight heads. Adapted from own_attn / own_join.
// Same key order, 32-key blocks, running max and partial order as SG=4.
// ops.h supplies the wave reductions.
#include "batch.h"
#include "prefill.h"
namespace ukvm {
struct alignas(16) Part { float o[LH][KVL], M[LH], z[LH]; };
static_assert(sizeof(Part) == 16448);

// two score waves and eight value waves. While computing scores
// for block b, the other waves finish block b-1. The first workgroup
// barrier protects both score and old weights. Then wave 0 normalizes
// the new scores while the value waves refill the old LDS buffer,
// fetch block b+2 and read one sparse list index for block b+3.
// The second barrier publishes weights + keys for the next iteration.
// CDNA4 transposed LDS load. In each 16-lane group, output lane r
// takes BF16 element r%4 from input lanes r/4+4*j for j=0..3.
// Each input lane l addresses row l/4 and column 4*(l%4) in an
// 8x16 tile. The second load moves down four rows of Stride BF16s.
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
constexpr int SPLITS=4;
template<int W=8>
__global__ __launch_bounds__(64*(W+2)) void attend(const Row2* rows,const __bf16* qf,
    const __bf16* ka,const __bf16* kb,const int32_t* list,Part* parts) {
#pragma clang fp contract(off)
  constexpr int COLS=KVL/(16*W);
  constexpr int V=W*2,I=(72+V-1)/V;
  const int t=blockIdx.x, p=blockIdx.y, tid=threadIdx.x;
  const int l=tid%64, r=l%16, g=l/16, wave=tid/64;
  int pos=rows[t].pos;
  if(pos<0) return;
  int n=min(DSA_K,pos+1), nb=kb?min(SWA_W,pos+1):0, total=n+nb;
  int chunks=(total+31)/32, first=chunks*p/SPLITS, end=chunks*(p+1)/SPLITS;
  Part& out=parts[t*SPLITS+p];
  if(first>=end) {
    if(tid<LH) {out.M[tid]=-INFINITY; out.z[tid]=0;}
    return;
  }
  ka+=size_t(rows[t].base)*KV_DIM;
  if(kb) kb+=size_t(rows[t].base)*KV_DIM;
  if(pos<DSA_K) list=nullptr;
  else list+=size_t(t)*DSA_K;
  __shared__ alignas(16) __bf16 keys[2][32][KV_DIM+16], w[LH][40];
  __shared__ alignas(16) float score[LH][36];
  __shared__ float factor[LH];
  const int h=r&7;
  const int ki=(tid-128)/V, col=(tid-128)%V;
  v4f acc[COLS]{};
  float M=-INFINITY,z=0;
  v4i query[18];
  if(wave<2) {
    const auto* q=(const v4i*)glb(qf+(t*LH+h)*KV_DIM);
#pragma unroll
    for(int s=0;s<18;s++)query[s]=q[4*s+g];
  }
  struct Block {v4i x[I];};
  // Nonnegative offsets use the first bank. Encode a window offset as -1-id.
  auto get_key=[&](int b) {
    int j=b*32+ki;
    if(j>=total)j=0;
    return j<n ? (list?list[j]:j) : -(pos-nb+1+j-n)-1;
  };
  auto fetch=[&](int id,Block& buf){
    const auto* k=id>=0?ka+size_t(id)*KV_DIM:kb+size_t(-1-id)*KV_DIM;
#pragma unroll
    for(int i=0;i<I;i++)if(col+i*V<72)buf.x[i]=*(const v4i*)glb(k+8*(col+i*V));
  };
  auto dump=[&](const Block& x,int set) {
#pragma unroll
    for(int i=0;i<I;i++)if(col+i*V<72)((v4i*)keys[set][ki])[col+i*V]=x.x[i];
  };
  auto consume=[&](int set) {
    auto v=*(const v4i*)&w[h][8*g];
    float f=factor[h];
#pragma unroll
    for(int j=0;j<COLS;j++)acc[j]=mfma_bf(transpose<KV_DIM+16>(&keys[set][8*g+r/4][(wave-2)*16*COLS+16*j+4*(r%4)]),v,acc[j]*f);
  };
  Block pending;
  int fwd=0;
  if(wave>=2) {
    int cur=get_key(first);
    int nxt=first+1<end?get_key(first+1):0;
    if(first+2<end)fwd=get_key(first+2);
    Block head;
    fetch(cur,head);
    dump(head,first&1);
    if(first+1<end)fetch(nxt,pending);
  }
  bar();
  for(int b=first;b<end;b++){
    if(wave<2){
      auto* k=(const v4i*)keys[b&1][wave*16+r];
      v4f x{};
#pragma unroll
      for(int s=0;s<18;s++)x=mfma_bf(k[4*s+g],query[s],x);
      if(r<8)*(v4f*)&score[r][wave*16+4*g]=x*(1.f/16.f);
    }else if(b>first)consume((b-1)&1);
    bar();
    if(wave>=2 && b+1<end){
      dump(pending,(b+1)&1);
      if(b+2<end){
        fetch(fwd,pending);
        if(b+3<end)fwd=get_key(b+3);
      }
    }
    if(wave==0){
      int head=l/8, i=4*(l%8);
      v4f e=*(v4f*)&score[head][i];
      float m=-INFINITY;
#pragma unroll
      for(int j=0;j<4;j++) {
        if(b*32+i+j>=total)e[j]=-INFINITY;
        m=fmaxf(m,e[j]);
      }
      float next=fmaxf(M,wave_red(m,8,OpMax())),f=b>first?expf(M-next):0.f;
      float zb=0;
#pragma unroll
      for(int j=0;j<4;j++) {e[j]=expf(e[j]-next);zb+=e[j];}
      *(uint64_t*)&w[head][i]=uint64_t(bf_pair(e[0],e[1]))|(uint64_t(bf_pair(e[2],e[3]))<<32);
      z=z*f+wave_red(zb,8,OpAdd());M=next;
      if(i==0)factor[head]=f;
    }
    bar();
  }
  if(wave>=2)consume((end-1)&1);
  if(wave==0 && l%8==0){out.M[l/8]=M;out.z[l/8]=z;}
  if(wave>=2 && r<LH) {
#pragma unroll
    for(int j=0;j<COLS;j++) *(v4f*)&out.o[r][((wave-2)*COLS+j)*16+4*g]=acc[j];
  }
}
static __global__ void finish(const Row2* rows,__bf16* lat,const Part* parts){
#pragma clang fp contract(off)
  const int t=blockIdx.x,h=blockIdx.y,d=2*threadIdx.x;
  uint32_t* dst=(uint32_t*)(lat+(t*LH+h)*KVL+d);
  if(rows[t].pos<0){*dst=0;return;}
  auto P=parts+t*SPLITS;
  float m=-INFINITY,z=0,x=0,y=0;
#pragma unroll
  for(int s=0;s<SPLITS;s++)m=fmaxf(m,P[s].M[h]);
#pragma unroll
  for(int s=0;s<SPLITS;s++){
    if(P[s].z[h]==0)continue;
    float f=expf(P[s].M[h]-m);
    z+=f*P[s].z[h];x+=f*P[s].o[h][d];y+=f*P[s].o[h][d+1];
  }
  *dst=bf_pair(x/z,y/z);
}
// When the number of queries is small, expose independent QK blocks
// first. Then one CTA processes one 32-key group per wave (wave zero
// may process a second group), retaining a stripe of PV keys in LDS.
// The maximum may be prefixed in parallel. The scale factors, denominator
// and BF16-rounded matrix products are still applied in canonical order.
// Only stripe 0 writes the shared M and z outputs. Scores occupy dead
// tail space after the partials, within driver.h's 16-part per-row budget.
// m[h] holds two independent 16-key maxima for head h. The last
// block writes both halves even when the second is all padding.
struct alignas(16) Sc { float x[8][32]; float m[8][2]; };
static_assert(sizeof(Sc)*68+sizeof(Part)*4<sizeof(Part)*16);
static __global__ __launch_bounds__(64)
void sparse_score16(const Row2* row,const __bf16* qf,const __bf16* ka,const __bf16* kb,const int* list,Sc* out){
#pragma clang fp contract(off)
  int t=blockIdx.x,b=blockIdx.y,j=b*16, l=threadIdx.x,g=l/16,r=l%16,h=r%8;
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
static __global__ __launch_bounds__(64*W)
void sparse_panel(const Row2* row,const __bf16* ka,const __bf16* kb,const int* list,Sc* scores,Part* parts){
#pragma clang fp contract(off)
  constexpr int B=17;
  const int t=blockIdx.x,s=blockIdx.y,stripe=blockIdx.z,tid=threadIdx.x,wave=tid/64;
  const int l=tid%64,r=l%16,h=r%8,g=l/16,head=l/8,i=4*(l%8);
  const int p=row[t].pos;
  if(p<0)return;
  const int n=min(DSA_K,p+1),nb=kb?min(SWA_W,p+1):0,all=n+nb,chunks=(all+31)/32;
  const int first=chunks*s/4,count=chunks*(s+1)/4-first;
  auto& out=parts[t*4+s];
  if(!count){if(!stripe && tid<8){out.M[tid]=-INFINITY;out.z[tid]=0;}return;}
  __shared__ alignas(16) __bf16 keys[B][32][D+Pad];
  __shared__ alignas(16) __bf16 wt[B][8][32];
  __shared__ float mx[B][8],f[B][8],zs[B][8];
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
inline void partial8(const Call2& c,const Buf2& b,const __bf16* ka,const __bf16* kb,
                       const int32_t* list,Part* parts,hipStream_t st){
  if(c.N<=16 && c.maxpos>=DSA_K){
    auto* sc=reinterpret_cast<Sc*>(parts+SPLITS*c.N);
    sparse_score16<<<dim3(c.N,136),64,0,st>>>(c.row,b.qf,ka,kb,list,sc);
    if(c.N<=8)
      sparse_panel<64,16,8,4><<<dim3(c.N,4,8),1024,0,st>>>(c.row,ka,kb,list,sc,parts);
    else
      sparse_panel<128,16,8,4><<<dim3(c.N,4,4),1024,0,st>>>(c.row,ka,kb,list,sc,parts);
    return;
  }
  constexpr int W=8;
  attend<W><<<dim3(c.N,SPLITS),64*(W+2),0,st>>>(c.row,b.qf,ka,kb,list,parts);
}
// Each CTA joins four attention partitions once per row and shares the
// BF16 latent vectors among G adjacent MX scale groups of 32 channels.
// Wave i joins row i in the original partition order. In each projection
// pair, the odd wave hands its 16-channel half to the even wave via LDS.
// Preserve ukvm::finish and ukvm::project_body<false,2,1,LH> arithmetic
// and rounding (pf_uv, ops.h, original join).
template<int R,int G=1>
__global__ __launch_bounds__(64*R)
void join_uv8(const Row2* rows,const Part* parts,const __bf16* weight,
              uint8_t* o8,uint8_t* o8s,int n){
#pragma clang fp contract(off)
  static_assert((G==1 || G==2) && G*2<=R);
  static_assert((R==4 || R==8 || R==16) && KVL==512 && VH==256 && SPLITS==4);
  const int wave=threadIdx.x/64, l=threadIdx.x%64, r=l%16, g=l/16;
  constexpr int width=32*G;
  const int h=blockIdx.x/(VH/width), col=(blockIdx.x%(VH/width))*width;
  const int first=blockIdx.y*R;
  __shared__ v4i tile[R][65];
  __shared__ v4f upper[G][64];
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
inline void attention_uv8(const Call2& c,const Buf2& b,const __bf16* ka,const __bf16* kb,
                          const int32_t* list,Part* parts,const __bf16* pv,hipStream_t st){
  partial8(c,b,ka,kb,list,parts,st);
  const auto* w=pv+c.rank*LH*VH*KVL;
  if(c.N<=16)
    join_uv8<4><<<dim3(LH*VH/32,(c.N+3)/4),256,0,st>>>(c.row,parts,w,b.o8,b.o8s,c.N);
  else if(c.N<=32)
    join_uv8<8><<<dim3(LH*VH/32,(c.N+7)/8),512,0,st>>>(c.row,parts,w,b.o8,b.o8s,c.N);
  else
    join_uv8<8,2><<<dim3(LH*VH/64,(c.N+7)/8),512,0,st>>>(c.row,parts,w,b.o8,b.o8s,c.N);
}
inline void attention8(const Call2& c,const Buf2& b,const __bf16* ka,const __bf16* kb,
                       const int32_t* list,Part* parts,hipStream_t st){
  partial8(c,b,ka,kb,list,parts,st);
  finish<<<dim3(c.N,LH),256,0,st>>>(c.row,b.lat,parts);
}
}
#else
// Split attention for eight heads. Adapted from own_attn / own_join.
// Same key order, 32-key blocks, running max and partial order as SG=4.
// m12 prefill.h supplies Tr8, ops.h supplies the wave reductions.
#include "batch.h"
#include "prefill.h"
namespace ukvm {
struct alignas(16) Part { float o[LH][KVL], M[LH], z[LH]; };
static_assert(sizeof(Part) == 16448);

// two score waves and eight value waves. While computing scores
// for block b, the other waves finish block b-1. The first workgroup
// barrier protects both score and old weights. Then wave 0 normalizes
// the new scores while the value waves refill the old LDS buffer,
// fetch block b+2 and read one sparse list index for block b+3.
// The second barrier publishes weights + keys for the next iteration.
constexpr int SPLITS=4;
template<int W=8>
__global__ __launch_bounds__(64*(W+2)) void attend(const Row2* rows,const __bf16* qf,
    const __bf16* ka,const __bf16* kb,const int32_t* list,Part* parts) {
#pragma clang fp contract(off)
  constexpr int COLS=KVL/(16*W);
  constexpr int V=W*2,I=(72+V-1)/V;
  const int t=blockIdx.x, p=blockIdx.y, tid=threadIdx.x;
  const int l=tid%64, r=l%16, g=l/16, wave=tid/64;
  int pos=rows[t].pos;
  if(pos<0) return;
  int n=min(DSA_K,pos+1), nb=kb?min(SWA_W,pos+1):0, total=n+nb;
  int chunks=(total+31)/32, first=chunks*p/SPLITS, end=chunks*(p+1)/SPLITS;
  Part& out=parts[t*SPLITS+p];
  if(first>=end) {
    if(tid<LH) {out.M[tid]=-INFINITY; out.z[tid]=0;}
    return;
  }
  ka+=size_t(rows[t].base)*KV_DIM;
  if(kb) kb+=size_t(rows[t].base)*KV_DIM;
  if(pos<DSA_K) list=nullptr;
  else list+=size_t(t)*DSA_K;
  __shared__ alignas(16) __bf16 keys[2][32][KV_DIM+8], w[LH][40];
  __shared__ alignas(16) float score[LH][36];
  __shared__ float factor[LH];
  const int h=r&7;
  const int ki=(tid-128)/V, col=(tid-128)%V;
  const Tr8 tr=tr8_init(l);
  v4f acc[COLS]{};
  float M=-INFINITY,z=0;
  v4i query[18];
  if(wave<2) {
    const auto* q=(const v4i*)glb(qf+(t*LH+h)*KV_DIM);
#pragma unroll
    for(int s=0;s<18;s++)query[s]=q[4*s+g];
  }
  struct Block {v4i x[I];};
  // Nonnegative offsets use the first bank. Encode a window offset as -1-id.
  auto get_key=[&](int b) {
    int j=b*32+ki;
    if(j>=total)j=0;
    return j<n ? (list?list[j]:j) : -(pos-nb+1+j-n)-1;
  };
  auto fetch=[&](int id,Block& buf){
    const auto* k=id>=0?ka+size_t(id)*KV_DIM:kb+size_t(-1-id)*KV_DIM;
#pragma unroll
    for(int i=0;i<I;i++)if(col+i*V<72)buf.x[i]=*(const v4i*)glb(k+8*(col+i*V));
  };
  auto dump=[&](const Block& x,int set) {
#pragma unroll
    for(int i=0;i<I;i++)if(col+i*V<72)((v4i*)keys[set][ki])[col+i*V]=x.x[i];
  };
  auto consume=[&](int set) {
    auto* a=(const v4i*)(keys[set][8*g+h]+(wave-2)*16*COLS+(r&8));
    auto v=*(const v4i*)&w[h][8*g];
    float f=factor[h];
#pragma unroll
    for(int j=0;j<COLS;j++)acc[j]=mfma_bf(tr8(a[2*j],tr),v,acc[j]*f);
  };
  Block pending;
  int fwd=0;
  if(wave>=2) {
    int cur=get_key(first);
    int nxt=first+1<end?get_key(first+1):0;
    if(first+2<end)fwd=get_key(first+2);
    Block head;
    fetch(cur,head);
    dump(head,first&1);
    if(first+1<end)fetch(nxt,pending);
  }
  bar();
  for(int b=first;b<end;b++){
    if(wave<2){
      auto* k=(const v4i*)keys[b&1][wave*16+r];
      v4f x{};
#pragma unroll
      for(int s=0;s<18;s++)x=mfma_bf(k[4*s+g],query[s],x);
      if(r<8)*(v4f*)&score[r][wave*16+4*g]=x*(1.f/16.f);
    }else if(b>first)consume((b-1)&1);
    bar();
    if(wave>=2 && b+1<end){
      dump(pending,(b+1)&1);
      if(b+2<end){
        fetch(fwd,pending);
        if(b+3<end)fwd=get_key(b+3);
      }
    }
    if(wave==0){
      int head=l/8, i=4*(l%8);
      v4f e=*(v4f*)&score[head][i];
      float m=-INFINITY;
#pragma unroll
      for(int j=0;j<4;j++) {
        if(b*32+i+j>=total)e[j]=-INFINITY;
        m=fmaxf(m,e[j]);
      }
      float next=fmaxf(M,wave_red(m,8,OpMax())),f=b>first?expf(M-next):0.f;
      float zb=0;
#pragma unroll
      for(int j=0;j<4;j++) {e[j]=expf(e[j]-next);zb+=e[j];}
      *(uint64_t*)&w[head][i]=uint64_t(bf_pair(e[0],e[1]))|(uint64_t(bf_pair(e[2],e[3]))<<32);
      z=z*f+wave_red(zb,8,OpAdd());M=next;
      if(i==0)factor[head]=f;
    }
    bar();
  }
  if(wave>=2)consume((end-1)&1);
  if(wave==0 && l%8==0){out.M[l/8]=M;out.z[l/8]=z;}
  if(wave>=2 && r<LH) {
#pragma unroll
    for(int j=0;j<COLS;j++) *(v4f*)&out.o[r][((wave-2)*COLS+j)*16+4*g]=acc[j];
  }
}
static __global__ void finish(const Row2* rows,__bf16* lat,const Part* parts){
#pragma clang fp contract(off)
  const int t=blockIdx.x,h=blockIdx.y,d=2*threadIdx.x;
  uint32_t* dst=(uint32_t*)(lat+(t*LH+h)*KVL+d);
  if(rows[t].pos<0){*dst=0;return;}
  auto P=parts+t*SPLITS;
  float m=-INFINITY,z=0,x=0,y=0;
#pragma unroll
  for(int s=0;s<SPLITS;s++)m=fmaxf(m,P[s].M[h]);
#pragma unroll
  for(int s=0;s<SPLITS;s++){
    if(P[s].z[h]==0)continue;
    float f=expf(P[s].M[h]-m);
    z+=f*P[s].z[h];x+=f*P[s].o[h][d];y+=f*P[s].o[h][d+1];
  }
  *dst=bf_pair(x/z,y/z);
}
// When the number of queries is small, expose independent QK blocks
// first. Then one CTA processes one 32-key group per wave (wave zero
// may process a second group), retaining a stripe of PV keys in LDS.
// The maximum may be prefixed in parallel. The scale factors, denominator
// and BF16-rounded matrix products are still applied in canonical order.
// Only stripe 0 writes the shared M and z outputs. Scores occupy dead
// tail space after the partials, within driver.h's 16-part per-row budget.
struct alignas(16) Sc { float x[8][32]; };
static_assert(sizeof(Sc)*68+sizeof(Part)*4<sizeof(Part)*16);
static __global__ __launch_bounds__(64)
void sparse_score16(const Row2* row,const __bf16* qf,const __bf16* ka,const __bf16* kb,const int* list,Sc* out){
#pragma clang fp contract(off)
  int t=blockIdx.x,b=blockIdx.y,j=b*16, l=threadIdx.x,g=l/16,r=l%16,h=r%8;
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
  if(r<8)*(v4f*)&out[t*68+b/2].x[r][16*(b&1)+4*g]=a*(1.f/16.f);
}
template<int D,int W,int Pad,int Group>
static __global__ __launch_bounds__(64*W)
void sparse_panel(const Row2* row,const __bf16* ka,const __bf16* kb,const int* list,Sc* scores,Part* parts){
#pragma clang fp contract(off)
  constexpr int B=17;
  const int t=blockIdx.x,s=blockIdx.y,stripe=blockIdx.z,tid=threadIdx.x,wave=tid/64;
  const int l=tid%64,r=l%16,h=r%8,g=l/16,head=l/8,i=4*(l%8);
  const int p=row[t].pos;
  if(p<0)return;
  const int n=min(DSA_K,p+1),nb=kb?min(SWA_W,p+1):0,all=n+nb,chunks=(all+31)/32;
  const int first=chunks*s/4,count=chunks*(s+1)/4-first;
  auto& out=parts[t*4+s];
  if(!count){if(!stripe && tid<8){out.M[tid]=-INFINITY;out.z[tid]=0;}return;}
  __shared__ alignas(16) __bf16 keys[B][32][D+Pad];
  __shared__ alignas(16) __bf16 wt[B][8][32];
  __shared__ float mx[B][8],f[B][8],zs[B][8];
  constexpr int rounds=(B+W-1)/W;
  v4f e[rounds]{};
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
    auto a=*(const v4f*)&scores[t*68+first+b].x[head][i];
    float M=-INFINITY;
#pragma unroll
    for(int k=0;k<4;k++){
      if((first+b)*32+i+k>=all)a[k]=-INFINITY;
      M=fmaxf(M,a[k]);
    }
    e[j]=a;
    M=wave_red(M,8,OpMax());
    if(!i)mx[b][head]=M;
    gather(b);
  }
  bar();
#pragma unroll
  for(int j=0;j<rounds;j++){
    int b=wave+j*W;if(b>=count)continue;
    float M=-INFINITY,z=0;
#pragma unroll
    for(int k=0;k<B;k++)if(k<b)M=fmaxf(M,mx[k][head]);
    float next=fmaxf(M,mx[b][head]);
    auto x=e[j];
#pragma unroll
    for(int k=0;k<4;k++){x[k]=expf(x[k]-next);z+=x[k];}
    *(uint64_t*)&wt[b][head][i]=uint64_t(bf_pair(x[0],x[1]))|(uint64_t(bf_pair(x[2],x[3]))<<32);
    z=wave_red(z,8,OpAdd());
    if(!i){f[b][head]=b?expf(M-next):0.f;zs[b][head]=z;}
  }
  bar();
  if(wave<D/16){
    v4f acc{};
    const Tr8 tr=tr8_init(l);
#pragma unroll 4
    for(int b=0;b<count;b++){
      auto x=tr8(*(const v4i*)&keys[b][8*g+h][16*wave+(r&8)],tr);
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
inline void partial8(const Call2& c,const Buf2& b,const __bf16* ka,const __bf16* kb,
                       const int32_t* list,Part* parts,hipStream_t st){
  if(c.N<=16 && c.maxpos>=DSA_K){
    auto* sc=reinterpret_cast<Sc*>(parts+SPLITS*c.N);
    sparse_score16<<<dim3(c.N,136),64,0,st>>>(c.row,b.qf,ka,kb,list,sc);
    if(c.N<=8)
      sparse_panel<64,16,0,4><<<dim3(c.N,4,8),1024,0,st>>>(c.row,ka,kb,list,sc,parts);
    else
      sparse_panel<128,16,8,4><<<dim3(c.N,4,4),1024,0,st>>>(c.row,ka,kb,list,sc,parts);
    return;
  }
  constexpr int W=8;
  attend<W><<<dim3(c.N,SPLITS),64*(W+2),0,st>>>(c.row,b.qf,ka,kb,list,parts);
}
// One CTA produces a 32-channel MX group for R tokens. Wave i joins row i
// in the original partition order. Each lane rounds eight BF16s into LDS.
// The first two waves compute one 16-column UV tile each. Wave 0 then has
// both halves of every scale group. No intermediate HBM write of b.lat.
// The reduction matches finish above, and projection + quantization follow
// ukvm::project_body<false,2,1,LH> (pf_uv, ops.h).
template<int R>
__global__ __launch_bounds__(64*R)
void join_uv8(const Row2* rows,const Part* parts,const __bf16* weight,
              uint8_t* o8,uint8_t* o8s,int n){
#pragma clang fp contract(off)
  static_assert((R==8 || R==16) && KVL==512 && VH==256 && SPLITS==4);
  const int wave=threadIdx.x/64, l=threadIdx.x%64, r=l%16, g=l/16;
  const int h=blockIdx.x/(VH/32), col=(blockIdx.x%(VH/32))*32;
  const int first=blockIdx.y*R;
  __shared__ v4i tile[R][65];
  __shared__ v4f upper[64];
  v4i w[16];
  if(wave<2){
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
  if(wave<2){
#pragma unroll
    for(int j=0;j<16;j++)a=mfma_bf(w[j],tile[r%R][4*j+g],a);
    if(wave==1)upper[l]=a;
  }
  __syncthreads();
  if(wave!=0)return;
  v4f b=upper[l];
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
  int off=(t*LH+h)*VH+col;
  bool valid=rows[t].pos>=0;
#pragma unroll
  for(int j=0;j<8;j+=4){
    auto z=fp8x4(clamp8(v[j]*scale),clamp8(v[j+1]*scale),clamp8(v[j+2]*scale),clamp8(v[j+3]*scale));
    ((uint32_t*)(o8+off))[g+j]=valid?z:0;
  }
  if(!g)o8s[off/32]=valid?uint8_t(code):0;
}
inline void attention_uv8(const Call2& c,const Buf2& b,const __bf16* ka,const __bf16* kb,
                          const int32_t* list,Part* parts,const __bf16* pv,hipStream_t st){
  partial8(c,b,ka,kb,list,parts,st);
  const auto* w=pv+c.rank*LH*VH*KVL;
  if(c.N<=32)
    join_uv8<8><<<dim3(LH*VH/32,(c.N+7)/8),512,0,st>>>(c.row,parts,w,b.o8,b.o8s,c.N);
  else
    join_uv8<16><<<dim3(LH*VH/32,(c.N+15)/16),1024,0,st>>>(c.row,parts,w,b.o8,b.o8s,c.N);
}
inline void attention8(const Call2& c,const Buf2& b,const __bf16* ka,const __bf16* kb,
                       const int32_t* list,Part* parts,hipStream_t st){
  partial8(c,b,ka,kb,list,parts,st);
  finish<<<dim3(c.N,LH),256,0,st>>>(c.row,b.lat,parts);
}
}
#endif
