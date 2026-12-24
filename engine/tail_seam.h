// Local layer boundaries for row owners. Arithmetic mirrors
// prefill.h pf_sum and pf_seam. All producers must have finished on stream.
#pragma once
#include "batch.h"
#include "ops.h"
namespace tail {
static_assert(THREADS==512 && WAVES==8 && HID==6144 && RANKS==8);
constexpr int words=HID/4;
struct Args {
  const __bf16* input; // [8,stride,HID], one already-rounded [rows,HID], or embedding table
  int stride;
  __bf16 *res, *x0;
  float *beta;
  const float *nw;
  __bf16 *xbf;                      // optional
  uint8_t *x8, *x8s;                // both null to skip MX quantization
  const __bf16 *gate;               // non-null opens a new loop after any close
  float bias;
  bool close, fresh;
  const int32_t *pos = nullptr;     // -1 marks padding
  const Row2 *row = nullptr;        // when embedding by owner row
};
DEV void unpack(uint64_t a,float* x) {
  x[0]=bf_lo(uint32_t(a)); x[1]=bf_hi(uint32_t(a));
  x[2]=bf_lo(uint32_t(a>>32)); x[3]=bf_hi(uint32_t(a>>32));
}
DEV uint64_t pack(const float* x) {
  return uint64_t(bf_pair(x[0],x[1])) | uint64_t(bf_pair(x[2],x[3]))<<32;
}
// 64-bit words. Router order [row/16][col/8][row%16][col%8].
template<bool packed> DEV int index(int w) {
  if constexpr (!packed) return w;
  int row=w/words, col=w%words;
  return (row/16)*(16*words) + (col/2)*32 + (row&15)*2 + (col&1);
}
#ifndef E2_RECEIVE_O
#define E2_RECEIVE_O 0
#endif
#if E2_RECEIVE_O
struct NoStart { DEV void operator()() const {} };
template<int count,bool packed=false,bool regular=false,int Shift=0,class Start=NoStart>
__global__ __launch_bounds__(THREADS) void boundary(Args a,Start start={}) {
#pragma clang fp contract(off)
  start();
#else
template<int count,bool packed=false,bool regular=false,int Shift=0>
__global__ __launch_bounds__(THREADS) void boundary(Args a) {
#pragma clang fp contract(off)
#endif
  // Let the compiler schedule all loads together on the common path.
  // Fresh inputs, loop gates and the final hidden state use the general path.
  if constexpr(regular){
    static_assert(count==8);
    a.fresh=false; a.gate=nullptr; a.close=false; a.row=nullptr;
  }
  const int t=blockIdx.x, tid=threadIdx.x, wave=tid>>6, lane=tid&63;
  const int at=t*words+tid;
  auto* residual=reinterpret_cast<uint64_t*>(a.res);
  auto* loop=reinterpret_cast<uint64_t*>(a.x0);
  auto* normed=reinterpret_cast<uint64_t*>(a.xbf);
  auto* mx=reinterpret_cast<uint32_t*>(a.x8);
  if(a.pos && a.pos[t]<0) {
    for(int w=at;w<(t+1)*words;w+=THREADS) {
      residual[w]=0;
      if(loop) loop[w]=0;
      if(regular||normed) normed[index<packed>(w)]=0;
      if(regular||mx) {mx[w]=0; if(!(w&7)) a.x8s[w>>3]=0;}
    }
    if(!tid && a.beta) a.beta[t]=0;
    return;
  }
  const size_t token=a.row ? a.row[t].token : uint32_t(t);
  const auto* src=reinterpret_cast<const uint64_t*>(a.input)+token*words+tid;
  const float beta=a.close ? a.beta[t] : 0;
  __shared__ float red[WAVES];
  float val[3][4], ss=0;
  #pragma unroll
  for(int k=0;k<3;k++) {
    uint64_t data[count];
    #pragma unroll
    for(int r=0;r<count;r++) data[r]=src[r*a.stride*words+k*THREADS];
    const int w=at+k*THREADS;
    float prev[4], start[4];
    if(!a.fresh) unpack(residual[w+Shift],prev);
    if(a.close) unpack(loop[w],start);
    unpack(data[0],val[k]);
    #pragma unroll
    for(int r=1;r<count;r++) {
      float add[4]; unpack(data[r],add);
      for(int j=0;j<4;j++) val[k][j]+=add[j];
    }
    for(int j=0;j<4;j++) {
      float v=bf_round(val[k][j]);
      if(!a.fresh) v=bf_round(v+prev[j]);
      if(a.close) v=bf_round(start[j]+bf_round(beta*bf_round(v-start[j])));
      val[k][j]=v;
      ss+=v*v;
    }
    residual[w]=pack(val[k]);
    if(a.gate) loop[w]=pack(val[k]);
  }
  ss=wave_red(ss,64,OpAdd());
  if(!lane) red[wave]=ss;
  bar();
  float mean=0;
  for(int i=0;i<WAVES;i++) mean+=red[i];
  mean/=float(HID);
  if(a.gate) {
    bar(); // red[] now reused for the gate dot product
    const float gain=1.f/sqrtf(mean+1.1920928955078125e-7f);
    float d=0;
    for(int k=0;k<3;k++) for(int j=0;j<4;j++)
      d+=bf_round(val[k][j]*gain)*float(a.gate[(tid+k*THREADS)*4+j]);
    d=wave_red(d,64,OpAdd());
    if(!lane) red[wave]=d;
    bar();
    if(!tid) {
      d=0;
      for(int i=0;i<WAVES;i++) d+=red[i];
      const float lg=bf_round(bf_round(d)+a.bias);
      a.beta[t]=bf_round(1.f/(1.f+expf(-lg)));
    }
  }
  const float inv=1.f/sqrtf(mean+1.e-5f);
  #pragma unroll
  for(int k=0;k<3;k++) {
    const int w=at+k*THREADS;
    float x[4], am=0;
    for(int j=0;j<4;j++) {
      x[j]=bf_round(val[k][j]*inv*a.nw[(tid+k*THREADS)*4+j]);
      am=fmaxf(am,fabsf(x[j]));
    }
    if(regular||normed) normed[index<packed>(w)]=pack(x);
    if(regular||mx) {
      const auto code=mx_code(wave_red(am,8,OpMax()));
      const float s=mx_inv(code);
      mx[w]=fp8x4(clamp8(x[0]*s),clamp8(x[1]*s),clamp8(x[2]*s),clamp8(x[3]*s));
      if(!(w&7)) a.x8s[w>>3]=uint8_t(code);
    }
  }
}
inline bool regular(const Args& a){
  return !a.fresh && !a.gate && !a.close && !a.row && a.xbf && a.x8 && a.x8s;
}
inline void launch(Args a,int rows,int count,hipStream_t st) {
  if(rows<=0) return;
  if(count==1) boundary<1><<<rows,THREADS,0,st>>>(a);
  else if(regular(a)) boundary<8,false,true><<<rows,THREADS,0,st>>>(a);
  else boundary<8><<<rows,THREADS,0,st>>>(a);
}
inline void seam_a(const Call2& c,const Buf2& b,const float* nw,const __bf16* embedding,
                   const __bf16* gate,float bias,bool close,hipStream_t st) {
  Args a{embedding?embedding:b.back,c.S,b.res,b.x0,b.beta,nw,b.xbf,b.x8,b.x8s,
         gate,bias,close,embedding!=nullptr,c.own_pos,embedding?c.row+c.rank*c.S:nullptr};
  launch(a,c.S,embedding?1:8,st);
}
inline void seam_m(const Call2& c,const Buf2& b,const float* nw,hipStream_t st) {
  Args a{b.opart,c.S,b.res,b.x0,b.beta,nw,b.xbf,b.x8,b.x8s,nullptr,0.f,false,false,c.own_pos};
  launch(a,c.S,8,st);
}
// For Packed=2 only. Allocate [ceil(S/16),768,16,8] for xbf. Last
// block at row >= S is unused and must not be consumed as a valid token.
inline void seam_m_packed(const Call2& c,const Buf2& b,const float* nw,hipStream_t st) {
  Args a{b.opart,c.S,b.res,b.x0,b.beta,nw,b.xbf,b.x8,b.x8s,nullptr,0.f,false,false,c.own_pos};
  if(c.S<=0)return;
  if(regular(a))boundary<8,true,true><<<c.S,THREADS,0,st>>>(a);
  else boundary<8,true><<<c.S,THREADS,0,st>>>(a);
}
} // namespace tail
