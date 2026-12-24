#pragma once
#include "ops.h"
// Eight tagged partial sums per token. One CTA owns the 64 lanes of
// one wave, three nonadjacent 256-column strips per token.
constexpr int SL_N=8;
struct SeamLds { uint32_t res[384],x0[384]; };
struct SeamBox {                      // this GPU, device scope
  // [parity, +2 for the pseudo slots >= 106][half][token][slice] sum of squares. The pseudo slots need their own copy: the last one
  // and slot 0 of the next step have the same parity, and a rejected row's workgroup may still be reading when slot 0 starts.
  pair_t ss[4][2][MAX_T][64];
  pair_t gdot[2][MAX_T][64];          // [cycle][token][slice] damp-gate dot product
};
struct SeamEnv {
  SeamBox* box;
  const pair_t* next;                 // [MAX_T] input tokens of the step, tag = tag of slot 0 (HeadBox.next)
  const __bf16* embed;                // [VOCAB][6144] embedding table
  const __bf16* gate_w[2];            // loop_region_gate_1_{0,1}.weight [6144]
  float gate_b[2];                    // its bias (bf16 value)
};

typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
typedef short i16x2_t __attribute__((ext_vector_type(2)));
__device__ inline float lo_f(uint32_t p) { return float(__builtin_bit_cast(bf16x2_t, p)[0]); }
__device__ inline float hi_f(uint32_t p) { return float(__builtin_bit_cast(bf16x2_t, p)[1]); }
__device__ inline uint32_t mk_bf(float a, float b) { bf16x2_t v; v[0] = (__bf16)a; v[1] = (__bf16)b; return __builtin_bit_cast(uint32_t, v); }
__device__ inline float rbf(float a) { return float((__bf16)a); }

// ---- wave reductions (64 lanes), same tree on every rank, so the ranks stay bit-identical
#define DPPF(v, ctl) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), ctl, 0xf, 0xf, true))
template <class Op> __device__ inline float row16_reduce(float v, Op op) {
  v = op(v, DPPF(v, 0xB1)); v = op(v, DPPF(v, 0x4E)); v = op(v, DPPF(v, 0x124)); return op(v, DPPF(v, 0x128)); }   // quad_perm x2, row_ror 4, 8
// TRAP (measured, clang 23 in the ROCm image): __builtin_bit_cast(float, vec[1]) reads vec[0]. Copy the element out first.
__device__ inline float as_f(uint32_t v) { return __builtin_bit_cast(float, v); }
template <class Op> __device__ inline float wave_reduce(float v, Op op) {
  v = row16_reduce(v, op); uint32_t x = __builtin_bit_cast(uint32_t, v);
  auto a = __builtin_amdgcn_permlane16_swap(x, x, false, false); uint32_t a0 = a[0], a1 = a[1];
  v = op(as_f(a0), as_f(a1)); x = __builtin_bit_cast(uint32_t, v);
  auto b = __builtin_amdgcn_permlane32_swap(x, x, false, false); uint32_t b0 = b[0], b1 = b[1];
  return op(as_f(b0), as_f(b1)); }

// biased exponent of the smallest power of two >= v = the UE8M0 code of ceil(log2(v)), clamped to [1, 254]
__device__ inline uint32_t code_ceil(float v) {
  uint32_t b = __builtin_bit_cast(uint32_t, v), e = ((b >> 23) & 255) + ((b & 0x7fffff) != 0); return e < 1 ? 1 : e > 254 ? 254 : e; }

DEV float four_gather(const pair_t* p,int lane,uint32_t tag){
  float a=lane<8 ? u2f(get_dev(p+lane,tag)) : 0.f;
  float s=0;
#pragma unroll
  for(int i=0;i<8;i++)s+=__shfl(a,i,64);
  return s;
}
struct AskNothing { DEV void operator()() const {} };
template<int P=1,class Ask=AskNothing>
DEV void seam(const Ctx& c0,int half,const SeamEnv& E,SeamLds& L,bool fresh=false,Ask ask=Ask()){
#pragma clang fp contract(off)
  const int own=c0.cta-(c0.T==1?164:0);
  if(own<0 || own>=c0.T*8){ask();return;}
  Ctx c=renew(c0);
  int t=own/8,s=own%8,par=c.slot&1,lane=c.lane,tid=c.tid;
  const bool first=!half && !c.slot;
  const bool region=!half && is_region_entry(c.slot);
  const bool close=region && c.slot!=26,open=region && c.slot!=82;
  const int idx=(tid/128)*1024+s*128+(tid%128);
  if(tid<384){
    float a,b;
    if(first){
      uint32_t tok=get_dev(E.next+t,c.tag);
      uint32_t v=((const uint32_t*)(E.embed+size_t(tok)*HID))[idx];
      a=bf_lo(v);b=bf_hi(v);
    }else{
      const PeerBox* me=c.peer[c.rank];
      const pair_t* ptr=half?me->part[par][0][0][t]:me->part[par^1][1][0][t];
      pair_t z[8];const uint32_t tag=c.tag-!half;
      while(true){
        bool ok=true;
#pragma unroll
        for(int r=0;r<8;r++){
          z[r]=__scoped_atomic_load_n(glb(ptr+r*MAX_T*(HID/2)+idx),__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
          ok &= uint32_t(z[r]>>32)==tag;
        }
        if(ok)break;
        __builtin_amdgcn_s_sleep(POLL_SLEEP);
      }
      a=bf_lo(z[0]);b=bf_hi(z[0]);
#pragma unroll
      for(int r=1;r<8;r++){a+=bf_lo(z[r]);b+=bf_hi(z[r]);}
      a=bf_round(a);b=bf_round(b);
      if(!fresh){
        auto old=L.res[tid];
        a=bf_round(a+bf_lo(old));b=bf_round(b+bf_hi(old));
      }
    }
    if(close){
      int cyc=c.slot==54?0:1;
      float d=four_gather(E.box->gdot[cyc][t],lane,c.tag-28);
      float lg=bf_round(bf_round(d)+E.gate_b[cyc]);
      float g=bf_round(1.f/(1.f+expf(-lg)));
      float x=bf_lo(L.x0[tid]),y=bf_hi(L.x0[tid]);
      a=bf_round(x+bf_round(g*bf_round(a-x)));
      b=bf_round(y+bf_round(g*bf_round(b-y)));
    }
    L.res[tid]=bf_pair(a,b);
    if(open)L.x0[tid]=bf_pair(a,b);
  }
  bar();
  auto* ss=E.box->ss[par+(c.slot>=SLOTS?2:0)][half][t];
  if(!c.wave){
    float d=0;
#pragma unroll
    for(int i=0;i<6;i++){
      uint32_t x=L.res[(i/2)*128+lane*2+i%2];
      float a=bf_lo(x),b=bf_hi(x);
      d+=a*a;d+=b*b;
    }
    d=wave_red(d,64,OpAdd());
    if(!lane)put_dev(ss+s,f2u(d),c.tag);
  }
  if(tid<384){
    float mean=four_gather(ss,lane,c.tag)/float(HID);
    if(open && !c.wave){
      int cyc=c.slot==26?0:1;
      float gain=1.f/sqrtf(mean+1.1920928955078125e-7f);
      float d=0;
#pragma unroll
      for(int i=0;i<6;i++){
        uint32_t x=L.res[(i/2)*128+lane*2+i%2];
        auto w=E.gate_w[cyc]+2*((i/2)*1024+s*128+lane*2+i%2);
        d+=bf_round(bf_lo(x)*gain)*float(w[0]);
        d+=bf_round(bf_hi(x)*gain)*float(w[1]);
      }
      d=wave_red(d,64,OpAdd());
      if(!lane)put_dev(E.box->gdot[cyc][t]+s,f2u(d),c.tag);
    }
    const auto* nw=half?c.L->n_post:c.L->n_in;
    float inv=1.f/sqrtf(mean+1.e-5f);
    float a=bf_round(bf_lo(L.res[tid])*inv*nw[idx*2]),b=bf_round(bf_hi(L.res[tid])*inv*nw[idx*2+1]);
    auto& H=c.hs[2*par+half];
    uint32_t code=mx_code(wave_red(fmaxf(fabsf(a),fabsf(b)),16,OpMax()));
    float rc=mx_inv(code);
    uint32_t two=__builtin_amdgcn_cvt_pk_fp8_f32(clamp8(a*rc),clamp8(b*rc),0,false);
    uint32_t nxt=__shfl_down(two,1,64);
    put_dev(&H.xbf[t][idx],bf_pair(a,b),c.tag);
    if(!(lane&1))put_dev(&H.x8[t][idx/2],two|(nxt<<16),c.tag);
    if(!(lane&15))put_dev(&H.x8s[t][idx/16],code,c.tag);
  }
  bar();ask();
}
