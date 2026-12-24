#pragma once
#include "driver.h"
#include <thread>
#include <memory>
namespace two {
#include "m4/env.h"
static_assert(NU==2 && CTAS==256 && THREADS==512);
constexpr int nrows=FOUR_ROWS;
constexpr int LDS_STAGE=KEYS_AT+CK*(KV_DIM/2);
union StageLds {alignas(16) uint32_t w[LDS_STAGE];MlpLds m;};
static_assert(sizeof(StageLds)+sizeof(SeamLds)<=160*1024);
struct Params {
  LayerW *weights;MlpW* mlp_w;
  HalfScratch* hs;PeerBox** peers;MlpScratch* ms;
  AttnEnv attn; SeamEnv seam;SeamLds* residual;
  int rank;
};
struct Call {int slot,p0;uint32_t tag;uint32_t ids[MAX_T];};
inline LayerW slice(const ::LayerW& src,int r){
  LayerW a;static_assert(sizeof(a)==sizeof(src));memcpy(&a,&src,sizeof(a));
  a.q_b.w+=r*(LH*QK*QL);a.q_b.s+=r*(LH*QK*QL/32);
  a.o.w+=r*(HID*QL);a.o.s+=r*(HID*QL/32);
  a.w_uk+=r*(LH*KVL*QNOPE);
  a.w_uv+=r*(LH*VH*KVL);
  return a;
}
inline Params init(Gpu2& g,int layers,int groups){
 Params a{}; int r=a.rank=g.rank;
 auto& m=*g.m;
 std::vector<LayerW> W(layers);std::vector<MlpW> M(layers);
 for(int l=0;l<layers;l++){
  W[l]=slice(g.packed->layer[l],r);auto& w=m.layer[l].m[r];
  M[l]={w.ug_w,w.ug_s,w.dn_w,w.dn_s,w.router,w.rbias,w.dense};
#ifdef FOUR_FIXED
  M[l].fx=(const float*)(g.bounds+l);M[l].lanes=int(g.packed->lane_down[l][r]);
#if FOUR_PACKED_ROUTER
  if(!w.dense){
    if(!g.packed->router[l])throw std::runtime_error("missing packed two-request router");
    M[l].router=g.packed->router[l];
  }
#endif
#endif
 }
 a.weights=e2_up(W.data(),layers);a.mlp_w=e2_up(M.data(),layers);
 a.residual=e2_dev<SeamLds>(MAX_T*8); a.hs=e2_dev<HalfScratch>(4);a.ms=e2_dev<MlpScratch>(2);
 a.seam={e2_dev<SeamBox>(1),e2_dev<pair_t>(MAX_T),m.embed,{m.gate_w[0],m.gate_w[1]},{m.gate_b[0],m.gate_b[1]}};
 auto& e=a.attn; e.as=e2_dev<AttnScratch>(2);e.cos_sin=m.cs;e.kv_len=g.kv_len;
 e.kv=g.kv;
 e.ixk=g.ixk;
 e.list=e2_dev<pair_t>(size_t(groups)*MAX_T*DSA_K);
 return a;
}
}
