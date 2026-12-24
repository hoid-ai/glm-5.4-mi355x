//  One exact rearrangement
// per stored layer, shared by all virtual ranks. No changes to the original
// LayerW or scale/weight bits. Keep raw views until simple comparison passes.
#pragma once
#include "weights.h"
#include "head_projection.h"
#include "query_value.h"
#include "rout_packed.h"
#include "down_lanes.h"
struct E2Packed {
  bool lane_down[STORED+1][RANKS]{};
  const __bf16* router[STORED+1]{};
  void router_copy(const LayerW& src,int l,hipStream_t st){
    if(src.is_dense || !src.router)return;
    __bf16* dst=nullptr;
    E2CK(hipMalloc(reinterpret_cast<void**>(&dst),size_t(HID)*EXPERTS*sizeof(__bf16)));
    rout::pack(src,dst,st);
    router[l]=dst;
  }
  LayerW layer[STORED+1]{};
  static MxW pack_mx(MxW in,int n,int k,hipStream_t st) {
    const size_t count=size_t(n)*k;
    MxW out{e2_dev<uint8_t>(count), e2_dev<uint8_t>(count/32)};
    proj::pack(in,out,n,k,st);
    return out;
  }
  void prepare_one(const LayerW& src,int l,hipStream_t st) {
    auto& dst=layer[l];
    dst=src;
    router_copy(src,l,st);
    dst.q_a=pack_mx(src.q_a,QL,HID,st);
    dst.kv_a=pack_mx(src.kv_a,KV_DIM,HID,st);
    dst.q_b=pack_mx(src.q_b,HEADS*QK,QL,st);
    dst.o=pack_mx(src.o,RANKS*HID,QL,st);
    if(src.has_index){
      dst.ix_wk=pack_mx(src.ix_wk,IDX_D,HID,st);
      dst.ix_wq=pack_mx(src.ix_wq,IDX_H*IDX_D,QL,st);
    }
    auto* k=e2_dev<__bf16>(HEADS*KVL*QNOPE);
    auto* v=e2_dev<__bf16>(HEADS*VH*KVL);
    ukvm::pack(src.w_uk,src.w_uv,k,v,st);
    dst.w_uk=k;dst.w_uv=v;
  }
  void prepare(const Model2& m,int layers,hipStream_t st){
    if(layers<1||layers>STORED+1)throw std::runtime_error("bad packed layer count");
    for(int l=0;l<layers;l++)prepare_one(m.layer[l].L,l,st);
    E2CK(hipGetLastError());
    E2CK(hipStreamSynchronize(st));
  }

  // Production-only. Repack into the original mutable device allocation.
  // Each destination is the same size and alignment as its corresponding input.
  // Never call on weights already packed. Raw simple.h projections no longer
  // apply. Call once per device after loading, before any readers are launched.
  void prepare_inplace(Model2& m,int n,hipStream_t st,bool lane_weights=false){
    if(n<1||n>STORED+1)throw std::runtime_error("bad packed layer count");
    constexpr size_t max_bytes=size_t(RANKS)*HID*QL;
    constexpr size_t uk_bytes=size_t(HEADS)*KVL*QNOPE*sizeof(__bf16);
    constexpr size_t uv_bytes=size_t(HEADS)*VH*KVL*sizeof(__bf16);
    static_assert(uk_bytes+uv_bytes<=max_bytes);
    uint8_t* temp=nullptr;
    E2CK(hipMalloc(reinterpret_cast<void**>(&temp),max_bytes+max_bytes/32));
    auto copy=[&](const void* out,const void* src,size_t bytes){
      E2CK(hipMemcpyAsync(const_cast<void*>(out),src,bytes,hipMemcpyDeviceToDevice,st));
    };
    auto convert=[&](MxW a,int rows,int k){
      const size_t bytes=size_t(rows)*k;
      if(!a.s || !a.w || bytes>max_bytes)throw std::runtime_error("invalid projection weights");
      proj::pack(a,{temp,temp+max_bytes},rows,k,st);
      copy(a.w,temp,bytes);
      copy(a.s,temp+max_bytes,bytes/32);
    };
    try{
      for(int l=0;l<n;l++){
        const auto& a=m.layer[l].L;
        // Only production and its explicit validation use the lane layout.
        // Bare down_fixed/down_large calls still require the original packing.
        if(lane_weights)for(int r=0;r<RANKS;r++){
          const auto& mlp=m.layer[l].m[r];
          if(!mlp.dn_w)continue;
          down::lanes::pack_once(mlp,st);
          lane_down[l][r]=true;
        }
        convert(a.q_a,QL,HID);
        convert(a.kv_a,KV_DIM,HID);
        convert(a.q_b,HEADS*QK,QL);
        convert(a.o,RANKS*HID,QL);
        if(a.has_index){
          convert(a.ix_wk,IDX_D,HID);
          convert(a.ix_wq,IDX_H*IDX_D,QL);
        }
        ukvm::pack(a.w_uk,a.w_uv,reinterpret_cast<__bf16*>(temp),
                   reinterpret_cast<__bf16*>(temp+uk_bytes),st);
        copy(a.w_uk,temp,uk_bytes);
        copy(a.w_uv,temp+uk_bytes,uv_bytes);
        layer[l]=a;
        router_copy(a,l,st);
      }
      E2CK(hipGetLastError());
      E2CK(hipStreamSynchronize(st));
    }catch(...){
      (void)hipFree(temp);
      throw;
    }
    E2CK(hipFree(temp));
  }
};
