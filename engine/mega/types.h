#pragma once
#include "driver.h"
#include "attn_data.h"
#include <hip/hip_cooperative_groups.h>
namespace mega {
struct State {
  Call2 c,view;
  Buf2 b;
  Wire2 wire;
  Slots* slots;
  uint64_t* ready[RANKS]; // Dedicated, uncached, zero at allocation.
  uint64_t* times;
  uint32_t base_epoch;
  pair_t *tagged_back[8],*tagged_o[8];
  uint64_t *attbuf,*ixmail;
  pair_t* tagmid;
  bool reuse_list;
};
struct Layer {
  int s;
  LayerW w;
  const MlpW* dw;
  const down::fixed::Bounds* z;
  Attn a;
  const __bf16 *embed,*gate,*router;
  float bias;
};
DEV uint32_t epoch(const State& d,const Layer& l){return d.base_epoch+uint32_t(l.s);}
DEV void sync(const State& d){
  cooperative_groups::this_grid().sync();
}
DEV void exchange(const State& d){
  sync(d);
  if(blockIdx.x==0 && threadIdx.x<64){
    const int p=threadIdx.x,r=d.c.rank;
    uint64_t id=0;
    if(!p)id=glb(d.ready[r])[r]+1;
    id=__shfl(id,0);
    if(p<RANKS){
      __scoped_atomic_store_n(glb(d.ready[p]+r),id,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
      while(__scoped_atomic_load_n(glb(d.ready[r]+p),__ATOMIC_ACQUIRE,__MEMORY_SCOPE_SYSTEM)<id)
        __builtin_amdgcn_s_sleep(1);
    }
  }
  sync(d);
}
}
