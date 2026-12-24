#include <hip/hip_runtime.h>
#include <stdint.h>
namespace two {
#include "m4/env.h"
static_assert(NU==2 && CTAS==256 && THREADS==512);
constexpr int nrows=FOUR_ROWS;
constexpr int LDS_STAGE=KEYS_AT+CK*(KV_DIM/2);
union StageLds {alignas(16) uint32_t w[LDS_STAGE];MlpLds m;};
static_assert(sizeof(StageLds)+sizeof(SeamLds)<=160*1024);

}
#include "args.h"
#include "mu.h"
namespace two {
const void* kernel(int n){
  switch(n){
    case 8:return (const void*)engine_k<8,true>;
  }
  return nullptr;
}
size_t argument_size(){return sizeof(EngineArgs);}
void launch(int n,const EngineArgs& a,hipStream_t stream){
  switch(n){
    case 8:engine_k<8,true><<<256,512,0,stream>>>(a);break;
    default:__builtin_trap();
  }
}
}
