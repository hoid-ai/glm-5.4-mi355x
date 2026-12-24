// Included after serve2::Engine. Only the opt-in sampler reads back scores.
// Credits: tail::project and rout's single-row probe. Reproduce the same
// ordered BF16 vocabulary product from the retained final normalized input.
#pragma once
#include "nucleus.h"
#if defined(__HIP__)
namespace tail {
static __global__ __launch_bounds__(64) void replay_sample(
    const v4i* w,const v4i* x,uint16_t* output,int n) {
  const int lane=threadIdx.x,group=lane/16,tile=blockIdx.x;
  const int row=blockIdx.y*16+lane%16;
  const int idx=row<n ? lane : group*16;
  v4f acc{};
  #pragma unroll 4
  for (int i=0;i<HID/32;++i) {
    const v4i a=glb(w)[(tile*(HID/32)+i)*64+lane];
    const v4i b=glb(x)[(blockIdx.y*(HID/32)+i)*64+idx];
    acc=mfma_bf(a,b,acc);
  }
  if (row<n) {
    #pragma unroll
    for (int j=0;j<4;++j)
      output[row*local_vocab+tile*16+4*group+j]=uint16_t(bf_bits(acc[j]));
  }
}
} // namespace tail
namespace e2sample {
struct Buffer {
  uint16_t* device=nullptr;
  uint16_t* host=nullptr;
};
inline void replay(serve2::Engine& e,int n,const double* temperature,
                   const double* top_p,const double* uniforms,uint32_t* next) {
  using namespace serve2;
  static_assert(tail::local_vocab*RANKS==VOCAB);
  static Buffer buffers[RANKS]; // Engine and workers have process lifetime.
  constexpr int shard=tail::local_vocab;
  e.team.run([&](int r) {
    auto& rank=e.ranks[r];
    auto& buf=buffers[r];
    if (!buf.device) buf.device=e2_dev<uint16_t>(MAX_HEAD*shard);
    if (!buf.host) E2CK(hipHostMalloc((void**)&buf.host,MAX_HEAD*shard*sizeof(uint16_t)));
    auto stream=rank.gpu.st;
    tail::replay_sample<<<dim3(tail::tiles,(n+15)/16),64,0,stream>>>(
        reinterpret_cast<const v4i*>(rank.model.head_shard[r]),
        reinterpret_cast<const v4i*>(rank.tail.x),buf.device,n);
    E2CK(hipGetLastError());
    E2CK(hipMemcpyAsync(buf.host,buf.device,n*shard*sizeof(uint16_t),hipMemcpyDeviceToHost,stream));
    E2CK(hipStreamSynchronize(stream));
  });
  // No worker reads any host shard until all eight copies have finished.
  e.team.run([&](int r) {
    for (int i=r;i<n;i+=RANKS) {
      if (temperature[i]==0.) continue;
      auto word=[&](int id){return buffers[id/shard].host[i*shard+id%shard];};
      next[i]=draw(word,TOKEN_IDS,{temperature[i],top_p[i],uniforms[i],next[i]});
    }
  });
}
} // namespace e2sample
#endif
extern "C" int e2_sample(int n,const double* temperature,const double* top_p,
                         const double* uniforms,uint32_t* next) {
  return serve2::call([&](serve2::Engine& e) {
    using namespace serve2;
    require(n>0 && n<=MAX_HEAD && n==e.sample_heads && !e.previous_draft,
            "sampling requires the immediately preceding target heads");
    e.sample_heads=0;
    require(temperature && top_p && uniforms && next,"null sampling argument");
    for (int i=0;i<n;++i)
      if (temperature[i]!=0.) e2sample::check({temperature[i],top_p[i],uniforms[i],next[i]});
#if defined(__HIP__)
    e2sample::replay(e,n,temperature,top_p,uniforms,next);
#else
    throw std::runtime_error("no sampling projection in the CPU mock");
#endif
  });
}
