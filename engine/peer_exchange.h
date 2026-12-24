// Zero-row fanout is a no-op, barriers still required.
// HIP, gfx950. E2 cross-device handoff. No allocation, synchronization on the host, or copies.
#pragma once
#include "batch.h"
struct Port2 {
  __bf16 *kvin, *ikin;
  uint8_t *a8, *a8s;
  uint32_t* ids;
  float* gam;
  __bf16* back;
  uint64_t* flag; // hipDeviceMallocUncached, 3 * RANKS words initialized to zero on the destination
};
struct Wire2 { Port2 peer[RANKS]; }; // visible via hipDeviceEnablePeerAccess

namespace wire {
inline Port2 port(const Buf2& b, uint64_t* flags) {
  return {b.kvin, b.ikin, b.a8, b.a8s, b.ids, b.gam, b.back, flags};
}

// Each GPU uses a single ordered stream, with one producer launch (or more), then barrier, then consumers.
// 0: kvin/ikin ready; 1: a8/a8s/ids/gam ready; 2: back ready.
// Every phase runs on every GPU, even with no local rows. All payload destinations are uncached.
// A faster writer cannot reuse a phase's flag or payload before a slower reader has finished. To do so,
// it must have received the reader's *next* phase flag, which follows consumption on that reader's stream.
// The flag array survives the call. Use a fresh (call.tag,slot) at each repetition of the three phases,
// including replays and draft steps. Distinct slots in one call may share a call.tag.
struct Flags { uint64_t* inbox[RANKS]; };
inline Flags flags(const Wire2& w) {
  Flags f;
  for (int i = 0; i < RANKS; ++i) f.inbox[i] = w.peer[i].flag;
  return f;
}
inline uint64_t stamp(uint32_t call_tag, int slot) {
  return (uint64_t(call_tag) << 32) | (uint32_t(slot) + 1u);
}
template<bool Virtual> __global__ __launch_bounds__(64)
void arrive(Flags f, int rank, int phase, uint64_t id) {
  if constexpr (Virtual) rank = blockIdx.x;  // 8 simulated ranks resident on one MI355X
  const int peer = threadIdx.x;
  if (peer >= RANKS || peer == rank) return;
  auto* dst = glb(f.inbox[peer] + phase * RANKS + rank);
  auto* src = glb(f.inbox[rank] + phase * RANKS + peer);
  __scoped_atomic_store_n(dst, id, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  while (__scoped_atomic_load_n(src, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != id)
    __builtin_amdgcn_s_sleep(1);
}
inline void barrier(const Wire2& w, const Call2& c, int slot, int phase, hipStream_t stream) {
  arrive<false><<<1,64,0,stream>>>(flags(w), c.rank, phase, stamp(c.tag,slot));
}
// Call once after ALL eight virtual producers, in their shared stream. Do not use barrier() on a
// serialized loop over virtual ranks, as the first rank would wait forever for the second.
inline void barrier_virtual(const Wire2& w, const Call2& c, int slot, int phase, hipStream_t stream) {
  arrive<true><<<RANKS,64,0,stream>>>(flags(w), 0, phase, stamp(c.tag,slot));
}
}

namespace wire {
using Words = uint64_t __attribute__((ext_vector_type(2)));
struct Destinations { uint8_t* v[RANKS]; uint8_t* s[RANKS]; };
inline Destinations destinations(const Wire2& w) {
  Destinations d;
  for (int i=0;i<RANKS;i++) { d.v[i]=w.peer[i].a8; d.s[i]=w.peer[i].a8s; }
  return d;
}
template <int Copies, int Threads, bool Vector>
__device__ __forceinline__ void fan_m_block(int cta, int rank, int rows, const uint8_t* v, const uint8_t* s, Destinations d) {
  // A virtual contiguous sequence of vectors: own activations then own scales. No invalid read on the last CTA.
  constexpr int Groups = RANKS / Copies;
  const int block = cta / Groups;
  const int i = block * Threads + threadIdx.x;
  const int count = rows * (HID / 16);
  const int nscales = rows * (HID / 32 / 16);
  if (i >= count + nscales) return;
  const bool scale = i >= count;
  const int j = scale ? i - count : i;
  const Words a = *glb(reinterpret_cast<const Words*>(scale ? s : v) + j);
  const int pos = (scale ? nscales : count) * rank + j;
  const int base = rank + block + cta % Groups;
  #pragma unroll
  for (int k = 0; k < Copies; ++k) {
    const int r = (base + k * Groups) % RANKS;
    auto* out = glb(reinterpret_cast<uint64_t*>(scale ? d.s[r] : d.v[r]) + 2 * pos);
    if constexpr (Vector) {
      // Aligned uncached peer memory. One 16-byte transaction.
      *reinterpret_cast<GLB Words*>(out) = a;
    } else {
      __scoped_atomic_store_n(out, a[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      __scoped_atomic_store_n(out+1, a[1], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
  }
}
template <int Copies, int Threads, bool Vector = false> __global__ __launch_bounds__(Threads)
void fan_m_kernel(int rank, int rows, const uint8_t* v, const uint8_t* s, Destinations d) {
  fan_m_block<Copies,Threads,Vector>(blockIdx.x,rank,rows,v,s,d);
}
template <int Copies, int Threads, bool Vector = false> inline void fan_m_impl(const Call2& c, const Buf2& b, const Wire2& w, hipStream_t stream) {
  static_assert(RANKS % Copies == 0);
  if (c.S <= 0) return;
  const int tiles = (c.S * ((HID + HID / 32) / 16) + Threads - 1) / Threads;
  fan_m_kernel<Copies, Threads, Vector><<<tiles * (RANKS / Copies),Threads,0,stream>>>
    (c.rank,c.S,b.x8,b.x8s,destinations(w));
}
inline void fan_m(const Call2& c, const Buf2& b, const Wire2& w, hipStream_t stream) {
  if(c.S < 128) fan_m_impl<1,128>(c,b,w,stream);
  else fan_m_impl<1,128,true>(c,b,w,stream);
}

// Optional physical eight-GPU producer completion for narrow calls only.
// The workgroups must all invoke this after their last store, even on
// padding rows. Only the last group waits, and only for other GPUs.
// Each rank uses a separate device counter on a single ordered stream.
struct Notify {
  Flags f;
  int rank;
  uint64_t id;
  uint32_t* count;
  __device__ __forceinline__ void operator()() const {
    __syncthreads();
    if(gridDim.x>1){
      __shared__ int last;
      if(!threadIdx.x){
        auto* n=glb(count);
        last=__scoped_atomic_fetch_add(n,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE)+1==gridDim.x;
        if(last)__scoped_atomic_store_n(n,0u,__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
      }
      __syncthreads();
      if(!last)return;
    }
    const int peer=threadIdx.x;
    if(peer>=RANKS || peer==rank)return;
    auto* tx=glb(f.inbox[peer]+rank);
    auto* rx=glb(f.inbox[rank]+peer);
    __scoped_atomic_store_n(tx,id,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
    while(__scoped_atomic_load_n(rx,__ATOMIC_ACQUIRE,__MEMORY_SCOPE_SYSTEM)!=id)
      __builtin_amdgcn_s_sleep(1);
  }
};
// Per peer, four blocks of 512 threads cover at most 8*396 vectors in two passes.
static __global__ __launch_bounds__(512)
void fan_notify(int S,const uint8_t* x,const uint8_t* xs,Destinations dst,Notify done){
  static_assert(RANKS==8 && HID==6144);
  const int stripe=blockIdx.x/8, to=(done.rank+stripe+blockIdx.x%8)&7;
  const int nv=S*384,ns=S*12;
  auto* out=glb((Words*)dst.v[to]+done.rank*nv);
  auto* outs=glb((Words*)dst.s[to]+done.rank*ns);
  #pragma unroll
  for(int j=0;j<2;j++){
    int i=(j*4+stripe)*512+threadIdx.x;
    if(i>=nv+ns)continue;
    if(i<nv)out[i]=glb((const Words*)x)[i];
    else outs[i-nv]=glb((const Words*)xs)[i-nv];
  }
  done();
}
}
