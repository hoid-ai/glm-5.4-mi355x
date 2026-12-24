// Exact nucleus over the model's BF16 logits. No sorting by token likelihood
// approximations, no top-k bound. Equal logits are ordered by ascending ID.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace e2sample {
inline uint16_t order(uint16_t bits) {
  if (bits==0x8000u) bits=0;
  return uint16_t(bits ^ ((bits&0x8000u) ? 0xffffu : 0x8000u));
}
inline double value(int key) {
  uint32_t bits=uint32_t(key ^ ((key&0x8000) ? 0x8000 : 0xffff))<<16;
  float x;
  std::memcpy(&x,&bits,sizeof(x));
  return double(x);
}
struct Options {
  double temperature, top_p, uniform;
  uint32_t greedy;
};
inline void check(const Options& opt) {
  if (!(std::isfinite(opt.temperature) && opt.temperature>0 &&
        opt.top_p>0 && opt.top_p<=1 && opt.uniform>=0 && opt.uniform<1))
    throw std::invalid_argument("invalid target sampling parameters");
}
// Read(i) returns the raw 16-bit representation of logit i. valid excludes
// the 24 padding IDs. Every representable ID contributes to the normalizer.
template<class Read>
inline uint32_t draw(Read read,int valid,Options opt) {
  check(opt);
  uint32_t count[65536]={};
  int high=-1,low=65536;
  uint32_t best=0;
  for (int i=0;i<valid;++i) {
    const uint16_t bits=read(i);
    if ((bits&0x7f80u)==0x7f80u) throw std::runtime_error("nonfinite target logit");
    int k=order(bits);
    ++count[k];
    if (k>high) {high=k;best=uint32_t(i);}
    if (k<low) low=k;
  }
  if (high<0 || best!=opt.greedy)
    throw std::runtime_error("replayed head disagrees with greedy target");
  const double maximum=value(high);
  auto mass=[&](int k){return std::exp((value(k)-maximum)/opt.temperature);};
  double total=0;
  for (int k=high;k>=low;--k)
    if (count[k]) total+=mass(k)*count[k];
  // Take the shortest prefix with mass > top_p * total, including
  // a deterministic prefix of the boundary tie if necessary.
  double kept=total;
  if (opt.top_p<1.) {
    const double goal=opt.top_p*total;
    double cum=0;
    for (int k=high;k>=low;--k) if (count[k]) {
      double w=mass(k);
      if (cum+count[k]*w>goal) {
        uint32_t lo=1,hi=count[k];
        while (lo<hi) {
          uint32_t mid=(lo+hi)/2;
          if (cum+mid*w>goal) hi=mid; else lo=mid+1;
        }
        kept=cum+lo*w;
        break;
      }
      cum+=count[k]*w;
    }
  }
  const double cutoff=std::min(opt.uniform*kept,std::nextafter(kept,0.));
  double cum=0;
  for (int k=high;k>=low;--k) if (count[k]) {
    double w=mass(k);
    if (cum+count[k]*w>cutoff) {
      uint32_t lo=1,hi=count[k];
      while (lo<hi) {
        uint32_t mid=(lo+hi)/2;
        if (cum+mid*w>cutoff) hi=mid; else lo=mid+1;
      }
      for (int i=0;i<valid;++i)
        if (order(read(i))==k && --lo==0) return uint32_t(i);
      break;
    }
    cum+=count[k]*w;
  }
  throw std::runtime_error("invalid target sampling CDF");
}
} // namespace e2sample
