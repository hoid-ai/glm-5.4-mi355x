#pragma once
// After driver.h. Addresses and layer metadata only. Set positions and N in State.
namespace mega {
struct Attn {
  const float* cs;
  __bf16 *kv,*src,*ixkey;
  ukvm::Part* parts;
  proj::Ports8 ports;
  int group;
  bool selects;
};
inline Attn attn_data(Gpu2& q,int s){
  const int src=q.source(s),g=ix_group(src);
  return {q.m->cs,q.bank(s),q.bank(src),q.ibank(s),
          reinterpret_cast<ukvm::Part*>(q.parts),q.ports8(g),g,q.m->layer[stored_layer(s)].L.has_index && !is_cycle1(s)};
}
}
