#pragma once
#include <cstdint>
struct Row2{int32_t pos,base;uint32_t token,next;};
struct Call2{int N,rank;uint32_t tag;int pos;};
constexpr int RANKS=8,STORED=78,SLOTS=106,E2_GROUPS=22,VOCAB=154880,E2_MAXN=16384;
constexpr int E2_FAST=31, KV_DIM=2, IDX_D=1;
inline int stored_layer(int s){return s<54?s:s-28;}
