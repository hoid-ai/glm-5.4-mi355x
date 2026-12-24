// engine/driver.h: buffers of one GPU and the launches of one slot, in the order of batch.h. A slot = A, wait 0, B, wait 1, C, wait 2.
// solo test: 8 virtual ranks on one GPU: all A, all B, all C (nothing to wait for). FAST: which peers' kernels are in (others: simple.h).
#pragma once
#include <chrono>
#include <map>
#include "weights.h"
#include "simple.h"
#include "peer_exchange.h"
#include "tail_seam.h"
#ifndef E2_SPLIT_SEAM
#define E2_SPLIT_SEAM 0
#endif
#if E2_SPLIT_SEAM
#include "down_split.h"
#endif
#ifndef E2_MERGE_A
#define E2_MERGE_A 0
#endif
#if E2_MERGE_A
#include "tail_merge.h"
#endif
#include "e2_pack.h"
#include "topk_ix.h"
#include "expert_router.h"
#include "wire_wide.h"
#include "expert_down.h"
#include "expert_down_fixed.h"
#include "down_large.h"
#include "gate_ug.h"
#include "proj_heads.h"
#include "ukvm_attn8.h"
enum E2Fast { E2_SEAM=1,E2_PROJ=2,E2_UKUV=4,E2_INDEX=8,E2_MLP=16,E2_FAST=31 };
// Simple expert fallback needs the BF16 inputs of all owners. Emit them
// explicitly when testing fast seams and slow experts together.
namespace wire {
struct BfDest { __bf16* to[RANKS]; };
static __global__ void publish_bf(const __bf16* x, BfDest d, int rank, int count) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count) *glb((Words*)d.to[blockIdx.y]+rank*count+i)=*glb((const Words*)x+i);
}
}
constexpr int GROUPS2 = E2_GROUPS;
inline int ix_group(int slot) { const int l = stored_layer(slot); return slot >= SLOTS ? GROUPS2 - 1 : l < 3 ? l : (l - 2) / 4 + 2; }
struct Lap { std::map<std::string, double> ms; bool on = false; };
struct Gpu2 {
  int fast=0;
  // The split-head path receives eight peer partials via direct
  // uncached stores. A local output never leaves this GPU.
  __bf16 *peer_o=nullptr,*local_o=nullptr;
  Row2* visible_rows=nullptr;
  int32_t* visible_pos=nullptr;
  Call2 view{};
  bool reuse_list=false;
  bool split_heads=true, force_large=false;
  const E2Packed* packed=nullptr;
  uint64_t* flags=nullptr;
  bool fused_handoff=false;
  uint32_t* arrival_count=nullptr;
  Slots* slots=nullptr;
  down::fixed::Bounds* bounds=nullptr;
  Wire2 wire() const {
    Wire2 w{};
    for(int i=0;i<RANKS;i++)w.peer[i]=wire::port(peer[i]->b,peer[i]->flags);
    return w;
  }
  bool pack_router=true, parallel_router=true;
  const __bf16* route_w(int s) const {
    if(!pack_router || !(fast&E2_SEAM) || !expert_fast() || !packed)return nullptr;
    return packed->router[stored_layer(s)];
  }
  bool joint_groups=true, wide_router=true;
  bool expert_fast() const { return fast&E2_MLP; }
  const LayerW& packed_layer(int s) const { return packed->layer[stored_layer(s)]; }
  void handoff(int slot,int phase){wire::barrier(wire(),c,slot,phase,st);}

  int rank = 0; Buf2 b{}; Call2 c{}; hipStream_t st = nullptr; Model2* m = nullptr; __bf16 *kv = nullptr, *ixk = nullptr, *axbf = nullptr; attn::Part* parts = nullptr; PfScratch* mlp = nullptr; Lap* lap = nullptr; int kv_len = 0, maxS = 0;
  Gpu2* peer[RANKS]{}; Row2* rows = nullptr; int32_t *pos = nullptr, *base = nullptr; std::chrono::steady_clock::time_point t0;
  void init(Model2* model, int r, hipStream_t s, int maxN, int nbanks, int ngroups, int kvl) {
    m = model; rank = r; st = s; kv_len = kvl; maxS = maxN / RANKS; const size_t S = maxS + 64, N = maxN + 512;
    flags=e2_dev<uint64_t>((E2_MERGE_A ? 8 : 3)*RANKS,true);
    arrival_count=e2_dev<uint32_t>(1);
    slots=e2_dev<Slots>(1);
    E2CK(hipMalloc(reinterpret_cast<void**>(&bounds),sizeof(*bounds)*(STORED+1)));
    for(int l=0;l<=STORED;l++){
      const auto& weights=m->layer[l].m[rank];
      if(weights.dn_s)down::prepare_bound(weights,bounds+l,st);
    }
    b.mid=e2_dev<uint8_t>(N*9*MOE_IL);
    b.mids=e2_dev<uint8_t>(N*9*(MOE_IL/32));
    visible_rows=e2_dev<Row2>(N);
    visible_pos=e2_dev<int32_t>(S);
    b.res = e2_dev<__bf16>(S * HID); b.x0 = e2_dev<__bf16>(S * HID); b.beta = e2_dev<float>(S); b.xbf = e2_dev<__bf16>(S * HID); b.x8 = e2_dev<uint8_t>(S * HID); b.x8s = e2_dev<uint8_t>(S * HID / 32);
    b.qkv = e2_dev<__bf16>(S * QKV_ROWS); b.ixr = e2_dev<__bf16>(S * IDX_D); b.q8 = e2_dev<uint8_t>(S * QL); b.q8s = e2_dev<uint8_t>(S * QL / 32); b.q = e2_dev<__bf16>(S * HEADS * QK); b.qf = e2_dev<__bf16>(S * HEADS * KV_DIM);
    b.iq = e2_dev<__bf16>(S * IDX_H * IDX_D); b.iw = e2_dev<float>(S * IDX_H); b.score_stride = (std::min(kvl,m->kv_len) + 1023) / 1024 * 1024; b.score = e2_dev<float>(S * b.score_stride); for (int g = 0; g < ngroups; g++) b.list[g] = e2_dev<int32_t>(S * DSA_K,true);
    b.lat = e2_dev<__bf16>(S * HEADS * KVL); b.o8 = e2_dev<uint8_t>(S * HEADS * VH); b.o8s = e2_dev<uint8_t>(S * HEADS * VH / 32);
    peer_o = e2_dev<__bf16>(64 * HID,true);
    b.opart = local_o = e2_dev<__bf16>(8 * S * HID);
    b.kvin = e2_dev<__bf16>(N * KV_DIM, true); b.ikin = e2_dev<__bf16>(N * IDX_D, true); b.router_lg = e2_dev<float>(S * EXPERTS); b.a8 = e2_dev<uint8_t>(N * HID, true); b.a8s = e2_dev<uint8_t>(N * HID / 32, true); b.ids = e2_dev<uint32_t>(N * 8, true); b.gam = e2_dev<float>(N * 8, true); b.back = e2_dev<__bf16>(8 * S * HID, true);
    b.part = e2_dev<__bf16>(size_t(PF_N) * HID); axbf = e2_dev<__bf16>(N * HID,true); parts = e2_dev<attn::Part>(attn::MAXPARTS); mlp = e2_dev<PfScratch>(1);
    kv = e2_dev<__bf16>(size_t(nbanks) * kvl * KV_DIM); ixk = e2_dev<__bf16>(size_t(ngroups) * kvl * IDX_D); rows = e2_dev<Row2>(N); pos = e2_dev<int32_t>(S); base = e2_dev<int32_t>(S); }
  void set_call(const std::vector<Row2>& r, uint32_t tag,const int32_t* visible=nullptr) {      // r: N rows incl. padding, N = 8 S
    c.N = int(r.size()); c.S = c.N / RANKS; c.rank = rank; c.tag = tag; c.maxpos = -1; for (const auto& x : r){
      if(x.pos < -1 || (x.pos >= 0 && (x.base < 0 || int64_t(x.pos)+x.base >= kv_len)))
        throw std::runtime_error("invalid physical KV row");
      c.maxpos=std::max(c.maxpos,x.pos);
    }
    if (c.S<=0 || c.S > maxS || (c.S%16 && ((fast&E2_FAST)!=E2_FAST || c.N>64)) || c.N>E2_MAXN || c.N%RANKS) throw std::runtime_error("bad call size");
    b.opart = narrow()?peer_o:local_o;
    if(c.maxpos>=m->kv_len)throw std::runtime_error("position beyond configured context");
    std::vector<int32_t> p(c.S), q(c.S); for (int i = 0; i < c.S; i++) { const Row2& x = r[size_t(rank) * c.S + i]; p[i] = x.pos; q[i] = x.pos < 0 ? 0 : x.base; }
    E2CK(hipMemcpy(rows, r.data(), r.size() * sizeof(Row2), hipMemcpyHostToDevice)); E2CK(hipMemcpy(pos, p.data(), 4 * p.size(), hipMemcpyHostToDevice)); E2CK(hipMemcpy(base, q.data(), 4 * q.size(), hipMemcpyHostToDevice)); c.row = rows; c.own_pos = pos; c.own_base = base;
    // As in m12 share_back: MTP rounds after the first always attend to
    // the last accepted row's visible keys, with its original index list.
    // Current positions still drive the rotary embedding and KV writes.
    view=c;
    reuse_list=visible!=nullptr;
    if(reuse_list){
      auto v=r;
      view.maxpos=-1;
      for(int i=0;i<c.N;i++)if(v[i].pos>=0){
        if(visible[i]<0 || visible[i]>v[i].pos)
          throw std::runtime_error("invalid MTP visibility");
        v[i].pos=visible[i];
        view.maxpos=std::max(view.maxpos,v[i].pos);
      }
      for(int i=0;i<c.S;i++)p[i]=v[rank*c.S+i].pos;
      E2CK(hipMemcpy(visible_rows,v.data(),v.size()*sizeof(Row2),hipMemcpyHostToDevice));
      E2CK(hipMemcpy(visible_pos,p.data(),p.size()*sizeof(int32_t),hipMemcpyHostToDevice));
      view.row=visible_rows;view.own_pos=visible_pos;
    }
  }
  template <class X, class F> simple::P8<X> to(F f) { simple::P8<X> p; for (int r = 0; r < RANKS; r++) p.p[r] = f(*peer[r]); return p; }
  void tick() { if (lap && lap->on) { E2CK(hipStreamSynchronize(st)); t0 = std::chrono::steady_clock::now(); } }
  void tock(const char* n) { if (lap && lap->on) { E2CK(hipStreamSynchronize(st)); const auto t = std::chrono::steady_clock::now(); lap->ms[n] += std::chrono::duration<double, std::milli>(t - t0).count(); t0 = t; } }
  __bf16* bank(int s) { return kv + size_t(s) * kv_len * KV_DIM; }
  __bf16* ibank(int s) { return ixk + size_t(ix_group(s)) * kv_len * IDX_D; }
  bool selects(int s) { return !reuse_list && m->layer[stored_layer(s)].L.has_index && !is_cycle1(s); }
  void seam(int s, int half) {
    const LayerW& L = m->layer[stored_layer(s)].L; simple::Seam P{half ? L.n_post : L.n_in, s || half ? nullptr : m->embed, half ? b.opart : b.back, 0, 0, nullptr, 0}; P.close = !half && (s == 54 || s == 82); P.open = !half && (s == 26 || s == 54);
    if (P.open) { P.gw = m->gate_w[s == 54]; P.gb = m->gate_b[s == 54]; }
    if(fast&E2_SEAM){
      if(!half) tail::seam_a(c,b,P.nw,P.embed,P.gw,P.gb,P.close,st);
      else {
        if(route_w(s))tail::seam_m_packed(c,b,P.nw,st);
        else tail::seam_m(c,b,P.nw,st);
        wire::fan_m(c,b,wire(),st);
        if(!expert_fast()){
          wire::BfDest bf{};
          for(int i=0;i<RANKS;i++)bf.to[i]=peer[i]->axbf;
          const int words=c.S*HID/8;
          wire::publish_bf<<<dim3((words+255)/256,RANKS),256,0,st>>>(b.xbf,bf,c.rank,words);
        }
      }
      return;
    }
    simple::seam_k<><<<c.S, THREADS, 0, st>>>(c, b, P, half, to<uint8_t>([](Gpu2& g) { return g.b.a8; }), to<uint8_t>([](Gpu2& g) { return g.b.a8s; }), to<__bf16>([](Gpu2& g) { return g.axbf; })); }
  void A(int s,bool draft=false) { const LayerW& L = m->layer[stored_layer(s)].L; tick(); if(!draft)seam(s, 0); tock("1 seam_a");
    if(fast&E2_PROJ)proj::qkva(c,b,packed_layer(s),selects(s),st);
    else { simple::gemm<HID>(c.S, b.x8, b.x8s, HID, L.q_a, QL, b.qkv, QKV_ROWS, 0, st); simple::gemm<HID>(c.S, b.x8, b.x8s, HID, L.kv_a, KV_DIM, b.qkv, QKV_ROWS, QL, st); if (selects(s)) simple::gemm<HID>(c.S, b.x8, b.x8s, HID, L.ix_wk, IDX_D, b.ixr, IDX_D, 0, st); } tock("2 q_a kv_a wk");
    simple::qkv_k<><<<c.S, THREADS, 0, st>>>(c, b, L.n_q, L.n_kv, m->cs, to<__bf16>([](Gpu2& g) { return g.b.kvin; })); if (selects(s)) simple::ixk_k<><<<c.S, 64, 0, st>>>(c, b, L.ix_kn_w, L.ix_kn_b, m->cs, to<__bf16>([](Gpu2& g) { return g.b.ikin; })); tock("3 qkv norm"); }
  void B(int s) { const LayerW& L = m->layer[stored_layer(s)].L; tick(); simple::store_k<KV_DIM><<<c.N, 64, 0, st>>>(c, b.kvin, bank(s)); if (selects(s)) simple::store_k<IDX_D><<<c.N, 64, 0, st>>>(c, b.ikin, ibank(s)); tock("4 kv store");
    if(fast&E2_PROJ)proj::qb(c,b,packed_layer(s),selects(s)&&c.maxpos>=DSA_K,st);
    else simple::gemm<QL>(c.S, b.q8, b.q8s, QL, L.q_b, HEADS * QK, b.q, HEADS * QK, 0, st); tock("5a q_b");
    if(fast&E2_UKUV)ukvm::uk(c,b,packed_layer(s).w_uk,m->cs,st);
    else simple::uk_k<><<<dim3(HEADS, c.S / 16), THREADS, 0, st>>>(c, b.q, b.qf, L.w_uk, m->cs); tock("5b uk");
    const int src = is_cycle1(s) ? s - 28 : s, g = ix_group(src); const bool sel = view.maxpos >= DSA_K;
    if(sel && selects(s) && (fast&E2_INDEX)){
      if(!(fast&E2_PROJ)) simple::gemm<QL>(c.S,b.q8,b.q8s,QL,L.ix_wq,IDX_H*IDX_D,b.iq,IDX_H*IDX_D,0,st);
      ix2::index(c,b,L,m->cs,ibank(s),g,st);tock("6 index");
    }else if (sel && selects(s)) { if(!(fast&E2_PROJ)) simple::gemm<QL>(c.S, b.q8, b.q8s, QL, L.ix_wq, IDX_H * IDX_D, b.iq, IDX_H * IDX_D, 0, st); simple::ixrope_k<><<<dim3(c.S, IDX_H / 2), 64, 0, st>>>(c, b.iq, m->cs); PfBuf pb{}; pb.xbf = (uint64_t*)b.xbf; pb.iw = b.iw; pf_ixw<><<<c.S / 16, THREADS, 0, st>>>(pb, L.ix_wp); tock("6a ix query");
      simple::score_k<><<<dim3(c.S, c.maxpos / 1024 + 1), THREADS, 0, st>>>(c, b, ibank(s)); tock("6b ix score"); simple::top_k<><<<c.S, THREADS, 0, st>>>(c, b.score, b.score_stride, b.list[g]); tock("6c ix top"); }
    attn::attention(view, b, bank(src), src != s ? bank(s) : nullptr, sel ? b.list[g] : nullptr, parts, st); tock("7 attention");
    if(fast&E2_UKUV)ukvm::uv(c,b,packed_layer(s).w_uv,st);
    else simple::uv_k<><<<dim3(HEADS, c.S / 16), THREADS, 0, st>>>(b.lat, L.w_uv, b.o8, b.o8s); tock("8a uv");
    if(fast&E2_PROJ)proj::o(c,b,packed_layer(s),st);
    else for (int p = 0; p < 8; p++) simple::gemm<QL>(c.S, b.o8 + p * QL, b.o8s + p * (QL / 32), HEADS * VH, MxW{L.o.w + size_t(p) * HID * QL, L.o.s + size_t(p) * HID * (QL / 32)}, HID, b.opart + size_t(p) * c.S * HID, HID, 0, st); tock("8b o");
    after_o(s);
  }
  void after_o(int s){
    const auto& L=m->layer[stored_layer(s)].L;
    if(wide_router && parallel_router && c.S>=16 && c.S%16==0 && route_w(s)){
      tail::seam_m_packed(c,b,L.n_post,st);
      wire::route_wide(c,b,L,wire(),route_w(s),st);
      return;
    }
    if(narrow() && parallel_router && route_w(s)){
      tail::seam_m_packed(c,b,L.n_post,st);
      rout::route_publish(c,b,L,wire(),route_w(s),st);
      return;
    }
    seam(s, 1); tock("9 seam_m");
    if(expert_fast()&&!L.is_dense){if(auto* w=route_w(s))rout::router_packed(c,b,L,wire(),w,true,st);
      else rout::router(c,b,L,wire(),st);tock("10 router");}
  }
  void C(int s, const MlpW* dw) { const MlpW& w = m->layer[stored_layer(s)].m[rank]; tick();      // dw: the same struct in GPU memory
    const bool lanes=packed && packed->lane_down[stored_layer(s)][rank];
    if(lanes&&!expert_fast())throw std::runtime_error("packed down requires E2_MLP");
    if(expert_fast()){
      const auto* scale=bounds+stored_layer(s);
      const bool dense=m->layer[stored_layer(s)].L.is_dense;
      const bool joint=joint_groups && c.N<=64 && !force_large;
      if(c.N<=64 && force_large){
        // Diagnostic only. The large kernels read the prefix arrays in router_lg.
        auto work=rout::work(c,b);
        rout::masks<false><<<1,512,0,st>>>(c.N,c.row,b.ids,slots,dense,work);
        rout::offsets<<<257,256,0,st>>>(work,1);
        rout::bases<<<1,512,0,st>>>(work.pre,slots);
        rout::scatter<<<(9*c.N+255)/256,256,0,st>>>(work,c.N,1,slots);
      }else if(!joint)rout::groups(c,b,slots,dense,st);
      tock("11 groups");
      if(c.N<=64 && !force_large){
        if(joint)gate::group_gate(c,b,dw,slots,st);
        else gate::gate_up(c,b,dw,slots,st);
        tock("12 gate up");
        if(lanes)down::lanes::down(c,b,dw,slots,wire(),st,scale);
        else down::down_fixed(c,b,dw,slots,wire(),st,scale);
        tock("13 down");
      }else{
        down::gate_up_large(c,b,dw,slots,st,!dense);tock("12 gate up");
        if(lanes)down::down_large<true>(c,b,dw,slots,wire(),st,scale);
        else down::down_large(c,b,dw,slots,wire(),st,scale);
        tock("13 down");
      }
      return;
    }
    for (int n0 = 0; n0 < c.N; n0 += PF_N) { const int n = std::min(PF_N, c.N - n0); E2CK(pf_mlp(dw, w, axbf + size_t(n0) * HID, b.a8 + size_t(n0) * HID, b.a8s + size_t(n0) * (HID / 32), n, b.part, mlp, st)); tock("10-13 mlp"); simple::back_k<><<<n, THREADS, 0, st>>>(c, b.part, n0, to<__bf16>([](Gpu2& g) { return g.b.back; })); tock("13b back"); } }

  // Split-head variant for 8..64 rows. For each phase enqueue ALL virtual producers
  // before the next phase. The physical path launches in parallel, one stream/rank.
  bool narrow() const {
    return split_heads && c.N<=64 && (fast&E2_FAST)==E2_FAST;
  }
  int source(int s) const {return is_cycle1(s)?s-28:s;}
  bool list_needed(int s) {return c.maxpos>=DSA_K && selects(s);}
  proj::Ports8 ports8(int group) const {
    proj::Ports8 d{};
    for(int r=0;r<RANKS;r++){
      d.list[r]=peer[r]->b.list[group];
      d.opart[r]=peer[r]->peer_o;
    }
    return d;
  }
  void A0(int s,bool draft=false){
    if(!draft)seam(s,0);
    wire::fan_m(c,b,wire(),st);
  }
  void A1(int s){
    const int g=ix_group(source(s));
    proj::project8(c,b,packed_layer(s),m->cs,bank(s),ibank(s),selects(s),g,ports8(g),st);
  }
  void B0(int s){
    const int src=source(s),g=ix_group(src);
    static_assert(sizeof(ukvm::Part)*64*16<=sizeof(attn::Part)*attn::MAXPARTS);
    const auto& L=packed_layer(s);
    ukvm::attention_uv8(view,b,bank(src),src!=s?bank(s):nullptr,view.maxpos>=DSA_K?b.list[g]:nullptr,
                     reinterpret_cast<ukvm::Part*>(parts),L.w_uv,st);
    proj::transmit8(c,b,L,ports8(g),st);
  }
  void B1(int s){after_o(s);}
  // Narrow producer and phase-zero exchange. The alternate paths retain
  // separate barriers, including all dense and unpacked router calls.
#ifndef E2_MULTI_A
#define E2_MULTI_A 0
#endif
#if E2_MERGE_A
  bool merged_a(int s)const{
    return fused_handoff && parallel_router && (c.N==8 || (E2_MULTI_A && c.N<=40)) && narrow() && s>0 && s<SLOTS &&
           s!=26 && s!=54 && s!=82 && route_w(s);
  }
#endif
  void a0_exchange(int s,bool draft){
#if E2_MERGE_A
    if(!draft && merged_a(s)){
      const auto& L=m->layer[stored_layer(s)].L;
      tail::Args a{b.back,c.S,b.res+8*HID,b.x0,b.beta,L.n_in,b.xbf,b.x8,b.x8s,
                   nullptr,0.f,false,false,c.own_pos,nullptr};
      auto w=wire();
      wire::Notify done{wire::flags(w),rank,wire::stamp(c.tag,2*s),arrival_count};
      if(c.S>1)tail::merged<true><<<c.S*8,512,0,st>>>(a,b.res,rank,wire::destinations(w),done);
      else tail::merged<false><<<8,512,0,st>>>(a,b.res,rank,wire::destinations(w),done);
      return;
    }
#endif
    if(!fused_handoff){A0(s,draft);handoff(2*s,0);return;}
#if E2_SPLIT_SEAM
    // The preceding normal phase-one exchange is still required. Never
    // bypass fresh inputs, proposal rows, or loop open/close semantics.
    if(!draft && (fast&E2_SEAM) && narrow() && s>0 && s<SLOTS &&
       s!=26 && s!=54 && s!=82){
      const auto& L=m->layer[stored_layer(s)].L;
      tail::Args a{b.back,c.S,b.res,b.x0,b.beta,L.n_in,b.xbf,b.x8,b.x8s,
                   nullptr,0.f,false,false,c.own_pos,nullptr};
      // Reuse up to 256 bytes of private MLP scratch on this ordered stream.
      auto* sums=reinterpret_cast<float*>(b.part);
      auto w=wire();
      wire::Notify done{wire::flags(w),rank,wire::stamp(c.tag,2*s),arrival_count};
      tail::split_partial<1><<<c.S*8,64,0,st>>>(a,sums);
      tail::split_fan<<<c.S*12,512,0,st>>>(a,sums,rank,wire::destinations(w),done);
      return;
    }
#endif
    if(!draft)seam(s,0);
    auto w=wire();
    wire::Notify done{wire::flags(w),rank,wire::stamp(c.tag,2*s),arrival_count};
    wire::fan_notify<<<32,512,0,st>>>(c.S,b.x8,b.x8s,wire::destinations(w),done);
  }
#if E2_RECEIVE_O
  // Every row participates before checking padding, then the
  // router's phase zero fences all the readers before the next O writes.
  struct ReceiveO {
    wire::Flags flags;
    int rank;
    uint64_t id;
    DEV void operator()() const {
      const int r=threadIdx.x;
      if(r<RANKS && r!=rank){
        auto* tx=glb(flags.inbox[r]+2*RANKS+rank);
        auto* rx=glb(flags.inbox[rank]+2*RANKS+r);
        __scoped_atomic_store_n(tx,id,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
        while(__scoped_atomic_load_n(rx,__ATOMIC_ACQUIRE,__MEMORY_SCOPE_SYSTEM)!=id)
          __builtin_amdgcn_s_sleep(1);
      }
      __syncthreads();
    }
  };
#endif
  void b1_exchange(int s){
#if E2_RECEIVE_O
    const bool receive=c.N<=40 && fused_handoff && parallel_router && route_w(s);
    if(!receive)handoff(2*s,2);
#endif
    if(!fused_handoff || !parallel_router || !route_w(s)){
      B1(s);handoff(2*s+1,0);return;
    }
    const auto& L=m->layer[stored_layer(s)].L;
    auto w=wire();
    wire::Notify done{wire::flags(w),rank,wire::stamp(c.tag,2*s+1),arrival_count};
#if E2_RECEIVE_O
    if(receive){
      ReceiveO begin{wire::flags(w),rank,wire::stamp(c.tag,2*s)};
      tail::Args a{b.opart,c.S,b.res,b.x0,b.beta,L.n_post,b.xbf,b.x8,b.x8s,nullptr,0.f,false,false,c.own_pos};
#if E2_MERGE_A
      if(merged_a(s))tail::boundary<8,true,true,8*tail::words><<<c.S,512,0,st>>>(a,begin);
      else
#endif
        tail::boundary<8,true,true><<<c.S,512,0,st>>>(a,begin);
    }else
#elif E2_MERGE_A
    if(merged_a(s)){
      tail::Args a{b.opart,c.S,b.res,b.x0,b.beta,L.n_post,b.xbf,b.x8,b.x8s,nullptr,0.f,false,false,c.own_pos};
      tail::boundary<8,true,true,8*tail::words><<<c.S,512,0,st>>>(a);
    }else
#endif
      tail::seam_m_packed(c,b,L.n_post,st);
    rout::route_publish(c,b,L,w,route_w(s),st,done);
  }
  // Physical ranks only. All ranks use the same row count, slot and tag.
  // Stamp pairs are disjoint across the two halves, including on graph replay.
  void slot(int s,const MlpW* dw,bool draft=false){
    if(reuse_list && (!draft || s!=SLOTS))throw std::runtime_error("list reuse outside MTP");
    if(narrow()){
      a0_exchange(s,draft);
      A1(s);if(list_needed(s))handoff(2*s,1);
      B0(s);
#if !E2_RECEIVE_O
      handoff(2*s,2);
#endif
      b1_exchange(s);
      C(s,dw);
#if E2_MERGE_A
      // The next A starts with the delayed fence in a dedicated fourth
      // phase. B0 below the next A fences everyone before its next reuse.
      if(!draft && merged_a(s+1))return;
#endif
      handoff(2*s+1,1);
    }else{
      A(s,draft);handoff(2*s,0);
      B(s);handoff(2*s,1);
      C(s,dw);handoff(2*s,2);
    }
  }
};
