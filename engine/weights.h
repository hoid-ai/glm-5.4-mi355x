// engine/weights.h: official GLM-5.4 MXFP8 files -> GPU, in the shapes of batch.h. Bytes are copied, never changed; kv_b -> bf16 and bf16 norms -> f32 are exact.
// One GPU gets ALL heads of q_b, uk, uv, o (13 GB more than m12) and 1/8 of every expert (packed layout, as m12).
#pragma once
#include <mutex>
#include "load.h"
#include "pack_mlp.h"
#include "mlp.h"
#define E2CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) throw std::runtime_error(std::string(#x ": ") + hipGetErrorString(e_)); } while (0)
struct Layer2 { LayerW L{}; MlpW m[RANKS]{}; };            // m[r]: experts' part of rank r (a real GPU fills only its own r)
// Optional second layout for the output projection at 1–16 rows.
// Costs at most one additional BF16 shard and a local ID table.
#ifndef E2_LOSSLESS_HEAD
#define E2_LOSSLESS_HEAD 0
#endif
#if E2_LOSSLESS_HEAD
struct Head12 {
  const uint32_t* ids=nullptr;
  const void* lo=nullptr;
  const uint32_t* hi=nullptr;
  const void* raw=nullptr;
  int cut=0;
};
#endif
struct Model2 { std::vector<Layer2> layer = std::vector<Layer2>(STORED + 1); const __bf16 *embed = nullptr, *head = nullptr, *gate_w[2]{}; float gate_b[2]{}; const float *n_final = nullptr, *cs = nullptr; int kv_len = 0;
  const float *n_mtp=nullptr, *enorm=nullptr, *hnorm=nullptr, *einv=nullptr;
#if E2_LOSSLESS_HEAD
  Head12 compact[RANKS]{};
#endif
  const __bf16 *eh_packed=nullptr, *head_shard[RANKS]{};
};
struct Blob2 { std::vector<uint8_t> v; size_t put(size_t n) { const size_t at = v.size(); v.resize(at + ((n + 255) & ~size_t(255))); return at; } };
// Initialization only. A later consumer may use a nonblocking stream,
// which does not implicitly wait for the default stream's zero fill.
template <class X> inline X* e2_dev(size_t n, bool unc = false) {
  void* p = nullptr;
  if (unc) E2CK(hipExtMallocWithFlags(&p, n * sizeof(X), hipDeviceMallocUncached));
  else E2CK(hipMalloc(&p, n * sizeof(X)));
  E2CK(hipMemset(p, 0, n * sizeof(X)));
  E2CK(hipStreamSynchronize(nullptr));
  return static_cast<X*>(p);
}
template <class X> inline X* e2_up(const X* s, size_t n) { X* p; E2CK(hipMalloc((void**)&p, n * sizeof(X))); E2CK(hipMemcpy(p, s, n * sizeof(X), hipMemcpyHostToDevice)); return p; }
// everything but the experts, all heads
inline LayerW e2_attn_weights(const glm::Ckpt& c, int l) {
  using namespace glm; const std::string P = "model.language_model.layers." + std::to_string(l) + ".", A = P + "self_attn."; Blob2 b; LayerW w{}; std::vector<std::pair<const void**, size_t>> fix;
  auto m = [&](MxW& d, const std::string& n, int64_t N, int64_t K) { const Mx s = mx(c, n, N, K); const size_t x = b.put(N * K), y = b.put(N * K / 32); memcpy(&b.v[x], s.w, N * K); memcpy(&b.v[y], s.s, N * K / 32); fix.push_back({(const void**)&d.w, x}); fix.push_back({(const void**)&d.s, y}); };
  auto f = [&](const float*& d, const std::string& n, int64_t N) { const auto* s = (const uint16_t*)c.get(n, "BF16", {N}).p; const size_t x = b.put(4 * N); for (int64_t i = 0; i < N; i++) ((float*)&b.v[x])[i] = bf(s[i]); fix.push_back({(const void**)&d, x}); };
  auto raw = [&](const void** d, const void* s, size_t n) { const size_t x = b.put(n); memcpy(&b.v[x], s, n); fix.push_back({d, x}); };
  m(w.q_a, A + "q_a_proj", QL, HID); m(w.kv_a, A + "kv_a_proj_with_mqa", KV_DIM, HID); m(w.q_b, A + "q_b_proj", HEADS * QK, QL);
  { const Mx s = mx(c, A + "o_proj", HID, HEADS * VH); const size_t x = b.put(s.N * s.K), y = b.put(s.N * s.K / 32); for (int p = 0; p < 8; p++) cut(s, 0, HID, p * QL, QL, &b.v[x] + size_t(p) * HID * QL, &b.v[y] + size_t(p) * HID * (QL / 32)); fix.push_back({(const void**)&w.o.w, x}); fix.push_back({(const void**)&w.o.s, y}); }
  { const Mx kb = mx(c, A + "kv_b_proj", HEADS * (QNOPE + VH), KVL); const size_t x = b.put(2 * size_t(HEADS) * KVL * QNOPE), y = b.put(2 * size_t(HEADS) * VH * KVL); auto *uk = (uint16_t*)&b.v[x], *uv = (uint16_t*)&b.v[y];
    for (int64_t h = 0; h < HEADS; h++) for (int64_t r = 0; r < QNOPE + VH; r++) { const int64_t row = h * (QNOPE + VH) + r; const uint8_t *q = kb.w + row * KVL, *s = kb.s + row * (KVL / 32);
      for (int64_t k = 0; k < KVL; k++) { const uint16_t v = to_bf_exact(std::ldexp(e4m3(q[k]), int(s[k / 32]) - 127)); if (r < QNOPE) uk[(h * KVL + k) * QNOPE + r] = v; else uv[(h * VH + r - QNOPE) * KVL + k] = v; } }
    fix.push_back({(const void**)&w.w_uk, x}); fix.push_back({(const void**)&w.w_uv, y}); }
  f(w.n_in, P + "input_layernorm.weight", HID); f(w.n_post, P + "post_attention_layernorm.weight", HID); f(w.n_q, A + "q_a_layernorm.weight", QL); f(w.n_kv, A + "kv_a_layernorm.weight", KVL);
  w.is_dense = l < 3; w.has_index = c.has(A + "indexer.wk.weight");
  if (!w.is_dense) { raw((const void**)&w.router, c.get(P + "mlp.gate.weight", "BF16", {EXPERTS, HID}).p, 2 * EXPERTS * HID); raw((const void**)&w.rbias, c.get(P + "mlp.gate.e_score_correction_bias", "F32", {EXPERTS}).p, 4 * EXPERTS); }
  if (w.has_index) { m(w.ix_wk, A + "indexer.wk", IDX_D, HID); m(w.ix_wq, A + "indexer.wq_b", IDX_H * IDX_D, QL); raw((const void**)&w.ix_wp, c.get(A + "indexer.weights_proj.weight", "BF16", {IDX_H, HID}).p, 2 * IDX_H * HID); f(w.ix_kn_w, A + "indexer.k_norm.weight", IDX_D); f(w.ix_kn_b, A + "indexer.k_norm.bias", IDX_D); }
  uint8_t* g = e2_up(b.v.data(), b.v.size()); for (auto& p : fix) *p.first = g + p.second; return w; }
inline MlpW e2_mlp_weights(const glm::Ckpt& c, int l, int rank, const LayerW& L, std::vector<uint8_t>& host) {
  using namespace glm; Dims d; const Packer pk = mlp_packer(); const bool dense = l < 3; const std::string M = "model.language_model.layers." + std::to_string(l) + ".mlp."; MlpSrc s{dense, rank, RANKS, {}, {}, {}};
  auto add = [&](const std::string& p, int64_t I) { s.gate.push_back(mx(c, p + "gate_proj", I, HID)); s.up.push_back(mx(c, p + "up_proj", I, HID)); s.down.push_back(mx(c, p + "down_proj", HID, I)); };
  if (dense) add(M, DENSE_I); else { for (int e = 0; e < EXPERTS; e++) add(M + "experts." + std::to_string(e) + ".", MOE_I); add(M + "shared_experts.", MOE_I); }
  const MlpPack o(mlp_pack_experts(d, dense)); if (host.size() < o.bytes) host.resize(o.bytes); pk.pack(d, s, host.data()); const uint8_t* g = e2_up(host.data(), o.bytes);
  return MlpW{g + o.ug_w, g + o.ug_s, g + o.dn_w, g + o.dn_s, L.router, L.rbias, dense}; }
// The host uses serial FP32 RMS on each embedding once, followed by
// BF16 rounding after enorm.weight. Keep the inverse RMS to save a second
// 1.90 GB table and do the final two multiplies while forming the draft input.
namespace tail {
#if E2_LOSSLESS_HEAD
// Stable row permutation. Each compressed row has 6144 high bytes in
// [54,61] after clearing bit 7. Preserve sign and every low byte. Only
// full 16-row tiles are encoded. All remaining rows stay in BF16.
inline Head12 head12(const uint8_t* head) {
  constexpr int rows=VOCAB/RANKS;
  std::vector<uint32_t> ids,bad;
  for(int i=0;i<rows;i++){
    auto row=head+size_t(i)*HID*2;
    int j=0;
    for(;j<HID;j++)if(unsigned((row[2*j+1]&127)-54)>7)break;
    (j==HID?ids:bad).push_back(i);
  }
  int stop=int(ids.size()/16)*16;
  ids.insert(ids.end(),bad.begin(),bad.end());
  size_t count=size_t(stop)*HID;
  std::vector<uint8_t> dst(count/2*3+size_t(rows-stop)*HID*2);
  auto* meta=dst.data()+count;
  for(int v=0;v<rows;v+=16)for(int k=0;k<HID;k+=32)for(int lane=0;lane<64;lane++){
    auto src=head+2*(size_t(ids[v+lane%16])*HID+k+(lane/16)*8);
    size_t at=size_t(v)*HID+k*16+lane*8;
    if(v>=stop){
      memcpy(dst.data()+count/2*3+(at-count)*2,src,16);
      continue;
    }
    uint32_t h[2]={};
    for(int i=0;i<8;i++){
      dst[at+i]=src[2*i];
      h[i/4]|=uint32_t(src[2*i+1]-54)<<(8*(i%4));
    }
    uint32_t code=h[0]|(h[1]<<4)|(h[1]>>28);
    memcpy(meta+at/2,&code,4);
  }
  auto data=e2_up(dst.data(),dst.size());
  return {e2_up(ids.data(),ids.size()),data,
          reinterpret_cast<const uint32_t*>(data+count),data+count/2*3,stop/16};
}
#endif
inline void load_extras(Model2& m,const glm::Ckpt& c,int r0,int r1,int threads) {
  const std::string p="model.language_model.", x=p+"layers."+std::to_string(STORED)+".";
  auto f32=[&](const std::string& name) {
    const auto* h=reinterpret_cast<const uint16_t*>(c.get(name,"BF16",{HID}).p);
    std::vector<float> v(HID);
    for(int i=0;i<HID;i++) v[i]=glm::bf(h[i]);
    return e2_up(v.data(),v.size());
  };
  auto gate=[&](const std::string& name,bool bias) {
    try { return c.get(name,"BF16",bias?std::vector<int64_t>{1}:std::vector<int64_t>{HID}).p; }
    catch(const std::runtime_error&) {
      return c.get(name,"BF16",bias?std::vector<int64_t>{}:std::vector<int64_t>{1,HID}).p;
    }
  };
  for(int i=0;i<2;i++) {
    const auto g="loop_region_gate_1_"+std::to_string(i);
    m.gate_w[i]=reinterpret_cast<const __bf16*>(e2_up(gate(g+".weight",false),2*HID));
    m.gate_b[i]=glm::bf(*reinterpret_cast<const uint16_t*>(gate(g+".bias",true)));
  }
  m.n_final=f32(p+"norm.weight");
  m.n_mtp=f32(x+"shared_head.norm.weight");
  m.enorm=f32(x+"enorm.weight");
  m.hnorm=f32(x+"hnorm.weight");
  // Each 1536-column partial gets separate packed [6144/16,1536/32,64,8].
  {
    const auto* raw=c.get(x+"eh_proj.weight","BF16",{HID,2*HID}).p;
    std::vector<uint8_t> packed(4*size_t(HID)*HID);
    constexpr int slice=2*HID/RANKS;
    for(int r=0;r<RANKS;r++) for(int v=0;v<HID;v+=16) for(int k=0;k<slice;k+=32)
      for(int lane=0;lane<64;lane++) {
        const size_t dst=(size_t(r)*HID+v)*slice+k*16+lane*8;
        const size_t src=size_t(v+lane%16)*2*HID+r*slice+k+(lane/16)*8;
        memcpy(packed.data()+2*dst,raw+2*src,16);
      }
    m.eh_packed=reinterpret_cast<const __bf16*>(e2_up(packed.data(),packed.size()));
  }
  const auto* embed=reinterpret_cast<const uint16_t*>(c.get(p+"embed_tokens.weight","BF16",{VOCAB,HID}).p);
  std::vector<float> inv(VOCAB);
  std::vector<std::thread> pool;
  for(int i=0;i<threads;i++) pool.emplace_back([&,i] {
    for(int t=VOCAB*i/threads;t<VOCAB*(i+1)/threads;t++) {
      float q=0;
      for(int j=0;j<HID;j++) { float a=glm::bf(embed[size_t(t)*HID+j]); q+=a*a; }
      inv[t]=1.f/std::sqrt(q/HID+1.e-5f);
    }
  });
  for(auto& worker:pool) worker.join();
  m.einv=e2_up(inv.data(),inv.size());
  // order() expressed on the host. One 16 x 32 tile per 64 lanes.
  const auto* head=c.get("lm_head.weight","BF16",{VOCAB,HID}).p;
  constexpr int rows=VOCAB/RANKS;
  std::vector<uint8_t> packed(size_t(rows)*HID*2);
  for(int r=r0;r<r1;r++) {
    for(int v=0;v<rows;v+=16) for(int k=0;k<HID;k+=32)
      for(int lane=0;lane<64;lane++) {
        const size_t dst=size_t(v)*HID+k*16+lane*8;
        const size_t src=size_t(r*rows+v+lane%16)*HID+k+(lane/16)*8;
        memcpy(packed.data()+2*dst,head+2*src,16);
      }
    m.head_shard[r]=reinterpret_cast<const __bf16*>(e2_up(packed.data(),packed.size()));
  }
#if E2_LOSSLESS_HEAD
  for(int r=r0;r<r1;r++)m.compact[r]=head12(head+size_t(r)*rows*HID*2);
#endif
  m.head=m.head_shard[r0]; // first local packed shard; use head_shard[] on virtual ranks
}
} // namespace tail
// layers [0, nl) for the ranks r0 .. r1-1 on the CURRENT device; full: also head, draft layer, loop gates
inline void e2_load(Model2& m, const glm::Ckpt& c, int nl, int r0, int r1, int kv_len, int threads, bool full) {
  if(nl<0 || nl>STORED || r0<0 || r1>RANKS || r1<=r0 || kv_len<=0 || threads<=0 || threads>1024)
    throw std::invalid_argument("e2_load: invalid layer, rank, context or thread count");
  int dev; E2CK(hipGetDevice(&dev)); std::vector<int> ls; for (int l = 0; l < nl; l++) ls.push_back(l); if (full) ls.push_back(STORED);
  std::atomic<size_t> a{0}, b{0}; std::mutex mu; std::string err; std::vector<std::thread> pool; const size_t nr = r1 - r0;
  auto run = [&](std::atomic<size_t>& next, size_t n, auto fn) { pool.clear(); for (int t = 0; t < threads; t++) pool.emplace_back([&] { try { E2CK(hipSetDevice(dev)); std::vector<uint8_t> host; for (size_t i; (i = next++) < n;) fn(i, host); } catch (const std::exception& e) { std::lock_guard<std::mutex> g(mu); err = e.what(); next = n; } }); for (auto& t : pool) t.join(); if (!err.empty()) throw std::runtime_error(err); };
  run(a, ls.size(), [&](size_t i, std::vector<uint8_t>&) { m.layer[ls[i]].L = e2_attn_weights(c, ls[i]); });
  run(b, ls.size() * nr, [&](size_t i, std::vector<uint8_t>& host) { const int l = ls[i / nr], r = r0 + int(i % nr); m.layer[l].m[r] = e2_mlp_weights(c, l, r, m.layer[l].L, host); });
  m.embed = (const __bf16*)e2_up((const uint16_t*)c.get("model.language_model.embed_tokens.weight", "BF16", {VOCAB, HID}).p, size_t(VOCAB) * HID); m.kv_len = kv_len;
  std::vector<float> cs(size_t(kv_len) * 64); for (int p = 0; p < kv_len; p++) for (int j = 0; j < 32; j++) { const double x = p * std::pow(8.0e6, -2.0 * j / 64); cs[size_t(p) * 64 + j] = float(std::cos(x)); cs[size_t(p) * 64 + 32 + j] = float(std::sin(x)); }
  m.cs = e2_up(cs.data(), cs.size());
  if(full) tail::load_extras(m,c,r0,r1,threads);
}
