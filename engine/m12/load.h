// load.h : GLM-5.4 MXFP8 checkpoint -> one contiguous blob per (stored layer, rank). Plain C++17, no HIP inside.
// Everything is a copy of the official bytes. The only conversions are exact: kv_b_proj E4M3 x 2^k -> bf16, bf16 norms -> f32.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
namespace glm {
struct Dims { int64_t hid = 6144, ql = 2048, kvl = 512, kpe = 64, heads = 64, qn = 192, qp = 64, vh = 256, moe_i = 2048, dense_i = 12288,
  experts = 256, vocab = 154880, ix_h = 32, ix_d = 128, ranks = 8, layers = 78, dense_layers = 3; };

struct Tensor { const uint8_t* p = nullptr; std::string dtype; std::vector<int64_t> shape; };
class Ckpt {                                              // all *.safetensors of a directory, memory-mapped
  std::unordered_map<std::string, Tensor> t_; std::vector<std::pair<void*, size_t>> maps_;
  static void skip(const char*& c) { while (*c == ' ' || *c == ',' || *c == ':' || *c == '\n') c++; }
  static std::string str(const char*& c) { if (*c != '"') throw std::runtime_error("bad safetensors header"); const char* b = ++c; while (*c != '"') { if (*c == '\\') c++; c++; } return std::string(b, c++); }
  static std::vector<int64_t> ints(const char*& c) { std::vector<int64_t> v; if (*c++ != '[') throw std::runtime_error("bad safetensors header"); for (skip(c); *c != ']'; skip(c)) { char* e; v.push_back(strtoll(c, &e, 10)); if (e == c) throw std::runtime_error("bad safetensors header"); c = e; } c++; return v; }
 public:
  explicit Ckpt(const std::string& dir) {
    for (auto& f : std::filesystem::directory_iterator(dir)) {
      if (f.path().extension() != ".safetensors") continue;
      int fd = open(f.path().c_str(), O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) throw std::runtime_error("open " + f.path().string());
      auto* m = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); close(fd); if (m == MAP_FAILED) throw std::runtime_error("mmap");
      maps_.push_back({(void*)m, size_t(st.st_size)}); uint64_t n; memcpy(&n, m, 8); if (n + 8 > uint64_t(st.st_size)) throw std::runtime_error("truncated " + f.path().string());
      std::string h((const char*)m + 8, n); const char* c = h.c_str(); if (*c++ != '{') throw std::runtime_error("bad safetensors header");
      for (skip(c); *c && *c != '}'; skip(c)) {
        std::string name = str(c); skip(c); if (*c++ != '{') throw std::runtime_error("bad safetensors header"); Tensor t; std::vector<int64_t> off;
        for (skip(c); *c != '}'; skip(c)) { std::string k = str(c); skip(c); if (*c == '"') { auto v = str(c); if (k == "dtype") t.dtype = v; } else { auto v = ints(c); (k == "shape" ? t.shape : off) = v; } }
        c++; if (name == "__metadata__") continue;
        if (off.size() != 2 || 8 + n + off[1] > uint64_t(st.st_size)) throw std::runtime_error("truncated tensor " + name);
        t.p = m + 8 + n + off[0]; t_[name] = std::move(t);
      }
    }
  }
  ~Ckpt() { for (auto& m : maps_) munmap(m.first, m.second); }
  Ckpt(const Ckpt&) = delete;
  bool has(const std::string& n) const { return t_.count(n); }
  const Tensor& get(const std::string& n, const char* dtype, std::vector<int64_t> shape) const {   // shape and type are always checked
    auto i = t_.find(n); if (i == t_.end()) throw std::runtime_error("missing tensor " + n);
    if (i->second.dtype != dtype || i->second.shape != shape) throw std::runtime_error("unexpected type or shape: " + n); return i->second; }
  size_t size() const { return t_.size(); }
};

// ---- number formats
inline float e4m3(uint8_t b) { int e = (b >> 3) & 15, m = b & 7; float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6); if (e == 15 && m == 7) v = NAN; return b & 128 ? -v : v; }
inline float bf(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; memcpy(&f, &u, 4); return f; }
inline uint16_t to_bf_exact(float f) { uint32_t u; memcpy(&u, &f, 4); if (u & 0xffff) throw std::runtime_error("not exact in bf16"); return u >> 16; }

struct Mx { const uint8_t *w, *s; int64_t N, K; };         // full checkpoint matrix: w[N][K] E4M3, s[N][K/32] UE8M0
inline Mx mx(const Ckpt& c, const std::string& n, int64_t N, int64_t K) { return {c.get(n + ".weight", "F8_E4M3", {N, K}).p, c.get(n + ".weight_scale_inv", "U8", {N, K / 32}).p, N, K}; }
// row-major copy of rows [r0, r0+n) and columns [k0, k0+k) ; k0 and k are multiples of 32
inline void cut(const Mx& m, int64_t r0, int64_t n, int64_t k0, int64_t k, uint8_t* w, uint8_t* s) {
  for (int64_t i = 0; i < n; i++) { memcpy(w + i * k, m.w + (r0 + i) * m.K + k0, k); memcpy(s + i * (k / 32), m.s + (r0 + i) * (m.K / 32) + k0 / 32, k / 32); } }

// ---- the MLP of one layer on one rank, as the packer sees it: pointers into the checkpoint, nothing copied yet
struct MlpSrc { bool dense; int64_t rank, ranks; std::vector<Mx> gate, up, down; };   // dense: 1 entry; MoE: experts 0..E-1, then shared at [E]
struct Packer { std::function<size_t(const Dims&, bool dense)> bytes; std::function<void(const Dims&, const MlpSrc&, uint8_t* dst)> pack; };
struct MlpOff { size_t gu_w, gu_s, d_w, d_s, stride; };    // row-major default: expert e at + e * stride
inline MlpOff row_major_off(const Dims& d, bool dense) {
  int64_t il = (dense ? d.dense_i : d.moe_i) / d.ranks; auto a = [](size_t x) { return (x + 255) & ~size_t(255); }; MlpOff o{};
  o.gu_s = a(2 * il * d.hid); o.d_w = o.gu_s + a(2 * il * d.hid / 32); o.d_s = o.d_w + a(d.hid * il); o.stride = o.d_s + a(d.hid * il / 32); return o; }
inline Packer row_major() {
  return {[](const Dims& d, bool dense) { return row_major_off(d, dense).stride * (dense ? 1 : d.experts + 1); },
          [](const Dims& d, const MlpSrc& m, uint8_t* p) { auto o = row_major_off(d, m.dense); int64_t il = m.gate[0].N / m.ranks;
            for (size_t e = 0; e < m.gate.size(); e++, p += o.stride) { cut(m.gate[e], m.rank * il, il, 0, d.hid, p, p + o.gu_s);
              cut(m.up[e], m.rank * il, il, 0, d.hid, p + il * d.hid, p + o.gu_s + il * d.hid / 32); cut(m.down[e], 0, d.hid, m.rank * il, il, p + o.d_w, p + o.d_s); } }}; }

// ---- blob layout of one layer on one rank; offsets are the same for every rank
struct LayerOff { size_t q_a_w, q_a_s, kv_a_w, kv_a_s, q_b_w, q_b_s, w_uk, w_uv, o_w, o_s, n_in, n_post, n_q, n_kv, router, rbias,
  ix_wk_w, ix_wk_s, ix_wq_w, ix_wq_s, ix_wp, ix_kn_w, ix_kn_b, mlp, bytes; bool dense, index; };
inline LayerOff layout(const Dims& d, const Packer& pk, bool dense, bool index) {
  LayerOff o{}; o.dense = dense; o.index = index; size_t at = 0; int64_t lh = d.heads / d.ranks, qk = d.qn + d.qp;
  auto put = [&](size_t n) { size_t r = at; at += (n + 255) & ~size_t(255); return r; }; auto put_mx = [&](size_t& w, size_t& s, int64_t N, int64_t K) { w = put(N * K); s = put(N * K / 32); };
  put_mx(o.q_a_w, o.q_a_s, d.ql, d.hid); put_mx(o.kv_a_w, o.kv_a_s, d.kvl + d.kpe, d.hid); put_mx(o.q_b_w, o.q_b_s, lh * qk, d.ql);
  o.w_uk = put(2 * lh * d.kvl * d.qn); o.w_uv = put(2 * lh * d.vh * d.kvl); put_mx(o.o_w, o.o_s, d.hid, lh * d.vh);
  o.n_in = put(4 * d.hid); o.n_post = put(4 * d.hid); o.n_q = put(4 * d.ql); o.n_kv = put(4 * d.kvl);
  if (!dense) { o.router = put(2 * d.experts * d.hid); o.rbias = put(4 * d.experts); }
  if (index) { put_mx(o.ix_wk_w, o.ix_wk_s, d.ix_d, d.hid); put_mx(o.ix_wq_w, o.ix_wq_s, d.ix_h * d.ix_d, d.ql); o.ix_wp = put(2 * d.ix_h * d.hid); o.ix_kn_w = put(4 * d.ix_d); o.ix_kn_b = put(4 * d.ix_d); }
  o.mlp = put(pk.bytes(d, dense)); o.bytes = at; return o; }

inline void fill_layer(const Ckpt& c, const Dims& d, const Packer& pk, int64_t layer, int64_t rank, const LayerOff& o, uint8_t* B) {
  const std::string L = "model.language_model.layers." + std::to_string(layer) + ".", A = L + "self_attn.", M = L + "mlp."; int64_t lh = d.heads / d.ranks, qk = d.qn + d.qp, dhv = d.qn + d.vh;
  auto f32 = [&](const std::string& n, int64_t N, size_t off) { auto* s = (const uint16_t*)c.get(n, "BF16", {N}).p; auto* q = (float*)(B + off); for (int64_t i = 0; i < N; i++) q[i] = bf(s[i]); };
  auto all = [&](const Mx& m, size_t w, size_t s) { cut(m, 0, m.N, 0, m.K, B + w, B + s); };
  all(mx(c, A + "q_a_proj", d.ql, d.hid), o.q_a_w, o.q_a_s); all(mx(c, A + "kv_a_proj_with_mqa", d.kvl + d.kpe, d.hid), o.kv_a_w, o.kv_a_s);
  cut(mx(c, A + "q_b_proj", d.heads * qk, d.ql), rank * lh * qk, lh * qk, 0, d.ql, B + o.q_b_w, B + o.q_b_s);
  cut(mx(c, A + "o_proj", d.hid, d.heads * d.vh), 0, d.hid, rank * lh * d.vh, lh * d.vh, B + o.o_w, B + o.o_s);
  Mx kb = mx(c, A + "kv_b_proj", d.heads * dhv, d.kvl); auto *uk = (uint16_t*)(B + o.w_uk), *uv = (uint16_t*)(B + o.w_uv);   // rows of a head: 192 key rows, then 256 value rows
  for (int64_t h = 0; h < lh; h++) for (int64_t r = 0; r < dhv; r++) { int64_t row = (rank * lh + h) * dhv + r; const uint8_t *w = kb.w + row * d.kvl, *s = kb.s + row * (d.kvl / 32);
    for (int64_t k = 0; k < d.kvl; k++) { uint16_t v = to_bf_exact(std::ldexp(e4m3(w[k]), int(s[k / 32]) - 127)); if (r < d.qn) uk[(h * d.kvl + k) * d.qn + r] = v; else uv[(h * d.vh + r - d.qn) * d.kvl + k] = v; } }
  f32(L + "input_layernorm.weight", d.hid, o.n_in); f32(L + "post_attention_layernorm.weight", d.hid, o.n_post); f32(A + "q_a_layernorm.weight", d.ql, o.n_q); f32(A + "kv_a_layernorm.weight", d.kvl, o.n_kv);
  if (o.index) { all(mx(c, A + "indexer.wk", d.ix_d, d.hid), o.ix_wk_w, o.ix_wk_s); all(mx(c, A + "indexer.wq_b", d.ix_h * d.ix_d, d.ql), o.ix_wq_w, o.ix_wq_s);
    memcpy(B + o.ix_wp, c.get(A + "indexer.weights_proj.weight", "BF16", {d.ix_h, d.hid}).p, 2 * d.ix_h * d.hid); f32(A + "indexer.k_norm.weight", d.ix_d, o.ix_kn_w); f32(A + "indexer.k_norm.bias", d.ix_d, o.ix_kn_b); }
  MlpSrc m{o.dense, rank, d.ranks, {}, {}, {}}; auto add = [&](const std::string& p, int64_t I) { m.gate.push_back(mx(c, p + "gate_proj", I, d.hid)); m.up.push_back(mx(c, p + "up_proj", I, d.hid)); m.down.push_back(mx(c, p + "down_proj", d.hid, I)); };
  if (o.dense) add(M, d.dense_i);
  else { for (int64_t e = 0; e < d.experts; e++) add(M + "experts." + std::to_string(e) + ".", d.moe_i); add(M + "shared_experts.", d.moe_i);
    memcpy(B + o.router, c.get(M + "gate.weight", "BF16", {d.experts, d.hid}).p, 2 * d.experts * d.hid); memcpy(B + o.rbias, c.get(M + "gate.e_score_correction_bias", "F32", {d.experts}).p, 4 * d.experts); }
  pk.pack(d, m, B + o.mlp); }
inline LayerOff layout_of(const Ckpt& c, const Dims& d, const Packer& pk, int64_t layer) { return layout(d, pk, layer < d.dense_layers, c.has("model.language_model.layers." + std::to_string(layer) + ".self_attn.indexer.wk.weight")); }

// Fill every (layer, rank) with `threads` workers. alloc gives a host buffer to worker w (pinned if you like); upload must be done with it on return.
// Layer 78 is the MTP layer and has the same layout as a MoE layer; its extra tensors and embed/head/gates go through Ckpt::get.
inline void load_layers(const Ckpt& c, const Dims& d, const Packer& pk, int threads, const std::function<uint8_t*(int w, size_t bytes)>& alloc,
                        const std::function<void(int w, int64_t layer, int64_t rank, const LayerOff&, const uint8_t* host)>& upload) {
  int64_t n = d.layers + 1; size_t big = 0; for (int64_t l = 0; l < n; l++) big = std::max(big, layout_of(c, d, pk, l).bytes);
  std::atomic<int64_t> next{0}; std::atomic<bool> bad{false}; std::vector<std::string> err(threads); std::vector<std::thread> pool;
  for (int w = 0; w < threads; w++) pool.emplace_back([&, w] { try { uint8_t* B = alloc(w, big);
      for (int64_t i; !bad && (i = next++) < n * d.ranks;) { int64_t l = i / d.ranks, r = i % d.ranks; auto o = layout_of(c, d, pk, l); fill_layer(c, d, pk, l, r, o, B); upload(w, l, r, o, B); }
    } catch (const std::exception& e) { err[w] = e.what(); bad = true; } });
  for (auto& t : pool) t.join(); for (auto& e : err) if (!e.empty()) throw std::runtime_error(e); }
}  // namespace glm
