// pack_mlp.h : glm::Packer for load.h producing the expert layouts of mlp.h. Plain C++17. Bytes are moved, never changed.
// Blob: [ug weights E][ug scales E][down weights E][down scales E], E = 257 (shared last), or 6 pseudo experts for a dense layer.
#pragma once
#include "load.h"
namespace glm {
struct MlpPack { static constexpr size_t UGW = 32 * 98304, UGS = 32 * 4096, DNW = 256 * 6144, DNS = 256 * 192;     // as UGW_B .. DNS_B in mlp.h
  size_t ug_w, ug_s, dn_w, dn_s, bytes;
  explicit MlpPack(size_t e) : ug_w(0), ug_s(e * UGW), dn_w(ug_s + e * UGS), dn_s(dn_w + e * DNW), bytes(dn_s + e * DNS) {} };
inline size_t mlp_pack_experts(const Dims& d, bool dense) { return dense ? 6 : d.experts + 1; }
inline void pack_ug(const Mx& gate, const Mx& up, int64_t r0, uint8_t* w, uint8_t* s) {      // 256 rows from r0 of each, K = 6144
  for (int g = 0; g < 8; g++) for (int q = 0; q < 4; q++) for (int wv = 0; wv < 8; wv++, w += 6 * 2048, s += 512) {
    const Mx& m = wv < 4 ? gate : up; const int64_t row0 = r0 + g * 32 + (wv >> 1 & 1) * 16; const int k0 = q * 12 + (wv & 1) * 6;
    for (int r = 0; r < 16; r++) { const uint8_t *src = m.w + (row0 + r) * m.K, *sc = m.s + (row0 + r) * (m.K / 32);
      for (int j = 0; j < 4; j++) { uint8_t* so = s + (j * 16 + r) * 8; so[6] = so[7] = 0;
        for (int st = 0; st < 6; st++) { so[st] = sc[(k0 + st) * 4 + j];
          for (int h = 0; h < 2; h++) memcpy(w + st * 2048 + h * 1024 + (j * 16 + r) * 16, src + (k0 + st) * 128 + h * 64 + j * 16, 16); } } } } }
inline void pack_down(const Mx& m, int64_t k0, uint8_t* w, uint8_t* s) {                       // 256 columns from k0, 6144 rows
  for (int b = 0; b < 256; b++) for (int r = 0; r < 24; r++) { const uint8_t* src = m.w + (int64_t(b) * 24 + r) * m.K + k0;
    memcpy(s + (b * 24 + r) * 8, m.s + (int64_t(b) * 24 + r) * (m.K / 32) + k0 / 32, 8);
    for (int j = 0; j < 4; j++) { uint8_t* o = w + b * 6144 + (r < 16 ? (j * 16 + r) * 64 : 4096 + (j * 8 + r - 16) * 64);
      for (int k = 0; k < 4; k++) memcpy(o + k * 16, src + k * 64 + j * 16, 16); } } }
inline Packer mlp_packer() {
  return {[](const Dims& d, bool dense) { return MlpPack(mlp_pack_experts(d, dense)).bytes; },
          [](const Dims& d, const MlpSrc& m, uint8_t* p) {
            if (d.hid != 6144 || m.ranks != 8 || d.moe_i != 2048 || d.dense_i != 12288) throw std::runtime_error("pack_mlp.h is built for GLM-5.4 on 8 ranks");
            const size_t E = mlp_pack_experts(d, m.dense); const MlpPack o(E);
            for (size_t e = 0; e < E; e++) { const size_t i = m.dense ? 0 : e; const int64_t at = m.dense ? m.rank * 1536 + int64_t(e) * 256 : m.rank * 256;
              pack_ug(m.gate[i], m.up[i], at, p + o.ug_w + e * o.UGW, p + o.ug_s + e * o.UGS); pack_down(m.down[i], at, p + o.dn_w + e * o.DNW, p + o.dn_s + e * o.DNS); } }}; }
}  // namespace glm
