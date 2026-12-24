// Owner-local keys and values, gfx950. Preserves pf_uk and pf_uv reduction order,
// BF16 rounding and MXFP8 conversion (prefill.h, ops.h).

#pragma once
#include "batch.h"
#include "ops.h"

namespace ukvm {

// [head, output, K] -> [head, output/16, K/32, 64 lanes, 8 BF16].
// Within each 16x32 block, the lane is (K group of 8) * 16 + output.
template<int K> __global__ void wpack(const __bf16* raw, __bf16* pk) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  const int l = i % 64, t = i / 64;
  int row = t / (K / 32) * 16 + l % 16;
  int col = t % (K / 32) * 32 + l / 16 * 8;
  ((v4i*)pk)[i] = *(const v4i*)(raw + row * K + col);
}

// All four allocations are distinct. Raw UK [64,512,192], UV [64,256,512].
// Packed outputs are exactly as large. Run once per stored layer on each device.
inline void pack(const __bf16* uk, const __bf16* uv, __bf16* pk, __bf16* pv, hipStream_t st) {
  wpack<QNOPE><<<HEADS * KVL * QNOPE / (8 * 256), 256, 0, st>>>(uk, pk);
  wpack<KVL><<<HEADS * VH * KVL / (8 * 256), 256, 0, st>>>(uv, pv);
}

// One wave handles A*16 output columns by T*16 rows. The pair of 16-column V
// tiles covers a full MXFP8 scale group. No regrouping across waves needed.
template<bool IsK, int A, int T, int H = HEADS>
__device__ __forceinline__
void project_body(const __bf16* src, const __bf16* w, const int32_t* pos,
             __bf16* qf, uint8_t* o8, uint8_t* o8s, int n,
             const Row2* rows = nullptr, const float* cs = nullptr) {
#pragma clang fp contract(off)
  // Small batch: eight heads per GPU. Each extra workgroup computes two
  // rotary projections using the same contiguous lane layout as pf_uk.
  if constexpr (IsK && H == LH) {
    constexpr int first = LH * KVL / (16 * A);
    static_assert(T == 1);
    if (blockIdx.x >= first) {
      const int g = 2 * (blockIdx.x - first) + threadIdx.x / 32;
      const int t = blockIdx.y * 16 + g / LH, head = g % LH, i = threadIdx.x % 32;
      if (t >= n) return;
      const int p = rows[t].pos;
      uint32_t z = 0;
      if (p >= 0) {
        auto pair = ((const uint32_t*)(src + (t * LH + head) * QK + QNOPE))[i];
        const float x = bf_lo(pair), y = bf_hi(pair);
        const float co = cs[size_t(p) * 64 + i], si = cs[size_t(p) * 64 + 32 + i];
        z = bf_pair(x * co - y * si, x * si + y * co);
      }
      ((uint32_t*)(qf + (t * LH + head) * KV_DIM + KVL))[i] = z;
      return;
    }
  }
  constexpr int K = IsK ? QNOPE : KVL, O = IsK ? KVL : VH;
  static_assert((IsK || A % 2 == 0) && O % (16 * A) == 0);
  const int h = blockIdx.x / (O / (16 * A));
  const int base = blockIdx.x % (O / (16 * A)) * 16 * A;
  const int l = threadIdx.x, r = l % 16, g = l / 16, row = blockIdx.y * 16 * T + r;
  int slot[T];
  bool valid[T];
#pragma unroll
  for (int j = 0; j < T; j++) {
    int t = row + j * 16;
    valid[j] = t < n && (H == LH ? rows[t].pos : pos[t]) >= 0;
    slot[j] = ((valid[j] ? t : 0) * H + h) * (IsK ? QK : KVL);
  }
  v4f acc[A][T]{};
#pragma unroll
  for (int s = 0; s < K / 32; s++) {
    v4i a[A], b[T];
#pragma unroll
    for (int i = 0; i < A; i++)
      a[i] = ((const v4i*)glb(w))[(((h * O + base) / 16 + i) * (K / 32) + s) * 64 + l];
#pragma unroll
    for (int j = 0; j < T; j++)
      b[j] = *(const v4i*)glb(src + slot[j] + s * 32 + g * 8);
#pragma unroll
    for (int i = 0; i < A; i++)
#pragma unroll
      for (int j = 0; j < T; j++) acc[i][j] = mfma_bf(a[i], b[j], acc[i][j]);
  }
#pragma unroll
  for (int j = 0; j < T; j++) {
    int t = row + j * 16;
    if constexpr (IsK) {
      if (t >= n) continue;
#pragma unroll
      for (int i = 0; i < A; i++) {
        auto v = acc[i][j];
        uint64_t z = uint64_t(bf_pair(v[0], v[1])) | (uint64_t(bf_pair(v[2], v[3])) << 32);
        *(uint64_t*)(qf + (t * H + h) * KV_DIM + base + i * 16 + g * 4) = valid[j] ? z : 0;
      }
    } else {
#pragma unroll
      for (int i = 0; i < A; i += 2) {
        float v[8], m = 0;
#pragma unroll
        for (int p = 0; p < 8; p++) {
          v[p] = bf_round(acc[i + p / 4][j][p % 4]);
          m = fmaxf(m, fabsf(v[p]));
        }
        // Lanes r, r+16, r+32 and r+48 represent one token. All lanes
        // participate in both shuffles, even in the final partial tile.
        m = fmaxf(m, __shfl_xor(m, 16));
        m = fmaxf(m, __shfl_xor(m, 32));
        unsigned code = mx_code(m);
        float s = mx_inv(code);
        if (t >= n) continue;
        int off = (t * H + h) * VH + base + i * 16;
#pragma unroll
        for (int p = 0; p < 8; p += 4) {
          auto z = fp8x4(clamp8(v[p] * s), clamp8(v[p+1] * s), clamp8(v[p+2] * s), clamp8(v[p+3] * s));
          ((uint32_t*)(o8 + off))[g + p] = valid[j] ? z : 0;
        }
        if (g == 0) o8s[off / 32] = valid[j] ? uint8_t(code) : 0;
      }
    }
  }
}

template<bool IsK, int A, int T, int H = HEADS>
__global__ __launch_bounds__(64)
void project(const __bf16* src, const __bf16* w, const int32_t* pos,
             __bf16* qf, uint8_t* o8, uint8_t* o8s, int n,
             const Row2* rows = nullptr, const float* cs = nullptr) {
  project_body<IsK,A,T,H>(src,w,pos,qf,o8,o8s,n,rows,cs);
}

// Separate launch so that projections never need the theta table.
// Position -1 denotes padding, which must not address the table.
static __global__ void rotary(const __bf16* src, const float* cs, const int32_t* pos, __bf16* qf) {
#pragma clang fp contract(off)
  int t = blockIdx.x / 4;
  int h = blockIdx.x % 4 * 16 + threadIdx.x / 32;
  int i = threadIdx.x % 32;
  uint32_t z = 0;
  if (pos[t] >= 0) {
    auto pair = ((const uint32_t*)(src + (t * HEADS + h) * QK + QNOPE))[i];
    const float x = bf_lo(pair), y = bf_hi(pair);
    const float c = cs[size_t(pos[t]) * 64 + i], s = cs[size_t(pos[t]) * 64 + 32 + i];
    z = bf_pair(x * c - y * s, x * s + y * c);
  }
  ((uint32_t*)(qf + (t * HEADS + h) * KV_DIM + KVL))[i] = z;
}

template<bool IsK, int A, int T>
inline void launch(const Call2& c, const Buf2& b, const __bf16* w, hipStream_t st) {
  constexpr int O = IsK ? KVL : VH;
  dim3 grid(HEADS * O / (16 * A), (c.S + 16 * T - 1) / (16 * T));
  project<IsK,A,T><<<grid, 64, 0, st>>>(IsK ? b.q : b.lat, w, c.own_pos, b.qf, b.o8, b.o8s, c.S);
}

inline void uk(const Call2& c, const Buf2& b, const __bf16* pk, const float* cs, hipStream_t st) {
  if (c.S <= 16) launch<true,2,1>(c,b,pk,st);
  else launch<true,4,2>(c,b,pk,st);
  rotary<<<4 * c.S, 512, 0, st>>>(b.q, cs, c.own_pos, b.qf);
}
inline void uv(const Call2& c, const Buf2& b, const __bf16* pv, hipStream_t st) {
  if (c.S <= 32) launch<false,2,1>(c,b,pv,st);
  else if (c.S <= 128) launch<false,4,2>(c,b,pv,st);
  else launch<false,4,4>(c,b,pv,st);
}

// Split-head path. Raw and packed weights still include 64 heads. Each
// activation is now [N,8,...]. Select this rank's panel internally.
inline void uk8(const Call2& c, const Buf2& b, const __bf16* pk, const float* cs, hipStream_t st) {
  constexpr int tiles = LH * KVL / 16;
  const dim3 grid(tiles + 16 * LH / 2, (c.N + 15) / 16);
  const auto* w = pk + c.rank * LH * KVL * QNOPE;
  project<true,1,1,LH><<<grid,64,0,st>>>(b.q,w,nullptr,b.qf,nullptr,nullptr,c.N,c.row,cs);
}
inline void uv8(const Call2& c, const Buf2& b, const __bf16* pv, hipStream_t st) {
  const dim3 grid(LH * VH / 32, (c.N + 15) / 16);
  const auto* w = pv + c.rank * LH * VH * KVL;
  project<false,2,1,LH><<<grid,64,0,st>>>(b.lat,w,nullptr,nullptr,b.o8,b.o8s,c.N,c.row,nullptr);
}
} // namespace ukvm
