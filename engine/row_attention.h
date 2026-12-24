// engine/row_attention.h: stage 7, own rows: one workgroup = one row, all 64 heads, its own list of up to 2048 positions (+ own last 128 rows of a second bank).
// Exact softmax; adding order differs from m12's (blocks of 32 keys, running maximum).
// match ukvm_attn8.h with four parts for every row, independent of user count.
// Needs ops.h / prefill.h (mfma_bf, wave_red, Tr8).
#pragma once
namespace attn {
constexpr int H64 = 64, BK = 32, AHEAD = 2, SG = 4;
struct AttnLds { alignas(16) __bf16 row[3][BK][KV_DIM + 16]; __bf16 w[2][H64][BK + 8]; float f[2][H64]; };       // +32 bytes per row, measured on gfx950
struct Part { float o[H64][KVL], M[H64], z[H64]; };        // one row's sums over a part of its list
// ka, kb: bank starts (kb null: one bank). list null: positions 0 .. pos. Grid (S, SG); SG > 1 only with SPLIT, then join.
template <bool SPLIT> __global__ __launch_bounds__(768) void own_attn(const __bf16* ka, const __bf16* kb, const __bf16* qf, const int32_t* lists, __bf16* lat, const int32_t* own_pos, const int32_t* own_base, Part* parts) {
#pragma clang fp contract(off)
  __shared__ AttnLds L;
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r = lane & 15, h8 = r & 7, pos = own_pos[tok]; if (pos < 0) return;
  const int n = pos + 1 < DSA_K ? pos + 1 : DSA_K, nb = kb ? (pos + 1 < SWA_W ? pos + 1 : SWA_W) : 0, all = n + nb, nblk = (all + BK - 1) / BK, bs = SPLIT ? nblk * int(blockIdx.y) / SG : 0, blocks = SPLIT ? nblk * (int(blockIdx.y) + 1) / SG : nblk;
  ka += size_t(own_base[tok]) * KV_DIM; if (kb) kb += size_t(own_base[tok]) * KV_DIM;
  // waves 0–3 issue both halves of QK before reducing 8 groups in
  // the original order. Wave-local XOR16/32 followed by a cross-half
  // add corresponds to XOR1/2/4 in 8-lane softmax. Waves 4–11
  // consume block b-1, publish b+1 and fetch b+2. The three blocks b-1, b and b+1
  // occupy distinct LDS rows. One barrier protects all three uses.
  static_assert(SPLIT && SG==4);
  const auto* list=lists?lists+size_t(tok)*DSA_K:nullptr;
  const int begin=bs;
  const int x=tid-256, key=x/16, col=x&15;
  v4f state[18]{};
  struct Block{v4i d[5];};
  auto offset=[&](int b){
    int j=b*BK+key;
    if(j>=all)j=0;
    return j<n?(list?list[j]:j):-(pos-nb+1+j-n)-1;
  };
  int ahead[2]{};
  auto gather=[&](int id,Block& q){
    auto* k=id>=0?ka+size_t(id)*KV_DIM:kb+size_t(-1-id)*KV_DIM;
#pragma unroll
    for(int i=0;i<4;i++)q.d[i]=((const v4i*)glb(k))[16*i+col];
    q.d[4]=((const v4i*)glb(k))[64+(col&7)];
  };
  auto publish=[&](int id,const Block& q){
    auto* p=(v4i*)L.row[id][key];
#pragma unroll
    for(int i=0;i<4;i++)p[16*i+col]=q.d[i];
    if(col<8)p[64+col]=q.d[4];
  };
  auto consume=[&](int b){
    float f[4];v4i a[4],w[4];
    const auto tr=tr8_init(lane);
    auto* pa=(const v4i*)(L.row[b%3][8*g+h8]+(wave-4)*64+(r&8));
#pragma unroll
    for(int i=0;i<4;i++){
      f[i]=L.f[b&1][16*i+r];a[i]=tr8(pa[2*i],tr);
      w[i]=*(const v4i*)&L.w[b&1][16*i+r][8*g];
    }
#pragma unroll
    for(int i=0;i<4;i++)
#pragma unroll
      for(int j=0;j<4;j++)state[4*i+j]=mfma_bf(a[i],w[j],state[4*i+j]*f[j]);
  };
  Block pending;
  if(wave<4){
    auto* p=(const v4i*)glb(qf+(size_t(tok)*H64+16*wave+r)*KV_DIM);
#pragma unroll
    for(int j=0;j<18;j++)state[j]=__builtin_bit_cast(v4f,p[4*j+g]);
  }else if(begin<blocks){
    Block head;
    int a=offset(begin), b=begin+1<blocks?offset(begin+1):0;
#pragma unroll
    for(int j=0;j<2;j++)if(begin+2+j<blocks)ahead[j]=offset(begin+2+j);
    gather(a,head);publish(begin%3,head);
    if(begin+1<blocks)gather(b,pending);
  }
  float M=-INFINITY,z=0;
  auto reduce=[&](float a,float b,auto op){
    a=op(a,__shfl_xor(a,16));b=op(b,__shfl_xor(b,16));
    a=op(a,__shfl_xor(a,32));b=op(b,__shfl_xor(b,32));
    return op(a,b);
  };
  bar();
  for(int b=begin;b<blocks;b++){
    if(wave<4){
      auto* lo=(const v4i*)L.row[b%3][r];auto* hi=(const v4i*)L.row[b%3][r+16];
      v4f e[2]{};
#pragma unroll
      for(int i=0;i<18;i++){
        auto q=__builtin_bit_cast(v4i,state[i]);
        e[0]=mfma_bf(lo[4*i+g],q,e[0]);e[1]=mfma_bf(hi[4*i+g],q,e[1]);
      }
      float m[2]={-INFINITY,-INFINITY};
#pragma unroll
      for(int h=0;h<2;h++)
#pragma unroll
        for(int j=0;j<4;j++){
          e[h][j]=b*32+16*h+4*g+j<all?e[h][j]*(1.f/16.f):-INFINITY;
          m[h]=fmaxf(m[h],e[h][j]);
        }
      float next=fmaxf(M,reduce(m[0],m[1],OpMax()));
      float factor=b>begin?expf(M-next):0.f;
      float sum[2]={};
      int h=wave*16+r;
#pragma unroll
      for(int k=0;k<2;k++){
#pragma unroll
        for(int j=0;j<4;j++){e[k][j]=expf(e[k][j]-next);sum[k]+=e[k][j];}
        *(uint64_t*)&L.w[b&1][h][16*k+4*g]=uint64_t(bf_pair(e[k][0],e[k][1]))|(uint64_t(bf_pair(e[k][2],e[k][3]))<<32);
      }
      if(!g)L.f[b&1][h]=factor;
      z=z*factor+reduce(sum[0],sum[1],OpAdd());M=next;
    }else{
      if(b>begin)consume(b-1);
      if(b+1<blocks)publish((b+1)%3,pending);
      if(b+2<blocks){
        gather(ahead[0],pending);
        ahead[0]=ahead[1];
        if(b+4<blocks)ahead[1]=offset(b+4);
      }
    }
    bar();
  }
  auto& P=parts[size_t(tok)*SG+blockIdx.y];
  if(wave<4){
    if(!g){P.M[16*wave+r]=M;P.z[16*wave+r]=z;}
  }else{
    if(begin<blocks)consume(blocks-1);
#pragma unroll
    for(int j=0;j<4;j++)
#pragma unroll
      for(int i=0;i<4;i++)*(v4f*)&P.o[16*j+r][(wave-4)*64+16*i+4*g]=state[4*i+j];
  }
}
template <int D = 0> __global__ __launch_bounds__(THREADS) void own_join(__bf16* lat, const int32_t* own_pos, const Part* parts) {      // grid (S, 16): four heads of a row
#pragma clang fp contract(off)

  // One lane combines four adjacent values of a head, four heads per CTA.
  const int tok = blockIdx.x, h = blockIdx.y * 4 + threadIdx.x / 128, d = 4 * (threadIdx.x % 128);
  auto* dst = (uint64_t*)(lat + (size_t(tok) * H64 + h) * KVL + d);
  if (own_pos[tok] < 0) {
    *dst = 0;
    return;
  }
  const Part* P = parts + size_t(tok) * SG;
  float m = -INFINITY, z = 0;
  v4f a = {0, 0, 0, 0};
#pragma unroll
  for (int s = 0; s < SG; s++) m = fmaxf(m, P[s].M[h]);
#pragma unroll
  for (int s = 0; s < SG; s++) {
    if (P[s].z[h] == 0) continue;
    const float w = expf(P[s].M[h] - m);
    z += w * P[s].z[h];
    a += w * *(const v4f*)&P[s].o[h][d];
  }
  const v4f y = a / z;
  *dst = uint64_t(bf_pair(y[0], y[1])) | uint64_t(bf_pair(y[2], y[3])) << 32;
}
constexpr int MAXPARTS = 1024;
inline void attention(const Call2& c, const Buf2& B, const __bf16* ka, const __bf16* kb, const int32_t* list, Part* parts, hipStream_t st) {
  constexpr int chunk = MAXPARTS / SG;
  for (int first = 0; first < c.S; first += chunk) {
    const int count = c.S - first < chunk ? c.S - first : chunk;
    auto* lat = B.lat + size_t(first) * H64 * KVL;
    const auto* query = B.qf + size_t(first) * H64 * KV_DIM;
    const auto* indices = list ? list + size_t(first) * DSA_K : nullptr;
    own_attn<true><<<dim3(count, SG), 768, 0, st>>>(
        ka, kb, query, indices, lat, c.own_pos + first, c.own_base + first, parts);
    own_join<><<<dim3(count, 16), THREADS, 0, st>>>(lat, c.own_pos + first, parts);
  }
}
}

