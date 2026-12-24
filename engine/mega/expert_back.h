#pragma once
// Narrow persistent experts. Include after driver.h, State, Layer and sync.
// Only N=8 or 16, 256 CTAs, 512 threads, packed down. The caller provides
// aligned LDS and enters and exits through a rank-wide exchange.
namespace mega {
namespace expert_detail {
using ::down::Tile;
using ::down::Destination;
using ::down::fixed::Bounds;
using ::gate::UrLds;
constexpr int Load=1;
struct UrW { v4i lo[Load][4],hi[Load][4]; };
using ::gate::UR_SLOTS;
struct GateScratch {
  UrLds lds;

  uint32_t mask[257][2],total[4],start[257],first[257];
};
static_assert(sizeof(GateScratch)<=65536);
// One wave handles the 64 candidate edges in an 8-row call.
// Eight ballots identify equal routed experts without 256 atomic bins.
// A stable first-lane order replaces expert order. Reduction still uses
// the original token and expert position, never the slot ordinal.
template<class T>
__device__ __forceinline__ void group8(const Row2* row,const uint32_t* ids,T* dst,bool dense,Slots* pub) {
  const int lane=threadIdx.x;
  if(lane<64){
    const int r=lane/8,k=lane%8;
    bool live=glb(row)[r].pos>=0, keep=live&&(!dense||k<6);
    int e=keep?(dense?k:int(glb(ids)[lane])):0;
    uint64_t peers=__builtin_amdgcn_ballot_w64(keep);
#pragma unroll
    for(int b=0;b<8;b++){
      bool bit=(e>>b)&1;
      uint64_t set=__builtin_amdgcn_ballot_w64(bit);
      peers&=bit?set:~set;
    }
    uint64_t prior=(uint64_t(1)<<lane)-1;
    int idx=__builtin_popcountll(peers&prior);
    bool lead=keep&&idx==0;
    uint64_t starts=__builtin_amdgcn_ballot_w64(lead);
    int n=lead?__builtin_popcountll(peers):0;
    unsigned end=rout::scan64(n,lane);
    uint32_t own=end-n;
    int start=__builtin_amdgcn_ds_bpermute(4*__builtin_ctzll(peers|(!keep)),own);
    int count=__builtin_popcountll(starts);
    uint64_t shared=__builtin_amdgcn_ballot_w64(live&&!dense&&!k);
    int total=__builtin_amdgcn_ds_bpermute(63*4,end);
    if(lane==0){
      int all=count+int(shared!=0);
      dst->slot_count=all;

      if(shared){
        uint32_t v=256|(__builtin_popcountll(shared)<<9)|(total<<14);
        dst->slot[count]=v;

      }
    }
    if(lead){
      int loc=__builtin_popcountll(prior&starts);
      uint32_t v=e|(n<<9)|(own<<14);
      dst->slot[loc]=v;

    }
    if(keep){
      dst->pick[start+idx]=9*r+k;

    }
    if(live&&!dense&&!k){
      int off=total+__builtin_popcountll(prior&shared);
      dst->pick[off]=9*r+8;

    }
  }
  __syncthreads();
}

DEV void group(int N,const Row2* row,const uint32_t* ids,rout::LocalSlots* dst,
               bool dense,Slots* publish,GateScratch& scratch){
  constexpr bool Small=true,Joint=true;
  const int tid=threadIdx.x, z=Joint?0:blockIdx.x, local=tid/8, t=z*64+local, k=tid%8;
  const bool live=t<N && glb(row)[t].pos>=0;
  const bool selected=live && (!dense || k<6);
  int e=selected ? (dense?k:glb(ids)[t*8+k]):0;
  auto& mask=scratch.mask;
  mask[tid/2][tid%2]=0;
  // Wave 0 supplies the shared expert; on dense layers no such picks.
  if(tid<64){
    int r=z*64+tid;
    uint64_t shared=__builtin_amdgcn_ballot_w64(!dense && r<N && glb(row)[r].pos>=0);
    if(tid<2)mask[256][tid]=uint32_t(shared>>(tid*32));
  }
  __syncthreads();
  unsigned bit=1u<<(local%32);
  if(selected)atomicOr(&mask[e][local/32],bit);
  __syncthreads();
  int n=tid<=256?__builtin_popcount(mask[tid][0])+__builtin_popcount(mask[tid][1]):0;
  int p=(local>=32?__builtin_popcount(mask[e][0]):0)+__builtin_popcount(mask[e][local/32]&(bit-1));
  if constexpr(Small){
    auto& total=scratch.total;auto& start=scratch.start;auto& first=scratch.first;
    rout::prefix(n,tid,total,dst,start,first);
    __syncthreads();
    if(tid<=256)for(int i=0;i<n;i+=16)
      dst->slot[first[tid]+i/16]=tid | (min(16,n-i)<<9) | ((start[tid]+i)<<14);
    if(selected)dst->pick[start[e]+p]=t*9+k;
    if(!k && live && !dense){
      int a=(local>=32?__builtin_popcount(mask[256][0]):0)+__builtin_popcount(mask[256][local/32]&(bit-1));
      dst->pick[start[256]+a]=t*9+8;
    }
    __syncthreads();
  }
}
DEV void gate(GateScratch& scratch,rout::LocalSlots& local,pair_t* tagged,unsigned epoch,const MlpW* wp, const uint8_t* x8, const uint8_t* x8s, const Slots* U, uint8_t (*mid)[256], uint8_t (*midc)[8],int N=0,const Row2* row=nullptr,const uint32_t* ids=nullptr,Slots* publish=nullptr) {
  constexpr bool Joint=true; auto& L=scratch.lds; Ctx c{}; c.cta = blockIdx.x; c.tid = threadIdx.x; c.lane = c.tid & 63; c.wave = __builtin_amdgcn_readfirstlane(c.tid >> 6); const MlpW w = *wp;

  if(N==8)group8(row,ids,&local,w.dense,nullptr);else group(N,row,ids,&local,w.dense,publish,scratch);
  const int all=Joint ? local.slot_count : glb(U)->slot_count;
  const int i0=all<=24 ? c.cta/8 : c.cta%32;
  const int g=all<=24 ? c.cta%8 : c.cta/32;
  const int rounds=max(1,(all+31)/32);
  const int per=(all+rounds-1)/rounds;
  if(i0>=per)return;
  auto slot=[&](int k){return local.slot[k*per+i0];};
  auto pick=[&](int sv,int p){return local.pick[(sv>>14)+p];};
  const int nset = all, r = c.lane & 15, j = c.lane >> 4, q = c.wave >> 1, h = c.wave & 1; if (i0 >= nset) return;
  auto wbase = [&](int k) { return glb((const v4i*)(w.ug_w + size_t(slot(k) & 511) * UGW_B + size_t(g) * 4 * 98304)) + q * 6144 + h * 768 + c.lane; };
  auto fetch = [&](UrW& P, GLB const v4i* b, int s0) {
#pragma unroll
    for (int k = 0; k < Load; k++)
#pragma unroll
      for (int m = 0; m < 4; m++) { P.lo[k][m] = __builtin_nontemporal_load(b+m * 1536 + (s0 + k) * 128); P.hi[k][m] = __builtin_nontemporal_load(b+m * 1536 + (s0 + k) * 128 + 64); } };
  UrW P; auto* b = wbase(0); fetch(P, b, 0);
  for (int k = 0; k * per + i0 < nset; k++) {
    const bool more = (k + 1) * per + i0 < nset; const int sv = __builtin_amdgcn_readfirstlane(int(slot(k))), n = sv >> 9 & 31, e = sv & 511;
    const int t = pick(sv,r < n ? r : 0) / 9; v4i bl[6], bh[6]; uint64_t sc[4], xs = 0; v4f acc[4]; uint32_t v[6];
    { auto* sb = glb((const uint64_t*)(w.ug_s + size_t(e) * UGS_B + size_t(g) * 4 * 4096)) + q * 512 + h * 64 + c.lane;
#pragma unroll
      for (int m = 0; m < 4; m++) { sc[m] = sb[m * 128]; acc[m] = v4f{0, 0, 0, 0}; } }
    { auto* xp = glb((const v4i*)(x8 + size_t(t) * HID + (2 * q + h) * 768)) + j; auto* z = glb((const uint32_t*)(x8s + size_t(t) * (HID / 32) + (2 * q + h) * 24));
#pragma unroll
      for (int i = 0; i < 6; i++) { bl[i] = xp[i * 8]; bh[i] = xp[i * 8 + 4]; v[i] = z[i]; } }
#pragma unroll
    for (int i = 0; i < 6; i++) xs |= uint64_t(v[i] >> (8 * j) & 255) << (8 * i);
    auto* nb = more ? wbase(k + 1) : b;
#pragma unroll
    for (int s0 = 0; s0 < 6; s0 += Load) { UrW Q;
      if (s0 + Load < 6) fetch(Q, b, s0 + Load); else if (more) fetch(Q, nb, 0);
#pragma unroll
      for (int d = 0; d < Load; d++)
#pragma unroll
        for (int m = 0; m < 4; m++) acc[m] = mfma_mx(P.lo[d][m], P.hi[d][m], bl[s0 + d], bh[s0 + d], acc[m], uint32_t(sc[m] >> (8 * (s0 + d))) & 255, uint32_t(xs >> (8 * (s0 + d))) & 255);
      if (s0 + Load < 6 || more) P = Q; }
    b = nb;
#pragma unroll
    for(int m=0;m<4;m++) *(v4f*)L.red[c.wave][m][c.lane]=acc[m];
    lbar();
    // Eight neighboring lanes own one 32-value quantization group.
    // The active mask always includes every lane of a participating group.
    if(c.tid<8*n){
      const int p=c.tid>>3,wd=c.tid&7,tl=wd>>2,ln=(wd&3)*16+p,to=pick(sv,p);
      auto sum4=[&](int m){auto X=[&](int i){return *(v4f*)L.red[i][m][ln];};
        return ((X(0)+X(1))+(X(2)+X(3))) + ((X(4)+X(5))+(X(6)+X(7)));};
      v4f g4=sum4(tl), u4=sum4(tl+2);
      float f[4],am=0;
#pragma unroll
      for(int i=0;i<4;i++){f[i]=swiglu(g4[i],u4[i]);am=fmaxf(am,fabsf(f[i]));}
#pragma unroll
      for(int x=1;x<8;x*=2)am=fmaxf(am,u2f(__builtin_amdgcn_ds_bpermute((c.lane^x)*4,f2u(am))));
      uint32_t code=mx_code(am);float rc=mx_inv(code);
      put_dev(tagged+to*72+g*8+wd,fp8x4(clamp8(f[0]*rc),clamp8(f[1]*rc),clamp8(f[2]*rc),clamp8(f[3]*rc)),epoch);
      if(wd==0) put_dev(tagged+to*72+64+g,code,epoch);
    }
    lbar(); }
}
struct WideShared {
  uint64_t codes[16*9];
  alignas(16) uint32_t values[16*9][64];
  uint32_t slot[129], pick[144];
  int count, valid[16];
  float weight[128];
  v4f part[16 * 9 * 8];
};

DEV Tile fetch_wide(const MlpW& w, const uint8_t* mid, const uint8_t* mids,
               const WideShared& sm, int index, int tile, int lane) {
  const int r=lane&15, j=lane>>4;
  const uint32_t u=sm.slot[index];
  const int n=(u>>9)&31, offset=u>>14;
  const size_t expert=u&511;
  const int p=sm.pick[offset+(r<n?r:0)], k=p%9;
  auto* a=glb((const v4i*)(w.dn_w+expert*DNW_B));
  auto* s=glb((const uint64_t*)(w.dn_s+expert*DNS_B+tile*256));
  auto* x=(const v4i*)sm.values[p];
  Tile d;
  d.pick=r<n?p:-1;
  d.weight=w.dense||k==8?1.0f:sm.weight[(p/9)*8+k];
  d.sa=s[r]>>(8*j);
  d.sh=s[16+r]>>(8*j);
  d.sx=sm.codes[p]>>(8*j);
#pragma unroll
  for(int m=0;m<4;m++){
    d.a[m]=__builtin_nontemporal_load(a+tile*512+lane+m*64);
    d.h[m]=__builtin_nontemporal_load(a+tile*512+lane+256+m*64);
    d.x[m]=x[4*m+j];
  }
  return d;
}

struct Scale { float st[16]; float fx[32]; };
DEV void project(const Tile& d, WideShared& sm, int j, const Scale& scale) {
  v4f a={}, h={};
#pragma unroll
  for(int i=0;i<2;i++){
    uint32_t sa=(d.sa>>(32*i))&255, sh=(d.sh>>(32*i))&255, sx=(d.sx>>(32*i))&255;
    a=mfma_mx(d.a[i*2],d.a[i*2+1],d.x[i*2],d.x[i*2+1],a,sa,sx);
    h=mfma_mx(d.h[i*2],d.h[i*2+1],d.x[i*2],d.x[i*2+1],h,sh,sx);
  }
  if(d.pick>=0){
    float g=d.weight*scale.st[d.pick/9]; sm.part[d.pick*8+j]=a*g;
    sm.part[d.pick*8+4+j]=h*g;
  }
}

struct DownScratch{WideShared buf;Scale scale;};
static_assert(sizeof(DownScratch)<=65536);
template<int Unroll>
DEV void down(const State& d,bool send,DownScratch& scratch,pair_t* tagged,unsigned epoch,int N, int S, int rank, const Row2* row,
        const uint8_t* mid, const uint8_t* mids, const float* gamma,
        const MlpW* weights, const rout::LocalSlots* slots, const Wire2& wire, const Bounds* z) {
  auto& sm=scratch.buf;auto& scale=scratch.scale;
  const int t=threadIdx.x, tile=blockIdx.x;
  const MlpW w=*weights;
  // At most 257 nonempty experts plus one extra set per 16 rows.
  if(t==0) sm.count=slots->slot_count;
  if(t<129) sm.slot[t]=slots->slot[t];
  if(t<N) sm.valid[t]=glb(row)[t].pos>=0;
  if(!w.dense && t<N*8) sm.weight[t]=glb(gamma)[t];
  for(int p=t;p<N*9;p+=512) sm.pick[p]=slots->pick[p];
  if(t<32)scale.fx[t]=z->fx[tile*32+t];
  // Tagged local activation words. Padded picks have no producer.
  for(int token=t/64;token<N;token+=8)if(glb(row)[token].pos>=0){
    auto load=[&](auto n){
      constexpr int cnt=decltype(n)::value;
      uint32_t words[cnt];
      poll<cnt>(words,epoch,true,[&](int k){return tagged+72*(token*9+k)+(t%64);});
#pragma unroll
      for(int k=0;k<cnt;k++)sm.values[token*9+k][t%64]=words[k];
    };
    if(w.dense)load(std::integral_constant<int,6>{});
    else load(std::integral_constant<int,9>{});
  }
  // Eight lanes a token. The first lane also covers the shared expert.
  if(t<N*8){
    const int r=t/8;
    int ex=-1000;
#pragma unroll
    for(int it=0;it<2;it++) {
      int k=(t%8)+8*it;
      if(glb(row)[r].pos>=0 && k<(w.dense?6:9)) {
        uint32_t tmp[8];
        poll<8>(tmp,epoch,true,[&](int i){return tagged+72*(9*r+k)+64+i;});
        uint64_t codes=0;
#pragma unroll
        for(int i=0;i<8;i++)codes|=uint64_t(tmp[i])<<(8*i);
        sm.codes[9*r+k]=codes;
        float gm=w.dense||k==8?1.0f:glb(gamma)[r*8+k];
        int power; (void)frexpf(gm,&power);
#pragma unroll
        for(int j=0;j<8;j++)ex=max(ex,int((codes>>(8*j))&255)-127+power);
      }
    }
#pragma unroll
    for(int k=4;k;k/=2)ex=max(ex,__shfl_xor(ex,k,8));
    if(!(t%8))scale.st[r]=glb(row)[r].pos>=0?ldexpf(1.0f,-ex):1.0f;
  }
  __syncthreads();
  const int n=__builtin_amdgcn_readfirstlane(sm.count);
  for(int i=t/64;i<n;i+=Unroll*8) {
    Tile d[Unroll];
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) d[u]=fetch_wide(w,mid,mids,sm,i+u*8,tile,t%64);
#pragma unroll
    for(int u=0;u<Unroll;u++)
      if(i+u*8<n) project(d[u],sm,(t%64)/16,scale);
  }
  __syncthreads();
  if(t<8*N){
    const int token=t/8, j=t%8;
    v4f y={};
    if(sm.valid[token]){
#pragma unroll
      for(int v=0;v<4;v++){
        int sum=0;
        float fx=scale.fx[j*4+v];
#pragma unroll
        for(int k=0;k<9;k++)if(k<6||!w.dense)
          sum+=int(rintf(sm.part[(token*9+k)*8+j][v]*fx));
        y[v]=float(sum)*((1.0f/scale.st[token])/fx);
      }
    }
    const int dst=token/S;
    if(send){
      auto* msg=d.tagged_back[dst]+((rank*S+token-dst*S)*HID+tile*32+j*4)/2;
      put_sys(msg,bf_pair(y[0],y[1]),epoch);
      put_sys(msg+1,bf_pair(y[2],y[3]),epoch);
      return;
    }
    auto* out=glb((uint32_t*)wire.peer[dst].back)+
              ((rank*S+token-dst*S)*HID+tile*32+j*4)/2;
    out[0]=bf_pair(y[0],y[1]);
    out[1]=bf_pair(y[2],y[3]);
  }
}



} // expert_detail
DEV void experts(const State& d,const Layer& l,uint32_t* sm,bool send) {
  // send iff there is another slot with the same partition in this call.
  // Each remaining word carries both payload and epoch. The consumer
  // must finish before any later producer can reuse the mailbox.
  const uint32_t epoch=mega::epoch(d,l);
  using namespace expert_detail;
  const auto& c=d.c;
  const auto& b=d.b;
  static_assert(sizeof(DownScratch)<=61440&&sizeof(GateScratch)<=61440&&sizeof(rout::LocalSlots)<=4096);
  auto* loc=reinterpret_cast<rout::LocalSlots*>(sm+15360);
  pair_t* tags=d.tagmid;

  gate(*reinterpret_cast<GateScratch*>(sm),*loc,tags,epoch,l.dw,b.a8,b.a8s,nullptr,
       reinterpret_cast<uint8_t (*)[256]>(b.mid),
       reinterpret_cast<uint8_t (*)[8]>(b.mids),c.N,c.row,b.ids,d.slots);
  __syncthreads();
  if(blockIdx.x<192) {
    down<2>(d,send,*reinterpret_cast<DownScratch*>(sm),tags,epoch,c.N,c.S,c.rank,c.row,
            b.mid,b.mids,b.gam,l.dw,loc,d.wire,l.z);
  }
  __syncthreads();
}
} // mega
