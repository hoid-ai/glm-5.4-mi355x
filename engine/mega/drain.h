#pragma once
namespace tail {
template<int count,bool packed=false,bool regular=false>
DEV void mega_boundary(Args a,uint32_t* sm,const pair_t* tagged=nullptr,uint32_t mark=0) {
#pragma clang fp contract(off)
  // Let the compiler schedule all loads together on the common path.
  // Fresh inputs, loop gates and the final hidden state use the general path.
  if constexpr(regular){
    static_assert(count==8);
    a.fresh=false; a.gate=nullptr; a.close=false; a.row=nullptr;
  }
  const int t=blockIdx.x, tid=threadIdx.x, wave=tid>>6, lane=tid&63;
  const int at=t*words+tid;
  auto* residual=reinterpret_cast<uint64_t*>(a.res);
  auto* loop=reinterpret_cast<uint64_t*>(a.x0);
  auto* normed=reinterpret_cast<uint64_t*>(a.xbf);
  auto* mx=reinterpret_cast<uint32_t*>(a.x8);
  if(a.pos && a.pos[t]<0) {
    // Every rank sends even padding. A padded row still has to wait for
    // all producers before it can signal reuse of the previous phase.
    if constexpr(count==8) {
      for(int j=0;j<6;j++) {
        uint32_t bad;
        do {
          bad=0;
#pragma unroll
          for(int i=0;i<8;i++) {
            auto* p=tagged+(i*a.stride+t)*3072+tid+j*512;
            auto v=__scoped_atomic_load_n(glb(p),__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
            bad|=uint32_t(v>>32)^mark;
          }
          if(bad)__builtin_amdgcn_s_sleep(4);
        } while(bad);
      }
    }
    for(int w=at;w<(t+1)*words;w+=THREADS) {
      residual[w]=0;
      if(loop) loop[w]=0;
      if(regular||normed) normed[index<packed>(w)]=0;
      if(regular||mx) {mx[w]=0; if(!(w&7)) a.x8s[w>>3]=0;}
    }
    if(!tid && a.beta) a.beta[t]=0;
    return;
  }
  const size_t token=a.row ? a.row[t].token : uint32_t(t);
  const auto* src=reinterpret_cast<const uint64_t*>(a.input)+token*words+tid;
  const float beta=a.close ? a.beta[t] : 0;
  float* red=reinterpret_cast<float*>(sm);
  float val[3][4], ss=0;
  #pragma unroll
  for(int k=0;k<3;k++) {
    uint64_t data[count];
    #pragma unroll
    for(int r=0;r<count;r++) {
      if constexpr(count==1)data[r]=src[k*THREADS];
    }
    if constexpr(count==8){
      const int row=t*words+tid+k*THREADS;
      pair_t msg[16];
      for(;;){
        uint32_t bad=0;
        #pragma unroll
        for(int i=0;i<16;i++){
          auto* ptr=tagged+2*(row+(i/2)*a.stride*words)+(i%2);
          msg[i]=__scoped_atomic_load_n(glb(ptr),__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
        }
        #pragma unroll
        for(int i=0;i<16;i++)bad|=uint32_t(msg[i]>>32)^mark;
        if(!bad)break;
        __builtin_amdgcn_s_sleep(4);
      }
      #pragma unroll
      for(int r=0;r<8;r++)data[r]=uint32_t(msg[2*r])|(msg[2*r+1]<<32);
    }
    const int w=at+k*THREADS;
    float prev[4], start[4];
    if(!a.fresh) unpack(residual[w],prev);
    if(a.close) unpack(loop[w],start);
    unpack(data[0],val[k]);
    #pragma unroll
    for(int r=1;r<count;r++) {
      float add[4]; unpack(data[r],add);
      for(int j=0;j<4;j++) val[k][j]+=add[j];
    }
    for(int j=0;j<4;j++) {
      float v=bf_round(val[k][j]);
      if(!a.fresh) v=bf_round(v+prev[j]);
      if(a.close) v=bf_round(start[j]+bf_round(beta*bf_round(v-start[j])));
      val[k][j]=v;
      ss+=v*v;
    }
    residual[w]=pack(val[k]);
    if(a.gate) loop[w]=pack(val[k]);
  }
  ss=wave_red(ss,64,OpAdd());
  if(!lane) red[wave]=ss;
  bar();
  float mean=0;
  for(int i=0;i<WAVES;i++) mean+=red[i];
  mean/=float(HID);
  if(a.gate) {
    bar(); // red[] now reused for the gate dot product
    const float gain=1.f/sqrtf(mean+1.1920928955078125e-7f);
    float d=0;
    for(int k=0;k<3;k++) for(int j=0;j<4;j++)
      d+=bf_round(val[k][j]*gain)*float(a.gate[(tid+k*THREADS)*4+j]);
    d=wave_red(d,64,OpAdd());
    if(!lane) red[wave]=d;
    bar();
    if(!tid) {
      d=0;
      for(int i=0;i<WAVES;i++) d+=red[i];
      const float lg=bf_round(bf_round(d)+a.bias);
      a.beta[t]=bf_round(1.f/(1.f+expf(-lg)));
    }
  }
  const float inv=1.f/sqrtf(mean+1.e-5f);
  #pragma unroll
  for(int k=0;k<3;k++) {
    const int w=at+k*THREADS;
    float x[4], am=0;
    for(int j=0;j<4;j++) {
      x[j]=bf_round(val[k][j]*inv*a.nw[(tid+k*THREADS)*4+j]);
      am=fmaxf(am,fabsf(x[j]));
    }
    if(regular||normed) normed[index<packed>(w)]=pack(x);
    if(regular||mx) {
      const auto code=mx_code(wave_red(am,8,OpMax()));
      const float s=mx_inv(code);
      mx[w]=fp8x4(clamp8(x[0]*s),clamp8(x[1]*s),clamp8(x[2]*s),clamp8(x[3]*s));
      if(!(w&7)) a.x8s[w>>3]=uint8_t(code);
    }
  }
}
}
namespace rout {
template<bool Fanout=true,class Done=NoNotify,bool Merge=false> DEV
void mega_pick(uint32_t* sm,int S, const float* lg, const float* bias, const int32_t* pos, Fan dst, Done done={},float* merged=nullptr) {
  const int tid=threadIdx.x, lane=tid%64, h=tid/256, e=tid%256, t=blockIdx.x*2+h;
  auto ck=(uint32_t (*)[32])sm,ce=(uint32_t (*)[32])(sm+64); auto cs=(float (*)[32])(sm+128);
  float score=0;
  if constexpr(Merge){
    if(t<S){
      const int i=t*256+e;
      score=glb(lg)[i]+glb(lg)[i+S*256];
      glb(merged)[i]=score;
    }
  }
  const bool live=t<S && glb(pos)[t]>=0;
  if(live){
    if constexpr(!Merge)score=glb(lg)[t*256+e];
    float p=1.f/(1.f+__expf(-score));
    const uint32_t key=order_key(p+glb(bias)[e]);
    const uint64_t m=ranked8<64>(key);
    if(m>>lane&1){
      int a=e/64*8+mask_index(m);
      ck[h][a]=key;ce[h][a]=e;cs[h][a]=p;
    }
  }
  bar();
  if(e<64 && t<S){
    uint32_t id=0; float wt=0;
    if(live){
      int i=lane&31;
      uint64_t m=ranked8<32>(ck[h][i]);
      bool on=(m>>lane)&1;
      float v=on ? cs[h][i]:0.f;
      float g=v/wave_red(v,64,OpAdd())*2.5f;
      if(on){id=ce[h][i];wt=g;}
      if(on){
        const int offset=t*8+mask_index(m);
#pragma unroll
        for(int d=0;d<(Fanout?RANKS:1);d++){glb(dst.ids[d])[offset]=id;glb(dst.gam[d])[offset]=wt;}
      }
    } else if(lane<8){
#pragma unroll
      for(int d=0;d<(Fanout?RANKS:1);d++){glb(dst.ids[d])[t*8+lane]=0;glb(dst.gam[d])[t*8+lane]=0;}
    }
  }
  done();
}
}
