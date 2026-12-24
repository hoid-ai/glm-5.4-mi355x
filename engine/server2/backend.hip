// Synchronous ABI over the eight-rank engine2 driver. No per-step
// thread creation or GPU allocation. The server controls speculative decoding.
#include "api.h"
#include "chain.h"
#include "driver.h"
#include "chooser.h"
#ifdef __HIP__
#include "mega/engine.h"
#else
#include "mega_mock.h"
#endif
#if E2_UPLOAD
#include "xfer_upload.h"
#endif
#include "output_head.h"
#if defined(__HIP__)
#include "tail_eh.h"
#endif
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#ifdef __HIP__
#pragma push_macro("MAX_ROWS")
#undef MAX_ROWS
#define MAX_ROWS 8
#include "four/bridge.h"
#pragma push_macro("USERS")
#undef USERS
#define USERS 2
#include "two/bridge.h"
#pragma pop_macro("USERS")
#pragma pop_macro("MAX_ROWS")
#endif

namespace serve2 {
constexpr int MAX_HEAD=128, TOKEN_IDS=154856; // LM head has VOCAB=154880 rows.
static_assert(sizeof(Row2)==16 && RANKS==8);
static void require(bool ok,const char* message) {
  if(!ok) throw std::invalid_argument(message);
}
// One fixed thread per GPU. An error before cross-device launches can return
// normally. During peer waits a dying rank can strand every other rank, so
// terminate the serving process if a launch or completion fails in that phase.
class Team {
  std::thread workers[RANKS];
  std::mutex lock;
  std::condition_variable start, done;
  uint64_t epoch=0;
  int pending=0;
  bool quit=false;
  std::function<void(int)> task;
  std::string error;
  void loop(int rank) {
    uint64_t seen=0;
    for(;;){
      std::unique_lock<std::mutex> l(lock);
      start.wait(l,[&]{return epoch!=seen || quit;});
      if(quit)return;
      seen=epoch;
      l.unlock();
      try {task(rank);}
      catch(const std::exception& e){
        std::lock_guard<std::mutex> guard(lock);
        if(error.empty())error="rank "+std::to_string(rank)+": "+e.what();
      }
      l.lock();
      if(--pending==0)done.notify_one();
    }
  }
  void stop(){
    {std::lock_guard<std::mutex> guard(lock);quit=true;}
    start.notify_all();
    for(auto& t:workers)if(t.joinable())t.join();
  }
public:
  Team(){
    try{for(int r=0;r<RANKS;r++)workers[r]=std::thread([this,r]{loop(r);});}
    catch(...){stop();throw;}
  }
  ~Team(){stop();}
  template<class F> void run(F fn){
    std::unique_lock<std::mutex> l(lock);
    task=fn;
    error.clear();
    pending=RANKS;
    ++epoch;
    start.notify_all();
    done.wait(l,[&]{return pending==0;});
    task=nullptr;
    if(!error.empty())throw std::runtime_error(error);
  }
};
struct Rank {
  Model2 model;
  Gpu2 gpu;
  mega::Plan plan{};
  E2Packed packed;
  MlpW* device=nullptr;
  int* heads=nullptr;
  uint32_t* chained=nullptr;
#if E2_UPLOAD
  xfer::Uploader upload;
#endif
  const int* active_heads=nullptr;
  tail::Tail tail;
  std::array<uint32_t,MAX_HEAD> out{};
  uint32_t* host=nullptr;
};
struct Engine {
  Chooser chooser;
#ifdef __HIP__
  bool use_pair=false;
  two::Single pair_step{};
  std::array<int,16> pair_gain{};
  bool use_four=false;
  four::Single four_step{};
  std::array<int,20> four_gain{};
#endif
  Team team;
  Rank ranks[RANKS];
  tail::Ports ports{};
  int capacity=0,maxN=0,context=0;
  uint32_t tag=0;
  std::vector<Row2> prev;
  int sample_heads=0;
  bool previous_draft=false;
  std::vector<int32_t> visible;
  bool ready=false,head_handoff=false;
  void init(const char* path,int kvlen,int n,int limit,int threads){
    require(path && *path && kvlen>=limit && limit>=1 && limit<=262144,
            "invalid checkpoint, KV pool or position limit");
    require(n>=128 && n<=E2_MAXN && n%128==0 && threads>0 && threads<=128,
            "bad max rows or CPU threads");
    chooser.init();
    int count=0;E2CK(hipGetDeviceCount(&count));require(count==8,"expected eight visible GPUs");
    // Sample once before launching the rank workers. Every physical
    // rank must select the same handoff protocol for the whole run.
    const char* value=std::getenv("E2_FUSED_HANDOFF");
    const bool fused=value && std::string(value)=="1";
    const char* tail_value=std::getenv("E2_HEAD_HANDOFF");
    head_handoff=fused && tail_value && std::string(tail_value)=="1";
    capacity=kvlen;maxN=n;context=limit;
    glm::Ckpt ck(path);
    team.run([&](int r){
      E2CK(hipSetDevice(r));
      for(int j=0;j<RANKS;j++)if(r!=j) {
        int ok=0;
        E2CK(hipDeviceCanAccessPeer(&ok,r,j));require(ok,"missing peer access");
        auto rc=hipDeviceEnablePeerAccess(j,0);
        if(rc==hipErrorPeerAccessAlreadyEnabled)(void)hipGetLastError();
        else E2CK(rc);
      }
    });
    team.run([&](int r){
      auto& a=ranks[r];
      hipStream_t st;
      E2CK(hipStreamCreateWithFlags(&st,hipStreamNonBlocking));
      e2_load(a.model,ck,STORED,r,r+1,limit,std::max(1,threads/RANKS),true);
      a.packed.prepare_inplace(a.model,STORED+1,st,true);
      std::array<MlpW,STORED+1> mlp;
      for(int l=0;l<=STORED;l++)mlp[l]=a.model.layer[l].m[r];
      a.device=e2_up(mlp.data(),mlp.size());
      a.heads=e2_dev<int>(MAX_HEAD);
      a.chained=e2_dev<uint32_t>(MAX_HEAD);
      E2CK(hipHostMalloc((void**)&a.host,MAX_HEAD*sizeof(uint32_t),hipHostMallocCoherent));
#if E2_UPLOAD
      if(std::getenv("E2_PACK_UPLOAD") && std::string(std::getenv("E2_PACK_UPLOAD"))=="1")a.upload.init();
#endif
      a.gpu.fast=E2_FAST;
      a.gpu.fused_handoff=fused;
      a.gpu.packed=&a.packed;
      a.gpu.init(&a.model,r,st,n,SLOTS+1,E2_GROUPS,kvlen);
      tail::init(a.tail,n/RANKS,MAX_HEAD);
      E2CK(hipDeviceSynchronize());
    });
    for(int r=0;r<RANKS;r++){
      ports.peer[r]=ranks[r].tail;
      for(int d=0;d<RANKS;d++)ranks[r].gpu.peer[d]=&ranks[d].gpu;
    }
#if E2_UPLOAD
    std::fprintf(stderr,"Engine2 packed upload %s\n",ranks[0].upload.device?"enabled":"disabled");
#endif
    std::fprintf(stderr,"Engine2 fused handoff %s\n",fused?"enabled":"disabled");
    team.run([&](int r){
      auto& a=ranks[r];
      a.plan.init(a.gpu,a.device);
      E2CK(hipDeviceSynchronize());
    });
    for(auto& a:ranks)for(int r=0;r<RANKS;r++)a.plan.link(r,ranks[r].plan);
#ifdef __HIP__
    const char* f=std::getenv("E2_FOUR");
    use_four=f && std::string(f)=="1";
    if(use_four){
      Chooser::read(four_gain,std::getenv("E2_FOUR_GAIN_BP"));
      four_step.prepare(*this);
    }
    const char* pair=std::getenv("E2_PAIR");
    use_pair=pair && std::string(pair)=="1";
    if(use_pair){
      Chooser::read(pair_gain,std::getenv("E2_PAIR_GAIN_BP"));
      pair_step.prepare(*this);
    }
#endif
    ready=true;
  }
  void copy(int src,int dst,int n){
    sample_heads=0;
    require(src>=0 && dst>=0 && n>=0 && size_t(src)+n<=capacity &&
            size_t(dst)+n<=capacity && (src==dst || std::abs(src-dst)>=n),
            "invalid or overlapping prefix");
    if(src==dst || !n)return;
    team.run([&](int r){
      Gpu2& g=ranks[r].gpu;
      auto move=[&](__bf16* p,int width,int banks){
        const size_t pitch=size_t(capacity)*width*sizeof(__bf16);
        E2CK(hipMemcpy2DAsync(p+size_t(dst)*width,pitch,p+size_t(src)*width,pitch,
                              size_t(n)*width*sizeof(__bf16),banks,hipMemcpyDeviceToDevice,g.st));
      };
      move(g.kv,KV_DIM,SLOTS+1);
      move(g.ixk,IDX_D,E2_GROUPS);
      E2CK(hipStreamSynchronize(g.st));
    });
  }
  void execute(const Row2* rows,int N,const int* heads,int nheads,uint32_t* next,bool draft,int rounds=1,bool decode=false){
    sample_heads=0;
    require(rows && N>=8 && N<=maxN && (N<=64?N%8==0:N%128==0),"bad physical row count");
    require(nheads>=0 && nheads<=MAX_HEAD && (!nheads || (heads && next)),"bad head request");
    require(!draft || prev.size()==size_t(N),"draft row ownership changed");
    std::vector<Row2> v(rows,rows+N);
    std::unordered_set<int> seen;
    for(int i=0;i<N;i++){
      auto x=v[i];
      if(x.pos==-1)continue;
      require(x.pos>=0 && x.pos<context && x.base>=0 && size_t(x.base)+x.pos<capacity &&
              x.token<TOKEN_IDS && (!draft || x.next<TOKEN_IDS),"bad token or cache address");
      require(seen.insert(x.base+x.pos).second,"duplicate KV destination");
      if(draft){
        const auto& last=prev[i];
        require(last.pos>=0 && last.base==x.base && last.pos+int(previous_draft)==x.pos,
                "draft input does not match preceding hidden row");
      }
    }
    require(!seen.empty(),"empty call");
    for(int j=0;j<nheads;j++)require(heads[j]>=0 && heads[j]<N && v[heads[j]].pos>=0,
                                     "bad index for head");
    int hmax=-1;
    if(rounds!=1){
      require(draft && !previous_draft && rounds>=2 && rounds<=7 && N<=64 &&
              nheads>0 && nheads<=16,"bad draft chain");
      for(int j=0;j<nheads;j++){
        const Row2& row=v[heads[j]];
        require(row.pos+rounds<=context && size_t(row.base)+row.pos+rounds<=capacity,
                "draft chain out of bounds");
        hmax=std::max(hmax,row.pos);
        for(int k=1;k<rounds;k++)
          require(seen.insert(row.base+row.pos+k).second,"duplicate draft chain destination");
      }
    }
    bool single=false;
    if(decode){
      require(!draft && rounds==1 && nheads==int(seen.size()),"decode requires all live heads");
      int max_pos=-1;
      for(const auto& x:v)max_pos=std::max(max_pos,int(x.pos));
      const bool ok=mega::supports(N,max_pos);
      single=chooser.select(nheads,N,ok,max_pos)==Chooser::Mega;
    }
    require(tag<=UINT32_MAX-rounds,"call tag exhausted");
    ++tag;
    // The first draft scores rows once. Subsequent rounds use its retained
    // sparse list and visible length, while advancing the RoPE position.
    const bool reuse=draft && previous_draft;
    if(draft){
      if(!reuse)visible.resize(N);
      for(int i=0;i<N;i++)if(!reuse || v[i].pos<0)visible[i]=v[i].pos;
    }
    // Materialize descriptors for ALL ranks before any peer starts polling.
    // A complete synchronous call owns the pinned sources until stream sync.
#if E2_UPLOAD
    const bool defer=N<=64 && ranks[0].upload.pinned;
    if(defer){
      for(auto& a:ranks)
        a.active_heads=a.upload.prepare(a.gpu,v,tag,reuse?visible.data():nullptr,heads,nheads,a.heads,true);
    }else
#endif
    // Complete all potentially blocking copies before any peer polling starts.
    team.run([&](int r){
      auto& a=ranks[r];
#if E2_UPLOAD
      a.active_heads=a.upload.prepare(a.gpu,v,tag,reuse?visible.data():nullptr,heads,nheads,a.heads);
#else
      a.gpu.set_call(v,tag,reuse?visible.data():nullptr);
      if(nheads)E2CK(hipMemcpy(a.heads,heads,size_t(nheads)*sizeof(int),hipMemcpyHostToDevice));
      a.active_heads=a.heads;
#endif
    });
    const bool direct=std::getenv("E2_DIRECT_TOKENS") && *std::getenv("E2_DIRECT_TOKENS")=='1';
    team.run([&](int r){
      auto& a=ranks[r];
      Gpu2& g=a.gpu;
      try{
#if E2_UPLOAD
        if(defer)a.upload.submit(g.st);
#endif
        for(int k=0;k<rounds;k++){
          if(draft){
#if E2_SHARD_EH && defined(__HIP__)
            // In a single burst each rank still has the previous head gather.
            // The admission checks guarantee distinct rows for repeated steps.
            if(k>0 && head_handoff && nheads>0 && nheads<=8)
              tail::shared_eh::run<16>(g,a.tail,a.active_heads,nheads);
            else
#endif
              tail::draft(g.c,g.b,a.model,a.tail,nullptr,g.st);
            g.slot(SLOTS,a.device+STORED,true);
          }else if(single)a.plan.run(g);
          else for(int s=0;s<SLOTS;s++)g.slot(s,a.device+stored_layer(s));
#if E2_FINAL_SPLIT && defined(__HIP__)
          const bool final_split=head_handoff && nheads>0 && nheads<=16 && g.c.S<=8;
          if(!final_split)
#endif
            tail::finish(g.c,g.b,a.model,g.st,draft);
          if(nheads){
            if(head_handoff && nheads<=16){
              wire::Notify done{wire::flags(g.wire()),r,wire::stamp(g.c.tag,300),g.arrival_count};
#if E2_FINAL_SPLIT && defined(__HIP__)
              if(final_split)tail::final_exchange<256,2>(g.c,g.b,a.model,g.st,draft,ports,a.active_heads,nheads,done);
              else
#endif
                tail::gather(g.c,g.b,ports,a.active_heads,nheads,g.st,done);
              for(auto& ptr:done.f.inbox)ptr+=RANKS; // phase 1
              tail::head(g.c,a.model,ports,nheads,g.st,done);
            }else{
              tail::gather(g.c,g.b,ports,a.active_heads,nheads,g.st);
              g.handoff(300,0);
              tail::head(g.c,a.model,ports,nheads,g.st);
              g.handoff(300,1);
            }
            tail::tokens(g.c,ports,nheads,g.st,direct?a.host+k*nheads:nullptr);
          }
          if(rounds>1)burst_mtp::after(g,a.active_heads,nheads,a.tail.tokens,
                                      a.chained,k,rounds,hmax,tag+k+1);
        }
        E2CK(hipGetLastError());
        E2CK(hipStreamSynchronize(g.st));
      }catch(const std::exception& e){
        std::fprintf(stderr,"engine2 rank %d failed during collective: %s\n",r,e.what());
        std::fflush(stderr);std::_Exit(70);
      }
    });
    tag+=rounds-1;
    nheads*=rounds;
    if(nheads){
      if(!direct)team.run([&](int r){
        auto& a=ranks[r];
        E2CK(hipMemcpy(a.out.data(),rounds>1?a.chained:a.tail.tokens,nheads*sizeof(uint32_t),hipMemcpyDeviceToHost));
      });
      const auto* ref=direct?ranks[0].host:ranks[0].out.data();
      for(int r=1;r<RANKS;r++)require(std::equal(ref,ref+nheads,(direct?ranks[r].host:ranks[r].out.data())),"head disagrees across ranks");
      for(int j=0;j<nheads;j++)require(ref[j]<TOKEN_IDS,"invalid token from head");
      std::copy(ref,ref+nheads,next);
    }
    if(rounds==1)prev.swap(v);else prev.clear();
    previous_draft=draft;
    if(!draft)sample_heads=nheads;
  }
};
static Engine* model=nullptr;
static std::string error;
template<class F> int call(F action) noexcept {
  try{
    require(model && model->ready,"backend not initialized");
    action(*model);
    return 0;
  } catch(const std::exception& e){error=e.what();return 1;}
}
}
#include "sample_device.h"
extern "C" int e2_init(const char* path,int kvlen,int n,int maxpos,int threads) try {
  using namespace serve2;
  require(model==nullptr,"engine already created");
  model=new Engine;
  model->init(path,kvlen,n,maxpos,threads);
  return 0;
}catch(const std::exception& e){serve2::error=e.what();return 1;}
extern "C" int e2_copy(int src,int dst,int n) {
  return serve2::call([&](serve2::Engine& e){e.copy(src,dst,n);});
}
static int verify_two(const Row2* x,int ignore,uint32_t* out,int fixed_code){
  return serve2::call([&](serve2::Engine& e){
    using serve2::require;
    require(x && out && ignore>=0 && ignore<=3,"bad paired call");
    require(!fixed_code || (ignore==3 && fixed_code>=1 && fixed_code<=4),"bad AgentX paired counts");
    out[0]=out[8]=0;
    int p=0;
    for(int u=0;u<2;u++){
      const auto a=x+u*4;
      require(a->pos>=1 && a->base>=0 && int64_t(a->pos)+7<=e.context &&
              int64_t(a->base)+a->pos+7<=e.capacity,"paired tail outside cache");
      for(int j=0;j<4;j++)require(a[j].pos==a->pos+j && a[j].base==a->base &&
                 a[j].token<serve2::TOKEN_IDS && a[j].next==~0u,"bad paired input");
      p=std::max(p,a->pos+3);
    }
    require(x[0].base+x[0].pos+7<=x[4].base || x[4].base+x[4].pos+7<=x[0].base,
            "paired slots overlap");
#ifdef __HIP__
    if(!e.use_pair || p>127996 || e.chooser.mode==serve2::Chooser::Staged)return;
    if(e.chooser.mode==serve2::Chooser::Automatic){
      int gain=e.pair_gain[(p>=2048)+(p>=4096)+(p>=16384)+(p>=65536)];
      if(gain<=-serve2::Chooser::MARGIN ||
         (gain<serve2::Chooser::MARGIN && e.chooser.last!=serve2::Chooser::Mega))return;
    }
    if(!e.pair_step.run(e,x,ignore,out,fixed_code))return;
    e.sample_heads=0;e.prev.clear();e.previous_draft=true;
    e.chooser.last=serve2::Chooser::Mega;
#endif
  });
}
extern "C" int e2_verify_pair(const Row2* x,int ignore,uint32_t* out){
  return verify_two(x,ignore,out,0);
}
extern "C" int e2_verify_fixed_pair(const Row2* x,int code,uint32_t* out){
  return verify_two(x,3,out,code?code:-1);
}
static int verify_one(int n,const Row2* x,int ignore,uint32_t* out,int fixed_count){
  return serve2::call([&](serve2::Engine& e){
    using serve2::require;
    require(x && out && (ignore==0||ignore==1),"bad multi-row call");
    require(n==4||n==6||n==7||n==8,"bad fused width");
    require(!fixed_count || (ignore==1 &&
      ((n==4 && (fixed_count==2||fixed_count==3)) ||
       (n==8 && (fixed_count==3||fixed_count==4)))),"invalid AgentX acceptance");
    int tail=2*n-1;
    out[0]=0;
    require(x[0].pos>=1 && x[0].base>=0 && int64_t(x[0].pos)+tail<=e.context &&
            int64_t(x[0].pos)+x[0].base+tail<=e.capacity,"multi-row tail outside cache");
    for(int j=0;j<n;j++)require(x[j].pos==x[0].pos+j && x[j].base==x[0].base &&
                 x[j].token<serve2::TOKEN_IDS && x[j].next==~0u,"bad multi-row input");
#ifdef __HIP__
    if(!e.use_four || x[0].pos+tail>128000 || e.chooser.mode==serve2::Chooser::Staged)return;
    if(e.chooser.mode==serve2::Chooser::Automatic){
      int p=x[0].pos+n-1;
      int bucket=(p>=2048)+(p>=4096)+(p>=16384)+(p>=65536);
      int gain=e.four_gain[4*bucket+(n==4?0:n-5)];
      if(gain<=-serve2::Chooser::MARGIN ||
         (gain<serve2::Chooser::MARGIN && e.chooser.last!=serve2::Chooser::Mega))return;
    }
    bool ok=n==4 ? e.four_step.run<4>(e,x,ignore!=0,out,fixed_count)
            : n==6 ? e.four_step.run<6>(e,x,ignore!=0,out,fixed_count)
            : n==7 ? e.four_step.run<7>(e,x,ignore!=0,out,fixed_count)
                   : e.four_step.run<8>(e,x,ignore!=0,out,fixed_count);
    if(!ok)return;
    e.sample_heads=0;e.prev.clear();e.previous_draft=true;
    e.chooser.last=serve2::Chooser::Mega;
#endif
  });
}
extern "C" int e2_verify_n(int n,const Row2* x,int ignore,uint32_t* out){
  return verify_one(n,x,ignore,out,0);
}
extern "C" int e2_verify_fixed_n(int n,const Row2* x,int count,uint32_t* out){
  return verify_one(n,x,1,out,count?count:-1);
}
extern "C" int e2_decode(const Row2* x,int n,const int* h,int k,uint32_t* out){
  return serve2::call([&](serve2::Engine& e){e.execute(x,n,h,k,out,false,1,true);});
}
extern "C" int e2_set_path(int mode){
  return serve2::call([&](serve2::Engine& e){e.chooser.force(mode);});
}
extern "C" int e2_last_path(){
  return serve2::model?int(serve2::model->chooser.last):0;
}
extern "C" int e2_step(const Row2* x,int n,const int* h,int k,uint32_t* out){
  return serve2::call([&](serve2::Engine& e){e.execute(x,n,h,k,out,false);});
}
extern "C" int e2_draft(const Row2* x,int n,const int* h,int k,uint32_t* out){
  return serve2::call([&](serve2::Engine& e){e.execute(x,n,h,k,out,true);});
}
extern "C" int e2_chain(const Row2* x,int n,const int* h,int k,uint32_t* out,int rounds){
  return serve2::call([&](serve2::Engine& e){
    if(rounds<2)throw std::runtime_error("chain requires at least two rounds");
    e.execute(x,n,h,k,out,true,rounds);
  });
}
extern "C" const char* e2_error(){return serve2::error.c_str();}
