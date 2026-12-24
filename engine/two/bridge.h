#pragma once
#include "four.h"
#include "args.h"
namespace two {
__global__ void prep(__bf16* out,const __bf16* embed,const float* inv,const float* w,int rank){
#pragma clang fp contract(off)
 int i=blockIdx.x*256+threadIdx.x,v=i/EH_K,k=i%EH_K+rank*EH_K;
 if(v<VOCAB)out[i]=__bf16(float(embed[v*HID+k])*inv[v]*w[k]);
}
struct Single {
 static constexpr int ring=8;
 EngineArgs args[8]{};
 HostOut* host=nullptr;ArgBox* ab[8]{};PeerBox* pb[8]{};uint32_t* ids[8]{};
 template<class Engine> void prepare(Engine& engine){
   if(argument_size()!=sizeof(EngineArgs))throw std::runtime_error("inconsistent argument size");
   E2CK(hipSetDevice(0));E2CK(hipHostMalloc((void**)&host,ring*sizeof(HostOut),hipHostMallocCoherent));memset(host,0,ring*sizeof(HostOut));
   engine.team.run([&](int r){
     auto& g=engine.ranks[r].gpu;auto& m=*g.m;
     auto a=init(g,STORED+1,GROUPS);
     pb[r]=e2_dev<PeerBox>(1,true);ab[r]=e2_dev<ArgBox>(1,true);ids[r]=e2_dev<uint32_t>(1,true);
     auto& z=args[r];
     z.rank=r;z.layer=a.weights;z.mlp=a.mlp_w;z.attn=a.attn;z.seam=a.seam;z.ms=a.ms;z.hs=a.hs;
     LayerW L{};L.n_in=m.n_final;z.norm_final=e2_up(&L,1);L.n_in=m.n_mtp;z.norm_mtp=e2_up(&L,1);
     auto& e=z.head;e.box=e2_dev<HeadBox>(1);z.seam.next=e.box->next;e.head=m.head_shard[r];e.eh=m.eh_packed+size_t(r)*HID*EH_K;e.hnorm=m.hnorm;
     e.abort=r?nullptr:ids[r];e.abort_id=0;e.host=r?nullptr:host;e.ring=ring;e.eos[0]=154820;e.eos[1]=154827;e.eos[2]=154829;
     if(r<4){
       auto p=e2_dev<__bf16>(VOCAB*EH_K);
       prep<<<VOCAB*EH_K/256,256,0,g.st>>>(p,m.embed,m.einv,m.enorm,r);e.enormed=p;
     }
     E2CK(hipDeviceSynchronize());
     {
     hipFuncAttributes zt{};E2CK(hipFuncGetAttributes(&zt,(const void*)kernel(8)));
     int n=0;E2CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&n,(kernel(8)),512,0));
     hipDeviceProp_t dev{};E2CK(hipGetDeviceProperties(&dev,r));
     printf("ready pair width=8 r=%d capacity=%d vgpr=%d scratch=%zu lds=%zu\n",r,dev.multiProcessorCount*n,zt.numRegs,zt.localSizeBytes,zt.sharedSizeBytes);
     if(dev.multiProcessorCount*n<256)throw std::runtime_error("low capacity");
     }
   });
   engine.team.run([&](int r){
    auto& z=args[r];z.peer=e2_up(pb,8);z.head.arg=e2_up(ab,8);
    for(int i=0;i<8;i++)z.px[i]=pb[i];
   });
 }
 uint32_t step=1;
 template<class Engine> bool run(Engine& e,const Row2* x,int ignore,uint32_t* out,int fixed_code=0){
   if(step>=0x00fffffdu)return false;
   for(int r=0;r<8;r++){
     args[r].head.fixed_code=fixed_code;
     auto& q=args[r].q;
     q.step0=step;
     for(int u=0;u<2;u++){
       q.up[u]=x[4*u].pos;q.ub[u]=x[4*u].base;q.plen[u]=1;
       q.max_new[u]=4;q.ign[u]=(ignore>>u)&1;q.prompt[u]=ids[r];
     }
     for(int j=0;j<8;j++)q.x[j]=x[j].token;
   }
   e.team.run([&](int r){
     try{
       auto st=e.ranks[r].gpu.st;
       launch(8,args[r],st);
       E2CK(hipGetLastError());E2CK(hipStreamSynchronize(st));
     }catch(const std::exception& err){
       std::fprintf(stderr,"two-request rank %d failed: %s\n",r,err.what());
       std::fflush(stderr);std::_Exit(70);
     }
   });
   const auto& a=host[step%ring];
   auto read=[&](uint64_t v){
     if((v>>32)!=step+1)throw std::runtime_error("missing two-request result");
     return uint32_t(v);
   };
   const uint32_t n=read(a.n);
   if(!(n&(1u<<28)))throw std::runtime_error("missing paired stop");
   for(int u=0;u<2;u++){
     auto p=out+8*u;
     p[0]=(n>>(u*3))&7;
     int forced=fixed_code?2+(((fixed_code-1)>>u)&1):0;
     if(forced && int(p[0])!=forced)throw std::runtime_error("forced pair mismatch");
     if(!p[0]||p[0]>4)throw std::runtime_error("bad paired count");
     for(int j=0;j<4;j++)p[1+j]=read(a.pr[4*u+j]);
     for(int j=0;j<3;j++)p[5+j]=read(a.pr[8+3*u+j]);
     for(int j=1;j<8;j++)if(p[j]>=154856)throw std::runtime_error("bad paired token");
     for(int j=0;j<int(p[0]);j++)
       if(read(a.tok[4*u+j])!=(j+1<forced?x[4*u+j+1].token:p[1+j]))throw std::runtime_error("bad paired commit");
     if(read(a.pr[14+4*u])!=p[p[0]])throw std::runtime_error("bad paired next token");
     for(int j=0;j<3;j++)if(read(a.pr[15+4*u+j])!=p[5+j])
       throw std::runtime_error("bad paired next draft");
   }
   // The last draft publishes next inputs for step+1. Skip that tag even
   // when a different request or a staged writer intervenes.
   step+=2;
   return true;
 }
};
}
