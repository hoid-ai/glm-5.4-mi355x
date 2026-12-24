#pragma once
#include "four.h"
#include "args.h"
namespace four {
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
     hipFuncAttributes zt{};E2CK(hipFuncGetAttributes(&zt,(const void*)kernel(4)));
     int n=0;E2CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&n,(kernel(4)),512,0));
     hipDeviceProp_t dev{};E2CK(hipGetDeviceProperties(&dev,r));
     printf("ready width=4 r=%d capacity=%d vgpr=%d scratch=%zu lds=%zu\n",r,dev.multiProcessorCount*n,zt.numRegs,zt.localSizeBytes,zt.sharedSizeBytes);
     if(dev.multiProcessorCount*n<256)throw std::runtime_error("low capacity");
     }
     {
     hipFuncAttributes zt{};E2CK(hipFuncGetAttributes(&zt,(const void*)kernel(6)));
     int n=0;E2CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&n,(kernel(6)),512,0));
     hipDeviceProp_t dev{};E2CK(hipGetDeviceProperties(&dev,r));
     printf("ready width=6 r=%d capacity=%d vgpr=%d scratch=%zu lds=%zu\n",r,dev.multiProcessorCount*n,zt.numRegs,zt.localSizeBytes,zt.sharedSizeBytes);
     if(dev.multiProcessorCount*n<256)throw std::runtime_error("low capacity");
     }
     {
     hipFuncAttributes zt{};E2CK(hipFuncGetAttributes(&zt,(const void*)kernel(7)));
     int n=0;E2CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&n,(kernel(7)),512,0));
     hipDeviceProp_t dev{};E2CK(hipGetDeviceProperties(&dev,r));
     printf("ready width=7 r=%d capacity=%d vgpr=%d scratch=%zu lds=%zu\n",r,dev.multiProcessorCount*n,zt.numRegs,zt.localSizeBytes,zt.sharedSizeBytes);
     if(dev.multiProcessorCount*n<256)throw std::runtime_error("low capacity");
     }
     {
     hipFuncAttributes zt{};E2CK(hipFuncGetAttributes(&zt,(const void*)kernel(8)));
     int n=0;E2CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&n,(kernel(8)),512,0));
     hipDeviceProp_t dev{};E2CK(hipGetDeviceProperties(&dev,r));
     printf("ready width=8 r=%d capacity=%d vgpr=%d scratch=%zu lds=%zu\n",r,dev.multiProcessorCount*n,zt.numRegs,zt.localSizeBytes,zt.sharedSizeBytes);
     if(dev.multiProcessorCount*n<256)throw std::runtime_error("low capacity");
     }
   });
   engine.team.run([&](int r){
    auto& z=args[r];z.peer=e2_up(pb,8);z.head.arg=e2_up(ab,8);
    for(int i=0;i<8;i++)z.px[i]=pb[i];
   });
 }
 uint32_t step=1;
 template<int R,class Engine> bool run(Engine& e,const Row2* x,bool ignore,uint32_t* out,int fixed_count=0){
   if(step>=0x00fffffdu)return false;
   for(int r=0;r<8;r++){
     args[r].head.fixed_count=fixed_count;
     auto& q=args[r].q;
     q.up[0]=x[0].pos;q.ub[0]=x[0].base;q.plen[0]=1;
     q.max_new[0]=R;q.ign[0]=ignore;q.prompt[0]=ids[r];q.step0=step;
     for(int j=0;j<R;j++)q.x[j]=x[j].token;
   }
   e.team.run([&](int r){
     try{
       auto st=e.ranks[r].gpu.st;
       launch(R,args[r],st);
       E2CK(hipGetLastError());E2CK(hipStreamSynchronize(st));
     }catch(const std::exception& err){
       std::fprintf(stderr,"multi-row rank %d failed: %s\n",r,err.what());
       std::fflush(stderr);std::_Exit(70);
     }
   });
   const auto& a=host[step%ring];
   auto read=[&](uint64_t v){
     if((v>>32)!=step+1)throw std::runtime_error("missing multi-row result");
     return uint32_t(v);
   };
   const uint32_t n=read(a.n);
   if(!(n&(1u<<28))||!(n&15)||(n&15)>R)
     throw std::runtime_error("invalid multi-row stop");
   out[0]=n&15;
   if(fixed_count && int(out[0])!=fixed_count)throw std::runtime_error("fixed count not respected");
   for(int j=0;j<2*R-1;j++){
     out[1+j]=read(a.pr[j]);
     if(out[1+j]>=154856)throw std::runtime_error("invalid multi-row token");
   }
   for(int j=0;j<int(out[0]);j++)
     if(read(a.tok[j])!=(j+1<fixed_count?x[j+1].token:out[1+j]))throw std::runtime_error("bad multi-row commit");
   if(read(a.pr[2*R-1])!=out[out[0]])throw std::runtime_error("bad multi-row next token");
   for(int j=0;j<R-1;j++)if(read(a.pr[2*R+j])!=out[1+R+j])
     throw std::runtime_error("bad multi-row next draft");
   // The last draft publishes next inputs for step+1. Skip that tag even
   // when a different request or a staged writer intervenes.
   step+=2;
   return true;
 }
};
}
