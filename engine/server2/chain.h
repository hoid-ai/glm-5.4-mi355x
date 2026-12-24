// Exact MTP continuation with a fixed set of requested draft heads.
// Rows outside the head set own no more work. First-round visibility and
// index lists stay unchanged for subsequent rounds, even across DSA_K.
#pragma once
#include "driver.h"
namespace burst_mtp {
#if defined(__HIP__)
static __global__ void move(const Row2* src,Row2* rows,int32_t* pos,int32_t* base,
   Row2* visible,int32_t* vp,int rank,int s,const int* heads,int k,
   const uint32_t* tokens,uint32_t* output,bool advance,bool first) {
 int i=threadIdx.x;
 if(i<k) {
    uint32_t id=tokens[i];
    output[i]=id;
 }
 if(!advance||i>=s*8)return;
 int active=-1;
 for(int a=0;a<k;a++) if(heads[a]==i)active=a;
 Row2 x=src[i];
 Row2 y{-1,0,0,~0u};
 // Keep the original invalid output for host rejection without using it
 // to index an embedding during outstanding collective work.
 if(active>=0)y={x.pos+1,x.base,0,tokens[active]<154856u?tokens[active]:0u};
 rows[i]=y;
 if(first)visible[i]=active>=0?x:y;
 if(i/s==rank){
    int j=i%s;
    pos[j]=y.pos;
    base[j]=y.base;
    if(first)vp[j]=active>=0?x.pos:-1;
 }
}
inline void after(Gpu2& g,const int* heads,int k,const uint32_t* tokens,
                  uint32_t* output,int depth,int rounds,int hmax,uint32_t tag) {
 bool next=depth+1<rounds;
 move<<<1,64,0,g.st>>>(g.c.row,g.rows,g.pos,g.base,g.visible_rows,g.visible_pos,
  g.rank,g.c.S,heads,k,tokens,output+depth*k,next,depth==0);
 if(!next)return;
 g.c.row=g.rows;g.c.own_pos=g.pos;g.c.own_base=g.base;
 g.c.maxpos=hmax+depth+1;
 g.c.tag=tag;
 g.view=g.c;
 g.view.maxpos=hmax;
 g.view.row=g.visible_rows;
 g.view.own_pos=g.visible_pos;
 g.reuse_list=true;
}
#else
// server2/check.sh substitutes mock/driver.h. Keep call and tag checks.
inline void after(Gpu2& g,const int* heads,int k,const uint32_t* tokens,
                  uint32_t* output,int depth,int rounds,int,uint32_t tag) {
 std::copy(tokens,tokens+k,output+depth*k);
 if(depth+1>=rounds)return;
 auto v=g.rows;
 std::fill(v.begin(),v.end(),Row2{-1,0,0,~0u});
 for(int j=0;j<k;j++){
    auto x=g.rows[heads[j]];
    v[heads[j]]={x.pos+1,x.base,0,tokens[j]};
 }
 g.set_call(v,tag,g.visible.data());
 gate.arrive_and_wait();
}
#endif
}
