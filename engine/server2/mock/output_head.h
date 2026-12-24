#pragma once
#include "driver.h"
namespace tail{
struct Tail{uint32_t* tokens;};
struct Ports{Tail peer[8];};
void init(Tail& t,int,int cap){t.tokens=e2_dev<uint32_t>(cap);}
void draft(Call2 c,Buf2&,Model2&,Tail&,const uint32_t* n,int){assert(!n&&c.rank==gpu);}
void finish(Call2 c,Buf2& b,Model2&,int,bool d){assert(c.rank==gpu&&b.last==(d?106:105));}
void gather(Call2 c,Buf2&,Ports& p,const int* rows,int n,int){
  for(int j=0;j<n;j++)p.peer[gpu].tokens[j]=rows[j]+c.tag;
}
void head(Call2,Model2&,Ports&,int,int){}
void gather(Call2 c,Buf2& b,Ports& p,const int* rows,int n,int st,wire::Notify done){
  gather(c,b,p,rows,n,st);
  done.check(c,0,n);
}
void head(Call2 c,Model2& m,Ports& p,int n,int st,wire::Notify done){
  head(c,m,p,n,st);
  done.check(c,1,n);
}
void tokens(Call2,Ports& p,int n,int,uint32_t* host=nullptr){
  if(host)std::copy_n(p.peer[gpu].tokens,n,host);
}
}
