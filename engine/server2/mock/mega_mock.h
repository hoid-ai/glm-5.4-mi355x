#pragma once
// Protocol test only. A CPU fake of Plan validates rank links and the control path.
namespace mega {
inline bool supports(int n,int hmax){return (n==8||n==16)&&hmax<2048;}
struct Plan {
  int self=-1;
  MlpW* w=nullptr;
  const Plan* ranks[8]{};
  void init(Gpu2& g,MlpW* device){
    assert(g.c.rank==gpu&&device&&self==-1);
    self=gpu;w=device;
    for(int j=0;j<8;j++)assert(g.peer[j]->c.rank==j);
  }
  void link(int r,const Plan& other){
    assert(other.self==r&&ranks[r]==nullptr);
    ranks[r]=&other;
  }
  void run(Gpu2& g){
    assert(self==gpu && (g.c.N==8||g.c.N==16));
    for(int j=0;j<8;j++)assert(ranks[j] && ranks[j]->self==j);
    for(int s=0;s<SLOTS;s++)g.slot(s,w+stored_layer(s));
  }
};
}
