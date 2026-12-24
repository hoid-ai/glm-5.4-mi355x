#pragma once
#include <array>
#include <charconv>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace serve2 {
// One caller owns this state. No device, stream or rank makes its own choice.
struct Chooser {
  enum Mode { Automatic=0, Staged=1, Mega=2 };
  static constexpr int UNKNOWN=-1000001;
  static constexpr int MARGIN=200; // 2% of measured staged latency, in basis points
  std::array<int,16> gain{},long_gain{};
  Mode mode=Automatic, last=Automatic;
  Chooser(){gain.fill(UNKNOWN);long_gain.fill(UNKNOWN);}
  void configure(const char* path,const char* values,const char* longer=nullptr){
    using V=std::string_view;
    V name(path?path:"auto");
    if(name=="auto")mode=Automatic;
    else if(name=="staged")mode=Staged;
    else if(name=="mega")mode=Mega;
    else throw std::invalid_argument("bad E2_PATH");
    last=Automatic;
    read(gain,values);read(long_gain,longer);
  }
  template<std::size_t N> static void read(std::array<int,N>& gain,const char* values){
    using V=std::string_view;
    gain.fill(UNKNOWN);
    if(!values)return;
    V rest(values);
    for(std::size_t i=0;i<N;i++){
      auto p=rest.find(',');
      V tok=rest.substr(0,p);
      if(tok.empty() || (p==V::npos)!=(i+1==N))
        throw std::invalid_argument("incorrect number of path gains");
      if(tok!="x"){
        int value=0;
        auto end=tok.data()+tok.size();
        auto res=std::from_chars(tok.data(),end,value);
        if(res.ec!=std::errc{}||res.ptr!=end||value>10000||value<=UNKNOWN)
          throw std::invalid_argument("invalid E2_PATH_GAIN_BP entry");
        gain[i]=value;
      }
      if(p!=V::npos)rest.remove_prefix(p+1);
    }
  }
  void init(){configure(std::getenv("E2_PATH"),std::getenv("E2_PATH_GAIN_BP"),std::getenv("E2_PATH_LONG_GAIN_BP"));}
  void force(int m){
    if(m<0 || m>2)throw std::invalid_argument("bad decode path");
    mode=Mode(m);
  }
  Mode select(int live,int physical,bool supported,int max_pos=0){
    if(!supported || live<1 || live>16 || physical!=8*((live+7)/8))
      return last=Staged;
    if(mode!=Automatic)return last=mode;
    const int x=(max_pos<16384?gain:long_gain)[live-1];
    if(x==UNKNOWN||x<=-MARGIN)return last=Staged;
    if(x>=MARGIN)return last=Mega;
    return last=(last==Mega?Mega:Staged);
  }
};
}
