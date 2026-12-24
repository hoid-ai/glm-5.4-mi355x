// One blocking upload of all descriptors for a narrow call.
// Include after driver.h. Existing set_call handles unsupported shapes.
#pragma once
#include <cstring>
#include <stdexcept>
namespace xfer {
struct alignas(64) Bundle {
    Row2 rows[64];
    int32_t pos[8],base[8],heads[128];
    Row2 visible_rows[64];
    int32_t visible_pos[8];
};
struct Uploader {
    Bundle* device = nullptr;
    Bundle* pinned=nullptr;
    size_t staged=0;
    void init() {
        device=e2_dev<Bundle>(1);
        const char* flag=std::getenv("E2_UP_ASYNC");
        if(flag && flag[0]=='1' && !flag[1]){
            E2CK(hipHostMalloc(reinterpret_cast<void**>(&pinned),sizeof(Bundle),hipHostMallocDefault));
        }
    }
    void submit(hipStream_t st){
        E2CK(hipMemcpyAsync(device,pinned,staged,hipMemcpyHostToDevice,st));
    }
    // Same descriptor addresses for every small call. Large calls use the
    // original addresses. A graph for a given shape must never change mode.
    template<class G>
    const int* prepare(G& g,const std::vector<Row2>& rows,uint32_t tag,
                      const int32_t* visible,const int* heads,int count,int* fallback,bool defer=false) {
        if(count<0 || count>128 || (count && !heads))
            throw std::runtime_error("invalid head count");
        if(!device || rows.size()>64 || (g.fast&E2_FAST)!=E2_FAST) {
            if(defer)throw std::runtime_error("unsupported deferred call");
            g.set_call(rows,tag,visible);
            if(count)E2CK(hipMemcpy(fallback,heads,count*sizeof(int),hipMemcpyHostToDevice));
            return fallback;
        }
        const int n=int(rows.size()),s=n/RANKS;
        if(!n || s>g.maxS || n%RANKS || g.rank<0 || g.rank>=RANKS)
            throw std::runtime_error("bad call size");
        Bundle b{};
        std::memcpy(b.rows,rows.data(),n*sizeof(Row2));
        if(count)std::memcpy(b.heads,heads,count*sizeof(int));
        int maxpos=-1,maxvisible=-1;
        for(int j=0;j<n;++j){
            const Row2& x=b.rows[j];
            if(x.pos < -1 || (x.pos>=0 && (x.base<0 || int64_t(x.base)+x.pos>=g.kv_len)))
                throw std::runtime_error("invalid physical KV row");
            maxpos=std::max(maxpos,x.pos);
            if(visible){
                Row2 y=x;
                if(x.pos>=0){
                    if(visible[j]<0 || visible[j]>x.pos)
                        throw std::runtime_error("invalid MTP visibility");
                    y.pos=visible[j];
                    maxvisible=std::max(maxvisible,y.pos);
                }
                b.visible_rows[j]=y;
            }
        }
        if(maxpos>=g.m->kv_len)throw std::runtime_error("position beyond configured context");
        for(int i=0;i<s;++i){
            const int j=g.rank*s+i;
            b.pos[i]=b.rows[j].pos;
            b.base[i]=b.pos[i]<0?0:b.rows[j].base;
            if(visible)b.visible_pos[i]=b.visible_rows[j].pos;
        }
        const auto bytes=visible?sizeof(Bundle):offsetof(Bundle,visible_rows);
        if(defer){
            if(!pinned)throw std::runtime_error("missing pinned staging");
            std::memcpy(pinned,&b,bytes);
            staged=bytes;
        }else E2CK(hipMemcpy(device,&b,bytes,hipMemcpyHostToDevice));
        g.c=Call2{n,s,g.rank,maxpos,tag,device->rows,device->pos,device->base};
        g.b.opart=g.narrow()?g.peer_o:g.local_o;
        g.view=g.c;g.reuse_list=visible!=nullptr;
        if(visible){
            g.view.maxpos=maxvisible;
            g.view.row=device->visible_rows;
            g.view.own_pos=device->visible_pos;
        }
        return device->heads;
    }
};
}
