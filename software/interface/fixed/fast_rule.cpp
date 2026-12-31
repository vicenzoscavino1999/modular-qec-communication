// Fixed matrix, exact minimum half matching by separable lower bounds.
// Driver utilities from B_plus/engine.cpp, specialized for full halves.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
using B=uint8_t; using ns=int64_t; using std::max; using std::min;
static inline ns now(){ LARGE_INTEGER t; QueryPerformanceCounter(&t);return 100*t.QuadPart;}
static inline void spin(ns t){while(now()<t)_mm_pause();}
static void require(bool ok,const char *s){if(!ok) throw std::runtime_error(s);}
static inline int bit(uint32_t x){unsigned long k;_BitScanForward(&k,x);return int(k);}
template<class T> static T* ptr(PyObject* args,int i,int type,ns count,bool wr=false){
    auto x=PyTuple_GET_ITEM(args,i);
    require(PyArray_Check(x),"expected numpy array");
    auto a=(PyArrayObject*)x;
    require(PyArray_TYPE(a)==type && PyArray_ISCARRAY_RO(a) && PyArray_SIZE(a)==count,"array dtype or size");
    if(wr)require(PyArray_ISWRITEABLE(a),"output read only");
    return (T*)PyArray_DATA(a);
}
static inline int match(PyObject *fn,uint64_t* hits,int n,B* out,int size){
    npy_intp count=n;
    PyObject* ix=PyArray_SimpleNewFromData(1,&count,NPY_UINT64,hits);
    if(!ix)throw std::runtime_error("index");
    PyObject* ans=PyObject_CallOneArg(fn,ix);
    Py_DECREF(ix);
    if(!ans)throw std::runtime_error("decoder");
    require(PyTuple_Check(ans)&&PyTuple_GET_SIZE(ans)==2,"decode return");
    memcpy(out,ptr<B>(ans,0,NPY_UINT8,size),size);
    int price=int(PyFloat_AsDouble(PyTuple_GET_ITEM(ans,1))+0.5);
    Py_DECREF(ans);return price;
}
constexpr int VID=14400, MID=59*29*63, K=14, MAXH=512;
struct Half{
    // idx = (x*15 + y)*32 + t; codes are indices into difference tables.
    uint16_t nb[VID][6];
    short label[VID]; B sideDist[VID];
    int code[VID]; B norm[MID],last[MID];
    int16_t occupied[VID+1];
    int h[MAXH],pos[MAXH],nxt[MAXH],parent[MAXH],count[MAXH],credits[MAXH];
    int pending[MAXH],growing[MAXH],tag[MAXH],price[MAXH],esc[MAXH];
    B axis[3][MAXH];
    int pair[K][K],single[K],ix[K],dp[1<<K];
    int crowded=0,stage=0,largest=0;
    Half(const int* graph,int side){
        memset(axis,0,sizeof(axis));memset(nb,0,sizeof(nb));memset(label,-1,sizeof(label));
        int seen[VID]={},terminal[VID]={};
        for(int k=0;k<82257;k++){
            int u=graph[3*k],v=graph[3*k+1],a=graph[3*k+2];
            require(u>=0 && u<VID && v>u && v<=VID && a>=-1 && a<=192,"invalid local graph");
            if(v==VID){label[u]=short(a);terminal[u]++;}
            else {require(seen[u]<6 && a==-1,"outgoing arcs");nb[u][seen[u]++]=uint16_t(v+1);}
        }
        for(int i=0;i<VID;i++){
            int x=i/480,y=i/32%15,t=i%32;
            code[i]=(x*29+y)*63+t;
            int d=min(min(x+1,30-x),side?15-y:y+1);
            sideDist[i]=B(d);
            int j=i;
            if(d==x+1)j-=480*(d-1);
            else if(d==30-x)j+=480*(d-1);
            else j+=(side?32:-32)*(d-1);
            require(terminal[j]==1 && terminal[i]==(d==1),"missing free exit");
            label[i]=label[j];
        }
        for(int x=-29;x<=29;x++)for(int y=-14;y<=14;y++)for(int t=-31;t<=31;t++){
            auto part=[](int x,int y,int t){
                x=max(x,0);y=max(y,0);t=max(t,0);
                return max(max(max(x,y),t),(x+y+t+1)/2);
            };
            int j=MID/2+(29*x+y)*63+t;
            norm[j]=B(part(x,-y,t)+part(-x,y,-t));
            int a=abs(x),b=abs(y);
            last[j]=B(x*y<0?min(a+b,max(a,b)+1+(a==b)):a+b);
        }
    }
    // Select complete matching components containing defects close to the seam.
    // Retain the contributions of all other components. Uses only B's state.
    int shortlist(uint64_t* ids,int& chosen,B* fixed,int n){
        int size=0;chosen=0;
        for(int r=0;r<n;r++)if(parent[r]==r){
            bool in_window=true;
            int j=r;
            do{
                int x=h[j]/480+1,depth=15-(h[j]/32%15);
                if(x<10||x>21||depth>4){in_window=false;break;}
                j=nxt[j];
            }while(j!=r);
            if(!in_window)continue;
            chosen+=price[r];
            int z=esc[r];j=r;
            do{
                ids[size++]=h[j];
                if(z&1){int b=label[h[j]];if(b>=0)fixed[b]^=1;}
                z>>=1;j=nxt[j];
            }while(j!=r);
        }
        return size;
    }
    inline int cost(int u,int v)const{
        return (((h[u]&h[v]&31)==31)?last:norm)[MID/2+pos[v]-pos[u]];
    }
    inline int root(int i){while(parent[i]!=i)i=parent[i];return i;}
    inline void join(int a,int b){
        a=root(a);b=root(b);if(a==b)return;
        if(count[a]<count[b])std::swap(a,b);
        parent[b]=a;count[a]+=count[b];
        std::swap(nxt[a],nxt[b]);
    }
    inline int score(int mask){
        if(dp[mask]>=0)return dp[mask];
        int a=bit(mask),rest=mask^(1<<a);
        int s=single[a]+score(rest);
        for(unsigned sub=rest;sub;sub&=sub-1){
            int b=bit(sub),z=pair[a][b];
            if(z<=single[a]+single[b])s=min(s,z+score(rest^(1<<b)));
        }
        return dp[mask]=s;
    }
    // Compare feasible cost with cost allowing individual outward payments.
    // Cost, artificial count, unspanned length, exit mask in bits 24+,20:23,14:19,0:13.
    // Prefer larger horizontal span among pairs at identical cost and zero artificial exits.
    // Bound search. A perfect unit pairing reaches the absolute lower bound.
    int trials;unsigned mask1[24];
    bool cover(unsigned flags){
        if(!flags)return true;
        if(--trials<0)return false;
        int i=bit(flags);
        auto rest=flags^(1u<<i);
        for(auto c=mask1[i]&rest;c;c&=c-1)
            if(cover(rest^(1u<<bit(c))))return true;
        return false;
    }
    bool pairs_only(int r){
        const int k=count[r];
        if(k>24 || k%2)return false;
        int members[24],v=r;
        for(int a=0;a<k;a++,v=nxt[v]){
            members[a]=v;mask1[a]=0;
            for(int b=0;b<a;b++)if(cost(members[b],v)==1)mask1[b]|=1u<<a;
        }
        trials=256;
        return cover((1u<<k)-1);
    }
    inline bool settle(int r){
        int k=count[r];largest=max(largest,k);
        if(k==1){
            price[r]=sideDist[h[r]];
            esc[r]=1; return credits[r]>=2*price[r];
        }
        // A unit cover has no exits, and already meets the lower bound k.
        // This also applies at later prices since credits always stay >= 1.
        if(!(k&1) && k<=K && pairs_only(r)){price[r]=k/2;esc[r]=0;return true;}
        if(k>K){if(pairs_only(r)){price[r]=k/2;esc[r]=0;return true;}crowded=k;return false;}
        int v=r;
        for(int a=0;a<k;a++,v=nxt[v]){
            ix[a]=v;
            int q=sideDist[h[v]]*2,p=credits[v];
            single[a]=q<=p?(q<<24)+((q/2)<<14)+(1<<a):(p<<24)+(1<<20);
            for(int j=0;j<a;j++){
                int u=ix[j],d=cost(u,v),span=abs(int(axis[0][u])-int(axis[0][v]));
                // d>9 costs more than both individual options; cap before shifting.
                pair[j][a]=d>9?0x7fffffff:((2*d)<<24)+((d-span)<<14);
            }
        }
        memset(dp,-1,sizeof(int)*(1<<k));dp[0]=0;
        int s=score((1<<k)-1);
        if(s&0xf00000)return false;
        price[r]=s>>25;esc[r]=s&16383;
        return true;
    }
    // Prefix stage. Defer *all* clusters that meet time CUT-1.
    static constexpr int CUT=22;
    int m=0,border=0,n0=0;
    int review[MAXH];
    void list_nodes(uint64_t* hits,int a,int n){
        for(int i=a;i<n;i++){
            int v=h[i]=int(hits[i]);pos[i]=code[v];
            parent[i]=nxt[i]=i;count[i]=1;tag[i]=0;credits[i]=1;
            occupied[v+1]=int16_t(i+1);
            axis[0][i]=B(v/480);axis[1][i]=B(v/32%15);axis[2][i]=B(v%32);
        }
    }
    inline void incident(int i){
        auto z=nb[h[i]];
        for(int k=0;k<6;k++){int j=occupied[z[k]];if(j)join(i,j-1);}
    }
    inline void group(int i){
        if(count[i]==2){price[i]=1;esc[i]=0;return;}
        // With all credits at 1, only a perfect unit pairing can settle.
        // No change to the fallback trigger above K.
        if(count[i]>1 && (count[i]>K || !(count[i]&1)) && settle(i))return;
        if(crowded)return;
        int j=i;do{credits[j]=2;j=nxt[j];}while(j!=i);
        if(!settle(i))pending[m++]=i;
    }
    void prefix(uint64_t* hits,int n){
        largest=0;crowded=0;stage=1;m=border=0;n0=n;
        if(n>MAXH)return;
        memset(occupied,0,sizeof(occupied));
        list_nodes(hits,0,n);
        for(int i=0;i<n;i++){
            incident(i);
            if((h[i]&31)==CUT-1)review[border++]=i;
        }
        for(int j=0;j<border;j++)tag[root(review[j])]=1;
        for(int i=0;i<n;i++)if(parent[i]==i && !tag[i]){
            group(i);if(crowded)return;
        }
    }
    bool solve(uint64_t* hits,int n,B *out,int &value){
        if(n>MAXH||crowded)return false;
        list_nodes(hits,n0,n);
        // The stored edge direction may point from either half of the schedule.
        for(int i=n0;i<n;i++)incident(i);
        for(int j=0;j<border;j++)incident(review[j]);
        for(int j=0;j<border;j++){
            int r=root(review[j]);if(tag[r]==2)continue;
            tag[r]=2;group(r);if(crowded)return false;
        }
        for(int i=n0;i<n;i++)if(parent[i]==i && tag[i]!=2){
            group(i);if(crowded)return false;
        }
        // Only raised prices can create a new strict conflict across components.
        for(int p=3;m && p<=9;p++){
            stage=p;
            int len=0;
            for(int j=0;j<m;j++){
                int a=pending[j],i=a;
                do{credits[i]=p;growing[len++]=i;i=nxt[i];}while(i!=a);
            }
            auto cap=_mm256_set1_epi8(char(p));
            for(int j=0;j<len;j++){
                int i=growing[j];
                auto x=_mm256_set1_epi8(char(axis[0][i])), y=_mm256_set1_epi8(char(axis[1][i])),t=_mm256_set1_epi8(char(axis[2][i]));
                for(int a=0;a<n;a+=32){
                    auto delta_axis=[&](int l,__m256i v){
                        return _mm256_abs_epi8(_mm256_sub_epi8(_mm256_loadu_si256((const __m256i*)(axis[l]+a)),v));};
                    auto d=_mm256_max_epi8(delta_axis(0,x),_mm256_max_epi8(delta_axis(1,y),delta_axis(2,t)));
                    auto mask=uint32_t(_mm256_movemask_epi8(_mm256_cmpgt_epi8(cap,d)));
                    for(;mask;mask&=mask-1){
                        int q=a+bit(mask);
                        if(q>=n)break;
                        if(2*cost(i,q)<p+credits[q])join(i,q);
                    }
                }
            }
            m=0;
            for(int j=0;j<len;j++){
                int r=root(growing[j]); if(tag[r]==p)continue;tag[r]=p;
                if(!settle(r))pending[m++]=r;
                if(crowded)return false;
            }
        }
        if(m)return false;
        memset(out,0,193);value=0;
        for(int r=0;r<n;r++)if(parent[r]==r){
            value+=price[r];int z=esc[r],i=r;
            for(;z;z>>=1,i=nxt[i])if(z&1){
                int b=label[h[i]]; if(b>=0)out[b]^=1;
            }
        }
        return true;
    }
};

// Inputs are padded raw Z outcomes. No future detector is read by the decoder.
static inline void packet(B* bytes,const B *x) {
    for(int j=0;j<192;j+=32){
        auto v=_mm256_loadu_si256((const __m256i*)(x+j));
        uint32_t k=uint32_t(_mm256_movemask_epi8(_mm256_cmpgt_epi8(v,_mm256_setzero_si256())));
        memcpy(bytes+j/8,&k,4);
    }
    bytes[24]=x[192];
}
static inline void local_acquire(const B *raw,const B *last,const uint16_t *map,ns release,
                           bool progressive,uint64_t* hits,int &n,B *share,ns &idle,Half *solver,ns &pre){
    // Detector time t uses check t and check t-1. Final uses data and check 30.
    alignas(32) B zero[480]={},data[480]={};
    const B *before=zero;
    // If the block is already complete, there is no remaining plane to wait for.
    const bool available=now()>=release;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    int k=0;
    for(int t=0;t<32;t++){
        if(!available && (progressive || t==0) && t!=31){
            ns due=release-(progressive?(30-t)*1000LL:0),start=now();
            if(start<due){spin(due);idle+=due-start;}
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        if(t==31){
            for(int x=0;x<471;x++){
                auto r=map+4*x;
                data[x]=last[r[0]]^last[r[1]]^last[r[2]]^last[r[3]];
            }
        }
        const B *row=t==31?data:raw+480*t;
        for(int j=0;j<480;j+=32){
            auto a=_mm256_loadu_si256((const __m256i*)(row+j));
            auto b=_mm256_loadu_si256((const __m256i*)(before+j));
            uint32_t w=uint32_t(_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_xor_si256(a,b),_mm256_setzero_si256())));
            if(j==448)w&=3u;
            for(;w;w&=w-1)hits[k++]=32*(j+bit(w))+t;
        }
        if(t&1){
            const B* prev=t==1?zero:raw+(t-2)*480;
            for(int j=0;j<12;j++)share[j*16+t/2]=row[459+j]^prev[459+j];
        }
        before=row;
        if(solver && t==Half::CUT-1){solver->prefix(hits,k);pre=now();}
    }
    share[192]=0;for(int j=450;j<459;j++)share[192]^=data[j];
    n=k;
}
// Exact branch and bound on the final, much smaller 12 x 16 graph.
// Twice each cost minus vertex potentials is nonnegative for every choice.
template<bool weighted> struct Seam {
    uint16_t distances[192][192],border[192];
    int p[48],farCost[48],takeLeft[48],first[48],w[48][48];
    int budget,opt,answer,value;
    static int low(uint64_t x){unsigned long i;_BitScanForward64(&i,x);return int(i);}
    Seam(){
        for(int i=0;i<192;i++){
            border[i]=(weighted?254:1)*min(i/16+1,12-i/16);
            for(int j=0;j<192;j++)distances[i][j]=(weighted?254:1)*abs(i/16-j/16)+(weighted?255:1)*abs(i%16-j%16);
        }
    }
    void search(uint64_t free,int c,int parity){
        if(c>opt||budget<0||(c==opt && answer==3))return;
        if(!free){if(c<opt){opt=c;answer=0;} answer|=1<<parity;return;}
        if(--budget<0)return;
        int i=low(free);
        uint64_t other=free^(1ull<<i);
        int preferred=first[i];
        uint64_t jbit=preferred<0?0:((1ull<<preferred)&other);
        if(jbit)search(other^jbit,c+w[i][preferred],parity);
        if(c>opt)return;
        if(c+farCost[i]<=opt)search(other,c+farCost[i],parity^takeLeft[i]);
        uint64_t sub=other^jbit;
        for(;sub && c<=opt;sub&=sub-1){
            int j=low(sub),price=w[i][j];
            if(c+price<=opt && price<=farCost[i]+farCost[j])
                search(other^(1ull<<j),c+price,parity);
        }
    }
    bool close(uint64_t* h,int n,B &parity){
        if(n>48)return false;
        for(int i=0;i<n;i++){
            int v=int(h[i]),closest=border[v],q=-1;
            int bound=closest*2;
            takeLeft[i]=v<96;
            for(int j=0;j<n;j++)if(j!=i){
                int c=distances[v][h[j]];
                bound=min(bound,c);
                if(c<closest){q=j;closest=c;}
            }
            first[i]=q;
            p[i]=bound;
            farCost[i]=2*border[v]-bound;
            for(int j=0;j<i;j++)w[j][i]=2*distances[v][h[j]]-p[i]-p[j];
        }
        opt=1000000000;budget=1024;answer=0;
        search((1ull<<n)-1,0,0);
        if(budget<0)return false;
        require(answer>0 && answer<=3,"no matching");
        require(!weighted||answer!=3,"weighted parity");
        if(weighted){value=opt;for(int i=0;i<n;i++)value+=p[i];value/=2;}
        parity=B(answer-1); // 2 = both parities have minimum length
        return true;
    }
};

// Equal-length tie only. Keep complete local components or remove them in full.
// Each accepted alternate must spend exactly the removed local price. The search
// bounds restrict improvement, never feasibility, and initial is always retained.
struct Alternatives{
    Seam<true> exact;
    uint64_t unit[64],nearby[64];
    B distance[64][64],exitCost[64];
    short target[64];
    B residual[193],decision;
    int best,visits,leaves;
    void consider(){
        uint64_t ids2[192];int len=0;
        for(int j=0;j<192;j++)if(residual[j])ids2[len++]=j;
        B p=0;
        if(exact.close(ids2,len,p) && exact.value<best){
            best=exact.value;decision=p^residual[192];
        }
    }
    void enumerate(uint64_t active,int extra){
        if(visits<=0||leaves<=0)return;
        --visits;
        if(!active){
            if(extra==0){--leaves;consider();}
            return;
        }
        int i=0,bestdeg=65;
        for(auto tmp=active;tmp;tmp&=tmp-1){
            int a=Seam<true>::low(tmp),deg=int(__popcnt64(unit[a]&active));
            if(deg<bestdeg){bestdeg=deg;i=a;if(!deg)break;}
        }
        auto other=active^(1ull<<i);
        if(2*exitCost[i]<=extra+1){
            int b=target[i];
            if(b>=0)residual[b]^=1;
            enumerate(other,extra+1-2*exitCost[i]);
            if(b>=0)residual[b]^=1;
        }
        for(auto tmp=other&nearby[i];tmp && visits>0 && leaves>0;tmp&=tmp-1){
            int j=Seam<true>::low(tmp);
            int e=extra+2-2*distance[i][j];
            if(e>=0)enumerate(other^(1ull<<j),e);
        }
    }
    B resolve(Half* initial,bool ok,int nh,uint64_t* hits,uint64_t* ports,int k,B* out,
              B* incoming,PyObject* weighted,int& strict){
        B p=0;
        if(!exact.close(ports,k,p)){
            match(weighted,ports,k,&p,1);strict|=4;
            return p^out[192]^incoming[24];
        }
        best=exact.value;
        decision=p^out[192]^incoming[24];
        if(!ok)return decision;
        const B initial_bit=decision;
        memcpy(residual,out,193);
        int price=0;
        int n=initial->shortlist(hits,price,residual,nh);
        int extra=2*price-n;
        if(n==0||n>63||extra<0||extra>6)return decision;
        for(int i=0;i<193;i++)residual[i]^=(incoming[i/8]>>(i%8))&1;
        for(int i=0;i<n;i++){
            int u=int(hits[i]);
            exitCost[i]=initial->sideDist[u];target[i]=initial->label[u];
            unit[i]=nearby[i]=0;
            for(int j=0;j<i;j++){
                int v=int(hits[j]);
                int d=(((u&v&31)==31)?initial->last:initial->norm)[MID/2+initial->code[v]-initial->code[u]];
                if(2*d<=extra+2){
                    distance[i][j]=distance[j][i]=B(d);
                    nearby[i]|=1ull<<j;nearby[j]|=1ull<<i;
                    if(d==1){unit[i]|=1ull<<j;unit[j]|=1ull<<i;}
                }
            }
        }
        visits=256;leaves=8;
        enumerate((1ull<<n)-1,extra);
        if(decision!=initial_bit)strict|=8;
        return decision;
    }
};

static inline void publish(B* box,uint32_t seq,ns due) {
    memcpy(box+48,&due,8);
    std::atomic_ref<uint32_t>(*(uint32_t*)box).store(seq,std::memory_order_release);
}
static inline ns acquire(B* box,uint32_t seq){
    auto tag=std::atomic_ref<uint32_t>(*(uint32_t*)box);
    ns s=now();
    while(tag.load(std::memory_order_acquire)!=seq){
        _mm_pause();if(now()-s>10000000000LL)throw std::runtime_error("channel timeout");
    }
    ns due;memcpy(&due,box+48,8);
    return due;
}
static PyObject* clockns(PyObject*,PyObject*){return PyLong_FromLongLong(now());}
static PyObject* race(PyObject*,PyObject* args){
    try{
        int n,side,rep,rate,prog,spacing,nf; constexpr int fast=2;
        long long origin;
        PyObject *local,*close,*weighted,*arrays;
        if(!PyArg_ParseTuple(args,"iiiiiiiLOOOO",&n,&side,&rep,&rate,&prog,&spacing,&nf,&origin,&local,&close,&weighted,&arrays))return nullptr;
        require(n>0 && n<=40000 && (side==0||side==1) && (rep==0||rep==1) && rate>0 && spacing==31000 && prog==1 &&
                nf==(side?915:937) && PyTuple_Check(arrays) && PyTuple_GET_SIZE(arrays)==8,"config");
        auto z=ptr<B>(arrays,0,NPY_UINT8,n*31*480);
        auto data=ptr<B>(arrays,1,NPY_UINT8,n*(nf+1));
        auto map=ptr<uint16_t>(arrays,2,NPY_UINT16,471*4);
        auto graph=ptr<int>(arrays,3,NPY_INT32,3*82257);
        auto slots=ptr<B>(arrays,4,NPY_UINT8,n*128,true);
        auto trace=ptr<ns>(arrays,5,NPY_INT64,n*16,true);
        auto check=ptr<B>(arrays,6,NPY_UINT8,n*26,true);
        auto order=ptr<int>(arrays,7,NPY_INT32,n);
        for(int i=0;i<471*4;i++)require(map[i]<=nf,"map");
        require((uintptr_t)slots%8==0,"alignment");
        auto half=std::make_unique<Half>(graph,side);auto seam=std::make_unique<Seam<false>>();auto alternatives=std::make_unique<Alternatives>();
        alignas(64) uint64_t hits[VID+192],ports[193];
        ns ready=origin;
        const ns air=rate?(232000LL+rate-1)/rate:0;
        for(int i=0;i<n;i++){
            int j=order[i];require(0<=j&&j<n,"order");
            B *slot=slots+128*i,*verify=check+26*i;
            ns *t=trace+16*i;
            ready=origin+ns(spacing)*i;
            ns begin=now(),idle=0,pre=0;
            int nh=0,cost=0;
            B out[193],share[193],message[25];
            local_acquire(z+j*480*31,data+j*(nf+1),map,ready,prog,hits,nh,share,idle,fast?half.get():nullptr,pre);
            ns loaded=now();
            bool ok=fast && half->solve(hits,nh,out,cost);
            if(!ok && side && rep){
                // B's second worker is a fast lane. Worker 0 serves every block.
                // Only a redundant copy may be skipped, never a logical decision.
                ns stop=now();
                memset(verify,255,26);
                t[0]=ready;t[1]=begin;t[2]=loaded;t[3]=t[4]=t[5]=t[6]=t[7]=stop;
                t[8]=idle;t[9]=nh;t[10]=-1;t[11]=0;t[12]=half->stage;t[13]=half->largest;
                t[14]=-1;t[15]=pre;
                continue;
            }
            if(!ok){std::sort(hits,hits+nh);cost=match(local,hits,nh,out,193);}
            ns solved=now();
            for(int k=0;k<193;k++)out[k]^=share[k];
            packet(message,out);
            ns encoded=now(),arrival=0,seen=0;
            B decision=0;int strict=0;
            if(!side){
                // Private to A. One successful election. Only that process sends a frame.
                auto token=std::atomic_ref<uint32_t>(*(uint32_t*)(slot+32));
                uint32_t empty=0;
                if(token.compare_exchange_strong(empty,rep+1)){
                    const ns previous=i?acquire(slot-128,i):0;
                    memcpy(slot+4,message,25);
                    encoded=now();arrival=max(previous,encoded)+air;
                    publish(slot,i+1,arrival);
                }
            }else{
                arrival=acquire(slot,i+1);spin(arrival);
                std::atomic_signal_fence(std::memory_order_seq_cst);
                seen=now();
                int k=0;
                for(int p=0;p<6;p++){
                    uint32_t x,y;
                    memcpy(&x,slot+4+4*p,4);memcpy(&y,message+4*p,4);
                    for(uint32_t w=x^y;w;w&=w-1)ports[k++]=p*32+bit(w);
                }
                B parity=0;
                if(k && !seam->close(ports,k,parity)){
                    if(rep){
                        // Worker 0 always finishes this exact closure.
                        ns stop=now();
                        memcpy(verify,message,25);verify[25]=255;
                        t[0]=ready;t[1]=begin;t[2]=loaded;t[3]=solved;t[4]=encoded;t[5]=arrival;
                        t[6]=stop;t[7]=seen;t[8]=idle;t[9]=nh;t[10]=cost;t[11]=ok;
                        t[12]=half->stage;t[13]=half->largest;t[14]=-2;t[15]=pre;
                        continue;
                    }
                    match(close,ports,k,&parity,1);strict=1;
                }
                if(parity==2){
                    decision=alternatives->resolve(half.get(),ok,nh,hits,ports,k,out,slot+4,weighted,strict);
                    strict|=2;
                }else decision=parity^message[24]^slot[28];
                // First result committed locally at B, after actual packet delivery.
                auto result=std::atomic_ref<uint32_t>(*(uint32_t*)(slot+64));
                uint32_t empty=0;
                result.compare_exchange_strong(empty,1u+2*rep+decision);
            }
            ns finish=now();
            memcpy(verify,message,25);verify[25]=decision;
            t[0]=ready;t[1]=begin;t[2]=loaded;t[3]=solved;t[4]=encoded;t[5]=arrival;t[6]=finish;
            t[7]=seen;t[8]=idle;t[9]=nh;t[10]=cost;t[11]=ok;t[12]=half->stage;t[13]=half->largest;t[14]=strict;t[15]=pre;
        }
        Py_RETURN_NONE;
    }catch(const std::exception& ex){if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,ex.what());return nullptr;}
}
static PyMethodDef entries[]={{"race",race,METH_VARARGS,nullptr},{"clock",clockns,METH_VARARGS,nullptr},{nullptr}};
static PyModuleDef second={PyModuleDef_HEAD_INIT,"fast_rule",nullptr,-1,entries};
PyMODINIT_FUNC PyInit_fast_rule(){
    LARGE_INTEGER hz;QueryPerformanceFrequency(&hz);
    if(hz.QuadPart!=10000000){PyErr_SetString(PyExc_RuntimeError,"Requires 10 MHz QPC");return nullptr;}
    import_array();
    return PyModule_Create(&second);
}
