// Clocked two-process replay for the n=T=31, W=9, L=7 circuit.
// Graphs, weights, tie representatives and matchings are supplied by the reference code.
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
#include <stdexcept>
using byte_t=uint8_t;
using ns=int64_t;
using std::max;
static inline ns now(){LARGE_INTEGER t;QueryPerformanceCounter(&t);return 100*t.QuadPart;}
static inline void spin(ns until){while(now()<until)_mm_pause();}
static void require(bool ok,const char *s){if(!ok)throw std::runtime_error(s);}
template<class T> static T* buf(PyObject* args,int i,int type,int dim,ns n,ns m=0,ns k=0,bool wr=false){
    auto x=PyTuple_GET_ITEM(args,i);
    require(PyArray_Check(x),"expected numpy array");
    auto a=(PyArrayObject*)x;
    require(PyArray_TYPE(a)==type && PyArray_ISCARRAY_RO(a) && PyArray_NDIM(a)==dim,"dtype/layout");
    require(PyArray_DIM(a,0)==n && (dim<2||PyArray_DIM(a,1)==m) && (dim<3||PyArray_DIM(a,2)==k),"shape");
    if(wr)require(PyArray_ISWRITEABLE(a),"read-only output");
    return (T*)PyArray_DATA(a);
}
static inline void matching(PyObject* fn,uint64_t* hits,int n,byte_t* out,int size){
    npy_intp count=n;
    PyObject* ix=PyArray_SimpleNewFromData(1,&count,NPY_UINT64,hits);
    if(!ix)throw std::runtime_error("index");
    PyObject* ans=PyObject_CallOneArg(fn,ix);
    Py_DECREF(ix);
    if(!ans)throw std::runtime_error("decoder");
    require(PyTuple_Check(ans)&&PyTuple_GET_SIZE(ans)==2,"decode return");
    auto bits=buf<byte_t>(ans,0,NPY_UINT8,1,size);
    memcpy(out,bits,size);
    Py_DECREF(ans);
}
static inline void pack(byte_t* d,const byte_t* x,int n){
    int j=0;
    for(;j+32<=n;j+=32){
        auto v=_mm256_loadu_si256((const __m256i*)(x+j));
        uint32_t word=_mm256_movemask_epi8(_mm256_cmpgt_epi8(v,_mm256_setzero_si256()));
        memcpy(d+j/8,&word,4);
    }
    if(j<n){
        uint32_t word=0;
        for(int k=j;k<n;k++)word|=uint32_t(x[k])<<(k-j);
        memcpy(d+j/8,&word,(n-j+7)/8);
    }
}
static inline void unpack(const byte_t* p,byte_t* x,int n){
    for(int j=0;j<n;j++)x[j]=(p[j/8]>>(j%8))&1;
}
static inline unsigned low(uint32_t word){unsigned long k;_BitScanForward(&k,word);return (unsigned)k;}
// Every input row is touched only after its scheduled release. Measured Z data
// include all 120 internal star outcomes and the first six local seam shares.
struct Input {
    uint32_t flags[128];
    byte_t last[128];
    ns idle=0;
    void acquire(const byte_t* rows,const byte_t* final,int nf,const uint16_t* map,ns deadline,bool progressive,bool prefix){
        memset(flags,0,sizeof(flags));
        alignas(32) byte_t temp[2][128]={};
        for(int t=0;t<31;t++){
            if(progressive || t==0){
                ns release=deadline-(progressive?(30-t)*1000LL:0);
                ns q=now();
                if(q<release){idle+=release-q;spin(release);}
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
            auto cur=temp[t&1];auto old=temp[1-(t&1)];
            memcpy(cur,rows+126*t,126);
            for(int j=0;j<128;j+=32){
                auto a=_mm256_load_si256((const __m256i*)(cur+j));
                auto b=_mm256_load_si256((const __m256i*)(old+j));
                auto v=_mm256_cmpgt_epi8(_mm256_xor_si256(a,b),_mm256_setzero_si256());
                uint32_t active=(uint32_t)_mm256_movemask_epi8(v);
                while(active){flags[j+low(active)]|=1u<<t;active&=active-1;}
            }
        }
        // Separate destructive plane, available with (and never before) round 31.
        alignas(32) byte_t tempdata[264];
        memcpy(tempdata,final,nf);tempdata[nf]=0;
        for(int j=0;j<126;j++){
            const auto a=map+4*j;
            last[j]=temp[0][j]^tempdata[a[0]]^tempdata[a[1]]^tempdata[a[2]]^tempdata[a[3]];
            if(!prefix)flags[j]|=uint32_t(last[j])<<31;
        }
    }
    void solve(PyObject* fn,bool prefix,byte_t* output,uint64_t* hits){
        int k=0;
        for(int j=0;j<120;j++){
            uint32_t z=flags[j];
            while(z){hits[k++]=j*(prefix?31:32)+low(z);z&=z-1;}
        }
        matching(fn,hits,k,output,prefix?285:257);
    }
    void add_shares(byte_t* x,int steps){
        for(int j=0;j<6;j++) for(int t=0;t<steps;t++) x[j*steps+t]^=(flags[120+j]>>t)&1;
    }
};
// Table order: empty, 120 singletons, pairs (i,j) with i<j ordered by j then i.
static inline bool tail(PyObject* fn,const byte_t* lookup,bool enable,const byte_t* z,byte_t frame,byte_t* suffix,uint64_t* hits){
    int n=0;
    for(int j=0;j<120;j++)if(z[j])hits[n++]=j;
    bool use=enable && n<=2;
    if(use){
        int k=n==0?0:n==1?int(1+hits[0]):int(121+hits[1]*(hits[1]-1)/2+hits[0]);
        unpack(lookup+k,suffix,7);
    }else matching(fn,hits,n,suffix,7);
    for(int j=0;j<6;j++)suffix[j]^=z[120+j];
    suffix[6]^=frame;
    return use;
}
static inline void adjust(byte_t* x,const byte_t* state,const int64_t* target){
    for(int i=0;i<98;i++)x[target[i]]^=state[186+i];
}
static inline void merge(byte_t* pkt,const byte_t* pre,const byte_t* suffix){
    for(int j=0;j<6;j++){
        memcpy(pkt+j*32,pre+j*31,31);
        pkt[j*32+31]=suffix[j];
    }
    pkt[192]=suffix[6];
}
// Aligned IPC slots, one writer, no overwrite. Only a four-byte tag and the
// payload are charged. Deadlines and isolated-run triggers are instrumentation.
static inline ns post(byte_t* box,uint32_t seq,ns tx,ns busy,ns &enq){
    enq=now();
    ns due=max(busy,enq)+tx;
    memcpy(box+48,&due,8);
    std::atomic_ref<uint32_t>(*(uint32_t*)box).store(seq,std::memory_order_release);
    return due;
}
static inline ns take(byte_t* box,uint32_t seq,ns &wait,bool trigger=false){
    ns s=now();
    auto tag=std::atomic_ref<uint32_t>(*(uint32_t*)box);
    while(tag.load(std::memory_order_acquire)!=seq){
        _mm_pause();
        if(now()-s>5000000000LL) throw std::runtime_error("timeout on channel");
    }
    ns due;memcpy(&due,box+48,8);
    if(!trigger&&due>s){wait+=due-s;spin(due);}
    return due;
}
static inline ns airtime(int bits,int mbps){
    return mbps?(ns(4+(bits+7)/8)*8000+mbps-1)/mbps:0;
}
static PyObject* loop(PyObject*,PyObject* args){
    try{
        int n,side,route,rate,progressive,enable,spacing;
        long long origin;
        PyObject *dec,*arrays;
        if(!PyArg_ParseTuple(args,"iiiiiiiLOO",&n,&side,&route,&rate,&progressive,&enable,&spacing,&origin,&dec,&arrays))return nullptr;
        require(n>0&&n<=100000 && (side==0||side==1) && route>=0&&route<=3 && rate>=0 && spacing>=0,"config");
        require(PyTuple_Check(dec)&&PyTuple_GET_SIZE(dec)==3&&PyTuple_Check(arrays)&&PyTuple_GET_SIZE(arrays)==9,"arguments");
        auto mainfn=PyTuple_GET_ITEM(dec,0);auto lastfn=PyTuple_GET_ITEM(dec,1);auto seamfn=PyTuple_GET_ITEM(dec,2);
        int nf=side?255:262;
        auto rows=buf<byte_t>(arrays,0,NPY_UINT8,3,n,31,126);
        auto last=buf<byte_t>(arrays,1,NPY_UINT8,2,n,nf);
        auto map=buf<uint16_t>(arrays,2,NPY_UINT16,2,126,4);
        auto dest=buf<int64_t>(arrays,3,NPY_INT64,1,98);
        auto lut=buf<byte_t>(arrays,4,NPY_UINT8,1,7261);
        auto slots=buf<byte_t>(arrays,5,NPY_UINT8,2,n,192,0,true);
        auto trace=buf<ns>(arrays,6,NPY_INT64,2,n,12,0,true);
        auto check=buf<byte_t>(arrays,7,NPY_UINT8,2,n,194,0,true);
        auto order=buf<int32_t>(arrays,8,NPY_INT32,1,n);
        require((uintptr_t)slots%8==0,"alignment");
        for(int j=0;j<504;j++)require(map[j]<=nf,"destructive index");
        for(int j=0;j<98;j++)require(dest[j]>=0&&dest[j]<126,"residual index");
        const bool full=route==3,fold=route==1,raw=route==2,compact=route==0;
        int early=full?0:raw?285:fold?187:186;
        int late=full?193:compact?7:126;
        const ns dur1=airtime(early,rate),dur2=airtime(late,rate);
        ns busy=0,ready=origin;
        alignas(64) uint64_t hits[3840];
        for(int i=0;i<n;i++){
            const int ix=order[i];require(ix>=0&&ix<n,"order");
            byte_t *box=slots+192*i,*prev=box+4,*postdata=box+68;
            ns* t=trace+i*12;
            uint32_t tag=i+1;
            if(spacing)ready=origin+ns(spacing)*i;
            else if(i){
                if(!side){ns w=0;ready=take(box-64,i,w,true);}
                else ready=trace[(i-1)*12+8]+36000;
            }
            const ns begin=now();
            Input state;
            state.acquire(rows+ix*3906,last+ix*nf,nf,map,ready,progressive,!side&&!full);
            const ns loaded=now();
            byte_t x[288],pkt[193],suffix[7];
            state.solve(mainfn,!side&&!full,x,hits);
            const ns matched=now();
            bool used=false;
            ns enq1=0,enq2=0,due1=0,due2=0,waiting=0;
            if(!side){
                if(full){
                    memcpy(pkt,x,192);pkt[192]=x[256];state.add_shares(pkt,32);
                    pack(postdata,pkt,193);
                }else{
                    state.add_shares(x,31);
                    pack(prev,x,raw?285:186);
                    if(fold)prev[23]|=x[284]<<2;
                    busy=due1=post(box,tag,dur1,busy,enq1);
                    if(!raw)adjust(state.last,x,dest);
                    if(compact){
                        used=tail(lastfn,lut,enable,state.last,x[284],suffix,hits);
                        pack(postdata,suffix,7);
                    }else pack(postdata,state.last,126);
                }
                busy=due2=post(box+64,tag,dur2,busy,enq2);
            }else{
                byte_t p[288],z[126],f;
                if(!full){
                    due1=take(box,tag,waiting);
                    unpack(prev,p,early);
                }
                enq1=now();
                due2=take(box+64,tag,waiting);
                enq2=now();
                if(full)unpack(postdata,pkt,193);
                else{
                    if(compact)unpack(postdata,suffix,7);
                    else{
                        unpack(postdata,z,126);
                        if(raw)adjust(z,p,dest);
                        f=fold?p[186]:p[284];
                        used=tail(lastfn,lut,enable,z,f,suffix,hits);
                    }
                    merge(pkt,p,suffix);
                }
                state.add_shares(x,32);
                int k=0;
                for(int j=0;j<192;j++)if(x[j]!=pkt[j])hits[k++]=j;
                byte_t parity;
                matching(seamfn,hits,k,&parity,1);
                check[i*194+193]=parity^pkt[192]^x[256];
            }
            ns finish=now();
            if(side){
                memcpy(check+i*194,pkt,193);
                if(!spacing){
                    ns after=finish+36000;memcpy(box+176,&after,8);
                    std::atomic_ref<uint32_t>(*(uint32_t*)(box+128)).store(tag,std::memory_order_release);
                }
            }
            t[0]=ready;t[1]=begin;t[2]=loaded;t[3]=matched;t[4]=enq1;t[5]=due1;
            t[6]=enq2;t[7]=due2;t[8]=finish;t[9]=state.idle;t[10]=waiting;t[11]=int(used);
        }
        Py_RETURN_NONE;
    }catch(const std::exception& ex){if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,ex.what());return nullptr;}
}
static PyObject* clockns(PyObject*,PyObject*){return PyLong_FromLongLong(now());}
static PyMethodDef meth[]={{"loop",loop,METH_VARARGS,nullptr},{"clock",clockns,METH_NOARGS,nullptr},{nullptr}};
static PyModuleDef mod={PyModuleDef_HEAD_INIT,"engine",nullptr,-1,meth};
PyMODINIT_FUNC PyInit_engine(){
    LARGE_INTEGER hz;QueryPerformanceFrequency(&hz);
    if(hz.QuadPart!=10000000){PyErr_SetString(PyExc_RuntimeError,"Requires 10 MHz QPC");return nullptr;}
    import_array();
    return PyModule_Create(&mod);
}
