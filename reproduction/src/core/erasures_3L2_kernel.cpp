// G3-19b. Exact flagged-erasure protocol, including the physical bit stream.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
using Byte = std::uint8_t;
constexpr int max_n = 65;
constexpr int max_bits = 3 * max_n + 2;
using Wire = std::array<Byte,(max_bits+7)/8>;
static void require(bool ok) { if(!ok) throw std::runtime_error("protocol invariant"); }
struct Packet {
    Wire bytes{};
    int bits=0;
    void push(int v) {
        require(v==0 || v==1);
        require(bits<max_bits);
        bytes[bits/8] |= Byte(v<<(bits%8));
        ++bits;
    }
    int get(int j) const { return (bytes[j/8]>>(j%8))&1; }
};
struct UF {
    std::vector<int> parent;
    std::vector<Byte> parity;
    void init(int n) {parent.assign(n,-1); parity.assign(n,0);}
    int root(int x) {
        while(parent[x]>=0) {
            const int p=parent[x]; if(parent[p]<0) return p;
            x=parent[x]=parent[p];
        }
        return x;
    }
    void merge_roots(int a,int b) {
        if(a==b) return;
        parent[a]+=parent[b]; parent[b]=a; parity[a]^=parity[b];
    }
    void unite(int u,int v) {
        int a=root(u), b=root(v); if(parent[a]>parent[b]) std::swap(a,b);
        merge_roots(a,b);
    }
};
struct Edge {int offset,u,v;};
struct Geometry {
    int n,L,m,k,sizeA,sizeB,sizeG;
    std::vector<Edge> A,B,G;
    Geometry(int N,int W):n(N),L(W),m(N/2),k(W+1),sizeA(k+m*(L-1)),
        sizeB(k+(n-m-1)*(L-1)),sizeG(2+n*(L-1)) {
        require(n>=3 && n<=max_n && L>=2 && L<=n);
        auto node=[&](int y,int x,bool upper,bool global){
            if(x<0) return 0;
            if(x==L-1) return global?1:L;
            if(global) return 2+y*(L-1)+x;
            if(y==m) return x+1;
            return k+(upper?y:y-m-1)*(L-1)+x;
        };
        for(int y=0;y<n;++y) {
            bool upper=y<m;
            auto add=[&](int off,int y0,int x0,int y1,int x1){
                int stride=2*n-1;
                (upper?A:B).push_back({(upper?y:y-m)*stride+off,node(y0,x0,upper,false),node(y1,x1,upper,false)});
                if(L==n) G.push_back({y*stride+off,node(y0,x0,upper,true),node(y1,x1,upper,true)});
            };
            for(int x=0;x<L;++x) add(x,y,x-1,y,x);
            if(y+1<n) for(int x=0;x<L-1;++x) add(n+x,y,x,y+1,x);
        }
    }
};
struct Engine {
    Geometry g;
    UF upper,contact,lower,global;
    explicit Engine(int n,int L):g(n,L){}
    // Each argument is owned by Alice. Geometry and wire ordering are public.
    Packet send(const Byte* flags,const Byte* syndrome,const Byte* mask) {
        const int k=g.k,w=g.L-1;
        upper.init(g.sizeA); contact.init(k);
        for(int y=0;y<g.m;++y)
            std::memcpy(upper.parity.data()+k+y*w,syndrome+y*(g.n-1),w);
        // Ascending-edge anchored spanning forest. All edges outside that
        // basis are set to one, matching the descending-submask baseline.
        for(const Edge& e:g.A) if(flags[e.offset]) {
            int a=upper.root(e.u), b=upper.root(e.v);
            if(a==b) continue;
            if(a<k && b<k) {
                upper.parity[a]^=1; upper.parity[b]^=1;
                contact.unite(a,b);
            } else {
                if(b<k || (a>=k && upper.parent[b]<upper.parent[a])) std::swap(a,b);
                upper.merge_roots(a,b);
            }
        }
        std::array<int,max_n+1> last;
        std::array<Byte,max_n+1> in{},out{};
        last.fill(-1);
        for(int j=0;j<k;++j) {
            int r=contact.root(j);
            if(last[r]>=0) {in[j]=1;out[last[r]]=1;}
            last[r]=j;
        }
        Packet msg;
        for(int j=0;j<k;++j) {msg.push(in[j]);msg.push(out[j]);}
        msg.push(upper.parity[0]);
        for(int j=1;j<g.L;++j) msg.push(upper.parity[j]^mask[j-1]);
        require(msg.bits==3*g.L+2); // checked on every actual emission
        return msg;
    }
    void read_lower(const Byte* flags,const Byte* checks) {
        const int k=g.k,w=g.L-1;
        lower.init(g.sizeB);
        for(int y=0;y<g.n-g.m-1;++y)
            std::memcpy(lower.parity.data()+k+y*w,checks+y*(g.n-1),w);
        for(const Edge& e:g.B) if(flags[e.offset]) lower.unite(e.u,e.v);
    }
    int lower_vote() {
        int left=lower.root(0);
        for(int j=1;j<g.k;++j) if(lower.root(j)==left) return 2;
        return lower.parity[left];
    }
    // The optional zero-bit control is read before processing the message.
    int receive(const Packet& msg,const Byte* flags,const Byte* checks,const Byte* half,int* local) {
        const int k=g.k;
        require(msg.bits==3*g.L+2);
        read_lower(flags,checks);
        if(local) *local=lower_vote();
        std::array<int,max_n+1> stack;
        int top=0;
        for(int j=0;j<k;++j) {
            if(msg.get(2*j)) {require(top>0);lower.unite(stack[--top],j);}
            if(msg.get(2*j+1)) stack[top++]=j;
        }
        require(top==0);
        for(int j=1;j<g.L;++j)
            lower.parity[lower.root(j)]^=msg.get(2*k+j)^half[j-1];
        int left=lower.root(0);
        return left==lower.root(g.L)?2:(msg.get(2*k)^lower.parity[left]);
    }
    int joint(const Byte* flags,const Byte* views,const Byte* mask) {
        const int w=g.n-1;
        global.init(g.sizeG);
        std::memcpy(global.parity.data()+2,views,g.n*w);
        for(int x=0;x<w;++x) global.parity[2+g.m*w+x]^=mask[x];
        for(const Edge& e:g.G) if(flags[e.offset]) global.unite(e.u,e.v);
        int left=global.root(0);
        return left==global.root(1)?2:global.parity[left];
    }
};
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API void* make_engine(int n,int L) {try{return new Engine(n,L);}catch(...){return nullptr;}}
API void drop_engine(void* p) {delete static_cast<Engine*>(p);}
API int local_one(void* ptr,const Byte* f,const Byte* s) {
    try{auto& e=*static_cast<Engine*>(ptr);e.read_lower(f,s);return e.lower_vote();}catch(...){return -1;}
}
API int emit_one(void* ptr,const Byte* f,const Byte* s,const Byte* a,Byte* out) {
    try{Packet m=static_cast<Engine*>(ptr)->send(f,s,a);std::memcpy(out,m.bytes.data(),(m.bits+7)/8);return m.bits;}catch(...){return -1;}
}
API int recv_one(void* ptr,const Byte* f,const Byte* s,const Byte* b,const Byte* wire,int bits) {
    try{require(bits>=0&&bits<=max_bits);Packet m;m.bits=bits;std::memcpy(m.bytes.data(),wire,(bits+7)/8);
        return static_cast<Engine*>(ptr)->receive(m,f,s,b,nullptr);}catch(...){return -1;}
}
// Output: exact posterior code, optional Bob-only code, actual wire length.
API int batch(void* ptr,int global_mode,int shots,const Byte* F,const Byte* V,const Byte* A,Byte* output) {
    try{
        Engine& e=*static_cast<Engine*>(ptr);
        const int n=e.g.n,w=n-1,m=e.g.m,offset=m*(2*n-1);
        for(int i=0;i<shots;++i,F+=n*(2*n-1),V+=n*w,A+=w,output+=3) {
            output[1]=0;output[2]=0;
            if(global_mode) {require(e.g.L==n);output[0]=Byte(e.joint(F,V,A));}
            else {
                Packet msg=e.send(F,V,A);
                require(msg.bits<=3*e.g.L+2);
                int local=0;
                output[0]=Byte(e.receive(msg,F+offset,V+(m+1)*w,V+m*w,e.g.L==n?&local:nullptr));
                output[1]=Byte(local);output[2]=Byte(msg.bits);
            }
        }
        return 0;
    }catch(...){return -1;}
}
