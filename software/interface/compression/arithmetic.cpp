// Static binary arithmetic code. Each block starts from the full 32-bit range.
// Decoder takes a packet and a shared table, never source bits or a packet length.
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
constexpr int N=2880, S=192, stride=8192;
constexpr u32 H=1u<<31, Q=1u<<30, MAX=std::numeric_limits<u32>::max();

// The missing predecessor has index N, whose state is always zero.
inline int context(const u16* p, const u8* state) {
    int c=p[6];
    for (int j=5; j>=0; --j) c=3*c+state[p[j]];
    return c;
}
inline u8 trit(u32 bit, int ctx) {
    return bit==0 ? 0 : (ctx%729==0 ? 1 : 2);
}
API int train(int count,const u16* pred,const u8* data,u32* hist) {
    for (int r=0;r<count;++r) {
        u8 state[N+1]={};
        for (int i=0;i<N;++i) {
            int ctx=context(pred+7*i,state);
            u8 b=data[r*(N+S)+i];
            ++hist[2*ctx+b];
            state[i]=trit(b,ctx);
        }
    }
    return 0;
}
inline void narrow(u32 lo,u32 hi,u16 ones,u32& cut) {
    // [lo,cut) is symbol zero and [cut,hi] is symbol one.
    cut=lo+u32(((u64(hi)-lo+1)*(65536u-ones))>>16);
}
inline int get(const u8* buf,int j) {
    return (buf[j/8]>>(7-(j%8)))&1;
}
API int encode(int count,const u16* pred,const u16* freq,const u8* data,u8* packets,u32* lengths) {
    for (int r=0;r<count;++r) {
        const auto* x=data+r*(N+S);
        auto* buf=packets+r*stride;
        int j=0, pending=0;
        auto put=[&](u32 bit){
            if (j%8==0) buf[j/8]=0;
            buf[j/8]|=u8(bit<<(7-j%8));
            ++j;
        };
        auto emit=[&](u32 bit){
            put(bit);
            while (pending>0) {put(1-bit); --pending;}
        };
        for (int i=0;i<S;++i) put(x[N+i]);
        u32 lo=0, hi=MAX;
        u8 state[N+1]={};
        for (int i=0;i<N;++i) {
            int ctx=context(pred+7*i,state);
            u32 cut;
            narrow(lo,hi,freq[ctx],cut);
            if (cut<=lo || cut>hi) return 1;
            if (x[i]) lo=cut; else hi=cut-1;
            state[i]=trit(x[i],ctx);
            for (;;) {
                u32 off;
                if (j+pending+3>=stride*8-32) return 2;
                if (hi<H) {emit(0); off=0;}
                else if (lo>=H) {emit(1); off=H;}
                else if (lo>=Q && hi<H+Q) {++pending; off=Q;}
                else break;
                lo=(lo-off)<<1;
                hi=((hi-off)<<1)|1u;
            }
        }
        // Choose a binary interval wholly inside the final interval.
        ++pending;
        emit(lo>=Q);
        lengths[r]=j;  // includes both termination bits and all deferred bits
    }
    return 0;
}
API int decode(int count,const u16* pred,const u16* freq,const u8* packets,u8* data,u32* used) {
    for (int r=0;r<count;++r) {
        const auto* buf=packets+r*stride;
        auto* x=data+r*(N+S);
        for (int i=0;i<S;++i) x[N+i]=u8(get(buf,i));
        u32 lo=0, hi=MAX, tag=0;
        int j=S;
        for (int k=0;k<32;++k) tag=(tag<<1)|get(buf,j++);
        u8 state[N+1]={};
        for (int i=0;i<N;++i) {
            int ctx=context(pred+7*i,state);
            u32 cut;
            narrow(lo,hi,freq[ctx],cut);
            if (tag<lo || tag>hi || cut<=lo || cut>hi) return 3;
            x[i]=u8(tag>=cut);
            if (x[i]) lo=cut; else hi=cut-1;
            state[i]=trit(x[i],ctx);
            for (;;) {
                u32 off;
                if (hi<H) off=0;
                else if (lo>=H) off=H;
                else if (lo>=Q && hi<H+Q) off=Q;
                else break;
                if (j>=stride*8) return 4;
                lo=(lo-off)<<1;
                hi=((hi-off)<<1)|1u;
                tag=((tag-off)<<1)|get(buf,j++);
            }
        }
        // 32-bit lookahead minus the two termination bits. Any suffix gives
        // the same output, including the next word of a concatenated stream.
        used[r]=j-30;
    }
    return 0;
}
