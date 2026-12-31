"""Three one-block lossless codes. Lengths count all payload bits including termination."""
import bisect
import ctypes as ct
import math
from pathlib import Path
import subprocess
import sys
from functools import lru_cache
from replay import HERE, spec, np

N, SEAM, NC, STRIDE = 2880, 192, 729, 8192
BITS = [(math.comb(N, k)-1).bit_length() for k in range(N+1)]

@lru_cache(None)
def column(j):
    return [math.comb(i, j) for i in range(N)]

def choose(i, j):
    return column(j)[i] if j<=112 else math.comb(i,j)

def encode_positions(coords, seam, ranked):
    k = len(coords)
    word = k
    if ranked:
        rank = sum(choose(x,j) for j,x in enumerate(coords,1))
        word = (word << BITS[k]) | rank
        size = 12+BITS[k]
    else:
        for x in coords:
            word = (word << 12) | x
        size = 12+12*k
    body = (word << (-size%8)).to_bytes((size+7)//8, 'big')
    return seam + body, SEAM + size

def decode_positions(packet, ranked):
    # Byte rounding only stores a wire string locally. The 12-bit k determines its end.
    k = (packet[24]<<4) | (packet[25]>>4)
    width = BITS[k] if ranked else 12*k
    size = 12+width
    assert len(packet) == 24 + (size+7)//8
    bits = int.from_bytes(packet[24:], 'big') >> (-size%8)
    value = bits & ((1<<width)-1)
    coords = []
    if ranked:
        top = N
        for j in range(k,0,-1):
            if value == 0:
                coords.extend(range(j-1,-1,-1))
                break
            if j <= 112:
                i = bisect.bisect_right(column(j), value, 0, top)-1
            else:
                i = bisect.bisect_right(range(top), value, key=lambda x: math.comb(x,j))-1
            assert j-1 <= i < top
            coords.append(i)
            value -= choose(i,j)
            top = i
    else:
        for _ in range(k):
            coords.append(value & 4095)
            value >>= 12
    assert value==0 and len(coords)==k
    return packet[:24], coords, SEAM + size

def positions_roundtrip(src, ranked):
    wire = np.packbits(src[:,N:],axis=1)
    got = np.zeros_like(src)
    size = np.empty(len(src),dtype=np.uint32)
    for i,row in enumerate(src):
        coords = np.flatnonzero(row[:N]).tolist()
        packet, length = encode_positions(coords,wire[i].tobytes(),ranked)
        seam, locs, size[i] = decode_positions(packet,ranked)
        assert size[i] == length
        if locs:
            got[i,locs] = 1
        got[i,N:] = np.unpackbits(np.frombuffer(seam,dtype=np.uint8))
    return got,size

def predictors():
    grid = list(np.ndindex(6,15,32))
    index = {v:i for i,v in enumerate(grid)}
    def edge(u, last):
        return 0 if u==0 else (2 if u==last else 1)
    pred = np.empty((N,7),dtype=np.uint16)
    for i,(x,y,t) in enumerate(grid):
        for j,(dx,dy,dt) in enumerate(spec['deltas']):
            v = index.get((x-dx,y-dy,t-dt), N)
            assert v==N or v<i
            pred[i,j] = v
        pred[i,6] = 9*edge(x,5)+3*edge(y,14)+edge(t,31)
    return pred

def build(directory):
    directory = Path(directory)
    src = HERE/'arithmetic.cpp'
    if sys.platform != 'win32':
        lib = directory/'coding.so'
        cmd = ['c++','-O3','-std=c++17','-fPIC','-shared',str(src),'-o',str(lib)]
    else:
        lib = directory/'coding.dll'
        dev = Path('C:/Program Files (x86)')
        compiler = sorted((dev/'Microsoft Visual Studio'/'2022').glob('*/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe'))[-1]
        ms = compiler.parents[3]
        sdk = dev/'Windows Kits'/'10'
        ver = sorted(p.name for p in (sdk/'Include').iterdir() if (p/'um'/'windows.h').exists())[-1]
        inc = [ms/'include']+[sdk/'Include'/ver/k for k in ('ucrt','um','shared')]
        libs = [ms/'lib'/'x64']+[sdk/'Lib'/ver/k/'x64' for k in ('ucrt','um')]
        cmd = [str(compiler),'/nologo','/LD','/std:c++17','/EHsc','/O2','/MD','/utf-8']
        cmd += ['/I'+str(p) for p in inc]+[str(src),'/link','/OUT:'+str(lib)]
        cmd += ['/LIBPATH:'+str(p) for p in libs]+['kernel32.lib']
    subprocess.run(cmd,cwd=directory,check=True)
    return str(lib.resolve())

def load(lib):
    dll = ct.CDLL(lib)
    for name, num in [('train',3),('encode',5),('decode',5)]:
        f = getattr(dll,name)
        f.argtypes = [ct.c_int]+[ct.c_void_p]*num
        f.restype = ct.c_int
    return dll

def call(fn,n,*arrays):
    assert all(x.flags.c_contiguous for x in arrays)
    if fn(n, *(x.ctypes.data for x in arrays)) != 0:
        raise ArithmeticError('invalid arithmetic stream')

def fit(lib, src):
    assert src.dtype==np.uint8 and src.shape==(12288,N+SEAM) and src.max()<=1
    counts = np.zeros((27,NC,2),dtype=np.uint32)
    call(lib.train,len(src),predictors(),src,counts)
    assert int(counts.sum())==N*len(src)
    pooled = counts.sum(axis=0)
    freq = np.empty((27,NC),dtype=np.uint16)
    for i,j in np.ndindex(freq.shape):
        z,o = map(int,counts[i,j])
        a,b = map(int,pooled[j])
        den = 2*(a+b+1)
        num = 65536*(o*den+64*(2*b+1))
        den *= z+o+64
        freq[i,j] = min(65535,max(1,(num+den//2)//den))
    return freq

def entropy_roundtrip(lib,pred,freq,src,suffix_check=False):
    assert src.dtype==np.uint8 and src.shape[1]==N+SEAM and src.max()<=1
    assert freq.dtype==np.uint16 and freq.shape==(27,NC) and freq.min()>0
    assert pred.dtype==np.uint16 and pred.shape==(N,7)
    packets = np.zeros((len(src),STRIDE),dtype=np.uint8)
    emitted = np.empty(len(src),dtype=np.uint32)
    call(lib.encode,len(src),pred,freq,src,packets,emitted)
    used = np.empty_like(emitted)
    got = np.empty_like(src)
    call(lib.decode,len(src),pred,freq,packets,got,used)
    assert np.array_equal(emitted,used)
    if suffix_check:
        # The decoder must work without the encoder revealing a stopping time.
        end = emitted[:,None]+np.arange(30)
        np.bitwise_or.at(packets,(np.arange(len(src))[:,None],end//8),128>>(end%8))
        check = np.empty_like(src)
        call(lib.decode,len(src),pred,freq,packets,check,used)
        assert np.array_equal(emitted,used) and np.array_equal(got,check)
    return got, used
