"""Exact one-way erasure decoder for flagged erasures. Wire: (incoming,outgoing) per
contact, left frame, then masked seam parities. Bits are packed low first."""

from __future__ import annotations

import ctypes as ct

import hashlib

import os

from pathlib import Path

import subprocess

from functools import lru_cache

from dataclasses import dataclass

import numpy as np

from models.common import work
HERE = work()

WORK=HERE/'erasures'

SEED=31902065

def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED,*keys]))

@lru_cache(None)
def library():
    build=Path(os.environ['QEC_BUILD'])
    src=Path(__file__).with_name('erasures_3L2_kernel.cpp')
    name='kernel_'+hashlib.sha256(src.read_bytes()).hexdigest()[:14]
    build.mkdir(exist_ok=True)
    if os.name=='nt':
        dll=build/(name+'.dll')
        if not dll.exists():
            installations=[Path(os.environ[key])/'Microsoft Visual Studio' for key in ('ProgramFiles(x86)','ProgramFiles') if key in os.environ]
            setups=[p for base in installations for p in base.glob('*/*/VC/Auxiliary/Build/vcvars64.bat')]
            if not setups: raise RuntimeError('MSVC x64 Build Tools required to build the erasure kernel.')
            bat=build/'build_erasures.cmd'
            bat.write_text('@echo off\ncall "'+str(setups[0])+'" >nul\nif errorlevel 1 exit /b 1\ncl /nologo /std:c++17 /O2 /EHsc /LD /Fe:'+dll.name+' "'+str(src)+'"\n',encoding='utf8')
            subprocess.run(['cmd','/d','/c',bat.name],cwd=build,check=True,
                           env={**os.environ,'TEMP':str(build),'TMP':str(build),'VSCMD_SKIP_SENDTELEMETRY':'1'})
    else:
        dll=build/(name+'.so')
        if not dll.exists():subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(dll)],check=True)
    lib=ct.CDLL(str(dll))
    p=ct.c_void_p;i=ct.c_int
    for key,args,ret in [('make_engine',[i,i],p),('drop_engine',[p],None),
            ('local_one',[p,p,p],i),('emit_one',[p,p,p,p,p],i),('recv_one',[p,p,p,p,p,i],i),
            ('batch',[p,i,i,p,p,p,p],i)]:
        f=getattr(lib,key);f.argtypes=args;f.restype=ret
    return lib

@dataclass(frozen=True)
class Message:
    data:bytes
    nbits:int
    def __len__(self):return self.nbits
    def bits(self):return [(self.data[j//8]>>(j%8))&1 for j in range(self.nbits)]

def arr(v):
    return np.ascontiguousarray(v,dtype=np.uint8)

def ptr(v):
    return v.ctypes.data

class Protocol:
    def __init__(self,n,L):
        self.n,self.L=n,L
        self.lib=library();self.handle=self.lib.make_engine(n,L)
        if not self.handle:raise ValueError((n,L))
    def __del__(self):
        if getattr(self,'handle',None):self.lib.drop_engine(self.handle)
    def send(self,upper_flags,upper_checks,alice_half):
        n=self.n;m=n//2
        f,s,a=map(arr,(upper_flags,upper_checks,alice_half))
        if (f.shape,s.shape,a.shape)!=((m,2*n-1),(m,n-1),(n-1,)):raise ValueError('Alice view shape')
        out=np.empty((3*self.L+9)//8,np.uint8)
        bits=self.lib.emit_one(self.handle,ptr(f),ptr(s),ptr(a),ptr(out))
        if bits!=3*self.L+2:raise ValueError('Invalid emission')
        return Message(out.tobytes(),bits)
    def receive(self,lower_flags,lower_checks,bob_half,msg):
        n=self.n;m=n//2
        f,s,b=map(arr,(lower_flags,lower_checks,bob_half))
        if (f.shape,s.shape,b.shape)!=((n-m,2*n-1),(n-m-1,n-1),(n-1,)):raise ValueError('Bob view shape')
        if len(msg)!=3*self.L+2 or len(msg.data)!=(len(msg)+7)//8:raise ValueError('Invalid wire length')
        packet=np.frombuffer(msg.data,np.uint8)
        val=self.lib.recv_one(self.handle,ptr(f),ptr(s),ptr(b),ptr(packet),len(msg))
        if val not in (0,1,2):raise ValueError('Invalid wire topology')
        return val
    def local(self,lower_flags,lower_checks):
        f,s=map(arr,(lower_flags,lower_checks))
        if (f.shape,s.shape)!=((self.n-self.n//2,2*self.n-1),(self.n-self.n//2-1,self.n-1)):
            raise ValueError('Zero-bit view shape')
        val=self.lib.local_one(self.handle,ptr(f),ptr(s))
        if val not in (0,1,2):raise ValueError('Invalid local posterior')
        return val
    def global_wire(self,upper_flags,upper_checks,alice_half):
        flat=np.concatenate((upper_flags.ravel(),upper_checks.ravel(),alice_half))
        if flat.size!=global_bits(self.n):raise ValueError('Global wire length')
        return Message(np.packbits(flat,bitorder='little').tobytes(),flat.size)
    def receive_global(self,lower_flags,lower_checks,bob_half,msg):
        n=self.n;m=n//2;w=n-1
        if len(msg)!=global_bits(n):raise ValueError('Global wire length')
        stream=np.unpackbits(np.frombuffer(msg.data,np.uint8),bitorder='little',count=len(msg))
        f_end=m*(2*n-1);s_end=f_end+m*w
        flags=np.concatenate((stream[:f_end].reshape(m,2*n-1),lower_flags))[None]
        views=np.concatenate((stream[f_end:s_end].reshape(m,w),bob_half[None],lower_checks))[None]
        return int(self.batch(flags,views,stream[s_end:][None],joint=True)[0,0])
    def batch(self,F,V,A,joint=False):
        n=self.n;S=len(F)
        if (F.shape,V.shape,A.shape)!=((S,n,2*n-1),(S,n,n-1),(S,n-1)):raise ValueError('Batch shape')
        if not all(v.dtype==np.uint8 and v.flags.c_contiguous for v in (F,V,A)):raise ValueError('Contiguous byte views required')
        out=np.empty((S,3),np.uint8)
        if self.lib.batch(self.handle,int(joint),S,ptr(F),ptr(V),ptr(A),ptr(out)):raise RuntimeError('Decoder invariant')
        if not joint and not np.all(out[:,2]==3*self.L+2):raise AssertionError('Per-shot wire bound')
        return out

def draw(n,t_code,count,rand):
    # One exact discrete uniform encodes both Bernoulli(t) erasure and fair replacement.
    u=rand.integers(0,2000,size=(count,n,2*n-1),dtype=np.uint16)
    flags=arr(u<2*t_code)
    e=u<t_code;h=e[:,:,:n];v=e[:,:-1,n:]
    s=h[:,:,:-1]^h[:,:,1:];s[:,:-1]^=v;s[:,1:]^=v
    a=rand.integers(0,2,size=(count,n-1),dtype=np.uint8)
    s[:,n//2]^=a.astype(bool)   # central row now contains only Bob's share
    y=np.bitwise_xor.reduce(h[:,:,0],axis=1)
    return flags,arr(s),a,arr(y)

def lengths(n):
    return [max(2,n//4),max(2,n//2),n]

def global_bits(n):
    return (n//2)*(2*n-1)+(n//2)*(n-1)+n-1
