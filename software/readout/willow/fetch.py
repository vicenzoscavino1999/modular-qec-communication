"""Read public ZIP directory, then only requested members. No model fitting or raw data redistribution."""
import urllib.request,urllib.error,json,io,zipfile,time,struct,zlib,hashlib,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
HERE=Path(__file__).resolve().parent
INPUT=HERE/'inputs'
URL="https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content"
SIZE=5716907033
PREFIX='google_105Q_surface_code_d3_d5_d7/'
PRIOR='decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem'
HEADER = ('circuit_ideal.stim','metadata.json',PRIOR)
OBS = ('detection_events.b8','obs_flips_actual.b8')
def get(i,j):
    assert 0<=i<j<=SIZE
    for attempt in range(7):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={i}-{j-1}'})
            with urllib.request.urlopen(req,timeout=100) as r:
                if r.status!=206 or r.headers['Content-Range']!=f'bytes {i}-{j-1}/{SIZE}':
                    raise ValueError((i,j,r.status,r.headers.get('Content-Range')))
                data=r.read()
                if len(data)!=j-i:raise ValueError('partial response')
                return data
        except Exception as e:
            if attempt==6:raise
            if attempt>=2:print('retry',i,j,repr(e),flush=True)
            time.sleep(min(55,2**(attempt+1)))
class Catalog(io.RawIOBase):
    def __init__(self):self.pos=0
    def tell(self):return self.pos
    def seekable(self):return True
    def seek(self,x,whence=0):
        self.pos=(0,self.pos,SIZE)[whence]+x
        return self.pos
    def read(self,n=-1):
        first=self.pos
        self.pos=SIZE if n<0 else min(SIZE,self.pos+n)
        return b'' if self.pos<=first else get(first,self.pos)
def index():
    name=INPUT/'directory.json'
    INPUT.mkdir(exist_ok=True)
    if name.exists():return json.loads(name.read_text())
    with zipfile.ZipFile(Catalog()) as z:
        result={x.filename[len(PREFIX):]:[x.header_offset,x.compress_size,x.file_size,x.compress_type,x.CRC] for x in z.infolist()
                if x.filename.startswith(PREFIX+'d7_at_q6_7/') or x.filename.startswith(PREFIX) and '/' not in x.filename[len(PREFIX):]}
    name.write_text(json.dumps(result,indent=1),encoding='utf8')
    return result

TEST=(13,30,50,70,90,110,130,150,170,190,210,230,250)
def member(idx,name):
    assert name in idx and name.startswith("d7_at_q6_7/") and '..' not in name
    off,compressed,length,typ,crc=idx[name]
    target=INPUT/name
    if target.exists():
        data=target.read_bytes()
    else:
        # Local header, name and extra precede the compressed data.
        size=off+30+len((PREFIX+name).encode())+compressed
        last=next((x[0] for x in sorted(idx.values()) if x[0]>off),SIZE)
        raw=get(off,min(size+200,last))
        assert raw[:4]==b'PK\x03\x04'
        n,e=struct.unpack_from('<HH',raw,26)
        assert raw[30:30+n].decode()==PREFIX+name
        data=raw[30+n+e:30+n+e+compressed]
        assert typ in (0,8) and len(data)==compressed
        if typ==8:data=zlib.decompress(data,-15)
    assert len(data)==length and zlib.crc32(data)==crc,name
    if not target.exists():
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(data)
    return name,hashlib.sha256(data).hexdigest()

def fetch(group):
    idx=index()
    for b in 'XZ':
        assert sorted(int(k.split('/')[2][1:]) for k in idx if k.endswith('/metadata.json') and k.split('/')[1]==b)==[1,10,*TEST]
    if group!='reference':
        lock=json.loads((HERE/'selection.json').read_text())
        assert lock['h'] in (1,2,3,4) and lock['utc'] and tuple(lock['test_rounds'])==TEST
    keys=[]
    for T in ([10] if group!='reserved' else TEST):
        for b in 'ZX':
            take=(HEADER+(OBS if b=='Z' else ())) if group=='reference' else (HEADER+OBS if group=='reserved' else OBS)
            keys.extend(f'd7_at_q6_7/{b}/r{T:02d}/{x}' for x in take)
    with ThreadPoolExecutor(max_workers=4) as pool:
        todo=[pool.submit(member,idx,k) for k in keys]
        sha={}
        for j,job in enumerate(todo,1):
            k,d=job.result()
            sha[k]=d
            if j%10==0:print(group,j,'/',len(keys),flush=True)
    p=HERE/(group+'_hashes.json')
    if p.exists():assert json.loads(p.read_text())==sha
    else:p.write_text(json.dumps(sha,indent=2)+'\n',encoding='utf8')
    print(group,len(sha),'files verified',flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=['reference','anchor','reserved'])
    fetch(parser.parse_args().group)
