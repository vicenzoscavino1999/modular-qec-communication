import hashlib, io, json, os, zipfile, zlib
from pathlib import Path
import urllib.request as url
from models.common import ROOT, load
def cache_dir():
    cache=Path(os.environ.get("QEC_INPUTS",Path.home()/".cache"/"modular-qec")).resolve()
    if cache.is_relative_to(ROOT):raise ValueError("Select a hardware cache outside the distribution")
    return cache
WILLOW='https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content'
ZIP_SIZE=5716907033
TAG='09cc674091116ee898f8c8bbb2c9c57817e36f1c'
GITHUB='https://raw.githubusercontent.com/ZhideLu/Exp_BivariateBicycleCode/'+TAG+'/'
def request(address,limit,r=None):
    hdr={'User-Agent':'Modular-QEC-reproduction/1','Accept-Encoding':'identity'}
    if r:
        hdr['Range']=f'bytes={r[0]}-{r[1]}'
        address+=f'?range={r[0]}-{r[1]}'
    for attempt in range(3):
        try:
            with url.urlopen(url.Request(address,headers=hdr),timeout=20) as f:
                if r and (f.status!=206 or f.headers.get('Content-Range')!=f'bytes {r[0]}-{r[1]}/{ZIP_SIZE}'):
                    raise OSError('El servidor no entregó el rango ZIP solicitado')
                data=f.read(limit+1)
                if len(data)>limit or (r and len(data)!=limit):raise OSError('Longitud inválida')
                return data
        except OSError:
            if attempt==2:raise

def wrange(lo,hi):
    if hi-lo>16000000:raise ValueError('Rango ZIP excesivo')
    return request(WILLOW,hi-lo+1,(lo,hi))

class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos=0;self.tail=wrange(ZIP_SIZE-100000,ZIP_SIZE-1)
    def seekable(self):return True
    def seek(self,o,w=0):
        self.pos=(0,self.pos,ZIP_SIZE)[w]+o;return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        lo=self.pos;hi=ZIP_SIZE if n<0 else min(ZIP_SIZE,lo+n);self.pos=hi
        if hi<=lo:return b''
        if lo>=ZIP_SIZE-len(self.tail):return self.tail[lo-ZIP_SIZE+len(self.tail):hi-ZIP_SIZE+len(self.tail)]
        return wrange(lo,hi-1)
def fetch():
    from .ibm_chain import inputs, IBM_FILES
    pins=json.loads(Path(__file__).with_name("input_checksums.json").read_bytes())
    remote=None
    try:
        for rel, pin in pins.items():
            path=cache_dir()/"datos"/rel
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==pin["sha256"]:
                continue
            if "git_blob_sha1" in pin:
                raw=request(GITHUB+rel,pin["bytes"])
                assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==pin["git_blob_sha1"]
            else:
                if remote is None: remote=zipfile.ZipFile(RemoteZip())
                raw=remote.read(rel)
                assert "%08x"%zlib.crc32(raw)==pin["crc32"]
            assert len(raw)==pin["bytes"] and hashlib.sha256(raw).hexdigest()==pin["sha256"]
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(path.suffix+".part");tmp.write_bytes(raw);tmp.replace(path)
    finally:
        if remote is not None: remote.close()
    needed=any(not (cache_dir()/'datos_ibm'/key).is_file() for key in IBM_FILES)
    ibm=inputs(download=needed)
    assert all(v["sha256"]==load("hardware_kunlun_ibm")["sources"]["ibm"][k]["sha256"] for k,v in ibm.items())
    print("Verified",len(pins),"Willow/Kunlun inputs and",len(ibm),"IBM files")
