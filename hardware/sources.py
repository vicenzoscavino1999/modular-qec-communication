"""Selective public archive retrieval. Only the requested members are decompressed."""
from pathlib import Path
import gzip, io, json, time, hashlib, zipfile, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent/'reproduction'
# Public reproduction at commit 7e854ba7af0410a2af05175c1e8f37268f164885.
PUBLIC_SHA={
    'src/core/frontier_2p1d.py':'c24a1c43417cf5ecb524086600ef529d44a4e7c0ddcc893452e57943b15daad9',
    'src/common.py':'b726b66dc7d2f837ee7f297a7c211420714f9cf72f494abe75f9c2ca3c7b682c',
    'src/stage4_circuit_2p1d/verificar_g3_19d.py':'4a8e0519b24b20c4dd72dbd379308e1b64c460f9b2ed9803665af2fa51305008',
    'data/hardware_willow.json.gz':'2aaa9c4d6a073043a638ad34310d02947e5d79d8a34196d71c8beafa79139053',
    'data/circuit_2p1d.json.gz':'ba1e56a9d90aa61b8ceb208d77a6a7fab505b6716444f0088af0a613d64dd07c'}
def public_record(name):
    return json.loads(gzip.decompress((PUBLIC/'data'/(name+'.json.gz')).read_bytes()))
CELLS = ['d7_at_q6_7/Z/r10','d5_at_q4_7/Z/r10','d5_at_q4_7/X/r10']
PRIOR = 'decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
def get(url,headers=None):
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers or {}),timeout=50) as r:
                if headers and 'Range' in headers:
                    assert r.status==206 and r.headers['Content-Range'].startswith('bytes ')
                    first,last=map(int,r.headers['Content-Range'].split()[1].split('/')[0].split('-'))
                    assert headers['Range']==f'bytes={first}-{last}'
                return r.read()
        except Exception:
            if i==4:raise
            time.sleep(1+i)
class Remote(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.pos=0
    def seek(self,x,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+x
        if self.pos<0:raise OSError('Negative seek')
        return self.pos
    def tell(self):return self.pos
    def seekable(self):return True
    def read(self,n=-1):
        end=self.size if n<0 else min(self.pos+n,self.size)
        if end<=self.pos:return b''
        start=self.pos;self.pos=end
        data=get(self.url,{'Range':f'bytes={start}-{end-1}'})
        assert len(data)==end-start
        return data
def fetch(kind):
    blue=kind=='bluvstein'
    record,key=(15685795,'Zenodo.zip') if blue else (13273331,'google_105Q_surface_code_d3_d5_d7.zip')
    folder=ROOT/'sources'/kind;folder.mkdir(exist_ok=True,parents=True)
    dest=folder/'manifest.json'
    if dest.exists():
        old=json.loads(dest.read_text());assert all(sha(folder/i)==v['sha256'] for i,v in old['files'].items());return old
    meta=json.loads(get(f'https://zenodo.org/api/records/{record}'))
    file=next(f for f in meta['files'] if f['key']==key)
    link=f'https://zenodo.org/api/records/{record}/files/{key}/content'
    z=zipfile.ZipFile(Remote(link,file['size']))
    wanted={'d3_metadata.npz','d5_metadata.npz','d5_X_memory.npz','d5_Z_memory.npz',
            'surface_code.py','surface_code_d3.py','noise_model.py','logical_circuit.py','memory.py','simulator.py','instruction.py','measurement_tracker.py'}
    wanted|={f'd3_{b}_memory_{q}.npz' for b in 'XZ' for q in ('ll','lr','ul','ur')}
    manifest=public_record('hardware_willow')['input_files'] if not blue else {}
    wanted_google={f'{cell}/{s}' for cell in CELLS for s in ('detection_events.b8','obs_flips_actual.b8','metadata.json','circuit_ideal.stim',PRIOR)}
    files={}
    for info in z.infolist():
        name=info.filename
        if '__MACOSX' in name:continue
        short=Path(name).name if blue else next((k for k in wanted_google if name.endswith('/'+k) or name==k),'')
        if short not in (wanted if blue else wanted_google):continue
        assert short not in files,short
        files[short]=info
    assert files.keys()==(wanted if blue else wanted_google),((wanted if blue else wanted_google)-files.keys(),z.namelist()[:30])
    def one(item):
        short,info=item;path=folder/short;path.parent.mkdir(parents=True,exist_ok=True)
        # Each worker reads one local header and compressed payload at its central-directory offset.
        import struct,zlib
        stream=Remote(link,file['size']);stream.seek(info.header_offset);head=stream.read(30)
        assert head[:4]==b'PK\x03\x04'
        nl,xl=struct.unpack_from('<HH',head,26);stream.seek(nl+xl,1)
        blob=stream.read(info.compress_size)
        data=zlib.decompress(blob,-15) if info.compress_type==8 else blob
        assert len(data)==info.file_size and zlib.crc32(data)==info.CRC
        digest=hashlib.sha256(data).hexdigest()
        if not blue:assert digest==manifest['/'.join(short.split('/')[:3])]['/'.join(short.split('/')[3:])]['sha256']
        path.write_bytes(data)
        return short,dict(member=info.filename,bytes=len(data),compressed=info.compress_size,sha256=digest)
    with ThreadPoolExecutor(6) as pool:out=dict(pool.map(one,files.items()))
    meta_out=dict(record=record,url=link,archive_checksum=file['checksum'],license=meta['metadata'].get('license'),files=out)
    # Verify downloaded members before installing the archived metadata.
    pinned=(ROOT/'provenance'/(kind+'.json')).read_bytes()
    recorded=json.loads(pinned)
    assert recorded['files']==files and recorded['record']==record
    assert recorded['archive_checksum']==meta_out['archive_checksum']
    dest.write_bytes(pinned)
    print(kind,len(files),'members saved',flush=True)
    return recorded
if __name__=='__main__':
    import sys
    fetch(sys.argv[1])

