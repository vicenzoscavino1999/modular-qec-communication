"""Replay archived single-shot trajectories. Separate inputs on each side from test labels."""
import json,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'window'))
from model import Memory,pt,np,cfg,HASH,pairs
from protocol import Local,Route

def layout(m,st,side):
    owner=int(side==1)
    seq=st.local[side].vertices+st.ports[:192]
    assert len(seq)==4032
    locs=[(x,y) for x,y,t in seq if t==0]
    assert seq==[(x,y,t) for x,y in locs for t in range(32)]
    z=[]
    for t in range(31):
        row=[]
        for x,y in locs:
            k,=[i for i in m.meas[t,'Z',x,y] if m.rec_owners[i]==owner]
            row.append(k)
        z.append(row)
    assert all(max(x)<min(y) for x,y in zip(z,z[1:])) and max(z[-1])<min(m.final.values())
    keys={v:i for i,v in enumerate(m.xy)}
    end=set(m.final.values())
    checks=[[i for i in m.checks[keys[x,y,31]] if m.rec_owners[i]==owner and i in end] for x,y in locs]
    final=sorted(set(sum(checks,[])))
    assert len(final)==(262 if owner else 255)
    index={v:i for i,v in enumerate(final)}
    mask=np.full((126,4),len(final),np.uint16)
    for j,line in enumerate(checks):
        mask[j,:len(line)]=[index[i] for i in line]
    return np.array(z),np.array(final),mask

def measure(raw,layout):
    z,final,mask=layout
    def get(i):return (raw[:,i//8]>>(i%8).astype(np.uint8))&1
    return get(z),get(final)

def inputs(z,final,mask):
    out=np.zeros((len(z),32,126),np.uint8)
    out[:,0]=z[:,0]
    out[:,1:31]=z[:,:-1]^z[:,1:]
    padded=np.pad(final,((0,0),(0,1)))
    out[:,31]=np.bitwise_xor.reduce(padded[:,mask],axis=2)^z[:,-1]
    return out.transpose(0,2,1).copy().reshape(len(z),-1)

def save(out,rows,path):
    result=dict(**out,**{k:np.concatenate(v) for k,v in rows.items()})
    for v in rows.values():assert sum(map(len,v))==12288
    if path.exists():
        with np.load(path,allow_pickle=False) as q:
            assert set(q.files)==set(result)
            for k,v in result.items():assert np.array_equal(v,q[k]),k
        print('Replay matches',path.name,flush=True)
    else:np.savez_compressed(path,**result)
    print('SHA256',path.name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)

def main():
    m=Memory()
    l=Local(m,9);r=Route(m,l,7)
    st=m.strips[9]
    la,lb=layout(m.m,st,1),layout(m.m,st,-1)
    src=D/'base'/'inputs.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='500d287260210ef8d6863ced04eda4ca65e4273cd9f53c3fdea20e294e484370'
    with np.load(src,allow_pickle=False) as f:
        out={k:f[k] for k in f.files if k.startswith(('9bot','9pre','9seam','9tail','9top'))}
        development={k:f[k] for k in ('9_pkt','9_ref','9_win','9_raw','9_extended','truth')}
        assert np.array_equal(f['9_dest'],r.dest)
    out.update(dest=r.dest,maskA=la[2],maskB=lb[2],circuit=HASH)
    rows=[{},{}]
    for i,seed in enumerate(cfg['groups']):
        with np.load(D.parent/'window'/'results'/f'paired_{i+1}.npz',allow_pickle=False) as f:
            known={k:f[k] for k in ('truth','single','compact','forwarded','changed')}
        for j,(a,ap,b,bp,y,raw,hidden) in enumerate(m.sample(seed,6144,raw=True)):
            sl=slice(j*1024,(j+1)*1024)
            a0,ap0,b0,bp0=a[:,:3840],ap[:,:192],b[:,:3840],bp[:,:192]
            az,af=measure(raw,la)
            bz,bf=measure(raw,lb)
            for u,v,z,fin,lay in [(a0,ap0,az,af,la),(b0,bp0,bz,bf,lb)]:
                assert np.array_equal(inputs(z,fin,lay[2]),np.column_stack((u,v)))
            early,mask=l.earlier(np.ascontiguousarray(a0[:,l.past]))
            pre,ext,state=r.encode_past(ap0[:,r.past],early,mask)
            post,rawbuf=r.encode_final(state,a0[:,r.a_idx],ap0[:,r.p_idx])
            pkt=r.compact(pre,post)
            assert np.array_equal(pkt,r.forwarded(ext,rawbuf))
            up,down=pt.solve(l.dec,a0,b0,l.z)
            ref,full=pt.close(up,down,ap0,bp0,r.seam,r.K)
            label=r.receiver(pkt,down,bp0)
            assert np.array_equal(y,known['truth'][sl])
            ix=pairs.index((9,7))
            for key,val in [('compact',label),('forwarded',label),('single',ref),('changed',np.any(np.packbits(pkt,axis=1,bitorder='little')!=full,axis=1))]:
                assert np.array_equal(known[key][ix,sl],val)
            vals={'az':az,'af':af,'bz':bz,'bf':bf,'9_pkt':pkt,'9_ref':ref,'9_win':label,'9_raw':rawbuf,'9_extended':ext,'9_full':full,'truth':y}
            if j<3:
                for k in development:
                    assert np.array_equal(vals[k],development[k][i*3072+sl.start:i*3072+sl.stop])
            for k,v in vals.items():rows[j//3].setdefault(k,[]).append(v.copy())
        print('PASS raw Z readout, full detector arrays and window decisions',i+1,seed,flush=True)
    for vals,name in zip(rows,['development','heldout']):save(out,vals,D/(name+'.npz'))
def baseline():
    # Preserve the original prepare.py and the hashes in the timing records.
    import os, shutil, subprocess, tempfile
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        root=Path(tmp)
        window=D.parent/'window'
        shutil.copytree(window/'results',root/'base'/'results')
        for file in ('prepare.py','design.json'):
            shutil.copy2(D/'base'/file,root/file)
        subprocess.run([sys.executable,'-B','prepare.py'],cwd=root,check=True,
                       env=dict(os.environ,PYTHONPATH=str(window)))
        assert (root/'inputs.npz').read_bytes()==(D/'base'/'inputs.npz').read_bytes()
    print('PASS original inputs for the timing control')

if __name__=='__main__':
    baseline()
    main()
    for file,digest in [('development.npz','010f0c8797ff9cc692b4af6ee1b7cb220895b314f6a8ffefbb3f5dc1ae5a640b'),
                        ('heldout.npz','00e1d9f8ee32338dd8dc79cb93dfa15bcd64d22a623fa79ff6f2347c18b8438b')]:
        assert hashlib.sha256((D/file).read_bytes()).hexdigest()==digest
