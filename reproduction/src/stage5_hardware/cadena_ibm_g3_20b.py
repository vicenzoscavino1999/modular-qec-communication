from src.stage5_hardware.sources import cache_dir
"""Virtual one-way partitions of real monolithic superconducting ibm_fez records. No physical inter-QPU link."""

import functools,hashlib,itertools,json,re,tarfile,urllib.request

from pathlib import Path

import numpy as np

import pymatching

from src.core.statistics import Blocks,analyze,compare

from src.stage5_hardware.g3_20b_kunlun_ibm import HERE,SEED,dump

IBM_FILES={'DESCRIPTION.txt':(2169,'8d0355ab1902dec67cefcd0100bc7431'),'README.md':(4399,'a58ffbe6f6c86697d260e2fa9a5da3e6'),
           'ibm_fez.tar.gz':(9021652,'27ce2827dde0713a436179121bfd7173')}

API='https://zenodo.org/api/records/20768087'

def inputs(download=False):
    folder=cache_dir()/'datos_ibm';folder.mkdir(exist_ok=True)
    if download:
        api=json.load(urllib.request.urlopen(API,timeout=45))
        files={x['key']:x for x in api['files']}
    out={}
    for n,(size,md5) in IBM_FILES.items():
        p=folder/n;url=API+'/files/'+n+'/content'
        if download:
            v=files[n];assert v['size']==size and v['checksum']=='md5:'+md5
            url=v['links']['self']
        if not p.exists():
            if not download:raise FileNotFoundError(p)
            raw=urllib.request.urlopen(url,timeout=120).read()
            assert len(raw)==size and hashlib.md5(raw).hexdigest()==md5
            tmp=p.with_suffix('.partial');tmp.write_bytes(raw);tmp.replace(p)
        raw=p.read_bytes();assert len(raw)==size and hashlib.md5(raw).hexdigest()==md5
        digest=hashlib.sha256(raw).hexdigest()
        from src.common import load
        assert digest==load("hardware_kunlun_ibm")["sources"]["ibm"][n]["sha256"]
        out[n]=dict(bytes=size,md5=md5,sha256=digest,api_content=url)
    return out

def chain_plan(d,T):
    a=d//2
    stream=[]
    for j in reversed(range(a)):
        stream.append(('D',j))
        if j<a-1:stream.extend(('S',t*(d-1)+j) for t in range(T))
    return a,stream

@functools.lru_cache(maxsize=256)
def graph(w,T,missing):
    """Constrain the accumulated left data parity at an extra detector; right boundary free."""
    n=(w-1)*(T+1);M=pymatching.Matching();left=n;right=n+1
    def idx(j,t):return t*(w-1)+j
    for t in range(T+1):
        for j in range(w):
            u=left if j==0 else idx(j-1,t);v=right if j==w-1 else idx(j,t)
            M.add_edge(u,v,weight=1.,merge_strategy='smallest-weight')
    for t in range(T):
        for j in range(w-1):
            M.add_edge(idx(j,t),idx(j,t+1),weight=0. if t*(w-1)+j in missing else 1.)
    M.set_boundary_nodes({right})
    return M

def costs(final,history,available=None):
    n,w=final.shape;T=history.shape[1]
    if available is None:available=np.ones((T,w-1),bool)
    m=history*available[None,:,:];v=np.zeros((n,T+1,w-1),np.uint8)
    v[:,:T]=m
    if T>1:v[:,1:T]^=m[:,:-1]
    v[:,T]=final[:,1:]^final[:,:-1]^m[:,-1]
    syn=np.column_stack((v.reshape(n,-1),final[:,0]))
    model=graph(w,T,tuple(np.flatnonzero(~available.ravel()).tolist()))
    e0=model.decode_batch(syn,return_weights=True)[1]
    syn[:,-1]^=1;e1=model.decode_batch(syn,return_weights=True)[1]
    return np.column_stack((e0,e1))

def decision(c,tie):
    return np.where(c[:,0]==c[:,1],tie,c[:,1]<c[:,0]).astype(np.uint8),np.abs(c[:,0]-c[:,1])

def chain_protocol(final,history):
    """Data and history are the only private inputs; preparation is never an argument."""
    n,d=final.shape;T=history.shape[1];a,stream=chain_plan(d,T);B=final[:,a:];sb=history[:,:,a-1:]
    tie=B[:,-1]
    cA=costs(final[:,:a],history[:,:,:a-1]);vote=decision(cA,final[:,a-1])[0]
    # B owns the interfacial ancilla. With no A bit, both possible boundary terminal values are allowed.
    def ext(value):return costs(np.column_stack((value,B)),sb)
    c0=ext(np.zeros(n,np.uint8));c1=ext(np.ones(n,np.uint8));free=np.minimum(c0,c1)
    idx=np.arange(n)
    out={'zero':decision(free,tie),'vote':decision(np.where(vote[:,None],c1,c0),tie)}
    raw=final[:,a-1];out['raw1']=decision(np.where(raw[:,None],c1,c0),tie)
    # A label-even, single-bit local consistency test. Accepting local typicality fixes the anchor to the tested z.
    typical=np.all(final[:,:a]==final[:,:1],axis=1)&~np.any(history[:,:,:a-1],axis=(1,2))
    constrained=np.column_stack((c0[:,0],c1[:,1]))
    out['flag']=decision(np.where(typical[:,None],constrained,free) if a>1 else free,tie)
    bits={'zero':0,'vote':1,'flag':1,'raw1':1}
    budgets=[2**i for i in range(1,8) if 2**i<len(stream)]+[len(stream)]
    for budget in budgets:
        word=np.column_stack([final[:,j] if kind=='D' else history.reshape(n,-1)[:,j] for kind,j in stream[:budget]])
        packet=np.packbits(word,axis=1,bitorder='little')
        rx=np.unpackbits(packet,axis=1,count=budget,bitorder='little')
        left=min(j for kind,j in stream[:budget] if kind=='D')
        f=np.zeros((n,d-left),np.uint8);f[:,a-left:]=B
        s=np.zeros((n,T,d-left-1),np.uint8);s[:,:,a-1-left:]=sb
        available=np.zeros(s.shape[1:],bool);available[:,a-1-left:]=True
        for i,(kind,j) in enumerate(stream[:budget]):
            if kind=='D':f[:,j-left]=rx[:,i]
            else:
                t,x=divmod(j,d-1);s[:,t,x-left]=rx[:,i];available[t,x-left]=True
        name='global' if budget==len(stream) else 'b'+str(budget)
        if name=='global':
            assert np.array_equal(f,final) and np.array_equal(s,history) and available.all()
        out[name]=decision(costs(f,s,available),tie);bits[name]=budget
    if a==1:assert np.array_equal(out['global'][0],out['vote'][0]) and np.array_equal(out['global'][1],out['vote'][1])
    return out,bits

def test_chain():
    # Independent minimum-Hamming oracle for two terminal qubits, one parity ancilla and one cycle.
    for f0,f1,s in itertools.product(range(2),repeat=3):
        expected=[]
        for z in (0,1):
            opts=[]
            for x,y in itertools.product(range(2),repeat=2):
                opts.append((x!=z)+(y!=z)+(s!=(x^y))+(f0!=x)+(f1!=y))
            expected.append(min(opts))
        np.testing.assert_array_equal(costs(np.array([[f0,f1]],np.uint8),np.array([[[s]]],np.uint8))[0],expected)
    for d in [3,5,11]:
        z=np.array([0,1],np.uint8);final=np.repeat(z[:,None],d,axis=1)
        pred,_=chain_protocol(final,np.zeros((2,3,d-1),np.uint8))
        for y,_ in pred.values():np.testing.assert_array_equal(y,z)

def groups():
    """Stream one job at a time, never extract paths from tar."""
    with tarfile.open(cache_dir()/'datos_ibm'/'ibm_fez.tar.gz','r|gz') as t:
        current=None;members={}
        for obj in t:
            if obj.isdir():continue
            assert obj.isfile()
            parent,filename=obj.name.rsplit('/',1)
            if parent!=current:
                if members:yield current,members
                current=parent;members={}
            assert filename not in members
            members[filename]=t.extractfile(obj).read()
        if members:yield current,members

def ibm_job(name,files,i,quick):
    meta=json.loads(files['info.json']);d,T=meta['d'],meta['rounds'];nc=meta['n_chains'];n=meta['shots']
    assert meta['backend']=='ibm_fez' and meta['basis'] in 'XZ' and meta['logical_states']==[0,1]
    cal=json.loads(files['calibration.json'])
    coupling=cal['coupling_map']
    if isinstance(coupling,str):coupling=json.loads(coupling)
    links={tuple(sorted(e)) for e in coupling}
    qasm=[files['circuit_state'+str(s)+'.qasm'].decode() for s in (0,1)];chains=None
    for q in qasm:
        names=sorted(re.findall(r'bit\[\d+\] c_data_([\d_]+);',q));assert len(names)==nc
        if chains is None:chains=names
        assert chains==names
        seen=set()
        for ty,reg,num,phys in re.findall(r'c_(data|syndrome)_([\d_]+)\[(\d+)\]\s*=\s*measure\s+\$(\d+)',q):
            line=list(map(int,reg.split('_')));j=int(num);z=int(phys)
            assert reg in names and len(line)==len(set(line))==2*d-1
            assert all(tuple(sorted(u)) in links for u in zip(line,line[1:]))
            order=line[::2] if ty=='data' else line[1::2]
            assert z==order[j%len(order)] and (ty,reg,j) not in seen
            seen.add((ty,reg,j))
        assert len(seen)==nc*(d+T*(d-1))
    # Both preparation circuits must have the same register ordering. Decode without passing their labels.
    records=json.loads(files['bitstrings.json']);assert len(records)==2
    order=[];batch={};scores={};lens=[];bits=None;state_slices=[];calvals=[];measured_asym=[]
    for reg in chains:
        for qubit in map(int,reg.split('_')[::2]):
            vals={p['name']:p['value'] for p in cal['qubits'][qubit]}
            calvals.append([qubit,vals.get('prob_meas1_prep0'),vals.get('prob_meas0_prep1'),vals.get('readout_error')])
    for rec in records:
        meta2=rec['metadata'];assert meta2.get('D',d)==d and meta2['n_syndrome_rounds']==T and meta2['basis']==meta['basis']
        vals=rec['per_shot_cregs'];cdec=[];nr=min(n,24) if quick else n;raw_ones=[]
        for reg in chains:
            f=np.asarray(vals['c_data_'+reg][:nr],dtype=np.uint8);v=np.asarray(vals['c_syndrome_'+reg][:nr],dtype=np.uint8)
            assert f.shape==(nr,d) and v.shape==(nr,T*(d-1)) and np.all(f<2) and np.all(v<2)
            raw_ones.append(f.mean(axis=0).tolist())
            cdec_chain,bits=chain_protocol(f,v.reshape(nr,T,d-1));cdec.append(cdec_chain)
        label=int(meta2['logical_state']);order.append(label);lens.append(nr)
        state_slices.append(np.full(nr*nc,label,np.uint8));measured_asym.append(dict(state=label,final_fraction_one=raw_ones))
        for k in bits:
            batch.setdefault(k,[]).append(np.column_stack([out[k][0] for out in cdec]).ravel())
            scores.setdefault(k,[]).append(np.column_stack([out[k][1] for out in cdec]).ravel())
    assert sorted(order)==[0,1]
    if quick:
        digest=hashlib.sha256()
        for k in sorted(bits):
            digest.update(np.concatenate(batch[k]).astype('u1').tobytes());digest.update(np.concatenate(scores[k]).astype('<i4').tobytes())
        return dict(rows=sum(lens),chains=nc,raw_bits=bits['global'],decision_gap_sha256=digest.hexdigest()),None
    shot=np.repeat(np.arange(sum(lens)),nc);truth=np.concatenate(state_slices)
    blocks=Blocks(lens,[SEED,i,53]);tie=np.random.default_rng([SEED,i,9]).permutation(len(truth))
    st={};rows={}
    for k,b in bits.items():
        pred=np.concatenate(batch[k]);e=pred^truth
        rr,draw=analyze(e,np.concatenate(scores[k]),tie,shot,blocks,1);st[k]=(rr,draw)
        rows[k]=dict(bits=b,alpha=rr,postselection=compare(st[k],st[k],100,90),errors_by_preparation={str(z):int(e[truth==z].sum()) for z in order})
    pairs={f'{a}-{b}':{str(c):compare(st[a],st[b],c,c) for c in (100,90)} for a,b in itertools.combinations(bits,2)}
    return dict(info=meta,shots=sum(lens),chain_samples=len(truth),source=name,chain_names=chains,
        cut_at=d//2,wire_order=chain_plan(d,T)[1],qasm_measurement_map_verified=True,calibration_date=cal['last_update_date'],
        distance_missing_in_circuit_metadata=any('D' not in rec['metadata'] for rec in records),ordered_data_readout_calibration=calvals,terminal_ones_by_preparation=measured_asym,
        methods=rows,paired=pairs,bootstrap_strata=lens,block_size=[min(1000,n) for n in lens]),st

def pool(jobs):
    # Each snapshot retains its own quota, physical shot clusters and independent bootstrap stream.
    methods=['zero','vote','raw1','flag','global'];out={};stats={}
    for key in methods:
        rr={};ds={}
        for a in (100,90):
            n=sum(row['methods'][key]['alpha'][str(a)]['n'] for row,st in jobs)
            e=sum(row['methods'][key]['alpha'][str(a)]['block_errors'] for row,st in jobs)
            draws=sum(st[key][1][a]*row['methods'][key]['alpha'][str(a)]['n'] for row,st in jobs)/n
            rr[str(a)]=dict(n=n,block_errors=e,risk=e/n,ci95=np.quantile(draws[:,0],[.025,.975]).tolist(),mean_logical_risk=e/n)
            ds[a]=draws
        stats[key]=(rr,ds);out[key]=dict(alpha=rr,postselection=compare(stats[key],stats[key],100,90))
    pairs={f'{a}-{b}':{str(c):compare(stats[a],stats[b],c,c) for c in (100,90)} for a,b in itertools.combinations(methods,2)}
    return dict(snapshots=len(jobs),shots=sum(r['shots'] for r,_ in jobs),chain_samples=sum(r['chain_samples'] for r,_ in jobs),
                methods=out,paired=pairs)

def evaluate(quick=False,reuse=False):
    from src.stage5_hardware.g3_20b_kunlun_ibm import CACHE
    alljobs=[]
    for i,(name,files) in enumerate(groups()):
        cache=CACHE/'IBM';cache.mkdir(exist_ok=True);p=cache/f'{i:02}.json';q=cache/f'{i:02}.npz'
        if reuse and not quick and p.exists() and q.exists():
            row=json.loads(p.read_text(encoding='utf8'));assert row['source']==name
            with np.load(q) as saved:
                st={k:(m['alpha'],{a:saved[k+str(a)] for a in (90,100)}) for k,m in row['methods'].items()}
        else:
            row,st=ibm_job(name,files,i,quick)
            if not quick:
                dump(p,row);np.savez_compressed(q,**{k+str(a):st[k][1][a] for k in st for a in (90,100)})
        alljobs.append((row,st))
        if (i+1)%10==0:print('IBM',i+1,'/ 41',flush=True)
    assert len(alljobs)==41
    if quick:return dict(snapshot_smokes=41,chain_rows=sum(r['rows']*r['chains'] for r,_ in alljobs),digests=[r['decision_gap_sha256'] for r,_ in alljobs])
    total=pool(alljobs);assert (total['shots'],total['chain_samples'])==(164864,1099776)
    budgets=[0,1,2,4,8,16,32,64];cap_stats={};curve={}
    for cap in budgets:
        chosen=[]
        for row,st in alljobs:
            raw=row['methods']['global']['bits']
            key='zero' if not cap else 'vote' if cap==1 else 'global' if cap>=raw else 'b'+str(cap)
            chosen.append((row,st,key))
        alpha={};draws={}
        for a in (100,90):
            n=sum(r['methods'][k]['alpha'][str(a)]['n'] for r,_,k in chosen)
            e=sum(r['methods'][k]['alpha'][str(a)]['block_errors'] for r,_,k in chosen)
            v=sum(st[k][1][a]*r['methods'][k]['alpha'][str(a)]['n'] for r,st,k in chosen)/n
            alpha[str(a)]=dict(n=n,block_errors=e,risk=e/n,mean_logical_risk=e/n,ci95=np.quantile(v[:,0],[.025,.975]).tolist())
            draws[a]=v
        cap_stats[cap]=(alpha,draws)
        meanbits=sum(r['chain_samples']*r['methods'][k]['bits'] for r,_,k in chosen)/total['chain_samples']
        curve[str(cap)]=dict(alpha=alpha,actual_mean_bits=meanbits,postselection=compare(cap_stats[cap],cap_stats[cap],100,90))
    total['budget_curve']=curve
    total['budget_differences']={f'{a}-{b}':{str(c):compare(cap_stats[a],cap_stats[b],c,c) for c in (100,90)}
                                  for a,b in itertools.combinations(budgets,2)}
    config={}
    for r,_ in alljobs:
        m=r['info'];key=f"d{m['d']}_r{m['rounds']}_{m['basis']}"
        config[key]=pool([(row,st) for row,st in alljobs if all(row['info'][v]==m[v] for v in ('d','rounds','basis'))])
    return dict(total=total,configurations=config,snapshots=[r for r,_ in alljobs],intermediate_results='Each snapshot lists every budget; pool uses common protocols.',
        register_convention='Ascending register indices, reshape (rounds,d-1) as in authors mwpm_eval.py; QASM and physical couplers checked.')
