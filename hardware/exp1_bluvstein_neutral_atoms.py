"""Virtual left/right cuts of Bluvstein et al. ternary hardware records; no training."""
import sys,time,json,hashlib,itertools
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np,stim
from sources import ROOT,fetch,sha,dump
from exp2_soft_boundary_willow_stim import F,pack,unpack,digest
from stats_hw import summarize,summary
from ldpc import BpOsdDecoder
from scipy.sparse import csc_matrix

DATA=ROOT/'sources/bluvstein'
def circuit_data(d,b,corner):
    sys.path.insert(0,str(DATA))
    from noise_model import NoiseModel
    from memory import MemorySimulator
    from surface_code import SurfaceCode
    sim=MemorySimulator(NoiseModel(NoiseModel.DEFAULT_NOISE_PARAMS),d,b,4,quadrant=corner)
    c=stim.Circuit('\n'.join(map(str,sim.lc.cleanse_custom_instrs().instructions)))
    line=np.arange(d*d).reshape(d,d)
    line=line[d//2,:] if b=='X' else line[:,d//2]
    c.append('OBSERVABLE_INCLUDE',[stim.target_rec(int(i)-d*d) for i in line],0)
    sc=SurfaceCode(d=d);xy={q:(i%d,i//d) for i,q in enumerate(sc.data_indices)}
    for q,quad in sc.support.items():
        choices={(xy[v][0]+(.5 if k%2==0 else -.5),xy[v][1]+(.5 if k<2 else -.5)) for k,v in enumerate(quad) if v is not None}
        assert len(choices)==1;xy[q]=choices.pop()
    mapping=[];meas=[];rounds=[];coords=[]
    for inst in c:
        if inst.name=='M':
            rnd=len(meas)//(d*d-1)
            targets=[v.value for v in inst.targets_copy()]
            meas.extend(targets);rounds.extend([rnd]*len(targets))
        if inst.name=='DETECTOR':
            ids=[len(meas)+v.value for v in inst.targets_copy()]
            anc=[i for i in ids if meas[i] in sc.ancilla_indices]
            assert len({meas[i] for i in anc})==1
            coords.append((*xy[meas[anc[0]]],max(rounds[i] for i in ids)))
            mapping.append(ids)
    n=len(meas)
    basis=np.eye(n,dtype=bool)
    conv=c.compile_m2d_converter()
    ref_s,ref_y=conv.convert(measurements=np.zeros((1,n),bool),separate_observables=True)
    H,Y=conv.convert(measurements=basis,separate_observables=True)
    H=(H^ref_s).astype(np.uint8);Y=(Y^ref_y).ravel().astype(np.uint8)
    chk=np.zeros_like(H)
    for j,ids in enumerate(mapping):chk[ids,j]=1
    assert np.array_equal(H,chk) and np.array_equal(np.flatnonzero(Y),n-d*d+line)
    assert H.sum(axis=1).max()<=2 and c.num_detectors==4*(d*d-1)
    dm=c.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True)
    edges=F.components(dm)
    xyz=np.array(coords)
    flags=np.array([xy[q] for q in meas])
    return c,conv,H,Y,dm,edges,xyz,flags
def sector_cost(model,v):
    assert not model.generic
    p,g=model.solve(v);_,w=model.free.run(v);w=w/F.SCALE
    return p,np.column_stack((np.where(p==0,w,w+g),np.where(p==1,w,w+g)))
def corrected(cost,par):
    return np.where(par[:,None].astype(bool),cost[:,::-1],cost)
def masked_options(flags,H):
    """Enumerate the binary completion span exactly for each physical flag pattern."""
    nr=len(flags);prefix=np.packbits(flags,axis=1)
    uniques,inverse=np.unique(prefix,axis=0,return_inverse=True)
    pos=np.argsort(inverse,kind='stable');counts=np.bincount(inverse)
    for rows in np.split(pos,np.cumsum(counts)[:-1]):
        idx=np.flatnonzero(flags[rows[0]])
        delta=np.zeros((1,H.shape[1]),np.uint8)
        for i in idx:delta=np.concatenate((delta,delta^H[i]))
        # Lexicographically prefer the originally observed (zero-fill) completion on ties.
        span=len(delta)
        for j in range(0,len(rows),max(1,8192//span)):
            yield rows[j:j+max(1,8192//span)],delta
def global_flag(model,s,flags,H,Y):
    z=np.empty(len(s),np.uint8);g=np.empty(len(s));toggle=np.column_stack((H,Y))
    for rows,D in masked_options(flags,toggle):
        if len(D)==1:
            z[rows],g[rows]=model.solve(s[rows])
            continue
        v=(s[rows,None,:]^D[None,:,:-1]).reshape(-1,s.shape[1])
        par=np.tile(D[:,-1],len(rows));_,e=sector_cost(model,v)
        vals=corrected(e,par).reshape(len(rows),len(D),2).min(axis=1)
        ties=vals[:,1]==vals[:,0]
        z[rows]=np.where(ties,model.free.run(s[rows])[0][:,0],vals[:,1]<vals[:,0]);g[rows]=abs(vals[:,1]-vals[:,0])
    return z,g
def sender(f,a,h,flags,H,Y):
    has_a=H[:,f.alice_ids].any(axis=1)
    mat=np.column_stack((H[:,f.alice_ids],H[:,f.port_ids],Y))
    mat[~has_a]=0
    flags=flags&has_a
    z=np.empty((len(a),f.nbits),np.uint8)
    for rows,D in masked_options(flags,mat):
        n=a.shape[1];v=(a[rows,None,:]^D[None,:,:n]).reshape(-1,n)
        p,w=f.sender.run(v);pick=w.reshape(len(rows),len(D)).argmin(axis=1)
        z[rows]=p.reshape(len(rows),len(D),-1)[np.arange(len(rows)),pick]^D[pick,n:]
    z[:,:h.shape[1]]^=h
    return z
def receiver(f,word,b,j,flags,H,Y):
    u=word;v=np.column_stack((j,b));v[:,f._local_ports]^=u[:,:-1]
    ids=np.r_[f.seam_ids,f.bob_ids]
    mat=np.column_stack((H[:,ids],Y));flags=flags&mat.any(axis=1).astype(bool)
    z=np.empty(len(v),np.uint8);g=np.empty(len(v))
    for rows,D in masked_options(flags,mat):
        packet=pack(u[rows],f.nbits)
        if len(D)==1:
            z[rows],g[rows],_=f.receive(packet,b[rows],j[rows])
            continue
        vv=(v[rows,None,:]^D[None,:,:-1]).reshape(-1,len(ids))
        ok=f.receiver.feasible(vv);en=np.empty((len(vv),2))
        for sel,repair in ((ok,False),(~ok,True)):
            if not sel.any():continue
            batch=vv[sel];model=f.receiver
            if repair:
                model=f._repair_model()
                batch=np.column_stack((batch,np.zeros((len(batch),len(f.alice_ids)),np.uint8)))
            _,en[sel]=sector_cost(model,batch)
        e=corrected(en,np.tile(D[:,-1],len(rows))).reshape(len(rows),len(D),2).min(axis=1)
        winner=(e[:,1]<e[:,0])^u[rows,-1];ties=e[:,1]==e[:,0]
        if ties.any():
            rr=rows[ties];winner[ties]=f.receive(pack(u[rr],f.nbits),b[rr],j[rr],gap=False)[0]
        z[rows]=winner;g[rows]=abs(e[:,1]-e[:,0])
    return z,g
def hypergraph(c,H,Y):
    dm=c.detector_error_model(approximate_disjoint_errors=True)
    rates={}
    for op in dm.flattened():
        if op.type!='error':continue
        ds=set();f=0
        for t in op.targets_copy():
            if t.is_relative_detector_id():ds.symmetric_difference_update([t.val])
            if t.is_logical_observable_id():f^=1
        key=(tuple(sorted(ds)),f);q=op.args_copy()[0];r=rates.get(key,0);rates[key]=r+q-2*r*q
    physical=[(tuple(np.flatnonzero(row)),int(y)) for row,y in zip(H,Y)]
    for key in physical:
        if key!=((),0):rates.setdefault(key,0.)
    keys=[k for k in rates if k!=((),0)];index={k:i for i,k in enumerate(keys)}
    mat=np.zeros((H.shape[1]+1,len(keys)),np.uint8)
    for i,(ds,logical) in enumerate(keys):mat[list(ds),i]=1;mat[-1,i]=logical
    return mat,np.array([rates[k] for k in keys]),np.array([index.get(k,-1) for k in physical])
def bp_osd(c,s,flags,H,Y):
    tagged,base,idx=hypergraph(c,H,Y)
    checks,logical=tagged[:-1],tagged[-1]
    n=len(s);pred=np.empty(n,np.uint8);confidence=np.empty(n)
    assert np.all((base>0)&(base<.5))
    decoder=BpOsdDecoder(csc_matrix(checks),error_channel=base.tolist(),max_iter=100,
        bp_method='minimum_sum',ms_scaling_factor=.75,schedule='parallel',omp_thread_count=1,
        osd_method='osd_cs',osd_order=4)
    start=time.perf_counter();converged=0;iterations=0
    for i,syndrome in enumerate(s):
        rates=base.copy();flagged=idx[flags[i]];rates[flagged[flagged>=0]]=.5
        decoder.update_channel_probs(rates)
        used=np.flatnonzero(decoder.decode(syndrome))
        assert np.array_equal(np.bitwise_xor.reduce(checks[:,used],axis=1,initial=np.uint8(0)),syndrome)
        pred[i]=np.bitwise_xor.reduce(logical[used],initial=np.uint8(0))
        confidence[i]=-np.log((1-rates[used])/rates[used]).sum()
        converged+=int(decoder.converge);iterations+=int(decoder.iter)
    return pred,confidence,dict(seconds=time.perf_counter()-start,decode_calls=n,bp_converged=converged,
        mean_bp_iterations=iterations/n,max_iter=100,osd_order=4,osd_method='osd_cs',syndrome_checks=checks.shape[0],
        columns=checks.shape[1],max_fault_degree=int(checks.sum(axis=0).max()))
def protocols(m,c,conv,H,Y,dm,edges,xyz,loc,d,basis,seed):
    loss=m==2
    bits=(m==1)
    s=conv.convert(measurements=bits,separate_observables=True)[0].astype(np.uint8)
    assert basis in ('X','Z')
    axis=0 if basis=='X' else 1
    cut=(d-2)/2
    f=F.Frontier(dm,coordinates=xyz,cut_axis='xy'[axis],cut_coord=cut,band_side='low')
    half=F.Frontier(dm,coordinates=xyz,cut_axis='xy'[axis],cut_coord=cut,band_side='low',rho=.5)
    mask=np.random.default_rng(seed).integers(2,size=(len(s),len(f.seam_ids)),dtype=np.uint8)
    ownA=loc[:,axis]<=cut;ownB=~ownA
    geometry=dict(axis=f.axis,A=len(f.alice_ids),S=len(f.seam_ids),B=len(f.bob_ids),bits=f.nbits)
    if d==5:assert tuple(geometry[k] for k in ("A","S","B","bits"))==(29,19,48,24),geometry
    gm=F.Sector(f.N,edges);raw=len(f.alice_ids)+len(f.seam_ids)
    rows={};counts={};times={}
    def add(key,z,g,wire,start):
        rows[key]=(z,g);counts[key]=wire;times[key]=time.perf_counter()-start
    start=time.perf_counter();wire=pack(np.column_stack((s[:,f.alice_ids],mask)),raw);u=unpack(wire)
    full=np.zeros_like(s);full[:,f.alice_ids]=u[:,:len(f.alice_ids)];full[:,f.seam_ids]=u[:,len(f.alice_ids):]^(mask^s[:,f.seam_ids]);full[:,f.bob_ids]=s[:,f.bob_ids]
    z,g=gm.solve(full);add('Global bare',z,g,raw,start)
    start=time.perf_counter();flagwire=pack(loss[:,ownA].astype(np.uint8),int(ownA.sum()))
    flags=np.empty_like(loss);flags[:,ownA]=unpack(flagwire);flags[:,ownB]=loss[:,ownB]
    z,g=global_flag(gm,full,flags,H,Y);add('Global flagged',z,g,raw+flagwire.nbits,start)
    start=time.perf_counter();z,g,bp=bp_osd(c,full,flags,H,Y)
    add('Global BP+OSD flagged',z,g,raw+flagwire.nbits,start)
    for name,layout in [('Frontier',f),('Half',half)]:
        a=s[:,layout.alice_ids];b=s[:,layout.bob_ids]
        h=mask[:,np.searchsorted(f.seam_ids,layout.seam_ids)];j=h^s[:,layout.seam_ids]
        start=time.perf_counter();wire=layout.send(a,h);w=unpack(wire);z,g,_=layout.receive(wire,b,j)
        add(name+' bare',z,g,wire.nbits,start)
        hasA=H[:,layout.alice_ids].any(axis=1);hasB=H[:,np.r_[layout.seam_ids,layout.bob_ids]].any(axis=1)
        if name=='Frontier':
            start=time.perf_counter()
            shared=np.flatnonzero(ownA&((loc[:,axis]==cut)|hasB))
            w=sender(layout,a,h,loss&ownA,H,Y)
            packet=pack(np.column_stack((w,loss[:,shared])),layout.nbits+len(shared));w=unpack(packet)
            known=np.zeros_like(loss);known[:,ownB]=loss[:,ownB];known[:,shared]=w[:,layout.nbits:]
            receiverY=Y.copy();receiverY[ownA&hasA]=0
            z,g=receiver(layout,w[:,:layout.nbits],b,j,known,H,receiverY)
            add('Frontier flagged',z,g,packet.nbits,start)
        else:
            start=time.perf_counter();z,g=receiver(layout,w,b,j,loss&ownB,H,Y)
            add('Half B flags',z,g,wire.nbits,start)
    b=s[:,f.bob_ids];a=s[:,f.alice_ids];j=s[:,f.seam_ids]^mask
    locb={int(g):i for i,g in enumerate(f.bob_ids)}
    local=F.Sector(len(locb),[(tuple(locb[k] for k in uv if k in locb),flag,q) for uv,flag,q in edges])
    for flagged in (False,True):
        start=time.perf_counter()
        z,g=global_flag(local,b,loss&ownB,H[:,f.bob_ids],Y) if flagged else local.solve(b)
        suffix=' B flags' if flagged else ' bare'
        zero=pack(np.zeros((len(z),0),np.uint8),0);add('Zero'+suffix,z,g,zero.nbits,start)
        start=time.perf_counter();vote=pack(f.local_vote(a,mask)[:,None],1)
        add('Vote'+suffix,z^unpack(vote)[:,0]^j[:,0],g,1,start)
    clean=~loss.any(axis=1)
    for hard,flagged in [('Frontier bare','Frontier flagged'),('Global bare','Global flagged'),('Half bare','Half B flags'),('Zero bare','Zero B flags'),('Vote bare','Vote B flags')]:
        for index in (0,1):assert np.array_equal(rows[hard][index][clean],rows[flagged][index][clean])
    return rows,counts,dict(clean_invariance_shots=int(clean.sum()),ancilla_loss=int(loss[:,:4*(d*d-1)].sum()),data_loss=int(loss[:,4*(d*d-1):].sum()),
                            shots_with_loss=int(loss.any(axis=1).sum()),readouts_A=int(ownA.sum()),shared_ids=shared.tolist(),
                            ports=len(f.port_ids),seam_checks=len(f.seam_ids),computing_s=times,bp=bp,geometry=geometry,cut=cut,circuit_sha256=digest(str(c).encode()),dem_sha256=digest(str(dm).encode()))
def run_file(file):
    d=int(file.name[1]);b=file.name[3];q=file.stem.rsplit('_',1)[-1] if d==3 else None
    c,conv,H,Y,dm,edges,xyz,loc=circuit_data(d,b,q)
    with np.load(file,allow_pickle=False) as src:m=src['measurement_events'].astype(np.uint8)
    assert np.all(m<=2)
    pred,bits,meta=protocols(m,c,conv,H,Y,dm,edges,xyz,loc,d,b,sum(file.name.encode()))
    # Unblind only after every decoder has returned.
    with np.load(file,allow_pickle=False) as src:y=src['observable_flips'].astype(np.uint8)
    inferred=conv.convert(measurements=m==1,separate_observables=True)[1][:,0]
    assert np.array_equal(y,inferred)
    meta.update(n=len(y),matches=int(np.sum(y==inferred)),observable_sha256=digest(y),bits=bits)
    return pred,y,meta
def main():
    fetch('bluvstein');work=ROOT/'working';work.mkdir(exist_ok=True)
    rows={};files={};ratio={};boots={};ratio_ci={}
    sig=digest((sha(__file__)+sha(ROOT/'stats_hw.py')+sha(ROOT/'exp2_soft_boundary_willow_stim.py')+sha(F.__file__)+sha(DATA/'manifest.json')).encode())
    for d,b in itertools.product((3,5),'XZ'):
        records=[];ys=[];block=[];strata=[];metrics={}
        for j,path in enumerate(sorted(DATA.glob(f'd{d}_{b}_memory*.npz'))):
            cache=work/(path.stem+'_predictions.npz');audit=work/(path.stem+'_audit.json')
            if cache.exists() and audit.exists() and json.loads(audit.read_text())['config']==sig:
                meta=json.loads(audit.read_text());rr=np.load(cache);y=rr['y'];pred={k:(rr['z'+k],rr['s'+k]) for k in meta['bits']}
            else:
                pred,y,meta=run_file(path);meta['config']=sig
                np.savez_compressed(cache,y=y,**{'z'+k:v[0] for k,v in pred.items()},**{'s'+k:v[1] for k,v in pred.items()})
                dump(audit,meta)
            files[path.name]=meta;records.append(pred);ys.append(y);nb=(len(y)+999)//1000
            block.extend((np.arange(len(y))//1000+len(strata)).tolist());strata.extend([j]*nb);metrics=meta['bits']
            print(path.name,'complete',len(y),flush=True)
        y=np.concatenate(ys);z={k:np.concatenate([v[k][0] for v in records]) for k in metrics}
        sc={k:np.concatenate([v[k][1] for v in records]) for k in metrics}
        key=f'd{d}{b}';seed=10*d+ord(b)
        row,boots[key]=summarize(z,sc,y,np.random.default_rng(seed).permutation(len(y)),block,seed,
            [('Frontier flagged','Frontier bare'),('Frontier flagged','Global flagged'),('Global BP+OSD flagged','Global flagged'),('Global BP+OSD flagged','Global bare')],strata,T=4,return_draws=True)
        row['n']=len(y)
        for k,r in row['methods'].items():
            r['bits']=metrics[k];r['compression']=None if metrics[k]==0 else (metrics['Global bare'] if 'bare' in k else metrics['Global flagged'])/metrics[k]
        selected=[meta for name,meta in files.items() if name.startswith(f'd{d}_{b}_memory')]
        assert all(q['bits']==metrics for q in selected)
        ca=sum(q['ancilla_loss'] for q in selected);cd=sum(q['data_loss'] for q in selected);cl=sum(q['shots_with_loss'] for q in selected)
        row['loss']={k:dict(count=i,total=t,rate=i/t) for k,i,t in [('ancilla',ca,len(y)*4*(d*d-1)),('data',cd,len(y)*d*d),('any',cl,len(y))]}
        row['seam']=dict(contacts=selected[0]['ports'],frame=1,flags=len(selected[0]['shared_ids']))
        for k,r in row['methods'].items():
            r['global_bare_over_wire']=metrics['Global bare']/metrics[k] if metrics[k] else None
            r['global_flagged_over_wire']=metrics['Global flagged']/metrics[k] if metrics[k] else None
        row["geometry"]=selected[0]["geometry"]
        rows[key]=row
    for b in 'XZ':
        ratio[b]={};ratio_ci[b]={}
        for k in rows['d3'+b]['methods']:
            e3=rows['d3'+b]['methods'][k];e5=rows['d5'+b]['methods'][k]
            ratio[b][k]={a:e3[a]['epsilon']/e5[a]['epsilon'] if e3[a]['epsilon'] is not None and e5[a]['epsilon'] else None for a in ('100','90')}
            ratio_ci[b][k]={}
            for a in ('100','90'):
                v3,v5=(boots['d'+str(d)+b][k][a] for d in (3,5))
                assert np.all((v3<.5)&(v5>0)&(v5<.5))
                ratios=np.expm1(np.log1p(-2*v3)/4)/np.expm1(np.log1p(-2*v5)/4)
                ratio_ci[b][k][a]=np.quantile(ratios,[.025,.975]).tolist()
    result=dict(files=files,cells=rows,suppression=ratio,suppression_ci95=ratio_ci,
                source_manifest_sha256=sha(DATA/'manifest.json'),stim=stim.__version__,frozen_decoder_sha256=sha(F.__file__))
    dump(ROOT/'results_bluvstein.json',result)
    summary(rows,ROOT/'summary_bluvstein.txt')
    from stats_hw import report_notes
    report_notes(result,ROOT/'summary_bluvstein.txt',True)
if __name__=='__main__':main()

