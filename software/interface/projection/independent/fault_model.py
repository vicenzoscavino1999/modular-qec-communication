"""Independently reconstruct all Pauli influences from the frozen Stim text."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,hashlib,re,itertools
D=Path(__file__).resolve().parent
OFF=((1,0,0),(0,1,0),(0,0,1),(1,-1,0),(1,0,1),(0,1,-1))
N=31
def check():
    data=gzip.decompress((D/'circuit.stim.gz').read_bytes())
    assert hashlib.sha256(data).hexdigest()=='19495cb20629bda0d2310288d15f36fceacf72edebef5fbc949a15cc178ebe08'
    from stim import Circuit
    circuit=Circuit(data.decode())
    assert circuit.num_detectors==29760 and circuit.num_observables==1
    # Work backwards on the file itself. Symmetric difference of endpoint sets,
    # including a distinguished marker for the left boundary.
    rec=defaultdict(set)
    x=defaultdict(frozenset)
    z=defaultdict(frozenset)
    marker=(-1,-1,-1)
    read=-1
    units=Counter()
    linear=Counter()
    sites=alternatives=links=idles=0
    coord=[]
    for line in reversed(data.decode().splitlines()):
        if line.startswith(('DET','OBS')):
            head,body=line.split(')',1)
            a=marker if head.startswith('OBS') else tuple(map(int,head.split('(')[1].split(',')))
            if a!=marker:coord.append(a)
            for r in re.findall(r'rec\[(-\d+)\]',body):rec[int(r)].symmetric_difference_update([a])
            continue
        op,*w=line.split()
        i=int(w[0])
        if op=='M(0)':
            x[i]=frozenset(rec[read]);z[i]=frozenset();read-=1
        elif op=='H':x[i],z[i]=z[i],x[i]
        elif op=='R':x[i]=z[i]=frozenset()
        elif op=='I':
            idles+=1
            if idles==31*1861:
                # Before the first data idles: an X row flips the input and no detector.
                # Each of the first 30 data rows occupies 31+30 slots. Row 30 has 31.
                assert i==0
                for row in range(31):
                    diff=set()
                    for col in range(31):diff.symmetric_difference_update(x[61*row+col])
                    assert diff=={marker}
        elif op=='CX':
            j=int(w[1]);x[i]^=x[j];z[j]^=z[i]
        else:
            assert op in ['X_ERROR(0.001)','DEPOLARIZE1(0.001)','DEPOLARIZE2(0.001)','DEPOLARIZE2(0.01)']
            link='(0.01)' in op
            links+=int(link)
            gens=[x[i]] if op.startswith('X_') else [a for k in map(int,w) for a in (x[k],z[k])]
            resp=[frozenset()]
            for gen in gens:resp.extend([a^gen for a in resp])
            assert len(resp) in (2,4,16)
            sites+=1;alternatives+=len(resp)-1
            for sig,n in Counter(resp[1:]).items():
                if not sig:continue
                d=list(sig-{marker})
                if len(d)==1:
                    col,y,t=d[0]
                    assert col==(1 if marker in sig else 30)
                    d.append((0 if col==1 else 31,y,t))
                else:assert len(d)==2 and marker not in sig
                edge=tuple(sorted(d))
                (linear if link else units)[edge]+=n*(15//(len(resp)-1))
    assert links==31*61 and idles==31*1861 and alternatives==3906715
    assert sites==468877 and read==-61413 and not any(x.values()) and not any(z.values())
    coord=coord[::-1]
    assert len(coord)==len(set(coord))==29760
    # Cross-check graph support separately through the Stim undecomposed model.
    G=set()
    for ins in circuit.detector_error_model().flattened():
        if ins.type!='error':continue
        sig=ins.targets_copy()
        d=[coord[r.val] for r in sig if r.is_relative_detector_id()]
        parity=sum(r.is_logical_observable_id() for r in sig)
        if len(d)==1:
            col,y,t=d[0]
            assert col==(1 if parity else 30)
            d.append((0 if parity else 31,y,t))
        else:assert len(d)==2 and not parity
        G.add(tuple(sorted(d)))
    assert G==(set(units)|set(linear)) and len(G)==171121
    maxima=defaultdict(int)
    free=defaultdict(list)
    for e in G:
        a,u=e;dx,dy,dt=delta=tuple(j-i for i,j in zip(a,u))
        seam=u[1]==a[1]==15
        assert delta in OFF
        if a[0]==0 or u[0]==31:
            assert delta==(1,0,0)
            tag='rough';cap=68 if seam else 53
        elif sum(map(abs,delta))==2:
            tag='diagonal';cap=8
        elif dt:tag='time';cap=61 if seam else 46
        elif a[2]==0:tag='start';cap=60 if seam else 45
        elif a[2]==31:tag='last';cap=19
        else:tag='bulk';cap=49 if seam else 34
        assert units[e]<=cap,(e,units[e],cap)
        if linear[e]:
            assert seam and tag not in ('diagonal','last') and linear[e]<=8 and not (a[2]==31 and u[2]==31)
        maxima[tag+'_seam' if seam else tag]=max(maxima[tag+'_seam' if seam else tag],units[e])
        for i,j in [(a,u),(u,a)]:
            if i[0] in (0,31) or i[1]==15:continue
            if j[0] in (0,31) or j[1]==15:free[i].append(e)
    for a in coord:
        for dx,dy,dt in OFF:
            u=(a[0]+dx,a[1]+dy,a[2]+dt)
            if 1<=u[0]<=30 and 0<=u[1]<=30 and 0<=u[2]<=31:
                assert (((a,u) in G)==(not (dx and dy and a[2]==31)))
    for a,edges in free.items():
        end,=set(min(edges))-{a}
        if end[0] in (0,31):continue
        col,y,t=a
        wanted=(col,15,t) if y==16 else ((col-1,15,t) if t<31 else (col,15,t-1))
        assert end==wanted and y in (14,16)
    # The contraction identity is a coboundary identity on each physical edge.
    # Internal vertices must be included before cancellation in a complete chain.
    for a,u in G:
        assert ((a[0]==0)^(1<=a[0]<=8)^(1<=u[0]<=8))==(a[0]==8 and u[0]==9)
    return dict(sites=sites,links=links,idles=idles,paulis=alternatives,edges=len(G),local_caps=dict(sorted(maxima.items())),
                link_cap=max(linear.values()),free_vertices=len(free))
if __name__=='__main__':print(check())
