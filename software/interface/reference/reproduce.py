"""Verify the archived calculation. Use --full for the original path sums and shot replay."""
import argparse,subprocess,sys
from itertools import product
if not __debug__:raise RuntimeError('Run without -O')
from result import ROOT,compute,M,k,json,np,table,TARGET,Q

def small_seam():
    from geometry import pt,parity_decoder,cost
    # Exhaust all chains of the physical seam n=3, T=1, including both optimal classes in ties.
    m=pt.c.Memory(3,1)
    _,edges,_,_=pt.c.inspect(m)
    seam=pt.c.Strip(m,edges,3).local[0]
    assert len(seam.vertices)==4 and len(seam.edges)<16
    best={}
    for mask in range(1<<len(seam.edges)):
        c={seam.edges[j] for j in pt.c.bits(mask)}
        odd=pt.c.boundary(c)
        x=tuple(int(v in odd) for v in seam.vertices)+(pt.c.left(c),)
        best[x]=min(best.get(x,10**4),len(c))
    assert len(best)==32
    assert np.array_equal(cost(parity_decoder(seam),np.array(list(best),np.uint8)),list(best.values()))
    cases=0; protected=0
    def gap(x):
        return best[x[:-1]+(1-x[-1],)]-best[x]
    choices=[x for x in best if gap(x)>=0]
    for a,b,f in product(choices,choices,(0,1)):
        r=best[tuple(x^y for x,y in zip(a[:-1],b[:-1]))+(f,)]
        if gap(a)+gap(b)>2*r:
            assert a[-1]==(b[-1]^f)
            protected+=1
        cases+=1
    print('PASS small seam',1<<len(seam.edges),'chains,',cases,'cases,',protected,'protected')

def run(*args):
    subprocess.run([sys.executable,'-B','-u',*args],cwd=ROOT,check=True)
def main(full):
    run('reference_bound.py',*(['--full'] if full else []))
    if full:run('compare.py')
    ans=compute()
    assert ans==json.loads((ROOT/'result.json').read_text())
    small_seam()
    # Enumerate all possible totals of disagreements on M calibration blocks and a new block.
    mx=max(z if z-1<=k else 0 for z in range(M+2))
    assert mx==k+1 and table(31)+Q(mx,M+1)<TARGET
    if full:run('geometry.py')
    geo=json.loads((ROOT/'geometry.json').read_text())
    assert len(geo)==2
    for row,g in zip(ans['routes'],geo,strict=True):
        assert (row['W'],row['L'])==(g['W'],g['L'])
        assert g['blocks']==M and g['actual_flips']==row['window_vs_narrow_single']
        assert 0<=g['certified_by_gap_sum']<=g['changed_packets']-g['actual_flips']
        print('W',row['W'],'disagreements',row['differences'],'risk ceiling',row['upper_risk'])
    print('Exchangeable rule upper bound',ans['rule_bound'])
    print('PASS', 'full path counts, comparisons and geometry' if full else 'archived decisions and arithmetic')
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full',action='store_true')
    main(cli.parse_args().full)
