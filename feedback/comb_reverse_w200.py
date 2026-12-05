"""Exact two-message repetition comb on the published normalized rate grid."""
import json
import math
import os
import sys
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'reproduction'
sys.dont_write_bytecode=True
os.environ['PAPER3_WORK']=str(HERE)
sys.path.insert(0,str(ROOT))
from src.common import load
from src.stage3_comb_exact.peine_dp_exacto import constants, envelope, split_spec, split_cells

P=Q(1,10)
Q_ODD=2*P*(1-P)
assert Q_ODD==Q(9,50)


def selective(cells):
    """Integer cross-products and rational thinning for both target coverages."""
    cells=[(int(a),int(b)) for a,b in cells if a+b]
    total=sum(a+b for a,b in cells)
    full=Q(sum(min(a,b) for a,b in cells),total)
    ordered=sorted((Q(min(a,b),a+b),a+b,min(a,b)) for a,b in cells)
    # Merge identical posterior risks before thinning the boundary class.
    mass=err=0
    i=0
    while i<len(ordered):
        post,weight,loss=ordered[i];i+=1
        while i<len(ordered) and ordered[i][0]==post:
            weight+=ordered[i][1];loss+=ordered[i][2];i+=1
        if 10*(mass+weight)>=9*total:
            take=Q(9*total-10*mass,10*weight)
            assert 0<=take<=1 and mass+weight*take==Q(9,10)*total
            risk=(err+loss*take)/(Q(9,10)*total)
            assert 0<risk<=full
            return {'90':risk,'100':full},(post,take)
        mass+=weight;err+=loss
    raise AssertionError('Missing posterior atoms')


def counts(w):
    # j=|V|, i=|U xor V|. For fixed V there are C(w,i) candidate U words.
    a=P.numerator; h=P.denominator-a
    choose=[math.comb(w,j) for j in range(w+1)]
    atom0=[h**(2*w-l+1)*a**l for l in range(2*w+1)]
    atom1=[a**(2*w-l+1)*h**l for l in range(2*w+1)]
    total_by_j=[]
    for j in range(w+1):
        mult=choose[j]
        total_by_j.append((sum(mult*ci*atom0[j+i] for i,ci in enumerate(choose)),
                           sum(mult*ci*atom1[j+i] for i,ci in enumerate(choose))))
    assert sum(a+b for a,b in total_by_j)==P.denominator**(2*w+1)
    return choose,atom0,atom1,total_by_j


def cut(w,b):
    if b<2: return -1
    words=0
    for j in range((w-1)//2+1):
        nx=words+math.comb(w,j)
        if 1+2*nx>1<<(b-2): return j-1
        words=nx
    return (w-1)//2


def reverse_curve(w,budgets):
    choose,atom0,atom1,by_j=counts(w)
    hist=[0]*(2*w+1); prev=-1; data={}
    for b in sorted(budgets):
        k=cut(w,b)
        for kk in range(prev+1,k+1):
            for j in (kk,w-kk):
                for i,ci in enumerate(choose):
                    hist[i+j]+=choose[j]*ci
        prev=k
        ok=[(mult*atom0[l],mult*atom1[l]) for l,mult in enumerate(hist) if mult]
        esc=by_j[k+1:w-k]
        total=P.denominator**(2*w+1)
        assert sum(x+y for x,y in ok+esc)==total
        alphabet=1+2*sum(choose[:k+1])
        code_bits=(alphabet-1).bit_length()
        assert code_bits+(2 if b>=2 else 0)<=b
        if k<(w-1)//2 and b>=2: assert alphabet+2*choose[k+1]>1<<(b-2)
        riscos,tie=selective(ok+esc)
        data[b]=(riscos,k,code_bits,alphabet,tie,Q(sum(x+y for x,y in esc),total))
    return data


def small_word_check():
    for w in (3,4,5,6):
        budgets=list(range(w+5))
        expected=reverse_curve(w,budgets)
        for b in budgets:
            k=cut(w,b); obs={}
            for u,v in product(range(1<<w),repeat=2):
                j=v.bit_count(); l=j+(u^v).bit_count()
                key=(u,v) if min(j,w-j)<=k else (None,v)
                old0,old1=obs.get(key,(0,0))
                obs[key]=(old0+9**(2*w-l+1),old1+9**l)
            assert selective(obs.values())[0]==expected[b][0]


def forward_curve(w,budgets,gold):
    published={int(b):r for b,r in gold['budgets'].items()}
    policies={b:{a:(Q(row['results'][a]['rational']),row['policies'][a]['bits'],row['policies'][a]['k'])
                 for a in ('90','100')} for b,row in published.items()}
    extra={}
    for b in sorted(set(budgets)-set(published)):
        base=max(v for v in published if v<b)
        best=policies[base].copy()
        for k in range(-1,w+1):
            size=split_spec(w,P,k)['bits']
            if base<size<=b:
                if k not in extra:
                    extra[k]=selective(split_cells(w,P,k))[0]
                for a in best:
                    best[a]=min(best[a],(extra[k][a],size,k))
        policies[b]=best
    return policies


def realized(r):
    return D(r.numerator)/D(r.denominator)


def exponent(r,w):
    # Exact expression is log(denominator/numerator)/w; this is its Decimal value.
    return (D(r.denominator).ln()-D(r.numerator).ln())/w


def hbits(x):
    return -(x*x.ln()+(1-x)*(1-x).ln())/D(2).ln()


def ceiling(p,h,rho):
    bound=envelope(p,float(rho))['upper']
    # Independent 70-digit conservative enclosure. The derivative of h2 on the
    # positive brackets used here is finite; opposite endpoint tests certify the root.
    eps=D('1e-55')
    pp=realized(p); d=(1-2*pp)*((1-pp)/pp).ln()
    if rho==0: return bound,(d-eps,d+eps)
    if rho>=h: return bound,(2*d-eps,2*d+eps)
    x=D(str(envelope(p,float(rho))['inverse_entropy']))
    lo=max(D(0),x-D('1e-13')); hi=x+D('1e-13')
    target=h-rho
    assert (lo==0 or hbits(lo)+eps<target) and hbits(hi)-eps>target
    s=pp**2/(pp**2+(1-pp)**2)
    slope=(D('.5')-s)*((1-s)/s).ln()/2
    interval=(2*d-slope*hi-eps,2*d-slope*lo+eps)
    assert interval[0]-D('1e-14') < D(str(bound)) < interval[1]+D('1e-14')
    return bound,interval


def pack_risk(r,w):
    return dict(rational=str(r),decimal=format(realized(r),'.12E'),
                exponent=str(exponent(r,w)),exact_exponent='ln(denominator/numerator)/w')


def main():
    small_word_check()
    with localcontext() as ctx:
        ctx.prec=74
        h=D(constants(P)['H']); hp=hbits(realized(P))
        gold=load('comb_exact_dp')['homogeneous'][str(P)]['rows']
        rows=[]; first={}; crossings={}; forward_first={}; first_grid={}
        for w in (64,200):
            source=gold[str(w)]
            original={Q(int(k),100):int(b) for k,b in source['normalized_grid'].items()}
            grid=sorted(set(original)|{Q(i,40) for i in range(20,45)})
            def assign(x): return int(w*h*realized(x))
            assert all(assign(x)==b for x,b in original.items())
            grid_budgets={assign(x) for x in grid}
            budgets=set(range(max(grid_budgets)+1))
            reverse=reverse_curve(w,budgets)
            forward=forward_curve(w,budgets,source)
            joint={a:Q(r['rational']) for a,r in source['modes']['joint'].items()}
            silent={a:Q(r['rational']) for a,r in source['modes']['zero'].items()}
            previous=silent.copy()
            width_rows=[]
            requests=[(realized(x),assign(x),True,x in original) for x in grid]
            requests.extend((D(b)/(w*h),b,False,False) for b in budgets-grid_budgets)
            for x,b,requested,original_point in sorted(requests):
                rho=D(b)/w; actual=rho/h
                rev,k,bits,alphabet,tie,escape=reverse[b]
                nominal_bound,_=ceiling(P,h,h*x) if requested else ceiling(P,h,rho)
                effective_bound,iv=ceiling(P,h,rho)
                fwd=forward[b]
                for a in ('90','100'):
                    assert joint[a]<=rev[a]<=previous[a]<=silent[a]
                    assert joint[a]<=fwd[a][0]<=silent[a]
                previous=rev
                score=exponent(rev['90'],w)
                assert score+D('1e-55')<iv[0] or score-D('1e-55')>iv[1]
                entry=dict(w=w,x_requested=str(x),requested_grid=requested,original_grid=original_point,b=b,x_effective=str(actual),
                           rho_effective=str(rho),cutoff=k,rank_bits=bits,reply_bits=(2 if b>=2 else 0),
                           alphabet=str(alphabet),escape_probability=str(escape),
                           cutoff_posterior_90=str(tie[0]),thinning_90=str(tie[1]),
                           reverse={a:pack_risk(rev[a],w) for a in rev},
                           forward={a:{**pack_risk(fwd[a][0],w),'prefix_length':fwd[a][2],'bits_used':fwd[a][1]} for a in rev},
                           upper_one_way_nominal=nominal_bound,upper_one_way_effective=effective_bound,
                           upper_effective_interval=[str(z) for z in iv],
                           reverse_above_upper_effective_90=(score>iv[1]),
                           reverse_beats_forward_90=rev['90']<fwd['90'][0])
                rows.append(entry);width_rows.append(entry)
            below=[z for z in width_rows if D(z['x_effective'])<1]
            cross=[z for z in below if z['reverse_above_upper_effective_90']]
            crossings[w]=len({z['b'] for z in cross})
            first[w]=None if not cross else min(({'b':z['b'],'x_effective':z['x_effective']} for z in cross),key=lambda z:z['b'])
            grid_cross=[z for z in cross if z['requested_grid']]
            first_grid[w]=min((z['b'] for z in grid_cross), default=None)
            forward_first[w]={
                name:next(({'b':z['b'],'x_effective':z['x_effective']} for z in below if z['reverse_beats_forward_90'] and (name=='all_integer' or z['requested_grid'])),None)
                for name in ('all_integer','requested_grid')}
        result=dict(p=str(P),q=str(Q_ODD),h=str(h),h_p=str(hp),normalized_reverse_rate=str(hp/h),
                    grid='union of Extended Data Fig. 1b and 0.500:0.025:1.100; budget floor(w*h*x_requested) on requested points; remaining integer budgets are also evaluated',
                    coverage=['9/10','1'],finite_forward='best affordable public prefix split per coverage',
                    reverse_escape='receiver uses its V posterior; b<2 uses the silent receiver',
                    seed=None,computation='deterministic integer convolution and exact rational thinning',
                    first_subunit_crossing_90=first,first_requested_grid_crossing_90=first_grid,first_reverse_better_than_finite_forward_90=forward_first,subunit_crossing_budget_count=crossings,results=rows)
        (HERE/'results_comb_reverse_w200.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        lines=['Asymmetric comb, p=1/10; h=H2(9/50), H2(p)/h='+format(hp/h,'.9f'),
               'At each budget b, both protocols have exactly the stated coverage. Coding escapes use the local V posterior.',
               'One-way asymptotic ceiling concerns interior coverage. x_eff=b/(w*h). Exponents are in nats per rung.',
               'G = requested grid point; I = additional integer budget, displayed at its effective rate.',
               '    w  x_req    b   x_eff    k   reverse R90 (E90)         forward R90 (E90)         reverse R100 (E100)       forward R100 (E100)       upper_eff upper_req']
        for z in rows:
            def cell(method,a):
                r=z[method][a]
                return f"{D(r['decimal']):.5E} ({D(r['exponent']):.6f})"
            lines.append(f"{'G' if z['requested_grid'] else 'I'} {z['w']:3d} {D(z['x_requested']):6.3f} {z['b']:4d} {D(z['x_effective']):8.5f} {z['cutoff']:3d}   "+
                         '   '.join(cell(m,a) for a in ('90','100') for m in ('reverse','forward'))+
                         f"   {z['upper_one_way_effective']:.7f} {z['upper_one_way_nominal']:.7f}")
        for w in (64,200):
            lines.append(f'At 90% coverage, w={w}: {crossings[w]} distinct integer budgets exceed the one-way asymptotic ceiling at x_eff<1. First: {first[w]}.')
            lines.append(f'First strict advantage over the finite published forward family: {forward_first[w]}.')
        out='\n'.join(lines)+'\n'
        (HERE/'summary_comb_reverse_w200.txt').write_text(out,encoding='utf-8')
        print(f'{len(rows)} grid entries, first crossings {first}. PASS')


if __name__=='__main__':
    main()
