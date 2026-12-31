"""Recompute two exact one-sided confidence limits and the separate exchangeable rule."""
from reference_bound import ROOT, table, generic, Q, TARGET
import json,hashlib,sys,math
import numpy as np
from scipy.stats import beta

cfg=json.loads((ROOT/'design.json').read_text(encoding='utf8'))
assert hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest()=='f61a3895e3de22638f4e0ce270909f3e3aef8f2d35b538bda6bb7a570e7f5821'
M=len(cfg['seeds'])*cfg['group_size']
k=cfg['k']
assert M==100000 and k==380
alpha=Q(1,200)
SCALE=10**8
def accepted_upper(x,num,den=SCALE):
    # Exact binomial lower tail at p=num/den. No floating-point decision.
    assert 0<=x<M and 0<num<den
    b=den-num
    p=t=1
    for j in range(1,x+1):
        t,rem=divmod(t*(M-j+1)*num,j)
        assert rem==0
        p=p*b+t
    return alpha.denominator*p*pow(b,M-x)<=alpha.numerator*pow(den,M)
def upper(x):
    if x==M:return Q(1)
    u=math.ceil(SCALE*beta.ppf(float(1-alpha),x+1,M-x))
    assert accepted_upper(x,u)
    assert not accepted_upper(x,u-1)
    return Q(u,SCALE)
def compute():
    data=(ROOT/'decisions.bin').read_bytes()
    assert len(data)*8==5*M
    y=np.unpackbits(np.frombuffer(data,np.uint8),bitorder='little').reshape(-1,5)
    ub=table(31)
    spare=TARGET-ub
    # Pre-chosen threshold is conservative with respect to the CP target.
    assert Q(436,100000)<spare and accepted_upper(k,436,100000)
    net=ub+Q(k+1,M+1)
    assert net<TARGET
    out=dict(sha256=hashlib.sha256(data).hexdigest(),M=M,k=k,confidence=0.99,reference=float(ub),
             reference29=float(table(29)),available=float(spare),rule_bound=float(net),routes=[])
    for i,(w,l) in enumerate(cfg['windows']):
        ref,win,single=y[:,0],y[:,1+2*i],y[:,2+2*i]
        dis=ref^win
        x=int(dis.sum())
        d=upper(x)
        by_group=dis.reshape(len(cfg['seeds']),-1).sum(axis=1).astype(int).tolist()
        # Each disagreement can be assigned to a width change or a window change, but not both.
        a,b=single^ref,single^win
        n1,n2,both=map(lambda v:int(v.sum()),(a,b,a&b))
        assert x==n1+n2-2*both
        out['routes'].append(dict(W=w,L=l,differences=x,by_group=by_group,estimate=x/M,
                 upper_disagreement=float(d),upper_risk=float(min(Q(1),ub+d)),
                 below_target=bool(ub+d<TARGET),use_window=bool(x<=k),
                 narrow_single_vs_wide=n1,window_vs_narrow_single=n2,both=both))
    return out
if __name__=='__main__':
    ans=compute()
    text=json.dumps(ans,indent=2)+'\n'
    print(text,end='')
    f=ROOT/'result.json'
    if f.exists():assert f.read_text(encoding='utf8')==text
    else:f.write_bytes(text.encode('utf8'))
