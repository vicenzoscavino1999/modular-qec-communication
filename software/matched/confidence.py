"""Fig. 3c,d and Supplementary Note 8. All fits use the first 40% in file order."""
import hashlib, json, os
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

if not __debug__:
    raise RuntimeError("Enable Python assertions.")
HERE = Path(__file__).resolve().parent
REF = json.loads((HERE.parent/"data/results_soft_boundary.json").read_bytes())["cells"]
INTERVALS = json.loads((HERE/"intervals.json").read_bytes())
K={'willow':('d7_at_q6_7/Z/r10',11,50000),'stim':('stim_p005',12,200000)}
S='S2-sparse'
H='Hard'
C='CalAB'

def features(b,a=None):
    # B receives only the midpoint of A's quantization bin.
    b=np.clip(b,0,32)
    v=np.column_stack((np.ones(len(b)),b/4,np.exp(-b/2)))
    if a is None: return v
    u=np.column_stack((a/4,np.exp(-a/2)))
    return np.column_stack((v,(v[:,:,None]*u[:,None,:]).reshape(len(b),-1)))
def logistic(x,y):
    # Unit quadratic penalty, excluding the intercept.
    reg=np.ones(x.shape[1]);reg[0]=0.
    def loss(t):
        z=x@t
        return np.logaddexp(0,z).sum()-y@z+.5*(reg*t)@t, x.T@(expit(z)-y)+reg*t
    fit=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                 options={'gtol':1e-7,'ftol':1e-14,'maxiter':600,'maxcor':20})
    assert fit.success and np.max(abs(fit.jac))<.05,(fit.message,fit.jac)
    return fit.x
def load_cell(name):
    key,k,n=K[name]
    with np.load(HERE/(name+'.npz'),allow_pickle=False) as z:
        d=dict(z)
    ref=REF[key]
    assert int(d['bits'])==k and len(d['y'])==n and d['qa'].max()<2**k
    assert hashlib.sha256(d['y'].tobytes()).hexdigest()==ref['labels_sha256']
    assert ref['methods'][S]['bits']==ref['methods'][H]['bits']+k
    for m,u in ref['methods'].items():
        assert hashlib.sha256(d['p_'+m].tobytes()).hexdigest()==u['pred_sha256']
        idx=np.lexsort((d['tie'],-d['g_'+m]))
        for a in ['100','90']:
            ids=idx[:u[a]['accepted']]
            assert (d['p_'+m][ids]!=d['y'][ids]).sum()==u[a]['errors']
    return d,ref
def order(score,tie):
    return np.lexsort((tie,-score))
def keep(score,tie):
    z=np.zeros(len(tie),bool);z[order(score,tie)[:9*len(tie)//10]]=True;return z
def decomposition(p,sc,y,tie,m):
    e=(p[m]!=y);z=(p[S]!=y)
    a=keep(sc[m],tie);b=keep(sc[S],tie)
    both=a&b;old=a&~b;new=b&~a
    def n(x):return int(x.sum())
    def changes(q):
        return dict(N=n(q),flips=n((p[m]!=p[S])&q),fixed=n(e&~z&q),broken=n(~e&z&q),
                    net=n(e&q)-n(z&q))
    dec=dict(common=changes(both),all=changes(np.ones_like(a)),old_selection=changes(a),new_selection=changes(b),
             dropped=n(old),added=n(new),old_errors_dropped=n(e&old),old_errors_added=n(e&new),
             errors_dropped=n(e&old),errors_added=n(z&new),
             gain_from_selection_first=n(e&a)-n(e&b),gain_from_decision_second=n(e&b)-n(z&b),
             gain_from_decision_first=n(e&a)-n(z&a),gain_from_selection_second=n(z&a)-n(z&b),
             gain_total=n(e&a)-n(z&b))
    assert dec['gain_total']==dec['gain_from_selection_first']+dec['gain_from_decision_second']==dec['gain_from_decision_first']+dec['gain_from_selection_second']==dec['common']['net']+dec['errors_dropped']-dec['errors_added']
    return dec

def evaluate(name):
    d,ref=load_cell(name)
    k,n=K[name][1:]
    nt=n*2//5
    b=d['g_Hard']
    a=(d['qa']+.5)*16/(1<<k)
    tr=slice(0,nt)
    ev=slice(nt,n)
    p={u:d['p_'+u][ev] for u in (H,S,'Conf4')}
    sc={u:d['g_'+u][ev] for u in p}
    y=d['y'][ev]
    tie=d['tie'][ev]
    target=(d['p_Hard'][tr]!=d['y'][tr]).astype(float)
    cap=8 if name=='willow' else 12
    coarse=(np.minimum((a*16/cap).astype(int),15)+.5)*cap/16
    for rule,margin in [('Cal4',coarse),(C,a)]:
        x=features(b,margin)
        fit=logistic(x[tr],target)
        sc[rule]=-(x[ev]@fit)
        p[rule]=p[H]
    assert np.array_equal(p['Conf4'],p[H])
    bits={u:ref['methods'][u]['bits'] for u in (H,S,'Conf4')}
    bits.update(CalAB=bits[S],Cal4=bits['Conf4'])
    rows={}
    for u in (H,C,S,'Conf4','Cal4'):
        bad=p[u]!=y
        rows[u]=[bits[u],int(bad.sum()),int((bad & keep(sc[u],tie)).sum())]
    orig=keep(sc[H],tie)
    changed=keep(sc['Conf4'],tie)
    err=p[H]!=y
    swaps=[int((changed&~orig&err).sum()),int((orig&~changed&err).sum())]
    dec=decomposition(p,sc,y,tie,C)
    report=[dec['common'][k] for k in ('N','fixed','broken')]
    report.extend(dec[k] for k in ('dropped','errors_dropped','errors_added'))
    report.extend(dec['all'][k] for k in ('fixed','broken'))
    expected={
      'willow': ([[100,2336,1241],[111,2336,1232],[111,1890,851]],1415,1232,
                 [546,372],[25978,205,37,1022,326,113,690,244]),
      'stim':   ([[176,3634,952],[188,3634,946],[188,3594,905]],1831,947,
                 [1086,207],[106705,6,3,1295,148,110,279,239])
    }
    assert ([rows[u] for u in (H,C,S)],rows['Conf4'][2],rows['Cal4'][2],swaps,report)==expected[name]
    assert bits[S]==bits[C]==bits[H]+k
    print(name, 'bits, all errors, retained errors:', *(rows[u] for u in (H,C,S)),flush=True)
    print(name, 'common, corrected, introduced, replacements, dropped/added errors, all corrected/introduced:',report)
    for m,u in [(C,H),(S,C)]:
        delta=(rows[m][2]-rows[u][2])/int(orig.sum())
        base=INTERVALS['cells'][name]['primary_and_controls'][m+' minus '+u]
        assert abs(delta-base['difference'])<1e-14
        print('Change (pp), 95% interval:',f'{100*delta:.3f}',[round(100*c,3) for c in base['ci95']])
    return rows

if __name__=='__main__':
    for name in K:
        evaluate(name)
    print('PASS matched risks and changed decisions (saved bootstrap intervals)')
