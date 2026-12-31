import numpy as np, pymatching
N,W=12000,288
def closure():
    a=pymatching.Matching()
    for j in range(192):
        x,t=divmod(j,16)
        if x==0:a.add_edge(192,j,weight=254,fault_ids=0)
        a.add_edge(j,193 if x==11 else j+16,weight=254)
        if t<15:a.add_edge(j,j+1,weight=255)
    a.set_boundary_nodes({192,193})
    return a

def raw(n):
    return np.zeros((n,128),np.uint8),np.zeros((2,n,16),np.int64),np.zeros((2,n,26),np.uint8)


def split(data):
    a=np.arange(W+N).reshape(4,-1)
    ids=np.r_[a[:,:72].ravel(),a[:,72:].ravel()]
    return [np.ascontiguousarray(x[ids]) if i<2 else x for i,x in enumerate(data)]

def perm(case,seed):
    return np.random.default_rng([seed,case[1],case[2],case[4]]).permutation(N).astype(np.int32)


def summary(case,tr):
    a,b=tr
    latency=(b[:,6]-a[:,0])/1000
    def q(x):return np.percentile(x,[50,95,99,100]).tolist()
    return dict(case=list(case),p50_95_99_max=q(latency),within=int((latency<=31).sum()),
       over=int((latency>31).sum()),last_us=float(latency[-1]),queue_last100_p50=float(np.median(latency[-100:])),
       backlog_us_end=float(max(0,latency[-1]-31)),
       encode_after_readout=q((a[:,4]-a[:,0])/1000),delivered_after_readout=q((b[:,7]-a[:,0])/1000),
       B_close=q((b[:,6]-b[:,7])/1000),
       local_match=[q((x[:,3]-x[:,2])/1000) for x in tr],
       busy_mean=[float(np.mean((x[:,6]-x[:,1]-x[:,8]-(0 if i==0 else x[:,7]-x[:,4]))/1000)) for i,x in enumerate(tr)],
       busy_raw=[float(np.mean((x[:,6]-x[:,1])/1000)) for x in tr],
       queue_peak_us=[float(np.maximum(x[:,1]-x[:,0]+30000,0).max()/1000) for x in tr],
       exact_original_calls=[int(N-x[:,11].sum()) for x in tr])
