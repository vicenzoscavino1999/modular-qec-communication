"""Fixed contact selection for Willow at distance seven, Supplementary Section 7.3.4.

Use the public matching graphs before looking at the measurement records.
Detector and packet indices start at zero. Bell shares are synthetic.
"""
from collections import defaultdict
from willow import np, fr, path_for, PRIOR, sha


def receiver_support(f):
    """Factor the two-sector cost by connected components of detector equations.
    A free boundary is not a detector equation and does not join components.
    """
    R = f.receiver
    assert R.flippable and not R.generic and not R.zero_components
    assert not R.free.base.any() and not R.free.tags.any()
    edges = R.free.edges
    adj = [set() for _ in range(R.n)]
    relevant, free = set(), set()
    for nodes, tag, cost in edges:
        if not nodes:  # edges outside the narrower control strip
            assert not tag and cost>0
            continue
        assert len(nodes) in (1,2) and cost>0
        if tag:
            relevant.update(nodes)
        if len(nodes)==2:
            u,v=nodes
            adj[u].add(v)
            adj[v].add(u)
        else:
            free.update(nodes)
    unseen = set(range(R.n))
    active = set()
    counts = []
    while unseen:
        todo=[unseen.pop()]
        comp=set(todo)
        while todo:
            for j in adj[todo.pop()]:
                if j in unseen:
                    comp.add(j)
                    unseen.remove(j)
                    todo.append(j)
        assert comp & free  # all binary patterns are feasible on this component
        affects_frame = bool(comp & relevant)
        if affects_frame:
            active.update(comp)
        counts.append(dict(size=len(comp),affects_frame=affects_frame))
    for nodes,tag,c in edges:
        if not nodes: continue
        assert len({i in active for i in nodes}) == 1
        assert not tag or nodes[0] in active
    return active, counts

def select(f,basis,t,cap):
    """Keep the frame and active contacts that can occur, including all active shares."""
    active, comps = receiver_support(f)
    ns=len(f.seam_ids)
    assert np.array_equal(f.port_ids[:ns], f.seam_ids)
    assert not f.sender.base.any() and not f.sender.tags.any()
    assert all(0 < p < .5 for _,_,p in f.edges)
    assert all(cost>0 for _,_,cost in f.sender.edges)
    # Group the local edges by their entire Alice syndrome column. A positive
    # cost optimum cannot use a strictly more costly edge with the same column.
    cheapest={}
    includes=defaultdict(list)
    for nodes,tag,cost in f.sender.edges:
        assert nodes
        cheapest[nodes]=min(cost,cheapest.get(nodes,cost))
        for j in fr.indices(tag):
            if j != f.nbits-1:
                assert len(nodes)==1
                includes[j].append((nodes,cost))
    kept, ignored, dominated, diffs=[],[],[],[]
    for j,vertex in enumerate(f._local_ports):
        if vertex not in active:
            ignored.append(j)
        elif j<ns:
            kept.append(j)  # never infer a random mask from a cost comparison
        elif includes[j] and all(cost>cheapest[nodes] for nodes,cost in includes[j]):
            dominated.append(j)
            diffs.extend(cost-cheapest[nodes] for nodes,cost in includes[j])
        else:
            kept.append(j)  # also retain any tied candidates
    retained=kept+[f.nbits-1]
    assert sorted(retained+ignored+dominated)==list(range(f.nbits))
    # The four-column budget is a comparison, never a selection parameter.
    assert len(retained)<=cap
    return dict(basis=basis,rounds=t,distance=7,cap=cap,
                prior_sha256=sha(path_for(basis,t)/PRIOR),original_bits=f.nbits,
                receiver_components=comps,active_bob=[j for j in range(len(f.bob_ids)) if j+ns in active],
                mask_indices=[j for j in kept if j<ns],kept_including_frame=retained,
                irrelevant=ignored,strictly_dominated=dominated,
                least_integer_advantage=min(diffs) if diffs else None,bits=len(retained))

def wire(bits):
    return fr.Wire(np.packbits(bits,axis=1,bitorder='little'),bits.shape[1])

def unpack(msg):
    return np.unpackbits(msg.data,axis=1,count=msg.nbits,bitorder='little')

def send(f,layout,a,selected_masks):
    """Only A data. The selected logical payload is the entire transmission."""
    symbols,_=f.sender.run(a)
    kept=symbols[:,layout['kept_including_frame']].copy()
    assert selected_masks.shape==(len(a),len(layout['mask_indices']))
    kept[:,:selected_masks.shape[1]] ^= selected_masks
    msg=wire(kept)
    assert msg.nbits==layout['bits'] and msg.nbits<=layout['cap']
    return msg

def receive(f,layout,msg,local_b,selected_halves):
    """Only the public layout, received packet and B data. All other coordinates
    get local zeroes. No original message or unused mask is available to B.
    """
    assert msg.nbits==layout['bits'] and msg.data.shape==(len(local_b),(msg.nbits+7)//8)
    assert selected_halves.shape==(len(local_b),len(layout['mask_indices']))
    bits=unpack(msg)
    view=np.zeros((len(bits),f.receiver.n),np.uint8)
    view[:,layout['mask_indices']]=selected_halves
    view[:,len(f.seam_ids)+np.asarray(layout['active_bob'])]=local_b
    view[:,f._local_ports[layout['kept_including_frame'][:-1]]] ^= bits[:,:-1]
    assert f.receiver.feasible(view).all()
    pred,_=f.receiver.solve(view,gap=False)
    return pred ^ bits[:,-1],view


def signed_cost(R,data):
    """Compute both parity minima separately using the constrained graph.
    Boundary parities sum to the detector parity. The second parity
    (after a vertex gauge change) is the requested logical sector.
    """
    assert not R.generic and R.flippable
    assert not R.free.base.any() and not R.free.tags.any()
    parity=np.bitwise_xor.reduce(data,axis=1)
    g=(data@R.gauge)&1
    c=[]
    for bit in (0,1):
        z=g^bit
        aug=np.column_stack((data,parity^z,z))
        _,cost=R.con.decode_batch(aug,return_weights=True)
        assert np.isfinite(cost).all()
        nearest=np.rint(cost).astype(np.int64)
        assert np.max(np.abs(cost-nearest))<1e-3
        c.append(nearest)
    return c[1]-c[0]
