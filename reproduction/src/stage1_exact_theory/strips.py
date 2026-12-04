from fractions import Fraction
def disjoint_strip_test():
    """Exact end-to-end test on the unrotated 9 by 9 Bell instrument."""
    n, width = 9, 3
    seam = n // 2
    columns = n - 1
    checks_per_row = (1 << columns) - 1
    edges = ([("h", x, y) for y in range(n) for x in range(n)] +
             [("v", x, y) for y in range(n-1) for x in range(1,n)])

    def incidence(kind, x, y):
        ends = ((x, y), (x+1, y)) if kind == "h" else ((x, y), (x, y+1))
        return sum(1 << (cy*columns+cx-1) for cx,cy in ends if 0<cx<n)

    checks = [incidence(*edge) for edge in edges]
    logical = sum(1 << idx for idx,(kind,x,_) in enumerate(edges) if kind=="h" and x==0)

    def reduce_syndrome(syndrome, positions):
        return sum(((syndrome >> pos) & 1) << j for j,pos in enumerate(positions))

    def half(start, upper):
        rows = range(seam) if upper else range(seam+1,n)
        pos = [y*columns+x-1 for y in rows for x in range(start+1,start+width)]
        mid = start + width//2
        scope = central = 0
        # A shortest Hamming chain for every interior syndrome. Endpoints outside
        # pos are free. Keep the first minimizer on ties, identically for all shots.
        minima = {0:(0,0)}
        for idx,(kind,x,y) in enumerate(edges):
            in_half = y in rows if kind=="h" else (y<seam if upper else y>=seam)
            in_width = start<=x<start+width if kind=="h" else start<x<start+width
            if not (in_half and in_width):
                continue
            scope |= 1 << idx
            cut = int(kind=="h" and x==mid)
            if cut:
                central |= 1 << idx
            delta = reduce_syndrome(checks[idx], pos)
            updated = minima.copy()
            for before,(weight,parity) in minima.items():
                after = before ^ delta
                if after not in updated or weight+1 < updated[after][0]:
                    updated[after] = (weight+1,parity^cut)
            minima = updated
        assert len(minima)==1<<len(pos)
        # Linear generators certify local syndrome dependence for every pattern.
        for idx,delta in enumerate(checks):
            if not (scope>>idx)&1:
                assert reduce_syndrome(delta,pos)==0
        return scope, central, pos, {key:v[1] for key,v in minima.items()}

    strips = []
    used = 0
    for start in range(0,n,width):
        upper,lower = half(start,True),half(start,False)
        mid = start+width//2
        seam_edge = 1 << edges.index(("h",mid,seam))
        scope = upper[0] | lower[0] | seam_edge
        assert not (scope & used)
        strips.append((mid,upper,lower,seam_edge,scope))
        used |= scope

    def decode(pattern, alice_mask):
        syndrome = 0
        active = pattern
        while active:
            lsb = active & -active
            syndrome ^= checks[lsb.bit_length()-1]
            active ^= lsb
        rows = [(syndrome>>(y*columns)) & checks_per_row for y in range(n)]
        a_prefix, b_prefix = alice_mask, alice_mask ^ rows[seam]
        for y in range(seam):
            a_prefix ^= rows[y]
        for y in range(seam+1,n):
            b_prefix ^= rows[y]
        label = (logical & pattern).bit_count()%2
        errors, messages = [], []
        for mid,upper,lower,sbit,_ in strips:
            left = (1 << mid)-1
            ap = (a_prefix & left).bit_count()%2
            bp = (b_prefix & left).bit_count()%2
            x = (upper[1] & pattern).bit_count()%2
            y = (lower[1] & pattern).bit_count()%2
            s = int(bool(sbit & pattern))
            assert label ^ ap ^ bp == x ^ y ^ s
            xhat = upper[3][reduce_syndrome(syndrome,upper[2])]
            yhat = lower[3][reduce_syndrome(syndrome,lower[2])]
            message = xhat ^ ap
            vote_error = message ^ yhat ^ bp ^ label
            assert vote_error == (x ^ xhat ^ y ^ yhat ^ s)
            errors.append(vote_error)
            messages.append(message)
        return errors,messages

    # Single-generator tests prove the linear prefix identities on the full
    # sample space. Dense backgrounds additionally exercise the nonlinear maps.
    alternation = sum(1<<i for i in range(0,len(edges),2))
    backgrounds = (0,alternation,((1<<len(edges))-1)^alternation,(1<<len(edges))-1)
    cases = external_checks = changed_messages = 0
    for pattern in backgrounds:
        before,wire = decode(pattern,0)
        for idx in range(len(edges)):
            after,_ = decode(pattern^(1<<idx),0)
            cases += 1
            for r,(_,_,_,_,scope) in enumerate(strips):
                if not (scope>>idx)&1:
                    assert before[r]==after[r]
                    external_checks += 1
        for mask in range(1<<columns):
            errors,new_wire = decode(pattern,mask)
            assert errors==before
            changed_messages += wire!=new_wire
            cases += 1
    assert changed_messages and external_checks
    p = Fraction(1,300)
    theta_upper = Fraction(3,25)
    assert 4*p*(1-p) < theta_upper**2 and 3*theta_upper < 1
    q_upper = p + 12*theta_upper**2/(1-3*theta_upper)**2
    assert q_upper == Fraction(2041,4800) < Fraction(1,2)
    return dict(p=str(p),theta_upper=str(theta_upper),limsup_vote_error_upper=str(q_upper),
                n=n,strips=len(strips),data_edges=len(edges),bell_masks=1<<columns,
                decoded_cases=cases,external_flip_comparisons=external_checks,
                mask_cases_changing_the_wire=changed_messages)
