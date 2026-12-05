"""Enumerate two Bell rows and all binary sender partitions (natural logarithms)."""
from itertools import product
import math
import numpy as np

def check_records():
    count = 0
    for bits in product(range(2), repeat=16):
        data, masks, off, read = bits[:6], bits[6:10], bits[10:14], bits[14:]
        previous = [(0, 0), (0, 0)]
        accumulated = [0, 0, 0]
        recovered = []
        for t in range(2):
            x = data[3*t:3*t+3]
            accumulated = [a ^ b for a, b in zip(accumulated, x)]
            a = masks[2*t:2*t+2]
            ext = off[2*t:2*t+2]
            noise = read if t == 0 else (0, 0)
            raw_b = tuple(a[j] ^ accumulated[j] ^ accumulated[j+1] ^ ext[j] ^ noise[j]
                          for j in range(2))
            clean_b = tuple(raw_b[j] ^ ext[j] ^ noise[j] for j in range(2))
            u, v = [], []
            for word, last, dest in zip((a, clean_b), previous, (u, v)):
                delta = tuple(word[j] ^ last[j] for j in range(2))
                dest.extend((delta[0], delta[0] ^ delta[1]))
            assert all(v[j] == u[j] ^ x[0] ^ x[j+1] for j in range(2))
            recovered.append(x[0])
            # Invert both prefix and time maps and restore exterior/readout offsets.
            assert tuple(u[j] ^ (u[j-1] if j else 0) ^ previous[0][j] for j in range(2)) == a
            assert tuple(v[j] ^ (v[j-1] if j else 0) ^ previous[1][j] ^ ext[j] ^ noise[j]
                         for j in range(2)) == raw_b
            previous = a, clean_b
        assert recovered[0] ^ recovered[1] == accumulated[0]
        count += 1
    return count

def relative(a, b):
    # Pointwise a log(a/b), with zero contribution from empty input cells.
    safe = (a > 0) & (b > 0)
    ratio = np.divide(a, b, out=np.ones_like(a), where=safe)
    return np.where(safe, a * np.log(ratio), 0)

def check_rate(p):
    p = np.longdouble(str(p))
    log2 = np.log(np.longdouble(2))
    K = max(2, math.ceil(1 / (2 * float(p))))
    prior_kl = (1-2*p) * np.log((1-p)/p)
    distance = np.array([[(i ^ j).bit_count() for j in range(4)] for i in range(4)])
    channel = p**distance * (1-p)**(2-distance)
    identity = np.eye(4, dtype=np.longdouble)
    noisy = np.kron(channel, channel)
    reveal_one = [np.kron(identity, channel), np.kron(channel, identity)]
    worst = dict.fromkeys(('contraction', 'C', 'reflection', 'B'), 0.)
    def record(key, difference):
        worst[key] = max(worst[key], float(np.max(difference)))

    for start in range(0, 32768, 256):
        # The bit at input zero is fixed to zero, removing message relabellings.
        bits = ((np.arange(start,start+256)[:,None] * 2 >> np.arange(16)) & 1)
        membership = np.stack((1-bits, bits), axis=1).astype(np.longdouble)
        joint = (membership @ noisy / 16).reshape(-1,2,4,4)
        message = membership.mean(axis=2)
        entropy = -relative(message,np.ones_like(message)).sum(axis=1)
        costs = []
        for t in range(2):
            input_joint = (membership @ reveal_one[t] / 16).reshape(-1,2,4,4)
            output = joint
            if t == 1:
                input_joint = input_joint.swapaxes(2,3)
                output = output.swapaxes(2,3)
            baseline = input_joint.sum(axis=2,keepdims=True)/4
            input_terms = relative(input_joint,baseline).sum(axis=2)
            d = input_terms.sum(axis=(1,2))
            costs.append(d)
            out_information = relative(output,baseline).sum(axis=(1,2,3))
            record('contraction', out_information - (1-2*p)*d)
            # Per-cell reflection KL, normalised conditional on (message, other row).
            refl = relative(output,output[:,:,::-1,:]).sum(axis=2)
            mass = 4*baseline[:,:,0,:]
            gap = refl - (2*K-1)*input_terms
            record('reflection', np.divide(gap,mass,out=np.zeros_like(gap),where=mass>0))
        record('C', 2*p*(costs[0]+costs[1])-entropy)

        # Conditional error sorted from least to greatest gives all optimal
        # acceptance breakpoints. Fractional thinning interpolates accepted masses.
        even = (1-p)**2 * joint + p*p * joint[:,:,::-1,::-1]
        odd = p*(1-p) * (joint[:,:,::-1,:]+joint[:,:,:,::-1])
        total = (even+odd).reshape(-1,32)
        error = np.minimum(even,odd).reshape(-1,32)
        order = np.argsort(np.divide(error,total,out=np.ones_like(error),where=total>0),axis=1)
        c = np.cumsum(np.take_along_axis(total,order,axis=1),axis=1)
        e = np.cumsum(np.take_along_axis(error,order,axis=1),axis=1)
        risk = np.divide(e,c,out=np.full_like(e,.5),where=c>0)
        lhs = c*(1-2*risk)*np.log((1-risk)/risk)
        # Stronger form with actual minimum row information; also test the bit budget.
        record('B', lhs - prior_kl - (2*K-1)*np.minimum(*costs)[:,None])
        record('B', lhs - prior_kl - (2*K-1)*log2/(4*p))
    assert max(worst.values()) < 1e-14, worst
    return worst

def main():
    count = check_records()
    assert count == 65536
    print(f'{count:,} invertible records; 32,768 binary partitions per noise rate')
    for p in (.001,.05,.15,.30,.45):
        print(f'p={p:g}:',check_rate(p))

if __name__ == '__main__':
    main()
