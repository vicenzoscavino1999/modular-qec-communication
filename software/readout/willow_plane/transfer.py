"""Move the open-window solve to B. Only the two payloads cross the virtual cut."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse, csv, hashlib, json, sys, time
if not __debug__:
    raise RuntimeError("Run without -O")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'willow_windows'))
import extend as ex
from protocol import Window, model, check_time, view, sha, BATCH, TEST, np, fr
SELECTION = '60193a4c5650e5908de0b0b1d7fbf3074bfa8b618562de153cf9577aa791d7d7'
ROUNDS = (10,) + TEST

def locate(source, target):
    # Lists of public, ordered column numbers.
    ix = np.searchsorted(source, target)
    assert np.array_equal(source[ix], target)
    return ix

def pack(values, n):
    assert values.shape[1] == n and values.dtype == np.uint8 and values.max() <= 1
    return fr.Wire(np.packbits(values, axis=1, bitorder='little'), n)

def unpack(wire, n):
    assert wire.nbits == n and wire.data.shape[1] == (n+7)//8
    if n % 8:
        assert not (wire.data[:, -1] >> (n % 8)).any()
    return np.unpackbits(wire.data, axis=1, count=n, bitorder='little')

class Layout:
    """Only timing, graph support and the order of coordinates. No shots."""
    def __init__(self, w, basis, T):
        f = w.f
        m = w.h - 1
        assert w.h in (5, 6) and 0 < w.s == T-m < T
        t = f.xyz[:, 2].astype(int)
        tp, ts = t[f.port_ids], t[f.seam_ids]
        assert np.array_equal(f.port_ids[:len(ts)], f.seam_ids)
        assert np.array_equal(w.post[:len(w.seam_post)], w.seam_post)
        self.pre, self.post = w.pre, w.post
        self.old = w.old
        self.past_mask = np.flatnonzero(ts < T)
        self.read_a = np.flatnonzero(w.ta == T)
        self.read_m = np.flatnonzero(ts == T)
        self.ma = locate(self.past_mask, w.seam_pre)
        self.known = np.flatnonzero(w.ta[w.new] < T)
        self.final = locate(w.new, self.read_a)
        self.pa = locate(w.old, w.new[self.known])
        self.slots = locate(self.known, w.rslot)
        self.shared = np.flatnonzero(ts[w.seam_post] < T)
        self.shared_final = locate(w.seam_post, self.read_m)
        self.pm = locate(self.past_mask, w.seam_post[self.shared])
        # OR over every fixed edge label, not just labels seen on the samples.
        support = 0
        for _, tag, _ in w.early:
            support |= int(tag)
        active = np.array([i for i, k in enumerate(w.post)
                           if (support >> int(k)) & 1], dtype=int)
        assert (tp[w.post[active]] == w.s).all()
        self.extra = active[w.post[active] >= len(ts)]
        self.unused = np.setdiff1d(np.arange(len(w.post)), np.r_[self.shared, self.extra])
        assert not len(np.intersect1d(self.unused, active))
        self.N = f.nbits
        self.nz = len(w.new)
        assert self.N == 10*T and len(w.ta)+len(ts) == 24*T
        assert (len(self.read_a), len(self.read_m)) == (9, 3)
        assert len(self.known) == 17*m and len(self.shared) == 7*m
        assert len(self.extra) == (3 if basis == 'X' else 0)
        assert w.bits['late'] == 10*m + (7 if basis == 'X' else 4)
        self.lengths = (len(w.pre), len(self.pa), len(self.pm), len(self.extra), 1)
        self.early = sum(self.lengths)
        self.late = len(self.read_a) + len(self.read_m)
        assert self.early == 10*T+14*m-3 and self.late == 12

class Sender:
    def __init__(self, w, layout):
        self.freeze = w.freeze
        self.l = layout

    def early(self, past, masks):
        l = self.l
        assert past.shape == (len(masks), len(l.old)) and masks.shape[1] == len(l.past_mask)
        pref, contacts, frame, residual = self.freeze(past, masks[:, l.ma])
        assert not contacts[:, l.unused].any()
        u = past[:, l.pa].copy()
        u[:, l.slots] ^= residual
        v = masks[:, l.pm] ^ contacts[:, l.shared]
        return pack(np.column_stack((pref, u, v, contacts[:, l.extra], frame)), l.early)

    def late(self, final_a, final_mask):
        assert final_a.shape[1] == 9 and final_mask.shape[1] == 3
        return pack(np.column_stack((final_a, final_mask)), self.l.late)

class Receiver:
    def __init__(self, layout, public_edges):
        self.l = layout
        self.suffix = fr.Free(layout.nz, len(layout.post)+1, public_edges)

    def recover(self, early, late):
        l = self.l
        x = unpack(early, l.early)
        y = unpack(late, 12)
        assert len(x) == len(y)
        pref, u, v, sides, frame = np.split(x, np.cumsum(l.lengths)[:-1], axis=1)
        z = np.empty((len(x), l.nz), np.uint8)
        z[:, l.known] = u
        z[:, l.final] = y[:, :9]
        back, _ = self.suffix.run(z)
        back[:, l.shared] ^= v
        back[:, l.extra] ^= sides
        back[:, l.shared_final] ^= y[:, 9:]
        back[:, -1:] ^= frame
        packet = np.empty((len(x), l.N), np.uint8)
        packet[:, l.pre] = pref
        packet[:, l.post] = back[:, :-1]
        packet[:, -1] = back[:, -1]
        return pack(packet, l.N)

def check_suffixes(w, l, sender, receiver, a, m):
    """One fixed earlier history, all 4096 binary endings. No new measurements."""
    pre = sender.early(a[:, l.old], m[:, l.past_mask])
    fixed = w.freeze(a[:, w.old], m[:, w.seam_pre])
    ends = ((np.arange(4096)[:, None] >> np.arange(12)) & 1).astype(np.uint8)
    k = 256
    def repeat(x):
        return np.repeat(x, k, axis=0)
    state = tuple(map(repeat, fixed))
    early = fr.Wire(repeat(pre.data), pre.nbits)
    for i in range(0, len(ends), k):
        tail = ends[i:i+k]
        original = repeat(a[:, w.new])
        original[:, l.final] = tail[:, :9]
        seam = repeat(m[:, w.seam_post])
        seam[:, l.shared_final] = tail[:, 9:]
        expected = w.finish(state, original, seam)
        got = receiver.recover(early, sender.late(tail[:, :9], tail[:, 9:]))
        assert np.array_equal(expected.data, got.data)
    return len(ends)

def run(b, T):
    start = time.perf_counter()
    ex.frozen()
    assert sha(ex.HERE/'selection.json') == SELECTION
    old, prior = ex.data_path(b, T), ex.name(b, T)
    with np.load(old, allow_pickle=False) as x:
        info = json.loads(str(x['meta']))
        assert info['files'] == ex.checks(b, T) and info['selection_sha'] == ex.LOCK
        ref, truth = x['reference'], x['truth']
    with np.load(prior, allow_pickle=False) as p:
        meta = json.loads(str(p['meta']))
        assert meta['old_sha'] == sha(old) and meta['selection_sha'] == SELECTION
        assert meta['mask_seed'] == info['mask_seed'] == 616402000+2*T+int(b=='Z')
        prior_decisions = p['decision']
    _, f = model(b, T)
    check_time(b, T, f)
    det, y = ex.read(b, T, f)
    assert np.array_equal(truth, y) and len(y) == 50000
    assert [z['h'] for z in meta['bits']] == [5, 6]
    rows = []
    for i, h in enumerate((5, 6)):
        w = Window(f, T, h)
        assert w.bits == meta['bits'][i]
        l = Layout(w, b, T)
        tx, rx = Sender(w, l), Receiver(l, w.late)
        rng = np.random.default_rng(info['mask_seed'])
        result = np.empty_like(ref)
        repairs = packet_diff = bit_diff = 0
        hashes = {k:hashlib.sha256() for k in ('early','late','source','recovered')}
        for j in range(0, len(y), BATCH):
            ix = slice(j, j+BATCH)
            s = np.unpackbits(det[ix], axis=1, count=f.N, bitorder='little')
            a, m, bob, half = view(f, s, rng)
            first = tx.early(a[:, l.old], m[:, l.past_mask])
            final = tx.late(a[:, l.read_a], m[:, l.read_m])
            assert first.nbits + final.nbits == 10*T + 14*h - 5 and final.nbits == 12
            rebuilt = rx.recover(first, final)
            result[ix], _, bad = f.receive(rebuilt, bob, half, gap=False)
            repairs += int(bad.sum())
            original = w.send(a, m)
            assert original.nbits == rebuilt.nbits == 10*T
            delta = original.data ^ rebuilt.data
            packet_diff += int(delta.any(axis=1).sum())
            if delta.any():
                bit_diff += int(np.unpackbits(delta).sum())
            for digest, message in zip(hashes.values(), (first, final, original, rebuilt)):
                digest.update(message.data.tobytes())
            if j == 0:
                tested = check_suffixes(w, l, tx, rx, a[:1], m[:1])
        digest = {key+'_sha256':v.hexdigest() for key,v in hashes.items()}
        diffs = int((result != prior_decisions[i]).sum())
        assert digest['source_sha256'] == digest['recovered_sha256']
        assert diffs == packet_diff == bit_diff == 0 and repairs == meta['repairs'][i]
        rows.append(dict(basis=b, T=T, role='anchor' if T==10 else 'comparison', N=len(y), h=h,
            mask_seed=info['mask_seed'], raw=24*T, original_total=w.bits['total'],
            original_early=w.bits['early'], original_late=w.bits['late'],
            prefix=l.lengths[0], interior=l.lengths[1], shares=l.lengths[2],
            side_ports=l.lengths[3], early_frame=l.lengths[4], early=l.early,
            final_interior=9, final_shares=3, late=l.late, total=l.early+l.late,
            extra_total=l.early+l.late-l.N, packet_diff=packet_diff, bit_diff=bit_diff,
            decision_diff=diffs, exhaustive_endings=tested, repairs=repairs,
            changed_vs_single=int((result!=ref).sum()), errors=int((result!=y).sum()),
            single_errors=int((ref!=y).sum()), saved_sha256=sha(prior),
            decision_sha256=hashlib.sha256(result.tobytes()).hexdigest(), **digest))
    print(b, T, 'exact', [r['changed_vs_single'] for r in rows], 'vs single,',
          round(time.perf_counter()-start, 1), 's', flush=True)
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--rounds', type=int, choices=ROUNDS, help='one duration, no output file')
    args = parser.parse_args()
    start = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run, b, T) for T in reversed(ROUNDS)
                if args.rounds in (None, T) for b in 'XZ']
        for job in as_completed(jobs):
            rows.extend(job.result())
    rows.sort(key=lambda r:(r['T'],r['basis'],r['h']))
    assert len(rows) == 4*(1 if args.rounds else len(ROUNDS))
    if args.rounds:
        if (HERE/'results.csv').is_file():
            with (HERE/'results.csv').open(encoding='utf8') as src:
                saved = [r for r in csv.DictReader(src) if int(r['T'])==args.rounds]
            assert saved == [{k:str(v) for k,v in r.items()} for r in rows]
            print('All four rows match the saved results.')
    else:
        with (HERE/'results.csv').open('w', newline='', encoding='utf8') as dest:
            out = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
    print(len(rows),'rows. Wall time',round(time.perf_counter()-start,2),'s')

if __name__ == '__main__':
    main()
