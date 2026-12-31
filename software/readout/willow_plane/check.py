"""Reconcile counts and hashes offline. Use transfer.py for the bitwise replay."""
from pathlib import Path
import csv, hashlib, json, sys
if not __debug__:
    raise RuntimeError('Run without -O')
sys.dont_write_bytecode = True
from transfer import ex, sha, np, HERE, ROUNDS, SELECTION

def table(path):
    with path.open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    out = {(r['basis'], int(r['T']), int(r['h'])):r for r in rows}
    assert len(out)==len(rows)
    return out

def check():
    ex.frozen()
    assert sha(ex.HERE/'selection.json') == SELECTION
    saved = table(ex.HERE/'results.csv')
    rows = table(HERE/'results.csv')
    assert set(rows) == {(b,T,h) for b in 'XZ' for T in ROUNDS for h in (5,6)}
    for (b,T,h), r in rows.items():
        p = saved[b,T,h]
        assert r['role'] == ('anchor' if T==10 else 'comparison')
        assert r['late_sha256'] == rows[b,T,5]['late_sha256']
        assert r['source_sha256'] == r['recovered_sha256']
        assert r['saved_sha256'] == sha(ex.name(b,T))
        assert r['mask_seed'] == str(616402000+2*T+int(b=='Z'))
        assert r['N'] == p['N'] == '50000' and r['exhaustive_endings']=='4096'
        assert all(r[k]=='0' for k in ('packet_diff','bit_diff','decision_diff'))
        assert int(r['early']) == sum(int(r[k]) for k in
            ('prefix','interior','shares','side_ports','early_frame')) == 10*T+14*h-17
        assert int(r['late']) == int(r['final_interior'])+int(r['final_shares']) == 12
        assert int(r['total']) == int(r['early'])+12 == 10*T+14*h-5
        assert int(r['raw']) == 24*T and int(r['extra_total']) == 14*h-5
        assert r['original_total'] == p['total'] == str(10*T)
        assert r['original_early'] == p['early'] == r['prefix']
        assert r['original_late'] == p['late'] == str(10*h-(3 if b=='X' else 6))
        assert r['repairs']==p['repairs']
        with np.load(ex.name(b,T), allow_pickle=False) as d, np.load(ex.data_path(b,T), allow_pickle=False) as a:
            meta=json.loads(str(d['meta']))
            assert meta['old_sha']==sha(ex.data_path(b,T)) and meta['selection_sha']==SELECTION
            pred=d['decision'][h-5]
            assert r['decision_sha256']==hashlib.sha256(pred.tobytes()).hexdigest()
            assert r['changed_vs_single']==p['change']==str(int((pred!=a['reference']).sum()))
            assert r['errors']==p['errors']==str(int((pred!=a['truth']).sum()))
            assert r['single_errors']==p['reference']==str(int((a['truth']!=a['reference']).sum()))
    for h in (5,6):
        keys = [k for k in rows if k[1]!=10 and k[2]==h]
        def total(name, bases='XZ'):
            return sum(int(rows[k][name]) for k in keys if k[0] in bases)
        bits=sum(int(rows[k]['N'])*int(rows[k]['original_total']) for k in keys)
        bounds=[max(float(saved[k]['hi']) for k in keys if k[0]==b) for b in 'XZ']
        assert len(keys)==26 and max(bounds)<=.001
        print('h', h, 'records', total('N'), 'packet bits', bits, 'vs own window',total('decision_diff'),
              'vs single X/Z', [total('changed_vs_single', b) for b in 'XZ'],
              'max upper X/Z', bounds, 'errors', total('errors'), 'single', total('single_errors'))
        for T in (13,250):
            r=rows['X',T,h]
            print('  T',T, 'early/late/total/raw',*[r[k] for k in ('early','late','total','raw')])
    print('OK',len(rows),'configurations including anchors and',
          sum(int(r['exhaustive_endings']) for r in rows.values()), 'synthetic checks logged.')
if __name__ == '__main__':
    check()
