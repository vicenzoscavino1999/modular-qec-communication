from src.common import load, frozen, sha
from .g3_20b_kunlun_ibm import CELLS
def tables():
    result=load("hardware_willow");j=load("hardware_kunlun_ibm")
    assert result["frozen_sha256"]==sha(frozen())
    assert len(result["cells"])==7 and result["unique_hardware_shots"]==350000
    for row in result['cells'].values():
        for k,m in row['methods'].items():
            for alpha,n in [('100',50000),('90',45000)]:
                stat=m['alpha'][alpha];assert stat['shots']==n and stat['risk']==stat['errors']/n
                assert 0<=stat['ci95'][0]<=stat['ci95'][1]<=1 and stat['repaired']<=m['repaired']
                assert 0<stat['latency']['median_us']<=stat['latency']['p95_us']
            assert sum(m['file_order_error_counts_per_1000'])==m['alpha']['100']['errors']
            assert sum(m['accepted90_per_1000'])==45000
        for delta in row['paired_differences']:
            a,aa=delta['left'];b,ab=delta['right']
            expected=row['methods'][a]['alpha'][aa]['risk']-row['methods'][b]['alpha'][ab]['risk']
            assert delta['difference']==expected
        for geom in row['geometry'].values():
            assert geom['wire_bits']==geom['S']+geom['extra_ports']+1
        assert len(row['paired_differences'])==12
        assert row['methods']['global']['alpha']['100']['errors']==row['audit']['global_errors']
    assert set(j['kunlun'])==set(CELLS) and sum(r['N'] for r in j['kunlun'].values())==335257
    for key,r in j['kunlun'].items():
        d=r['design'];n=len(d['wire_bell']);assert len(r['bell'])==n+1
        assert len(r['paired_bell'])==n*(n+1)//2
        assert r['baseline']['rows']==r['N'] and r['all_syndrome_rows_equal_mat']==r['N']
        assert r['full_bandwidth_bayes_reference']['hardware']['100']['risk']==r['bell'][str(n)]['alpha']['100']['risk']
        for m in r['bell'].values():
            for a,s in m['alpha'].items():
                assert s['risk']==s['block_errors']/s['n'] and len(s['per_logical_ci95'])==d['k']
                assert 0<=s['ci95'][0]<=s['ci95'][1]<=1
        for owner in r['owner'].values():assert owner['alpha']==r['bell'][str(owner['bell_equivalent_bits'])]['alpha']
    I=j['ibm'];t=I['total'];assert len(I['snapshots'])==41 and len(I['configurations'])==40
    assert (t['shots'],t['chain_samples'])==(164864,1099776)
    for k in t['methods']:
        for a in ('100','90'):
            m=t['methods'][k]['alpha'][a]
            assert m['block_errors']==sum(r['methods'][k]['alpha'][a]['block_errors'] for r in I['snapshots'])
    assert t['budget_curve']['64']['alpha']['100']['block_errors']==t['methods']['global']['alpha']['100']['block_errors']

def run(from_cache=False,full=False,workers=4):
    from src.core.statistics import unit
    from . import g3_20a_willow as willow, g3_20b_kunlun_ibm as kunlun
    from .cadena_ibm_g3_20b import test_chain
    tables();unit();willow.test_bootstrap();test_chain()
    if full or from_cache:
        if full and not from_cache:
            from .sources import fetch
            fetch()
        kunlun.CACHE.mkdir(parents=True,exist_ok=True)
        willow.run(quick=not full)
        kunlun.main(quick=not full,workers=workers)
    return "7 Willow cells, 5 Kunlun cells, 41 IBM snapshots; paired bootstrap, retained risks and counts"
