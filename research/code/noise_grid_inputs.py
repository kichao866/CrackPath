"""Extended index reader. The frozen two-file reader stops before scoring on the incomplete index.
The third, separately generated UAV-CrackX digest list is required to account for all 5,801 inputs.
"""
from noise_gate import *
def grid():
    cut=load_gate()
    refs=['data/index/generated_'+suffix+'.csv.gz' for suffix in ('first','second','uav')]
    inputs=select(['test','external']);d={z['id']:z['ds'] for z in inputs}
    assert len(inputs)==len(d)==5801
    hashes={};counts={}
    for source in refs:
        total=0
        with gzip.open(source,'rt') as handle:
            for v in csv.DictReader(handle):
                uid=v['id']
                if uid not in d:continue
                assert (d[uid]=='UAV-CrackX')==source.endswith('generated_uav.csv.gz')
                key=uid,int(v['scale']),v['degradation']
                assert key not in hashes
                hashes[key]=v['sha256_rgb'];total+=1
        counts[source]=total
    assert len(hashes)==len(inputs)*len(GRID_KEYS) and counts[refs[-1]]==1200*21
    meta=dict(ticks=cut,weight=sha(WEIGHT),original=sha('code/noise_gate.py'),addition=sha('code/noise_grid_inputs.py'),
              digests={k:sha(k) for k in refs},counts=counts,samples=len(inputs),cells=len(GRID_KEYS),
              reason='The frozen loader omits the separate UAV-CrackX digest index and stops on row count. Add this index before any scoring. Use the unchanged measure function and threshold.')
    p=Path('results/audit/noise_grid_index.json')
    if p.is_file():
        x=read_json(p);x.pop('created');assert meta==x
    else:
        assert not SCORES.exists()
        write_json(p,dict(created=iso_utc(),**meta))
    print('Input index verified',counts,'threshold',cut,flush=True)
    if SCORES.exists():return
    part=SCORES.with_suffix('.tmp')
    with ProcessPoolExecutor(4) as pool,gzip.open(part,'wt',newline='',compresslevel=4) as h:
        out=csv.writer(h);out.writerow(['id']+[f'x{n}_{k}' for n,k in GRID_KEYS])
        for i,(uid,scores) in enumerate(pool.map(measure,inputs,chunksize=4)):
            assert uid==inputs[i]['id']
            values=[]
            for (n,k),(ticks,ident) in zip(GRID_KEYS,scores,strict=True):
                assert hashes.pop((uid,n,k))==ident,(uid,n,k)
                values.append(ticks)
            out.writerow([uid,*values])
            if (i+1)%500==0:print('Grid measurements',i+1,len(inputs),flush=True)
    assert not hashes
    part.replace(SCORES)
    print('All digests matched',len(inputs)*len(GRID_KEYS),sha(SCORES),flush=True)
if __name__=='__main__':grid()
