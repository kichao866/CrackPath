"""Build or check reports/Inspection.html from the archived bitmaps and workload tables.
    python code/inspection_view.py --verify
    python code/inspection_view.py --output my_inspection.html
This step runs on CPU with NumPy. The resulting standalone file uses a separate JS implementation.
"""
from journal_verify import ROOT,read,rows,sha,SEEDS
from collections import defaultdict
import argparse,base64,json,math,hashlib
from pathlib import Path
import numpy as np
DIR='results/audit/inspection/'
HEADER='results/stats/workload_'
methods=['crackpath','union','independent','geometry','real']
scopes=['ALL','ID','OOD','DeepCrack','CRACK500','S2DS','SZCrack','SegCODEBRIM','UAV-CrackX',
        'Concrete400_validation','LSU_test','PaveCrack1300','CFD','source_val','Concrete400_train']
metrics=['accepted','blocks','frames','iou','connected','false_link','fp','fn','p01','p10','n01','n10']
def packed(x):
    return base64.b64encode(np.packbits(x,bitorder='little')).decode('ascii')
def cases():
    data=read(DIR+'missed.json')
    assert sha(DIR+'missed.npz')==data['archive']
    with np.load(ROOT/(DIR+'missed.npz')) as z:
        x=z['masks']
    assert x.shape==(2,3,512,512) and x.dtype==np.uint8 and x.max()==1
    return [dict(c,bits=[packed(x) for x in values],
                 masks={k:hashlib.sha256(m.tobytes()).hexdigest() for k,m in zip(['base','proposed'],values[:2])})
            for c,values in zip(data['cases'],x,strict=True)]
def pack():
    mark=read(DIR+'workload.json')
    for file,h in mark['tables'].items():assert sha(file)==h
    def clean(r):
        n=int(float(r['images']))
        return n,[float(r[m] or 'nan')/(n if m in ['accepted','blocks','frames'] else 1) for m in metrics]
    caps=defaultdict(list);nn={};control=defaultdict(list)
    for row in rows(HEADER+'caps.csv'):
        key=row['scope'],row['method'],int(row['cap'])
        n,v=clean(row);assert nn.setdefault(key[0],n)==n
        caps[key].append(v)
    assert set(nn)==set(scopes) and nn['ALL']==4502
    for row in rows(HEADER+'controls.csv'):
        n,v=clean(row);assert n==nn[row['scope']]
        control[row['scope'],row['method']].append(v)
    def summarise(items):
        assert len(items)==len(SEEDS)
        vv=np.array(items)
        assert (np.isfinite(vv).all(0)|np.isnan(vv).all(0)).all()
        return [round(float(x),10) if math.isfinite(x) else None for x in vv.mean(0)]
    controls=['bicubic','protect_cp','protect_fill']
    groups={}
    for s in scopes:
        a=[[summarise(caps.pop((s,m,k))) for k in range(65)] for m in methods]
        for line in a:
            assert line[0][1:3]==[0,0] and line[-1][0]==1
            assert all(all(u[j]<=v[j] for j in range(3)) for u,v in zip(line,line[1:]))
        groups[s]={'n':nn[s],'caps':a,'base':[summarise(control.pop((s,m))) for m in controls]}
    assert not caps and not control
    return dict(groups=groups,methods=methods,controls=controls,scopes=scopes,metrics=metrics,
                cases=cases(),sources=mark['tables'])
def build():
    raw=json.dumps(pack(),allow_nan=False,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    template=(ROOT/'code/inspection_view.html').read_text(encoding='utf-8')
    assert template.count('@@ARCHIVE@@')==1
    return template.replace('@@ARCHIVE@@',raw).encode('utf-8')
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'reports/Inspection.html')
    a=p.parse_args()
    if not __debug__:raise ValueError('Please enable asserts')
    data=build()
    if a.verify:
        assert a.output.read_bytes()==data
    else:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.output.with_suffix('.part')
        tmp.write_bytes(data);tmp.replace(a.output)
    print('Checked',a.output,len(data),'bytes',hashlib.sha256(data).hexdigest())
if __name__=='__main__':run()
