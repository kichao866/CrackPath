"""Extract the one shared crop in all three affected held-out observations.
Selected after evaluation. Replay the original labels and the alternative polygons.
"""
from rater_score import D,PLAN,MAN,archive,inside,sha,read_json,write_json,marks,utility,apply,reference,transitions,REF,SEEDS
from rater_stats import frame
import sys,csv,numpy as np
def select():
    harm=[r for r in frame('common') if r['arm']=='held' and r['space']=='all' and int(r['first_harm'])]
    assert len(harm)==3 and set(int(r['seed']) for r in harm)==set(SEEDS)
    uid,={r['id'] for r in harm}
    return uid,{int(r['seed']):r for r in harm}
def make(write=False):
    uid,options=select()
    matched,=[q for q in read_json(D/'index.json')['pairs'] if q['id']==uid]
    source,=[q for q in read_json(MAN) if q['id']==uid]
    assert matched['key']==18
    with archive() as z:grids=marks(z,matched,source)[0]
    refs=[reference(y) for y in grids]
    result=[];routes=[]
    with np.load(D/'cube.npz') as x:
        scores=x['u'];offset=x['offset']
    for t,s in enumerate(SEEDS):
        h=options[s]
        with np.load(D/f'images_{s}.npz') as z:
            i,=np.flatnonzero((z['id']==uid)&(z['arm']=='held'))
            a,o,b=z['a'][i],z['regions'][i],z['b'][i]
        assert o.max()==14
        j=156*t+i
        n=int(h['first']);r=int(h['chosen'])
        delta=r^n
        assert delta>0 and not (delta&(delta-1)) and n>r
        assert a[o==delta.bit_length()].all() and not b[o==delta.bit_length()].any()
        for z,(y,ref,mark) in enumerate(zip(grids,refs,REF,strict=True)):
            data=utility(a,o,y,ref.paths(),ref.coords(),14)
            assert np.array_equal(scores[offset[j]:offset[j+1],z],data[:,0])
            result.append(data)
            base,old=ref.quick(a)
            for bits in (0,n,r):
                val,new=ref.quick(apply(a,o,bits))
                np.testing.assert_allclose(np.array(val)[[0,1,2,3,4,5,7,8]],data[bits],rtol=0,atol=1.e-12)
                states=transitions(old,new,ref.paths())
                for k,(p,q,v) in enumerate(zip(ref.paths(),new,states,strict=True)):
                    routes.append([s,mark,bits,k,int(p[0]),int(p[1]),p[2],int(p[3]),int(v),*q])
            print(s,mark,'original optimum',data[n,0]-data[0,0],'common',data[r,0]-data[0,0],
                  'positive',ref.details()[5],'negative',ref.details()[6])
    case=np.stack(result).reshape(3,3,16384,8)
    table=D/'case.npz';points=D/'case_routes.csv'
    if write and not table.exists():np.savez_compressed(table,data=case)
    if write and not points.exists():
        with points.open('x',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow('seed mark bits route start end length negative state connected coverage longest_gap gaps linked'.split())
            w.writerows(routes)
    assert np.array_equal(np.load(table)['data'],case)
    with points.open(encoding='utf8',newline='') as f:
        vals=csv.reader(f);next(vals)
        for a,b in zip(vals,routes,strict=True):assert a==list(map(str,b))
    doc=dict(id=uid,key=matched['key'],fold=matched['fold'],n=int(np.prod(case.shape[:3])),paths=len(routes),
        note='One retrospectively selected crop, chosen by harm after switching marks. The three seeds are repeated measurements.',
        files={str(f):sha(f) for f in [D/'joint.json',D/'verified.json','code/rater_case.py',points,table]})
    if write and not (D/'case.json').exists():write_json(D/'case.json',doc)
    assert doc==read_json(D/'case.json')
if __name__=='__main__':make('--write' in sys.argv)
