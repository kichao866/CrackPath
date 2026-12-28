"""Verify the component sensitivity and archived additive lattice without images or ML libraries.
--compact needs the standard library and replays the reported plans from their route bitsets.
Full mode independently reoptimises all recorded subsets with NumPy.
"""
from frontier_read import ROOT,SEEDS,records,load_case,solve,ORACLES,METHODS,measures,sha
from pathlib import Path
from collections import Counter,defaultdict
import gzip,json,csv,math,argparse
BASE=ROOT/'results/audit/coherent'
STATS=ROOT/'results/stats'
FIXED=tuple(json.loads((ROOT/'code/coherent_plan.json').read_text(encoding='utf8'))['methods'])
DEFS={'nearest':('nearest_p','nearest_n'),'loose':('loose_p','any_n'),'common':('common_p','any_n')}
def read(f):
    with (gzip.open if f.suffix=='.gz' else open)(f,'rt',encoding='utf-8-sig',newline='') as g:
        yield from csv.DictReader(g)
def load(f):return json.loads(f.read_text(encoding='utf8'))
def verify(compact=False):
    proof=load(BASE/'checks.json')
    for key in ('plan','seal','checks'):
        for k,h in load(BASE/(key+'.json'))['files'].items():
            if compact and not (ROOT/k).is_file():
                assert Path(k).suffix in ('.npz','.zst','.gz') and not k.startswith('results/stats/'),k
                continue
            assert sha(ROOT/k)==h,k
    if not compact:import numpy as np
    fixed=defaultdict(Counter);selected=defaultdict(Counter)
    count=covers=images=0
    for seed in SEEDS:
        if not compact:
            with np.load(BASE/f'{seed}.npz') as z:box=dict(z)
            assert len(box['id'])==5801 and box['offset'][0]==0 and box['offset'][-1]==len(box['blob'])
        masks=read(BASE/f'{seed}_fixed.csv.gz')
        ids=set()
        for i,rows in enumerate(records(seed,BASE)):
            root=rows['bicubic']
            uid=root['id']
            assert uid not in ids and root['bits']=='0'
            ids.add(uid)
            group=root['ds']
            labels=[group] if group=='PaveCrack1300' else [group,'ALL',{'test':'ID','external':'OOD'}[root['split']]]
            n,area,P,N=map(int,(root['n'],root['area'],root['P'],root['N']))
            count+=1<<n;covers+=n*(1<<n)//2;images+=1
            if not compact:
                assert box['id'][i]==uid
                pos,neg,fp,fn=load_case(box,i,n)
                best=solve(area,n,pos,neg,fp,fn)
                assert best.tolist()==[[int(rows[k]['bits']),int(rows[k]['eligible'])] for k in ORACLES]
            def vals(t):return tuple(int(t[k]) for k in ('positive','negative','fp','fn'))
            for m,r in rows.items():
                index=int(r['bits'])
                got=vals(r)
                assert 0<=got[0]<1<<P and 0<=got[1]<1<<N and 0<=index<1<<n
                if not compact:assert got==(pos[index],neg[index],fp[index],fn[index])
                a=measures(area,got,vals(root))
                for k,v in a.items():assert math.isclose(float(r[k]),v,abs_tol=2e-14,rel_tol=1e-14),(k,v)
                if m in ORACLES[4:] or m=='veto':assert a['joint_ok']
                if m in ORACLES:assert 1<=int(r['eligible'])<=1<<n
                for label in labels:
                    for scope in ['all']+(['positive'] if area else [])+(['both'] if P and N else []):
                        stat=selected[seed,label,scope,m]
                        stat['images']+=1
                        stat.update({k:a[k] for k in ('iou','repairs','broken','added','removed','tp','fp','fn','joint_ok')})
            chosen=rows['crackpath']
            assert rows['veto']['bits']==(chosen['bits'] if chosen['joint_ok']=='1' else '0')
            now=[next(masks) for _ in FIXED]
            assert tuple(r['method'] for r in now)==FIXED
            far=int(now[0]['far'])
            signs=int(now[0]['delete_bits'])
            assert signs<1<<n and far<1<<N
            if not compact:
                packed=pos.astype(np.int64)+(neg.astype(np.int64)<<24)
                for k in range(n):
                    m=packed.reshape(-1,2,1<<k)
                    a,b=(1,0) if (signs>>k)&1 else (0,1)
                    assert not (m[:,a]&~m[:,b]).any()
            for r in now:
                method=r['method']
                for k in ('id','seed','ds','group','P','N','split','n','area'):assert r[k]==root[k]
                assert int(r['far'])==far and int(r['delete_bits'])==signs
                assert not ((int(r['nearest_p'])|int(r['common_p']))&~int(r['loose_p']))
                assert not (int(r['nearest_n'])&~int(r['any_n']))
                if method in rows:
                    assert (int(r['common_p']),int(r['any_n']))==vals(rows[method])[:2]
                for case,(x,y) in DEFS.items():
                    u,v=(int(r[k]) for k in (x,y))
                    a,b=(int(now[0][k]) for k in (x,y))
                    assert 0<=u<1<<P and 0<=v<1<<N
                    plus,loss,fpn,rem=map(int.bit_count,(u&~a,a&~u,v&~b,b&~v))
                    if method=='union' and case!='nearest':assert loss==rem==0
                    nf=far.bit_count()
                    stats=dict(images=1,P=P,N=N,F=nf,positive_images=int(P>0),negative_images=int(N>0),far_images=int(nf>0),
                        pos=u.bit_count(),neg=v.bit_count(),remote=(v&far).bit_count(),
                        repairs=plus,broken=loss,added=fpn,removed=rem,balance=100*(plus-loss-fpn+rem),
                        connected=u.bit_count()/max(P,1),false_link=v.bit_count()/max(N,1),far_link=(v&far).bit_count()/max(1,nf))
                    for label in labels:fixed[seed,label,case,method].update(stats)
        assert len(ids)==5801 and next(masks,None) is None
        print('checked',seed,len(ids),count,flush=True)
    assert count==proof['subsets']==232288281 and images==proof['images']==17403 and covers==proof['covers']
    for d,k,tag in [(fixed,'coherent_fixed','definition'),(selected,'coherent','population')]:
        div={'balance':'images','connected':'positive_images','false_link':'negative_images','far_link':'far_images','iou':'images'}
        for r in read(STATS/(k+'_seeds.csv')):
            stats=d.pop((int(r['seed']),r['scope'],r[tag],r['method']))
            for col,val in stats.items():
                den=stats[div[col]] if col in div else 1
                if den:assert abs(float(r[col])-val/den)<2e-10,(k,r['scope'],col,val,den,r[col])
                else:assert not r[col]
        assert not d
    return dict(images=images,subsets=count,covers=covers,policy_rows=images*len(FIXED),winner_rows=images*len(METHODS),
        explicit=proof['explicit'],route_checks=proof['route_checks'],full=not compact,sha=sha(BASE/'checks.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compact',action='store_true')
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    r=verify(a.compact)
    if a.write:
        assert not a.compact
        (BASE/'verified.json').write_text(json.dumps(dict(record=r,program=sha(Path(__file__))),indent=2)+'\n',encoding='utf8')
    print(r)
