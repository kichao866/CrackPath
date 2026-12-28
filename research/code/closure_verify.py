"""Verify matched closing controls using Python 3.11 standard library and the compact audit data."""
import argparse,csv,gzip,os,math,sys,hashlib,json
from collections import defaultdict
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
AUD='results/audit/closure/'
SEEDS=['42','3407','2026']
FIELDS=['iou','connected','common_c','false_link','common_w','fp','fn','utility']
def stamp(p):
    with (BASE/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
    return json.loads((BASE/p).read_text(encoding='utf-8'))
def stream(name):
    with (gzip.open if str(name).endswith('.gz') else open)(BASE/name,'rt',encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f)
def near(a,b,tol=1.e-9):
    assert (a is None and b=='') or (a is not None and math.isclose(float(a),float(b),abs_tol=tol,rel_tol=tol)),(a,b)
def weighted_size(r):
    if r['split']=='val':return ['source_val']
    if r['split']=='dev':return ['CFD']
    if r['ds']=='PaveCrack1300':return [r['ds']]
    if r['ds'] in ('LSU','Concrete400'):return [r['ds']+'_'+r['original_split']]
    return [r['ds'],'ID' if r['split']=='test' else 'OOD','ALL']
def verify(compact=False):
    assert __debug__
    seen=set()
    def check(files,missing_ok=False):
        for name,h in files.items():
            if not (BASE/name).is_file() and missing_ok:continue
            assert stamp(name)==h,name
            seen.add(name)
    methods=load('code/closure_plan.json')['methods']
    rec=load(AUD+'checks.json')
    for k in ('seal','plan','projection_patch'):check(load(AUD+k+'.json')['files'],compact)
    old,new=[(BASE/p).read_bytes() for p in ('code/closure_stats.py','code/closure_stats2.py')]
    assert old.replace(b'assert y[keys].equals(units)',b'assert y[keys].equals(units[keys])')==new
    assert rec['seal']==stamp(AUD+'seal.json')
    for k in ('tables','sources','projections'):check(rec[k],compact and k=='sources')
    check({'code/'+k:v for k,v in rec['programs'].items()})
    cells=defaultdict(lambda:defaultdict(float))
    rows=instances=0
    for tag in ('original','extra'):
        fresh=tag=='extra'
        root='results/acquisition/' if fresh else 'results/'
        inp='results/audit/capture_index.json' if fresh else 'data/index/manifest.json'
        ids=[r for r in load(inp) if r['split']!='train']
        assert len(ids)==(852 if fresh else 6327)
        for seed in SEEDS:
            folder=root+('closing/' if fresh else 'certified/closing/')+seed+'/'
            info=load(folder+'complete.json')
            assert info['seal']==rec['seal'] and methods==info['methods']
            assert info['source']==stamp(root+'certified/'+seed+'/complete.json')
            assert str(info['seed'])==seed and not info['trial'] and info['acquisition']==fresh
            assert info['images']==len(ids) and info['image_method_rows']==len(methods)*len(ids)
            projection=stream(AUD+tag+'_'+seed+'.csv.gz')
            for ref,r,z in zip(ids,stream(folder+'decisions.csv.gz'),projection,strict=True):
                instances+=1
                for t in ['id','ds','group']:assert r[t]==ref[t]==z[t]
                assert ref['split']==z['split']
                scopes=weighted_size(ref)
                pos,neg=int(float(z['positive_paths'])),int(float(z['negative_paths']))
                data={}
                for k in methods:
                    rows+=1
                    a,b,c,d,n=[int(r[k+'_'+t]) for t in ('nearest_p','nearest_n','common_p','common_n','n_components')]
                    assert n>=0 and min(a,b,c,d)>=0 and max(a,c)<(1<<pos) and max(b,d)<(1<<neg)
                    if k=='bicubic':i,j,g,h=a,b,c,d
                    if k in ['protect_cp','protect_fill']:assert not (i&~a or g&~c) and j==b and h==d
                    if k not in ['crackpath','protect_cp']:assert not (g&~c or h&~d)
                    tp,fp,fn=[int(z[k+'_'+key]) for key in ('tp','fp','fn')]
                    assert min(tp,fp,fn)>=0
                    data[k]=(tp,fp,fn,a,b,c,d)
                    if k!='bicubic':assert tp+fn==data['bicubic'][0]+data['bicubic'][2]
                    u=float(z[k+'_utility']);iou=tp/(tp+fp+fn) if tp+fp+fn else 1.
                    for scope in scopes:
                        s=cells[scope,seed,k]
                        s['n_images']+=1;s['tp_total']+=tp;s['fp_total']+=fp;s['fn_total']+=fn
                        s['iou']+=iou;s['utility']+=u;s['n_components']+=n
                        for v,m,div,key,count in [(a,i,pos,'connected','p'),(b,j,neg,'false_link','n'),
                                              (c,g,pos,'common_c','common_c_'),(d,h,neg,'common_w','common_w_')]:
                            if div:
                                s[key]+=v.bit_count()/div
                                s[key+'_size']+=1
                            orig=count in ('p','n')
                            s[count+('01' if orig else 'gain')]+=(v&~m).bit_count()
                            s[count+('10' if orig else 'loss')]+=(m&~v).bit_count()
                            if orig:
                                s[count+'11']+=(v&m).bit_count()
                                s[count+'00']+=div-(v|m).bit_count()
                for l,k in [('bicubic','protect_fill'),('protect_fill','assigned4'),('assigned4','separate4'),
                            ('separate4','disk4'),('bicubic','closing')]:
                    x,y=data[l],data[k]
                    assert x[0]<=y[0] and x[1]<=y[1] and x[2]>=y[2] and not (x[5]&~y[5] or x[6]&~y[6])
    raw={}
    for r in stream('results/stats/closure_seeds.csv'):
        ix=r['scope'],r['seed'],r['method'];s=cells[ix];m=s['n_images']
        assert m and ix not in raw
        for key in ['n_images','fp_total','fn_total','p01','p10','p11','p00','n01','n10','n11','n00',
                    'common_c_gain','common_c_loss','common_w_gain','common_w_loss']:
            near(s[key],r[key],0.)
        for key in ['iou','utility','n_components']:near(s[key]/m,r[key])
        for key in ['connected','false_link','common_c','common_w']:
            q=s[key+'_size']
            near(s[key]/q if q else None,r[key])
        near(s['tp_total']/(s['tp_total']+s['fp_total']+s['fn_total']),r['micro_iou'])
        raw[ix]=r
    assert len(raw)==len(cells)==360
    families=defaultdict(dict)
    for r in stream('results/stats/paired_closure.csv'):
        a,b,m,label=r['A'],r['B'],r['metric'],r['scope']
        assert a=='protect_fill' and b!=a and m in FIELDS and r['experiment']=='closure'
        tab=families[label]
        assert (b,m) not in tab
        vals=[float(raw[label,s,a][m])-float(raw[label,s,b][m]) for s in SEEDS]
        near(sum(vals)/3,r['delta_A_minus_B'])
        tab[b,m]=float(r['p_paired_group_wilcoxon']),float(r['p_holm'])
    assert len(families)==15
    for v in families.values():
        assert len(v)==56
        prob=0.
        for idx,(p,h) in enumerate(sorted(v.values())):
            assert 0<=p<=h<=1
            prob=min(1.,max(prob,(56-idx)*p))
            near(prob,h)
    assert rows==172296 and instances==21537
    return dict(verified_files=len(seen),image_seed_instances=instances,mask_rows=rows,seed_cells=len(raw),tests=sum(map(len,families.values())))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compact',action='store_true')
    print(json.dumps(verify(p.parse_args().compact)))
