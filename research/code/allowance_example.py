"""A worked 2-block example. Choice is by the proposal, without inspecting labels.
Default replays the selection and independently enumerates the selected example.
Use --write on the full experiment to generate the demonstration files once.
"""
from pathlib import Path
import sys,subprocess,itertools,hashlib,json,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/cases/Quota'
RAW=ROOT/'results/allowance/original'
SEEDS=(42,3407,2026)
def choice():
    best=None;totals=np.zeros(4,np.int64)
    for seed in SEEDS:
        with np.load(RAW/str(seed)/'facts.npz') as d:
            assert d['models'][0]=='crackpath' and d['caps'][2]==2
            exact,greedy,each=d['benefit'][:,0,2].T
            keep=np.isin(d['split'],['test','external'])&(d['ds']!='PaveCrack1300')
            assert keep.sum()==4502
            gap=exact-np.maximum(greedy,each)
            totals+=np.array([keep.sum(),((exact>greedy)&keep).sum(),((exact>each)&keep).sum(),((gap>0)&keep).sum()])
            j=int(np.argmax(np.where(keep,gap,-1)))
            if best is None or gap[j]>best[0]:best=(int(gap[j]),seed,j)
    return (*best,totals.tolist())
def case():
    advantage,seed,j,totals=choice()
    with np.load(RAW/str(seed)/'facts.npz') as d:
        start,end=map(int,d['index'][3*j:3*j+2])
        uid=str(d['id'][j])
        details=[dict(pixels=int(w),force=int(a),edges=[]) for w,a in zip(d['changed'][start:end],d['forced'][start:end])]
        for k,x,y in d['edge']:
            if start<=k<end:details[k-start]['edges'].append([int(x),int(y)])
        kept,greedy,additive=d['benefit'][j,0,2].tolist()
        bits=sum(1<<k for k,x in enumerate(d['selected'][start:end]) if int(x)&4)
        region=int(d['blocks'][j,0,2])
        name=d['names'].tolist();m=d['measures'][j]
        measured={a:dict(zip(d['columns'].tolist(),[float(x) if np.isfinite(x) else None for x in m[name.index(a)]]))
                  for a in ('bicubic','crackpath_2','crackpath_64')}
    # No branch-and-bound, cover reduction or shared states.
    count=0;solution=None
    for k in (0,1,2):
        for marks in itertools.combinations(range(64),k):
            r=sum(1<<z for z in marks)
            feasible=sum(1<<i for i,d in enumerate(details) if (d['force']&~r)==0 and
                         all((a in marks or b in marks) for a,b in d['edges']))
            for zones in range(1<<len(details)):
                count+=1
                if zones&~feasible:continue
                score=sum(d['pixels'] for i,d in enumerate(details) if zones>>i&1)
                trial=(-score,k,zones,r)
                if solution is None or trial<solution:solution=trial
    assert solution==(-kept,region.bit_count(),bits,region)
    return dict(choice='Largest number of retained pixels over the better of greedy and additive, six test datasets, k=2. Ties follow seed order 42, 3407, 2026 then file order.',
               total=totals[0],beats_greedy=totals[1],beats_additive=totals[2],beats_both=totals[3],
               extra=advantage,id=uid,seed=seed,index=j,attempts=count,problem=details,retained=kept,greedy=greedy,
               additive=additive,marks=[k for k in range(64) if region>>k&1],zones=[k for k in range(len(details)) if bits>>k&1],
               measurements_after_selection=measured)
def generate(q):
    from predictions import Reader
    from inspection import read,png
    assert not OUT.exists()
    with tempfile.TemporaryDirectory(dir=OUT.parent) as folder:
        t=Path(folder)
        with Reader(RAW/str(q['seed'])) as model:
            a,b,c=[model.read(q['id'],name) for name in ['bicubic','crackpath_64','crackpath_2']]
        png(t/'a.png',a*255);png(t/'b.png',b*255)
        temp=t/'out'
        subprocess.run([sys.executable,'-u',ROOT/'code/allowance.py',t/'a.png',t/'b.png',temp,'--blocks','2'],check=True)
        for original,key in zip((a,b,c),('before','unrestricted','after')):
            assert np.array_equal(original,read(temp/(key+'.png')))
        temp.rename(OUT)
def run():
    if not __debug__:raise RuntimeError('Enable assertions')
    note=case()
    if '--write' in sys.argv:generate(note)
    get=lambda file:json.loads((OUT/file).read_text(encoding='utf8'))
    job=get('quota.json')
    assert job['retained']==note['retained'] and job['selected_zones']==note['zones']
    assert get('review.json')['sets']['selected']==note['marks']
    path=OUT/'example.json'
    note.update(files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.iterdir()) if f!=path and f.is_file()})
    if '--write' in sys.argv:
        path.write_text(json.dumps(note,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    assert note==get(path.name)
    print('Case',note['id'],note['marks'],note['zones'],note['attempts'],note['extra'])
if __name__=='__main__':run()
