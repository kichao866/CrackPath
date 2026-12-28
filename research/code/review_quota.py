"""Make a finite review queue from outputs of inspection.py. No model or labels needed.
python code/review_quota.py --blocks 12 A/review.json B/review.json --out workload.json
python code/review_quota.py --cap 3 A/review.json B/review.json --out workload.json
Each decision allows a candidate to enter review or retains the original. The program
does not modify a mask. Check each accepted change in context. No safety or timing claim.
"""
import argparse,itertools,json,random,math,sys
from pathlib import Path
def checked(cost):
    if any(type(k)!=int or not 0<=k<=64 for k in cost):raise ValueError('Costs must be integers in 0..64')
def admission(cost,resource,limit):
    """Inclusion probabilities at a given expected capacity. Boundary ties receive equal probability."""
    checked(cost)
    if resource not in ('blocks_uniform','frames_uniform','blocks_light'):raise ValueError(resource)
    w=[int(c>0) if resource=='frames_uniform' else c for c in cost]
    if not 0<=limit<=sum(w):raise ValueError('Expected capacity outside attainable interval')
    if resource!='blocks_light':
        p=[(limit/sum(w) if c else 1.) for c in range(2)] if sum(w) else [1.,1.]
        return [p[int(k>0)] for k in cost]
    credit=limit
    by_cost={0:1.}
    for k in sorted(set(cost)-{0}):
        size=k*cost.count(k)
        by_cost[k]=min(1.,credit/size)
        credit=max(0,credit-size)
    return [by_cost[x] for x in cost]
def choose(cost,*,blocks=None,cap=None,seed=42):
    """Indivisible decisions. For an aggregate block budget, this maximises number admitted."""
    checked(cost)
    if (cap is None)==(blocks is None):raise ValueError('Specify one form of budget')
    if cap is not None:
        if type(cap)!=int or not 0<=cap<=64:raise ValueError('Frame limit outside 0..64')
        return [k<=cap for k in cost]
    if type(blocks)!=int or blocks<0:raise ValueError('Total limit must be a nonnegative integer')
    order=list(range(len(cost)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda j:cost[j])
    active=[False]*len(cost)
    for j in order:
        if cost[j]>blocks:break
        active[j]=True
        blocks-=cost[j]
    return active
def unit():
    count=0
    for k in itertools.product(range(4),repeat=4):
        cost=list(k)
        for b in range(sum(k)+1):
            mask=choose(cost,blocks=b)
            actual=sum(c*a for c,a in zip(cost,mask))
            assert actual<=b
            best=max(sum(z) for z in itertools.product((0,1),repeat=len(k)) if sum(x*c for x,c in zip(z,k))<=b)
            assert sum(mask)==best
            for name in ('blocks_uniform','blocks_light'):
                p=admission(cost,name,b)
                assert all(0<=v<=1 for v in p) and math.isclose(sum(c*v for c,v in zip(k,p)),b)
                if name=='blocks_light':assert best-1.e-9<=sum(p)<best+1-1.e-10
            count+=1
        for b in range(sum(c>0 for c in cost)+1):
            p=admission(cost,'frames_uniform',b)
            assert math.isclose(sum(v for v,c in zip(p,cost) if c>0),b,abs_tol=1.e-11)
        for b in range(4):assert choose(cost,cap=b)==[v<=b for v in k]
    return count
def record(j,file):
    obj=json.loads(file.read_text(encoding='utf8'))
    selected=obj['sets']['selected']
    k=obj['required']
    checked([k])
    if not (len(set(selected))==len(selected)==k and all(type(a)==int and 0<=a<64 for a in selected)):
        raise ValueError('Invalid block record')
    if not set(obj['sets']['forced']).issubset(selected):raise ValueError('Omitted forced block')
    h,w=obj['shape']
    if type(h)!=int or type(w)!=int or min(h,w)<=0:raise ValueError('Invalid dimensions')
    return dict(position=j,folder=file.parent.name,shape=[h,w],masks=obj['masks'],required=k,selected=selected)
def main():
    if '--test' in sys.argv:
        print('Integer optimality and fractional checks:',unit())
        return
    p=argparse.ArgumentParser(description=__doc__)
    option=p.add_mutually_exclusive_group(required=True)
    option.add_argument('--blocks',type=int,help='Total number of blocks allowed across these items')
    option.add_argument('--cap',type=int,choices=range(65),metavar='0..64',help='Per-frame limit')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('files',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if len({f.resolve(strict=True) for f in a.files})!=len(a.files):p.error('Duplicate input path')
    rows=[record(i,f) for i,f in enumerate(a.files)]
    k=[v['required'] for v in rows]
    include=choose(k,blocks=a.blocks,cap=a.cap,seed=a.seed)
    for v,y in zip(rows,include,strict=True):
        v['action']=('inspect' if v['required'] else 'no_relation_alert') if y else 'keep_initial'
    out=dict(total=a.blocks,per_frame=a.cap,seed=a.seed,admitted=sum(include),spent=sum(c for c,m in zip(k,include) if m),
        note='Blocks are units of attention, not work time. Examine each frame. No alert does not imply correctness.',items=rows)
    with a.out.open('x',encoding='utf8') as f:json.dump(out,f,indent=2,ensure_ascii=False)
    print(len(rows),'items,',out['spent'],'blocks,',sum(include),'admitted')
if __name__=='__main__':main()
