"""Replay frozen image edits with five definitions of path connectivity.

Usage: python replay_settings.py <Analysis folder> [output directory]
Requires NumPy and OpenCV. Reads exact.csv, separation.csv and npz files in the
Analysis package. No model is trained. Changes to the path tests are evaluated
on the same 161 primary and 11 additional cases, identified by the original rule.
"""
import csv, json, hashlib, sys
from collections import Counter
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
RULES = ((4,7),(2,7),(6,7),(4,5),(4,9))
EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
assert EL.sum()==17

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(path, rows):
    with path.open('w',encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def render(d,code):
    switches=np.array([0]+[(int(code)>>j)&1 for j in range(len(d['delta_tp']))],dtype=np.uint8)
    return np.bitwise_xor(d['base'],switches[d['regions']])

def check_raster(d,mask):
    # Direct calculation on the entire 512 x 512 grid, independent of the subset graph.
    h,w=mask.shape
    labels=cv2.connectedComponents(np.ascontiguousarray(mask,dtype=np.uint8),connectivity=8)[1]
    covered=cv2.dilate(mask, EL).ravel()
    near={}
    for point in np.unique(d['anchors'][:,:2]):
        i,j=divmod(int(point),w)
        i0=max(i-6,0)
        j0=max(j-6,0)
        r,c=np.nonzero(mask[i0:i+7,j0:j+7])
        r+=i0
        c+=j0
        sq=(r-i)**2+(c-j)**2
        if r.size: hit=int(sq.argmin())
        for radius in [2,4,6]:
            near[point,radius]=int(labels[r[hit],c[hit]]) if r.size and sq[hit]<=radius**2 else 0
    result=[]
    for k,(a,b,neg) in enumerate(d['anchors']):
        path=d['pix'][d['ptr'][k]:d['ptr'][k+1]]
        n=int(covered[path].sum())
        result.append([bool(near[a,r] and near[a,r]==near[b,r] and (neg or 10*n>=q*len(path))) for r,q in RULES])
    return np.array(result,dtype=bool).T

def pieces(d):
    # An unchanged connected piece is permanently active. For each candidate region,
    # its original sign says whether selecting it activates or removes that piece.
    mask,reg=d['base'],d['regions']
    nfix,lab=cv2.connectedComponents(((mask>0)&(reg==0)).astype('uint8'),connectivity=8)
    flags=[0]*nfix
    for j in range(1,len(d['delta_tp'])+1):
        yy,xx=np.nonzero(reg==j)
        window=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
        mask_j=(reg[window]==j).astype('uint8')
        count,idx=cv2.connectedComponents(mask_j,connectivity=8)
        assert count==2 and np.ptp(mask[yy,xx])==0
        lab[yy,xx]=len(flags)
        flags.append(-j if mask[yy[0],xx[0]] else j)
    assert flags[0]==0
    pad=np.pad(lab,1)
    y,x=np.nonzero(reg)
    edges=set()
    for dy in range(3):
        for dx in range(3):
            a,b=lab[y,x],pad[y+dy,x+dx]
            valid=(a!=b)&(b>0)
            edges.update(zip(np.minimum(a[valid],b[valid]).tolist(),np.maximum(a[valid],b[valid]).tolist()))
    return lab,np.asarray(flags,dtype=int),sorted(edges)

def enumerate_regions(d):
    n=len(d['delta_tp'])
    codes=np.arange(1<<n,dtype=np.int32)
    switch={0:np.ones(codes.size,bool)}
    for j in range(1,n+1):
        switch[j]=((codes>>(j-1))&1).astype(bool)
        switch[-j]=np.logical_not(switch[j])
    labels,flag,edges=pieces(d)
    h,w=labels.shape
    ordered={}
    rays=sorted((dy*dy+dx*dx,dy,dx) for dy in range(-6,7) for dx in range(-6,7) if dy*dy+dx*dx<=36)
    for p in np.unique(d['anchors'][:,:2]):
        y,x=divmod(int(p),w)
        seen=set()
        seq=[]
        for dist,dy,dx in rays:
            if 0<=y+dy<h and 0<=x+dx<w:
                e=int(labels[y+dy,x+dx])
                if e and e not in seen:
                    seen.add(e)
                    seq.append((dist,e))
                    if flag[e]==0: break
        ordered[int(p)]=seq
    keep={0}|{q for edge in edges for q in edge}|{j for seq in ordered.values() for _,j in seq}
    ix={k:i for i,k in enumerate(sorted(keep))}
    # Disjoint sets maintained for all binary selections in parallel.
    parent=np.broadcast_to(np.arange(len(keep),dtype=np.int32),(len(codes),len(keep))).copy()
    def root(rows,x):
        b=parent[rows,x]
        while True:
            a=parent[rows,b]
            if np.array_equal(a,b):return a
            b=a
    for u,v in edges:
        rows=np.flatnonzero(switch[flag[u]]&switch[flag[v]])
        a=root(rows,ix[u])
        b=root(rows,ix[v])
        parent[rows,np.maximum(a,b)]=np.minimum(a,b)
    near={}
    for point,seq in ordered.items():
        for r in (2,4,6):
            who=np.zeros(codes.size,dtype=np.int32)
            for sq,j in reversed(seq):
                if sq<=r*r:
                    who[switch[flag[j]]]=ix[j]
            near[point,r]=root(codes,who)
    # A skeleton site is covered when any active foreground reaches it inside the ellipse.
    ys,xs=np.divmod(d['pix'],w)
    yp,xp=np.nonzero(EL)
    patch=np.pad(labels,2)[ys[:,None]+yp,xs[:,None]+xp]
    def patterns(a):
        for row in a:
            yield tuple(sorted(set(int(g) for g in flag[row[row!=0]])))
    cached={}
    output=np.zeros((len(RULES),len(codes),len(d['anchors'])),dtype=bool)
    for k,(u,v,neg) in enumerate(d['anchors']):
        i,j=map(int,d['ptr'][k:k+2])
        hits=np.zeros(len(codes),dtype=np.int32)
        if not neg:
            for pat,m in Counter(patterns(patch[i:j])).items():
                if not pat:continue
                if 0 in pat:hits+=m
                else:
                    if pat not in cached:cached[pat]=np.logical_or.reduce([switch[g] for g in pat])
                    hits+=m*cached[pat]
        for b,(r,q) in enumerate(RULES):
            x,y=near[u,r],near[v,r]
            output[b,:,k]=(x!=0)&(x==y)
            if not neg:output[b,:,k]&=(10*hits>=q*(j-i))
    return output

def case(folder,cohort,row,exact):
    sample=row['sample']
    path=folder/'data'/(sample+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    with np.load(path,allow_pickle=False) as h: d=dict(h)
    chosen=int(d['chosen'])
    states=enumerate_regions(d)
    k=states.shape[1]
    assert k==int(row['plans']) and chosen==int(row['chosen'])
    np.testing.assert_array_equal(d['a'],states[0,0,:])
    np.testing.assert_array_equal(d['m'],states[0,chosen,:])
    valid_set={0,chosen,k-1,chosen^(k-1),(k-1)//3,2*(k-1)//3}
    if int(row['free_n']):valid_set.add(int(row['free_bits']))
    for code in sorted(valid_set):
        np.testing.assert_array_equal(check_raster(d,render(d,code)),states[:,code,:])
    negative=d['anchors'][:,2].astype(bool)
    correct=states!=negative[None,None,:]
    expected=correct[:,0,:]|correct[:,chosen,:]
    feasible=((~expected[:,None,:])|correct).all(axis=2)
    assert int(feasible[0].sum())==int(row['free_n'])
    mixed=(~feasible[:,0])&(~feasible[:,chosen])
    conflict=(~feasible.any(axis=1))
    assert mixed[0] and np.all(~conflict | mixed)
    assert bool(conflict[0])==(sample in exact)
    valid_pixel=None
    if sample in exact and int(exact[sample]['pixel']):
        idx=json.loads(exact[sample]['pixel_indices'])
        edited=render(d,chosen)
        assert len(idx)==len(set(idx))==int(exact[sample]['pixel_changes'])
        assert np.all(edited.ravel()[idx]!=d['base'].ravel()[idx])
        edited.ravel()[idx]=d['base'].ravel()[idx]
        pixel_answers=check_raster(d,edited)
        valid_pixel=np.all((~expected)|(pixel_answers!=negative[None,:]),axis=1)
        assert valid_pixel[0]
    out=[]
    for j,(r,q) in enumerate(RULES):
        out.append(dict(cohort=cohort,sample=sample,seed=row['seed'],dataset=row['ds'],id=row['id'],group=row['group'],
                        radius=r,coverage=q/10,subsets=k,dense_checks=len(valid_set),
                        nominal_conflict=int(conflict[0]),mixed=int(mixed[j]),
                        feasible_subsets=int(feasible[j].sum()),conflict=int(conflict[j]),
                        preserved_by_fixed_minimum=int(valid_pixel[j]) if valid_pixel is not None else '',
                        all_mixed=int(mixed.all()),all_conflict=int(conflict.all()),
                        fixed_minimum_passes_all=int(valid_pixel.all()) if valid_pixel is not None else '',
                        common_whole_solutions=int(np.sum(feasible.all(axis=0)))))
    return out

def summary(rows,c):
    data=[]
    for r,q in RULES:
        block=[a for a in rows if a['cohort']==c and a['radius']==r and a['coverage']==q/10]
        block0=[a for a in block if a['nominal_conflict']]
        fixed=[a for a in block if a['fixed_minimum_passes_all']!='']
        cf=[a for a in fixed if a['all_conflict']]
        data.append(dict(cohort=c,radius=r,coverage=q/10,frozen_cases=len(block),
                         subsets=sum(a['subsets'] for a in block),dense_checks=sum(a['dense_checks'] for a in block),
                         mixed=sum(a['mixed'] for a in block),
                         conflicts=sum(a['conflict'] for a in block),
                         of_nominal_conflicts=sum(a['conflict'] for a in block0),
                         fixed_minima=len(fixed),fixed_pass=sum(a['preserved_by_fixed_minimum'] for a in fixed),
                         all_five_mixed=sum(a['all_mixed'] for a in block),
                         all_five_conflict=sum(a['all_conflict'] for a in block),
                         all_five_conflict_with_fixed_minimum=len(cf),
                         all_five_conflict_and_fixed_pass=sum(a['fixed_minimum_passes_all'] for a in cf),
                         fixed_pass_all=sum(a['fixed_minimum_passes_all'] for a in fixed),
                         common_subset_exists=sum(a['common_whole_solutions']>0 for a in block)))
    return data
def run(base,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    data=[]
    for cohort,folder in [('six',base),('Pave',base/'Pave')]:
        exact={a['sample']:a for a in read(base/'exact.csv') if a['cohort'].lower()==cohort.lower()}
        items=read(folder/'separation.csv')
        print(cohort, len(items), len(exact),flush=True)
        assert len(items)==(161 if cohort=='six' else 11)
        for i,row in enumerate(items,1):
            rows.extend(case(folder,cohort,row,exact))
            if i%30==0: print('Replayed',cohort,i,flush=True)
        d=summary(rows,cohort)
        data.extend(d)
        print(d[0])
        for x in d[1:]:
            print('Setting', x['radius'],x['coverage'],'mixed, conflicts, repeated, fixed pass',
              x['mixed'],x['conflicts'],x['of_nominal_conflicts'],x['fixed_pass'])
        save(out/'replay_details.csv',rows)
        save(out/'replay_summary.csv',data)
    assert data[0]['conflicts']==78 and data[0]['fixed_pass']==56
    assert data[5]['conflicts']==9 and data[5]['fixed_pass']==7
    print('All original subset counts and fixed corrections verified.')
if __name__=='__main__':
    if len(sys.argv)<2:sys.exit(__doc__)
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
