"""Run the same candidate edits against two sources of reference marks.
An alternative conversion of the UNB polygons measures raster sensitivity.
Run from the research environment with the archive and the original training masks.
--replay makes no changes and compares every saved array and row.
"""
from rater_index import D,PLAN,MAN,archive,inside,sha
from common import *
from journal_lock import bind
from metrics import reference,score,transitions,detail,ACTION
from operations import apply
from _subset_paths import utility
from background_algebra import transform,direct
from contextlib import ExitStack
from collections import Counter
import csv,sys,cv2,gzip,tempfile
cv2.setNumThreads(0)
REF=PLAN['references']
ARMS=PLAN['arms']
CMP=[(0,1),(0,2),(1,2)]
HEAD='id group seed arm'
STATES='p00 p01 p10 p11 n00 n01 n10 n11'
BOTH=' '.join(f'{p}_{x}' for p in ['before','restored'] for x in ACTION)
def lock(new=False):
    record=read_json(D/'maps.json')
    files=[D/'maps.json',D/'maps_lock.json',D/'index.json','code/rater_plan.json','code/rater_score.py']
    for k,h in record['files'].items():
        assert sha(k)==h
        files.append(k)
    assert record['lock']==sha(D/'maps_lock.json')
    for k,h in read_json(D/'maps_lock.json')['files'].items():assert sha(k)==h
    return bind(D/'score_lock.json',files,'Reference sensitivity, fixed operations',new)
def marks(z,p,original):
    raw=z.read(p['unb'].replace('images/','labels/')[:-3]+'txt')
    polygons=[]
    for v in raw.decode('utf8').splitlines():
        if not v.strip():continue
        c,*rest=v.split()
        poly=np.asarray(rest,float).reshape(-1,2)
        assert c=='0' and len(poly)>=3 and (poly>=0).all() and (poly<=1).all()
        polygons.append(poly)
    h,w=p['shape']
    assert max(h,w)<=648 and min(h,w)<512
    source=cv2.imread(original['mask'],0)
    assert source.shape==(h,w)
    def raster(fn):
        canvas=np.zeros((640,640),'uint8')
        for poly in polygons:
            xy=fn(poly*640).astype(np.int32).clip(0,639)
            cv2.fillPoly(canvas,[xy],1,lineType=cv2.LINE_8)
        return cv2.resize(inside(canvas,p['rectangle']),(w,h),interpolation=cv2.INTER_NEAREST)
    arr=[(source>127).astype('uint8'),raster(np.rint),raster(np.floor)]
    return [cv2.resize(v,(512,512),interpolation=cv2.INTER_NEAREST) for v in arr],len(polygons),hashlib.sha256(raw).hexdigest()
def trial():
    for shape in [(360,640),(640,360),(484,648)]:
        from rater_index import rectangle
        full=np.zeros((640,640),'uint8')
        part=inside(full,rectangle(*shape))
        assert max(part.shape)==640
        part[:]=1
        assert int(full.sum())==part.size
    nchecks=0
    for n in (0,1,2,5,9):
        a=np.zeros((64,64),'u1');a[20,6:50]=1;a[40,6:50]=1
        o=np.zeros_like(a)
        for k in range(n):o[19:22,6+k*5]=1+k
        # Make regions single-signed and connected.
        a[o!=0]=0
        for m in (np.zeros_like(a),a,np.maximum(a,(o>0).astype('u1'))):
            r=reference(m)
            test=utility(a,o,m,r.paths(),r.coords(),n)
            for k in range(1<<n):
                v=np.asarray(r.quick(apply(a,o,k))[0])
                np.testing.assert_allclose(test[k],v[[0,1,2,3,4,5,7,8]],atol=1.e-12,rtol=0)
                nchecks+=1
    print('unit checks',nchecks,flush=True)
    return nchecks
def main(replay=False):
    tests=trial()
    if '--test' in sys.argv:return
    space(11.5)
    sig=lock(not replay)
    rows={r['id']:r for r in read_json(MAN)}
    members=[v for v in read_json(D/'index.json')['pairs'] if v['eligible']]
    info={m['id']:m for m in members}
    assert len(info)==len(members)==52 and len(REF)==3
    count=Counter();table=Counter();slices=[]
    outputs={}
    def save(f):
        to=D/f.name
        if not replay and not to.exists():f.replace(to);outputs[str(to)]=sha(to);return
        if f.suffix=='.npz':
            with np.load(f) as a,np.load(to) as b:
                assert set(a.files)==set(b.files)
                for k in a.files:assert np.array_equal(a[k],b[k]),(to,k)
        else:
            def de(p):
                with gzip.open(p,'rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
            assert de(f)==de(to),to
        outputs[str(to)]=sha(to)
    with tempfile.TemporaryDirectory(dir='tmp',prefix='rater_scores_') as tmp:
        folder=Path(tmp)
        with ExitStack() as st:
            writers={}
            def writer(k,fields):
                w=csv.writer(st.enter_context(gzip.open(folder/(k+'.csv.gz'),'wt',encoding='utf8',compresslevel=5,newline='')))
                header=fields.split();assert len(set(header))==len(header)
                w.writerow(header)
                def send(*values):
                    assert len(values)==len(header),(k,header,values)
                    w.writerow(values);table[k]+=1
                writers[k]=send
                return send
            agreement=writer('agreement','id group key n_poly source target area_source area_target iou dice cldice boundary_f1 components_source components_target')
            images=writer('outcomes',HEAD+' mark index source threshold nodes edges sets n_all '+STATES+' '+BOTH)
            routes=writer('routes',HEAD+' mark route start_flat end_flat length negative state '+' '.join(f'{p}_{e}' for p in ('before','restored') for e in ('connected','coverage','gap','gaps','link')))
            atoms=writer('actions',HEAD+' kind bits original round floor')
            best=writer('choices',HEAD+' space mark bits original round floor')
            values={};src={}
            with archive() as z:
                for p in members:
                    uid=p['id']
                    arr,num,digest=marks(z,p,rows[uid])
                    values[uid]=arr
                    src[uid]=dict(unb=digest,polygons=num,grid=[hashlib.sha256(y.tobytes()).hexdigest() for y in arr])
                    for i,j in CMP:
                        y,v=arr[i],arr[j]
                        r=reference(y);e,*_=score(r,v)
                        agreement(uid,p['group'],p['key'],num,REF[i],REF[j],int(y.sum()),int(v.sum()),
                            *[e[k] for k in ('iou','dice','cldice','boundary_f1')],detail(r)['components'],detail(reference(v))['components'])
            for seed in SEEDS:
                with np.load(D/f'images_{seed}.npz') as z:d={k:z[k] for k in z.files}
                for arm in ARMS:
                    train=Path('runs/cross/data')/str(seed)/arm/'train.npz'
                    with np.load(train) as z:g={k:z[k] for k in ('id','alpha','beta','rewards','state_counts','inter','labels','base','full','n','e','s','pair','sub')}
                    for idx in np.flatnonzero(d['arm']==arm):
                        uid=str(d['id'][idx]);p=info[uid];head=(uid,p['group'],seed,arm)
                        t=int(d['index'][idx]);n,e,l=map(int,[d[k][idx] for k in ('n','e','s')])
                        assert g['id'][t]==uid and all(np.array_equal(d[k][idx],g[k][t]) for k in ('pair','sub','n','e','s'))
                        a,b,o=[d[k][idx] for k in ('a','b','regions')]
                        pairs=d['pair'][idx][:e].astype(int)
                        ids=1<<np.arange(n);edges=(1<<pairs[:,0])|(1<<pairs[:,1])
                        lib=d['sub'][idx][:l].astype(int)
                        assert np.array_equal(lib[:n+e+1],np.r_[0,ids,edges])
                        assert len(set(lib))==l
                        # Re-run the full metric and the accelerated implementation on the same rasters.
                        cube=[];ctxt=[];gain=[]
                        for j,(mark,y) in enumerate(zip(REF,values[uid],strict=True)):
                            r=reference(y);paths=r.paths()
                            base,old=r.quick(a);after,new=r.quick(b)
                            gain.append(after[0]-base[0])
                            states=transitions(old,new,paths)
                            pos=int(r.details()[5])
                            hist=np.stack([np.bincount(v,minlength=4) for v in (states[:pos],states[pos:])])
                            for k,(q,v,aa,bb) in enumerate(zip(paths,states,old,new,strict=True)):
                                routes(*head,mark,k,int(q[0]),int(q[1]),q[2],int(q[3]),int(v),*aa,*bb)
                            images(*head,mark,t,int(d['source'][idx]),int(d['thr'][idx]),n,e,l,1<<n,*hist.ravel(),*base,*after)
                            actions=utility(a,o,y,paths,r.coords(),n)
                            brute=np.asarray(r.actions(a,o.astype('int32'),lib.astype('int32')))
                            np.testing.assert_allclose(brute[:,[0,1,2,3,4,5,7,8]],actions[lib],atol=1.e-11,rtol=0)
                            u=actions[:,0].copy()
                            assert len(u)==1<<n and np.isfinite(u).all()
                            # Explicit masked checks also cover a non-library choice.
                            for key in set([int(u.argmax()),(1<<n)-1,int((idx+11)*997)%(1<<n)]):
                                np.testing.assert_allclose(r.quick(apply(a,o,key))[0][0],u[key],atol=1.e-11,rtol=0)
                                count['explicit']+=1
                            coeff=transform(u,.25);alpha=coeff[ids].copy()
                            for side in pairs.T:np.add.at(alpha,side,-.25*coeff[edges])
                            for subset in (ids,edges):
                                if len(subset):
                                    h=int(subset[idx%len(subset)])
                                    assert abs(direct(u,n,h,.25)-coeff[h])<1.e-11
                                    count['direct']+=1
                            if not j:
                                assert np.array_equal(hist,g['state_counts'][t])
                                for s0,s1 in [(brute,g['rewards'][t,:l]),(base,g['base'][t]),(after,g['full'][t]),
                                        (alpha,g['alpha'][t,:n]),(coeff[edges],g['beta'][t,:e]),(gain[-1],g['labels'][t,0])]:
                                    np.testing.assert_array_equal(np.asarray(s0,dtype='float32'),s1)
                                np.testing.assert_allclose(transform(u,0.)[edges],g['inter'][t,:e],atol=3.e-7,rtol=1.e-7)
                            cube.append(u);ctxt.append([coeff[ids],coeff[edges],alpha])
                            count.update(utilities=len(u),library=len(lib),paths=len(paths))
                        cube=np.stack(cube,axis=1)
                        slices.append(cube)
                        count.update(images=1,nodes=n,edges=e,sets=l)
                        atoms(*head,'restoration',-1,*gain)
                        for k in lib[1:]:
                            key=int(k);bits=key.bit_count()
                            if bits==2:
                                x=key&-key
                                delta=(cube[key]-cube[key-x])-(cube[x]-cube[0])
                            else:delta=cube[key]-cube[0]
                            atoms(*head,'joint' if bits>2 else 'edge' if bits==2 else 'node',key,*delta)
                        for j,(name,keys) in enumerate([('context_first',ids),('context_edge',edges),('context_linear',ids)]):
                            for k,v in enumerate(keys):atoms(*head,name,v,*[q[j][k] for q in ctxt])
                        for area,keys in [('library',np.sort(lib)),('all',np.arange(1<<n))]:
                            for j,mark in enumerate(REF):
                                top=int(keys[np.argmax(cube[keys,j])])
                                best(*head,area,mark,top,*(cube[top]-cube[0]))
                    print(seed,arm,'totals',dict(count),flush=True)
        for name in writers:save(folder/(name+'.csv.gz'))
        ends=np.cumsum([0]+[len(k) for k in slices])
        f=folder/'cube.npz'
        np.savez_compressed(f,u=np.vstack(slices),offset=ends)
        save(f)
    receipt=dict(lock=sig,files=outputs,source=src,tests=tests,totals=dict(count),tables=dict(table))
    assert count['images']==468 and len(ends)==469 and count['utilities']==3*ends[-1]
    if not replay and not (D/'scores.json').exists():write_json(D/'scores.json',receipt)
    assert read_json(D/'scores.json')==receipt
    print('raw rows',dict(table),'replayed' if replay else 'checked')
if __name__=='__main__':main('--replay' in sys.argv)
