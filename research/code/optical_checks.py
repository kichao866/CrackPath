"""Re-solve the photometric fit with ordinary least squares. Verify sampling independently by integer programming."""
from common import *
from optical_lock import STORE,GEOM,INDEX,AUD,geometry,sha
from scipy.optimize import milp,Bounds,LinearConstraint
from itertools import product
from collections import Counter
def displacement(k):
    z=[]
    for y in (-k,k):
        for x in (-k,k):
            z.extend([[x,-y,1,0],[y,x,0,1]])
    return np.asarray(z,dtype=np.float64)
def quantiles(x):
    return dict(zip(['min','p25','median','p75','max'],map(float,np.percentile(x,[0,25,50,75,100]))))
def check():
    raw=read_json(GEOM)
    assert geometry()==raw['geometry_lock']
    ids={r['id']:r for r in read_json(INDEX)}
    links=read_json(AUD/'capture_screen.json')['links']
    seen=set();elig=[];taken=[];maxres=0.;n=0
    for c in raw['candidates']:
        link=links[int(c['pair'][1:])]
        ca,cb=(ids[c[u]] for u in ('coarse','dense'))
        assert not link['flip'] and not link['duplicate']
        assert ca['group']==cb['group']==c['group']
        assert c['coarse_height']!=c['dense_height']
        assert {ca['id'],cb['id']}=={link['a'],link['b']}
        m=np.array(link['matrix']);M=np.array(c['transform'])
        xy=np.asarray([[0.,0.],[101.,50.],[90.,2300.],[3400.,1550.],[111.,733.]])
        uv=xy@M[:2,:2].T+M[:2,2]
        u=(xy+.5)*560./max(ca['width'],ca['height'])-.5
        v=(uv+.5)*560./max(cb['width'],cb['height'])-.5
        if link['a']!=ca['id']:u,v=v,u
        assert np.max(abs(u@m[:,:2].T+m[:,2]-v))<1e-8
        assert abs(math.sqrt(np.linalg.det(M[:2,:2]))-c['sampling_ratio'])<1e-8
        points=set()
        if c['accepted']:
            elig.append(c);assert c['sampling_ratio']>=1.25
        assert c['selected']==bool(c['indices'])
        if c['selected']:
            assert c['coarse'] not in seen and c['dense'] not in seen
            seen.update((c['coarse'],c['dense']))
            assert len(set(c['indices']))==len(c['indices'])==min(len(c['accepted']),32)
        for i,t in enumerate(c['accepted']):
            n+=1
            x,y=t['x'],t['y']
            assert (x,y) not in points and x%128==64 and y%128==64
            points.add((x,y))
            a,b=[np.asarray(t[u]) for u in ('outer','inner')]
            assert min(a[:,2].min(),b[:,2].min())>=.40
            beta=np.linalg.lstsq(displacement(90),a[:,:2].ravel(),rcond=None)[0]
            for mat,k,name,bound in [(a,90,'outer_max',1.5),(b,32,'inner_max',1.25)]:
                mx=np.linalg.norm(mat[:,:2]-(displacement(k)@beta).reshape(-1,2),axis=1).max()
                assert abs(mx-t[name])<1e-8 and mx<=bound
            assert bool(mx<=.5)==t['tight']
            assert math.hypot(*beta[:2])<=.045
            for i1,j1 in ((0,0),(0,511),(511,511),(511,0),(183,206)):
                dx=(i1+.5)/4-64;dy=(j1+.5)/4-64
                u=x+63.5+dx*(1+beta[0])-dy*beta[1]+beta[2]
                v=y+63.5+dy*(1+beta[0])+dx*beta[1]+beta[3]
                direct=M[:2]@[u,v,1]
                assert all(direct>=2) and all(direct<[cb['width']-2,cb['height']-2])
                ref=np.array(t['to_dense'])@[i1,j1,1]
                maxres=max(maxres,float(abs(direct-ref).max()))
            assert t['measured_scale']>=1.25
            if i in c['indices']:
                taken.append(dict(pair=c['pair'],id=f"Optical_{c['pair']}_{i:04d}",coarse=c['coarse'],dense=c['dense'],group=c['group'],**t))
    assert maxres<1e-8 and taken==raw['images'] and n==raw['eligible_windows']
    assert len(taken)==raw['selected_windows'] and len(seen)==2*raw['pairs']
    assert len(elig)==raw['qualifying_pairs']
    vertices=sorted({r[k] for k in ('coarse','dense') for r in elig})
    incidence=np.array([[int(v==r['coarse'] or v==r['dense']) for r in elig] for v in vertices])
    weights=np.asarray([min(32,len(r['accepted'])) for r in elig])
    solution=milp(-weights-32.*len(elig)-1.,integrality=1,bounds=Bounds(0.,1.),constraints=LinearConstraint(incidence,0.,1.),options={'mip_rel_gap':0.})
    assert solution.success
    assert int(np.rint(solution.x).sum())==raw['pairs'] and int(np.rint(solution.x)@weights)==len(taken)
    report=dict(source=sha(GEOM),checker=sha(__file__),accepted=n,cardinality=raw['pairs'],sample_size=len(taken),max_abs_error=maxres,
        window_counts=dict(Counter(t['group'] for t in taken)),tight_counts=dict(Counter(t['group'] for t in taken if t['tight'])),
        frame_pairs=dict(Counter(r['group'] for r in elig if r['selected'])),nominal_height_reversals=sum(c['height_reversal'] for c in raw['candidates']),
        selected_reversals=sum(c['height_reversal'] for c in elig if c['selected']),scale=quantiles([r['measured_scale'] for r in taken]),
        max_heldout_error=quantiles([r['inner_max'] for r in taken]),min_correlation=quantiles([r['inner_corr'] for r in taken]))
    p=STORE/'geometry_check.json'
    if p.exists():assert read_json(p)==report
    else:write_json(p,report)
    print(report)
if __name__=='__main__':check()
