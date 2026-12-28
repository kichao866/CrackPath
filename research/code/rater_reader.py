"""Regenerate the single-crop decision explorer. All inputs are archived in both versions.
The masks are predictions and the displayed reference support consists of counts.
Run --verify to check the byte image of the archived page after numerical replay.
"""
from rater_stats import *
import base64,hashlib
def b64(v):return base64.b64encode(v.tobytes(order='C')).decode('ascii')
def unique(items):
    v,=list(items)
    return v
def body():
    meta=read(P+'case.json');uid=meta['id']
    for f,h in meta['files'].items():assert sha(f)==h
    def selected(k):
        return [r for r in frame(k) if r['id']==uid and r['arm']=='held']
    common=selected('common')
    ov=selected('overlap')
    outcomes=selected('outcomes')
    sites=list(rows(P+'case_routes.csv'))
    parts=[]
    with np.load(ROOT/(P+'case.npz')) as z:data=z['data']
    assert data.shape==(3,3,16384,8)
    codes=np.arange(16384)
    sel=((codes[:,None]>>np.arange(14))&1).astype('float64')
    for i,s in enumerate(seeds):
        values=data[i]
        with np.load(ROOT/(P+f'images_{s}.npz')) as z:
            g,=np.flatnonzero((z['id']==uid)&(z['arm']=='held'))
            a=z['a'][g];o=z['regions'][g]
        item=unique(q for q in common if int(q['seed'])==s and q['space']=='all')
        top=int(item['first']);best=int(item['chosen'])
        delta=top^best;assert not delta&(delta-1) and best<top
        h=[r for r in ov if int(r['seed'])==s]
        assert [int(r['region']) for r in h]==list(range(-1,15))
        boxes=[]
        for j,r in enumerate(h[2:],1):
            y,x=np.where(o==j);drop=int(r['sign'])==-1
            assert len(y)==int(r['area']) and (a[y,x]==int(drop)).all()
            boxes.append(dict(index=j,drop=drop,size=len(x),support=[int(r[t]) for t in refs],
                    bounds=[int(x.min()),int(y.min()),int(x.max()),int(y.max())]))
        gain=values[:,:,0]-values[:,0,0][:,None]
        optimum=gain.max(1)
        regret=np.max(optimum[:,None]-gain,axis=0)
        eligible=np.min(gain,axis=0)>=0
        assert np.argmax(gain[0])==top and np.where(eligible,regret,np.inf).argmin()==best
        assert int(eligible.sum())==int(item['admissible'])
        assert boxes[delta.bit_length()-1]['drop']
        display=[]
        for j,m in enumerate(refs):
            chart=values[j]
            ref=unique(u for u in outcomes if int(u['seed'])==s and u['mark']==m)
            pos,neg=[sum(int(ref[t]) for t in state if t[0]==kind) for kind in 'pn']
            assert (pos,neg)==(24,1)
            base_pred=int(h[0]['area']);tp0=int(h[0][m]);alltrue=tp0+int(float(ref['before_fn']))
            fg=base_pred+sel@np.array([int(v['area'])*int(v['sign']) for v in h[2:]])
            tp=tp0+sel@np.array([int(v[m])*int(v['sign']) for v in h[2:]])
            assert np.array_equal(fg-tp,chart[:,6]) and np.array_equal(alltrue-tp,chart[:,7])
            union=alltrue+fg-tp
            jaccard=tp/union
            dice=2*tp/(fg+alltrue)
            c,w,cov=chart[:,3:6].T
            u=.45*dice+.15*jaccard+.25*c+.15*cov-.2*w
            np.testing.assert_allclose(np.stack([u,jaccard,dice],1),chart[:,:3],rtol=0,atol=1.e-12)
            connected=np.rint(c*pos).astype('uint8');wrong=np.rint(w*neg).astype('uint8')
            assert np.array_equal(c,connected/pos) and np.array_equal(w,wrong/neg)
            for bits in (0,top,best):
                raw=[q for q in sites if int(q['seed'])==s and int(q['bits'])==bits and q['mark']==m]
                assert len(raw)==25
                assert sum(int(float(q['connected'])) for q in raw if q['negative']=='0')==connected[bits]
                assert sum(int(float(q['connected'])) for q in raw if q['negative']=='1')==wrong[bits]
                assert abs(sum(float(q['coverage']) for q in raw)/pos-cov[bits])<1.e-12
            display.append(dict(area=alltrue,pre=base_pred,tp=tp0,best=int(np.argmax(gain[j])),u=b64(chart[:,0].astype('<f8')),
                c=b64(connected),w=b64(wrong),cov=b64(cov.astype('<f8'))))
        panel=dict(seed=s,best=best,top=top,focus=delta.bit_length(),boxes=boxes,metrics=display,
            viable=int(eligible.sum()),mask=b64((a*16+o).astype('uint8')))
        parts.append(panel)
    return dict(id=uid,unb=meta['key'],parts=parts)
def main():
    content=body()
    source='code/rater_view.html'
    x=(ROOT/source).read_text(encoding='utf8')
    assert x.count('@@DATA@@')==1
    data=x.replace('@@DATA@@',json.dumps(content,ensure_ascii=True,separators=(',',':'))).encode('utf8')
    to='reports/Reference.html'
    if '--verify' not in sys.argv:
        (ROOT/to).parent.mkdir(exist_ok=True)
        (ROOT/to).write_bytes(data)
    assert data==(ROOT/to).read_bytes()
    receipt=dict(files={k:sha(k) for k in [source,'code/rater_reader.py',to,P+'case.json']},choices=49152,outcomes=147456)
    p=ROOT/(P+'reader.json')
    if '--verify' not in sys.argv:p.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    assert read(P+'reader.json')==receipt
    print('Reference case',content['id'],len(data),hashlib.sha256(data).hexdigest())
if __name__=='__main__':main()
