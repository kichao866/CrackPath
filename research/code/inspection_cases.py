"""All six-set examples where the disc-padded alert missed an observed CrackPath false link.
Micro-averaging counts seed observations, including repeats of the same reference.
"""
from inspection_lock import *
from inspection import inspect,cells,board,bits,raster
from metrics import reference
from predictions import Reader
import cv2,sys
def make(write=False):
    select_rows=select(['val','dev','test','external'])
    out=[];masks=[];grid=board((512,512))
    for ext,s,folder in sources():
        if ext!='original':continue
        with np.load(AUDIT/(ext+'_'+str(s)+'.npz')) as z:
            k=METHODS.index('crackpath')
            current=z['values'][:,k,:]
            st=z['state'];areas=z['sites'][:,24:]
            assert z['id'].tolist()==[r['id'] for r in select_rows]
        with Reader(folder) as rd:
            for i,r in enumerate(select_rows):
                if r['split'] not in ('test','external') or r['ds'] not in DOMAINS+PRIMARY_EXTERNAL:continue
                for k0 in bits(st[i,k+1,1]&~st[i,0,1]):
                    if areas[i,k0]&current[i,5]:continue
                    uid=r['id']
                    a=rd.read(uid,'bicubic');m=rd.read(uid,'crackpath')
                    ans,values=inspect(a,m)
                    ref_mask=read_pair(r)[1];ref=reference(ref_mask)
                    num=len(ref.coords())+k0
                    start,end,_,negative=map(int,ref.paths()[num])
                    assert negative==1
                    ua,um,uy=[raster(g)[0][[start,end]].tolist() for g in [a,m,ref_mask]]
                    assert not (ua[0]==ua[1]>0) and um[0]==um[1]>0 and uy[0]!=uy[1] and all(uy)
                    touched=cells(grid.ravel()[[start,end]])
                    assert touched==areas[i,k0] and not (touched&ans['margin']) and touched&ans['selected']
                    assert ans['selected']==current[i,0] and ans['margin']==current[i,5]
                    out.append(dict(id=uid,ds=r['ds'],seed=s,route=num,negative_id=k0,
                        xy=[[p%512,p//512] for p in (start,end)],old=ua,new=um,truth=uy,
                        edit=list(bits(ans['changed'])),padded=list(bits(ans['margin'])),minimum=list(bits(ans['selected'])),
                        endpoints=list(bits(touched)),forced=list(bits(ans['forced']))))
                    masks.append(np.stack([a,m,ref_mask]))
    assert len(out)==2
    f=AUDIT/'missed.npz';g=AUDIT/'missed.json'
    if write:
        np.savez_compressed(f,masks=np.stack(masks))
        write_json(g,dict(cases=out,archive=sha(f),program=sha('code/inspection_cases.py')))
    else:
        with np.load(f) as z:assert np.array_equal(z['masks'],np.stack(masks))
        assert read_json(g)==dict(cases=out,archive=sha(f),program=sha('code/inspection_cases.py'))
    return out
if __name__=='__main__':print(make('--write' in sys.argv))
