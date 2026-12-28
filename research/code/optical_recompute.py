"""Full audit of the paired camera windows in a separate inventory.
Only references, masks and their metadata are used for this replay.
"""
from common import *
from optical_lock import RAW,STORE,TMP,seal,GEOM,sha
from optical_eval import data,obtain,row,SHIFT,NAMES,LABELS
from predictions import Reader
from audit_results import pixel_check,path_check
import recompute as rec
import sys,tempfile,pandas as pd
from functools import lru_cache
def configure(trial,root):
    tests=data(trial)
    byid={r['id']:r for r in tests}
    idx={row(t,k)['id']:dict(row(t,k),tile=t['id'],key=k) for t in tests for k in LABELS}
    @lru_cache(1)
    def load(k):return obtain(byid[k],trial)
    def get(entry,native=False):
        lr,_,labs=load(entry['tile'])
        return up(lr),labs[entry['key']]
    rec.read_pair=get
    rec.REFERENCE=idx;rec.STORE=root/'recomputed';rec.STAMP=rec.source_stamp()
    rec.STAMP.update({v:sha(Path('code')/v) for v in ['optical_recompute.py','optical_images.py','optical_eval.py','audit_results.py']})
    if not trial:rec.STAMP['geometry']=sha(GEOM)
    rec.STORE.mkdir(exist_ok=True,parents=True)
    return tests,load
def one(folder,root,tests,load,mark):
    cfg=read_json(folder/'complete.json')
    assert cfg['seal']==mark
    x=pd.read_csv(folder/'images.csv.gz')
    info=dict(folder=str(folder),checked_rows=pixel_check(x),images=len(tests)*2,
        sha256={z.name:sha(z) for z in sorted(folder.glob('*')) if z.is_file() and z.suffix in ['.gz','.json','.zst']},**path_check(folder,x))
    assert cfg['stored_masks']==info['unique_masks']
    dec=rec.load_index(folder,'decisions')
    seen=0
    with Reader(folder) as reader:
        d=pd.read_csv(folder/'shifts.csv.gz')
        checks={(r.id,r.method,r.dx,r.dy):(r.tp,r.fp,r.fn) for r in d.itertuples(index=False)}
        assert len(checks)==len(d)==len(tests)*len(LABELS)*len(SHIFT)*(len(NAMES)+1)
        for tile in tests:
            lr,b,labs=load(tile['id'])
            views=[row(tile,k)['id'] for k in LABELS]
            pred={m:reader.read(views[0],m) for m in NAMES}
            for name in pred:assert np.array_equal(pred[name],reader.read(views[1],name))
            assert np.array_equal(pred['union'],np.maximum(pred['bicubic'],pred['real']))
            same=int((labs['denser'].astype(bool)&labs['coarser'].astype(bool)).sum())
            for label,uid in zip(LABELS,views):
                entry=dec[uid]
                gt=labs[label]
                assert entry['source']==tile['id'] and int(entry['both'])==same
                assert int(entry['dense_only'])+same==labs['denser'].sum()
                assert int(entry['coarse_only'])+same==labs['coarser'].sum()
                for img,k in ((lr,'lr'),(b,'dense'),(gt,'reference')):
                    assert hashlib.sha256(img).hexdigest()==entry[k+'_sha256']
                other=labs['denser' if label=='coarser' else 'coarser']
                for dx,dy in SHIFT:
                    shifted=np.roll(gt,shift=(dy,dx),axis=(0,1))[4:-4,4:-4]
                    for name,mask in [*pred.items(),('other_label',other)]:
                        bins=np.bincount(((mask[4:-4,4:-4]<<1)+shifted).ravel(),minlength=4)
                        assert (bins[3],bins[2],bins[1])==checks.pop((uid,name,dx,dy))
                        seen+=1
        assert not checks
    name=root/'integrity'/(folder.name+'.json')
    write_json(name,dict(info,shifted_rows=seen))
    out=rec.single((name,0))
    return dict(**out,shifted_rows=seen,proof=sha(name),replay=sha(rec.STORE/name.name))
def run(trial=False):
    mark='trial' if trial else seal()
    with tempfile.TemporaryDirectory(prefix='optical_replay_',dir='results') as temp:
        root=Path(temp)/'audit' if trial else STORE;paths=Path(temp)/'raw' if trial else RAW
        if trial:shutil.copytree(TMP/'trial',paths)
        tests,load=configure(trial,root)
        summaries={str(s):one(paths/str(s),root,tests,load,mark) for s in SEEDS}
        assert len(set(v['truth_digest'] for v in summaries.values()))==1
        total={k:sum(q[k] for q in summaries.values()) for k in ['images','rows','paths','unique_masks','shifted_rows']}
        if not trial:write_json(root/'replay.json',dict(seal=mark,details=summaries,**total))
        print('paired camera recheck',total,flush=True)
if __name__=='__main__':run('--trial' in sys.argv)
