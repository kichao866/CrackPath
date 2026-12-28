"""Fixed supplement screening; the two image collections share the exact candidate and registration code.
Use on an isolated run of this module only. No masks, predictors or outcomes enter candidate matching.
"""
from common import *
from dam_lock import HOME,PLAN,SCREEN,INDEX,lock,DESIGN
from confirm_fetch import fingerprint
from prepare import imagehash
import confirm_data as base
import group_register as reg
import cv2,sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
WORK=Path('tmp/dam')
CANDIDATES=WORK/'candidates.json'
ORIGINAL=base.source_rows
def previous():
    old=ORIGINAL()+read_json(HOME/'confirmation.json')+read_json('data/index/uav_unlabeled.json')
    def add(r):
        if not ('phash' in r and 'rgb_sha256' in r):
            im=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            z=hashlib.sha256(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).hexdigest()
            if 'rgb_sha256' in r:assert r['rgb_sha256']==z
            r.update(phash=imagehash(im)[0],rgb_sha256=z)
        return r
    with ThreadPoolExecutor(4) as p:old=list(p.map(add,old))
    assert len({r['id'] for r in old})==len(old)==10078
    return old
def run(stages):
    lock()
    space(10.5)
    assert CANDIDATES.exists()
    raw=read_json(CANDIDATES)
    assert len({r['id'] for r in raw})==len(raw)
    verified=WORK/'aligned.json'
    gallery=previous()
    reg.DATA.update({r['id']:r for r in gallery})
    base.RAW=CANDIDATES
    base.SCRATCH=WORK
    base.MANIFEST=INDEX
    base.EVIDENCE=verified
    base.source_rows=lambda:gallery
    for k in stages:
        if k=='features':base.features()
        elif k=='vote':base.vote()
        elif k=='confirm':
            base.confirm()
            d=read_json(verified)
            assert len(raw)==d['new']==d['kept']+len(d['excluded'])
            accepted=read_json(INDEX)
            assert len({r['rgb_sha256'] for r in accepted})==len(accepted)
            assert not {r['rgb_sha256'] for r in accepted}.intersection(r['rgb_sha256'] for r in gallery)
            d['earlier_supplement_archives']=d.pop('archives')
            d.update(archive=fingerprint(HOME/'dam_archive.json'),annotation=fingerprint(HOME/'dam_annotation.json'),
                     design=fingerprint(PLAN),index=fingerprint(INDEX),previous_counts=dict(Counter(r['ds'] for r in gallery)),
                     largest_group=max(Counter(r['group'] for r in accepted).values()))
            if SCREEN.is_file():assert read_json(SCREEN)==d
            else:write_json(SCREEN,d)
            print('earlier',len(gallery),'dam',len(raw),'eligible',len(accepted),'groups',d['groups'],'largest',d['largest_group'])
        else:raise ValueError(k)
if __name__=='__main__':run(sys.argv[1:] or ['features','vote','confirm'])
