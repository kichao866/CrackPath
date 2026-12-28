"""Reuse the original segmentation training loop with a grouped source fold excluded."""
from cross_lock import base,seg,DIR,FOLDS,SEEDS,read_json,sha
from common import select,space
from argparse import Namespace
import train,sys
def fit_segment(s,f,trial):
    assert s in SEEDS and f in FOLDS
    sig=base()
    ids=read_json(DIR/'splits.json')['fold']
    def rows(split,domain):
        values=select(split,domain)
        if split=='train':
            values=[v for v in values if ids[v['id']]!=f]
        else:assert split=='val'
        return values
    assert train.select is select
    train.select=rows
    try:
        a=Namespace(model='segformer',seed=s,init=None,epochs=16,scale=1.,view='bicubic',
                    tag='cross/source'+str(f),smoke=trial,fold_excluded=f,split_hash=sha(DIR/'splits.json'),base_seal=sig)
        space(11.5)
        train.run(a)
    finally:train.select=select
    if not trial:
        root=seg(f,s)
        record=read_json(root/'done.json')
        assert record['epochs']==16 and record['n_train']==sum(v!=f for v in ids.values()) and record['n_val']==408
if __name__=='__main__':fit_segment(int(sys.argv[1]),int(sys.argv[2]),'--trial' in sys.argv)
