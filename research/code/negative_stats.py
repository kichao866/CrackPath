"""Count necessary conditions. These are upper bounds, never implemented predictions."""
from negative_lock import DIR,sha,freeze
from common import *
from analysis_tables import intervals,TABLE
from certified_stats import partitions
import pandas as pd,sys
NUM=['P','N','base_area','extra_area','q_added','cp_added','disc_added','cp_forbidden','disc_forbidden']
def reduced(d):
    x=d[NUM].copy()
    x['eligible_distance']=d.gate.map(int.bit_count)
    for pre,key,mid,final in [('common','common_q','common_ceiling','common_ceiling'),('near','loose','near_common_only','near_ceiling')]:
        initial=d[pre+'_start']
        x[pre+'_lost']=d.P-initial.map(int.bit_count)
        for name,t in [('strong',pre+'_bound'),('q',key),('common_veto',mid),('ceiling',final),('observed',pre+'_union_certified')]:
            assert not (initial&~d[t]).any()
            x[pre+'_'+name]=(d[t]&~initial).map(int.bit_count)
        assert (x[pre+'_observed']<=x[pre+'_ceiling']).all()
        assert (x[pre+'_ceiling']<=x[pre+'_common_veto']).all()
        assert (x[pre+'_common_veto']<=x[pre+'_q']).all()
    return x
def main(mode):
    stamp=freeze()
    tables=[];hashes={}
    for fresh in ([False,True] if mode=='all' else [False]):
        for s in SEEDS:
            name=('extra' if fresh else 'original')+'_'+str(s)
            f=DIR/(name+'.csv.gz');meta=DIR/(name+'.json');r=read_json(meta)
            assert r['seal']==stamp and r['table']==sha(f)
            hashes[str(meta)]=sha(meta)
            df=pd.read_csv(f)
            w=reduced(df)
            for scope,ix in partitions(df,fresh):
                a={k:int(v) for k,v in w.loc[ix].sum().items()}
                tables.append(dict(seed=s,scope=scope,images=int(ix.sum()),**a))
    t=pd.DataFrame(tables)
    assert len(t)==(45 if mode=='all' else 36)
    print(t[t.scope.isin(['ALL','LSU_test','Concrete400_validation'])].to_string(index=False))
    print(t[t.scope=='ALL'].drop(columns=['scope','seed']).sum().to_dict())
    if mode!='all':return
    files={}
    for name,df in [('negative_seeds',t),('negative_summary',intervals(t,['scope']))]:
        p=TABLE/(name+'.csv')
        df.to_csv(p,index=False,float_format='%.16g')
        files[str(p)]=sha(p)
    write_json(DIR/'checks.json',dict(seal=stamp,files=hashes,tables=files,unit=sha(DIR/'unit.json'),
            helpers={name:sha('code/'+name) for name in ['certified_stats.py','analysis_tables.py','certified_check.py','predictions.py']}))
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('main','all')
    main(mode)
