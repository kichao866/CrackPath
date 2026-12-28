"""Matched false positives for the additional specialists and the connectivity-preserving variants.
The original controlled_* tables and their correction families stay intact.
"""
from extended_fp import *
from fp_stats import create,SCHEMES,SCORES
from fp_extension import target
from iso_topology import NAMES,DEST
from analysis_tables import reduce_frame,KEYS,write,pair_frame,formal_pvalues,summarise
COMPARISONS={
    'guard_expand':['crackpath','expanded','guard_drop','guard_forest','fixed_expand','guard_base'],
    'fixed_expand':['crackpath','fixed_base'],
    'guard_base':['bicubic','expanded_no_graph','fixed_base'],
    'native_adapted':['bicubic','crackpath','native_bicubic','native_real','native_union','native_transferred','native_expanded','native_expanded_no_graph','native_geometry'],
    'multi_adapted':['bicubic','crackpath','multi_bicubic','multi_real','multi_union','multi_transferred','multi_expanded','multi_expanded_no_graph','multi_geometry','native_adapted'],
    'multi_union':['bicubic','union','multi_bicubic','native_union','multi_expanded_no_graph','multi_real'],
    'multi_expanded_no_graph':['expanded_no_graph','multi_bicubic','multi_expanded','native_expanded_no_graph'],
    'comp_adapted':['bicubic','crackpath','union','multi_adapted','multi_union',*['comp_'+m for m in BRANCH[:-1]]],
}
def sets(s,groups):
    tables=[(DEST/str(s),NAMES,'primary'),(target('extras',s),['no_state','no_I','matched','no_graph','plain','separate','expanded','expanded_no_graph','add_unlisted'],'extras')]
    for k in groups:
        assert (folder(k,s)/'complete.json').is_file()
        tables.append((folder(k,s),list(names(k)),k))
    return tables
def build(groups):
    records=[];params=[];pairs=[]
    pooled={k:[] for k in SCHEMES}
    fields=['method','seed','id','ds','group','split',*KEYS,'fp','fn','recall','precision','boundary_f1']
    for s in SEEDS:
        raw={}
        for path,methods,kind in sets(s,groups):
            by,grid=create(path,methods)
            if kind in groups:params.append(grid.assign(folder=kind))
            for lab,data in zip(SCHEMES,by):
                base=data['bicubic']
                if lab in raw:
                    pd.testing.assert_frame_equal(base[SCORES],raw[lab],check_exact=True,check_dtype=False)
                    data.pop('bicubic')
                else:raw[lab]=base[SCORES]
                df=pd.concat(list(data.values())).reset_index().assign(seed=s)
                pooled[lab].append(df[fields])
                records.extend(reduce_frame(df,s,lab))
        print('integrated extended controls',s,len(records),flush=True)
    for lab,parts in pooled.items():
        data=pd.concat(parts,ignore_index=True)
        assert not data.duplicated(['id','method','seed']).any()
        methods=set(data.method)
        assert len(methods)==19+sum(len(names(k)) for k in groups)
        for a,others in COMPARISONS.items():
            if a not in methods:continue
            assert set(others)<=methods
            pairs.extend(pair_frame(data,a,others,lab,fields[6:]))
        if 'complement' in groups:
            for key in cp.ARMS[1:]:
                for op in ['real','union','transferred']:
                    a='comp_'+key+'_'+op
                    pairs.extend(pair_frame(data,a,['comp_regular_'+op],lab,fields[6:]))
    return pd.DataFrame(records),pd.concat(params,ignore_index=True),formal_pvalues(pairs)
def run(trial=False):
    groups=GROUPS[:1] if trial else GROUPS
    data,settings,stats=build(groups)
    assert not data.duplicated(['experiment','method','scope','seed']).any()
    count=19+sum(len(names(k)) for k in groups)
    assert len(data)==60*count
    same=data[data.experiment=='within_dataset_iso_fp'].groupby(['scope','seed']).fp_total
    assert (same.max()-same.min()).max()<1.e-6
    if not trial:
        assert count==54
        ref=pd.read_csv('results/stats/topology_fp_seeds.csv')
        q=ref.merge(data,on=['scope','method','seed','experiment'],validate='one_to_one')
        assert len(q)==len(ref)
        for key in KEYS+['micro_iou','fp_total','fn_total','connected','false_link']:
            np.testing.assert_allclose(q[key+'_x'],q[key+'_y'],rtol=1.e-7,atol=1.e-7,equal_nan=True)
        summarise(data.to_dict('records'),'extended_fp')
        write(settings,'extended_fp_settings')
        write(stats,'paired_extended_fp')
    print('equal false positive checks passed',count,len(data),len(settings),len(stats),flush=True)
if __name__=='__main__':run('--trial' in sys.argv)
