"""Reproduce the locked laser audit using unrounded TN means from integer confusions.
The stored per-seed mean TN values have 12 significant digits. Subtracting
two large mean counts to calculate a small SD can lose precision. All original
files, comparisons, and tolerances are retained. Run instead of laser_verify.py.
"""
from collections import defaultdict
from pathlib import Path
import sys,math,json,statistics
import laser_verify as v

def load_tn():
    values={};raw={}
    docs={x['id']:x for x in v.read(v.AUD+'index.json')}
    for grid,names in v.METHODS.items():
        for s in v.SEEDS:
            f=f'results/laser/{grid}/{s}/images.csv.gz'
            raw[f]=v.sha(f)
            totals=defaultdict(list);seen=set()
            for row in v.rows(f):
                uid=row['id'];name=row['method']
                t=docs[uid]
                assert name in names and row['ds']==t['ds'] and (uid,name) not in seen
                seen.add((uid,name))
                counts=[int(row[k]) for k in ('tp','tn','fp','fn')]
                assert min(counts)>=0
                pixels=int(t['width'])*int(t['height']) if grid=='native' else 512**2
                assert sum(counts)==pixels
                totals[t['ds'],name].append(counts[1])
                if t['ds']=='3DCrack' and t['sample']!=v.BAD:
                    totals['3DCrack-without-800',name].append(counts[1])
            assert len(seen)==len(docs)*len(names)
            for (domain,method),x in totals.items():
                assert len(x)=={'3DCrack':250,'3DCrack-without-800':249,'IR-intensity':103,'IR-range':103}[domain]
                values[domain,grid,method,str(s)]=sum(x)/len(x)
    return values,raw

def run():
    if not __debug__:raise RuntimeError('Enable Python assertions')
    compact='--compact' in sys.argv;write='--write' in sys.argv
    if write:assert '--signs' in sys.argv and not compact
    original=v.table
    seeds=original('seeds','sensor grid method seed')
    mean=original('mean','sensor grid method')
    truth,raw=load_tn()
    assert set(seeds)==set(truth) and len(truth)==168
    for ix,x in truth.items():
        assert float(format(x,'.12g'))==float(seeds[ix]['tn']),(ix,x,seeds[ix]['tn'])
    details=[]
    for ix,row in mean.items():
        rounded=[float(seeds[(*ix,str(s))]['tn']) for s in v.SEEDS]
        full=[truth[(*ix,str(s))] for s in v.SEEDS]
        prior=statistics.stdev(rounded)
        exact=statistics.stdev(full)
        archived=float(row['tn_sd'])
        v.eq(archived,exact)
        if not math.isclose(prior,archived,abs_tol=1.e-8,rel_tol=1.e-8):
            details.append(dict(group=list(ix),rounded=rounded,exact=full,from_rounded=prior,from_counts=exact,stored=archived))
    def high_precision(key,names):
        tab=original(key,names)
        if key=='seeds':
            for r in tab.values():
                ix=tuple(r[j] for j in ('sensor','grid','method','seed'))
                r['tn']=str(truth[ix])
        return tab
    try:
        v.table=high_precision
        v.proof(False,compact,'--signs' in sys.argv)
    finally:v.table=original
    report=dict(note='Verify the 12-digit TN export, then supply raw count means to the original audit. No change to any tolerance or output.',
        code=v.sha('code/laser_precision.py'),original=v.sha('code/laser_verify.py'),raw=raw,
        analysis=v.sha(v.AUD+'analysis.json'),verified=v.sha(v.AUD+'verified.json'),rechecked=len(truth),details=details)
    target=v.ROOT/(v.AUD+'precision.json')
    if write and not target.exists():
        target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    saved=v.read(v.AUD+'precision.json')
    own=report.pop('details');recorded=saved.pop('details')
    assert saved==report
    for a,b in zip(own,recorded,strict=True):
        assert a['group']==b['group'] and a['rounded']==b['rounded'] and a['exact']==b['exact']
        for key in ('from_rounded','from_counts','stored'):v.eq(a[key],b[key])
    print('Reported TN cells',len(truth),'SDs affected',len(own),flush=True)
if __name__=='__main__':run()
