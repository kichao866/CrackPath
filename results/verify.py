"""Recompute the principal counts from published numerical records. Python 3.9+, no packages."""
from collections import Counter, defaultdict
from statistics import median
from pathlib import Path
from math import isclose
import csv
import gzip

DIR = Path(__file__).resolve().parent

def table(name):
    path = DIR / name
    op = gzip.open if name.endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)

def key(r):
    return (int(r['seed']), r['id'])

def must(test, label):
    if not test:
        raise ValueError(label)

def grouped_review(groups, score, event, frac=0.1):
    # Fixed expected openings within each dataset and seed, sharing ties equally.
    count=0.0
    for rows in groups.values():
        budget = frac * len(rows)
        cutoff = sorted((int(r[score]) for r in rows),reverse=True)[int(budget)]
        above = sum(int(r[score])>cutoff for r in rows)
        equal = sum(int(r[score])==cutoff for r in rows)
        tie_weight = (budget-above)/equal
        for r in rows:
            value=int(r[score])
            count+=int(r[event])*(1 if value>cutoff else tie_weight if value==cutoff else 0)
    return count

def main():
    pred = {}
    groups = defaultdict(list)
    for r in table('crackpath_predictions.csv'):
        k=key(r)
        must(k not in pred, ('Duplicate image',k))
        pred[k]=r
        groups[(r['ds'],k[0])].append(r)
        must((float(r['iou'])>float(r['initial_iou']))==(r['iou_increased']=='True'),k)
    must(len(pred)==13506 and len(groups)==18,'prediction coverage')
    for seed in [42,3407,2026]:
        rows = [r for k,r in pred.items() if k[0]==seed]
        must(len(rows)==4502 and len({r['group'] for r in rows})==1536,'scene groups')
    print('Images and runs     4502 images, 1536 scene groups, 3 seeds, 13506 predictions')
    totals=Counter()
    counts=defaultdict(Counter)
    for seed in [42,3407,2026]:
        seen=set()
        for row in table('paths_%d.csv.gz'%seed):
            k=(seed,row['id'])
            kpath=(k,int(row['route']))
            must(k in pred and kpath not in seen, ('path key',kpath))
            seen.add(kpath)
            col=('n' if int(row['negative']) else 'p')+row['before']+row['after']
            counts[k][col]+=1
            totals[col]+=1
        must(len(seen)==103499, ('path total',seed))
    cols = 'p00 p01 p10 p11 n00 n01 n10 n11'.split()
    for k,r in pred.items():
        for code in ['p01','p10','n01','n10']:
            must(int(r[code])==counts[k][code], ('transition',k,code))
        for prefix,col in [('p','positive_paths'), ('n','negative_paths')]:
            must(sum(counts[k][x] for x in cols if x[0]==prefix)==int(r[col]),('pair count',k))
        positive = counts[k]['p01']+counts[k]['n10']
        negative = counts[k]['p10']+counts[k]['n01']
        must((positive>0 and negative>0)==(r['mixed']=='True'), ('mixed status',k))
    must([totals[x] for x in cols]==[189505,4101,145,64978,46750,424,13,4581], 'Fig. 3')
    print('Point pairs         %d total, %d recoveries, %d breaks, %d new false links, %d removals'%
          (sum(totals.values()),totals['p01'],totals['p10'],totals['n01'],totals['n10']))
    bad=[r for r in pred.values() if int(r['n01'])]
    improved=sum(float(r['iou'])>float(r['initial_iou']) for r in bad)
    must((len(bad),improved)==(341,233),'Fig. 1e')
    print('Improved overlap    %d/%d with a new false link (%.1f%%)'%(improved,len(bad),100*improved/len(bad)))
    mix=[r for r in pred.values() if r['mixed']=='True']
    false=sum(int(r['n01']) for r in mix)
    repairs=sum(int(r['p01']) for r in mix)
    must([len(mix),len({r['id']for r in mix}),len({r['group']for r in mix}),false,repairs]==[161,127,108,199,337],'mixed outcomes')
    print('Mixed predictions   %d, accounting for %d/%d new false links (%.1f%%)'%(len(mix),false,totals['n01'],100*false/totals['n01']))
    replay=list(table('figures/Fig10/replay.csv'))
    must(len(replay)==len(mix),'region replay cohort')
    must(Counter((r['seed'],r['ds'],r['group']) for r in replay)==Counter((r['seed'],r['ds'],r['group']) for r in mix),'region replay provenance')
    whole=sum(int(r['free_n'])>0 for r in replay)
    undo=sum(int(r['undo_n'])>0 for r in replay)
    unsolved={r['sample'] for r in replay if int(r['free_n'])==0}
    pixel=[r for r in table('figures/Fig10/outcomes.csv') if r['cohort']=='six']
    must({r['sample'] for r in pixel}==unsolved, 'case correspondence')
    solved=[int(r['pixel_changes']) for r in pixel if int(r['pixel'])==1]
    must((whole,undo,len(pixel),len(solved),median(solved))==(83,81,78,56,4),'Fig. 10')
    print('With annotations    %d withdrawal, %d other whole-region, %d pixel, %d unresolved'%
          (undo,whole-undo,len(solved),len(pixel)-len(solved)))
    print('Pixel changes       median minimum %g in the %d feasible cases'%(median(solved),len(solved)))
    area=lambda c:100*sum(int(r[c]) for r in pred.values())/(64*len(pred))
    exact,margin=area('visible'),area('radius')
    saving=100*(1-exact/margin)
    must((round(exact,2),round(margin,2),round(saving,2))==(4.20,4.53,7.24),'Fig. 11b')
    print('Review area         %.2f%% selected, %.2f%% adaptive margin, %.2f%% relative reduction'%(exact,margin,saving))
    arr=list(table('figures/Fig11/triage_all_boot.csv'))
    for event,score in [('p10','lost_pairs'),('p10','removed'),('n01','old_pairs'),('n01','changed_pixels')]:
        q=grouped_review(groups,score,event)
        share=100*q/totals[event]
        point=[float(r['point']) for r in arr if (r['score'],r['event'],r['contrast'],r['cohort'],float(r['frac']))==(score,event,'share','Main',.1)]
        must(len(point)==1 and isclose(share,point[0],abs_tol=1e-7),('ranking',score,event,share,point))
        print('First 10%%           %.1f%% of %s with rank by %s'%(share,event,score))
    t=Counter()
    visited=defaultdict(set)
    miou=Counter()
    areas_by_ds=defaultdict(list)
    for r in table('method_comparison.csv.gz'):
        k=key(r)
        m=r['method']
        must(k in pred and k not in visited[m],('comparison key',k,m))
        visited[m].add(k)
        t[m]+=1
        miou[m]+=float(r['iou'])
        if m=='bicubic' and int(r['seed'])==42:
            pixels=sum(int(r[c]) for c in ('tp','fp','tn','fn'))
            must(pixels==512**2,'evaluation grid')
            areas_by_ds[r['ds']].append(100*(int(r['tp'])+int(r['fn']))/pixels)
        if m=='crackpath':
            must(all(int(r[col])==counts[k][col] for col in cols),('state mismatch',k))
        if m in ('crackpath','bicubic'):
            metric='iou' if m=='crackpath' else 'initial_iou'
            must(isclose(float(r['iou']),float(pred[k][metric]),abs_tol=1e-8),('IoU mismatch',k,m))
    must(len(t)==16 and set(t.values())=={13506},'controlled comparison coverage')
    print('Method comparison   %d rows, %d configurations'%(sum(t.values()),len(t)))
    print('Mean image IoU      '+', '.join('%s %.2f%%'%(k,100*miou[k]/t[k]) for k in ('bicubic','crackpath','independent','union')))
    def quantile(a,f):
        pos=f*(len(a)-1)
        i=int(pos)
        return a[i]+(pos-i)*(a[min(i+1,len(a)-1)]-a[i])
    for row in table("figures/Fig05/foreground.csv"):
        m=sorted(areas_by_ds[row['ds']])
        must(len(m)==int(row['n']) and m.count(0)==int(row['zero']),'foreground counts')
        for col,f in [('p10',.10),('q1',.25),('p50',.5),('q3',.75),('p90',.90)]:
            must(isclose(quantile(m,f),float(row[col]),abs_tol=1e-7),('Fig. 5b',col,row['ds']))
    print('Foreground area     verified five quantiles per dataset from pixel counts')
    print('Checks passed.')

if __name__=='__main__':
    main()
