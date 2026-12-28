"""Recover scene clusters and select one side of each cross-split component.
The frozen decisions are distributed so that rebuilding the train set does not
depend on floating-point tie breaking in feature extraction or registration.
"""
from common import *
from collections import defaultdict,Counter
priority={'external':0,'test':1,'dev':2,'val':3,'train':4}
class Components:
    def __init__(self):self.table={}
    def find(self,a):
        root=self.table.setdefault(a,a)
        if a!=root:self.table[a]=self.find(root)
        return self.table[a]
    def merge(self,a,b):
        x,y=sorted((self.find(a),self.find(b)))
        self.table[y]=x
def freeze():
    rows=read_json('data/index/before_registration.json')
    whole=[dict(r,split='test',ds='CRACK500') for r in read_json('data/index/whole.json')]
    info={v['id']:v for v in rows+whole}
    full={r['id'] for r in whole}
    clusters=Components();dup=Components()
    logs=defaultdict(list)
    def add(r,kind):
        a,b=r['a'],r['b']
        clusters.merge(info[a]['group'],info[b]['group'])
        logs[kind].append([a,b])
        if r.get('duplicate') and a not in full and b not in full:dup.merge(a,b)
    for ds in (*DOMAINS,*EXTERNAL,'CFD'):
        for r in read_json('results/audit/aligned_'+ds+'.json')['verified']:
            if r['related']:add(r,'within_domain')
    prior=read_json('results/audit/registration.json')
    for r in prior['reviewed']:
        n=r['inliers'];corr=r['aligned_corr']
        if r['strong'] or (r['support']>=.002 and r['overlap']>=.05 and ((n>=9 and corr>.7) or (n>=16 and corr>.28) or n>=30)):
            add(r,'cross_partition')
    members=defaultdict(list)
    for uid,r in info.items():members[clusters.find(r['group'])].append(uid)
    def score(uid):
        return priority[info[uid]['split']],uid in full,uid
    exclude={};group={};examples=[];scene_notes=[]
    for scene in members.values():
        ids=sorted(scene,key=score);ref=ids[0];split=info[ref]['split']
        allgroups=sorted({info[u]['group'] for u in ids})
        wh=sorted(info[u]['group'] for u in ids if u in full)
        parent=wh[0] if wh else info[ref]['group']
        for s in allgroups:group[s]=parent
        if len(allgroups)>1:
            scene_notes.append(dict(group=parent,groups=allgroups,count=len(ids),original_splits=dict(Counter(info[u]['split'] for u in ids))))
        first={}
        for u in ids:
            if u in full:continue
            if info[u]['split']!=split:
                exclude[u]=dict(id=u,keep=ref,keep_group=parent,why='overlapping_capture')
                continue
            h=dup.find(u)
            if h not in first:first[h]=u
            else:exclude[u]=dict(id=u,keep=first[h],keep_group=parent,why='registered_duplicate')
    remaining=[r for r in rows if r['id'] not in exclude]
    assert all(u not in exclude for u in (v['keep'] for v in exclude.values()))
    counts=Counter((r['ds'],r['split']) for r in remaining)
    print(len(remaining),Counter(r['split'] for r in remaining),dict(counts))
    print('excluded',Counter((info[z]['ds'],info[z]['split'],e['why']) for z,e in exclude.items()))
    for d in DOMAINS+EXTERNAL+('CFD',):
        sizes=Counter(group[v['group']] for v in remaining if v['ds']==d)
        print(d,'groups',len(sizes),'largest',max(sizes.values()))
    plan=dict(inputs=len(rows),remaining=len(remaining),splits=dict(Counter(v['split'] for v in remaining)),
        scene_map={a:b for a,b in group.items() if a!=b},excluded=exclude)
    write_json('results/audit/scene_components.json',dict(related=logs,clusters=scene_notes))
    write_json('results/audit/scene_decisions.json',plan)
    return plan
def apply_scene(rows,duplicates):
    obj=read_json('code/split_lock.json')
    assert len(rows)==obj['inputs']
    ok=[];parents=obj['scene_map'];exclude=obj['excluded']
    for r in rows:
        if r['id'] in exclude:
            duplicates.append(exclude[r['id']]);continue
        original=r['group'];group=parents.get(original,original)
        ok.append(dict(r,source_group=original,group=group))
    assert len(ok)==obj['remaining']
    assert dict(Counter(v['split'] for v in ok))==obj['splits']
    return ok
def whole_rows():
    rows=read_json('data/index/whole.json')
    parents=read_json('code/split_lock.json')['scene_map']
    return [dict(r,source_group=r['group'],group=parents.get(r['group'],r['group'])) for r in rows]
def verify():
    obj=read_json('code/split_lock.json');rs=select()
    seen={r['id']:r for r in rs}
    for r in whole_rows():seen[r['id']]=dict(r,split='test')
    actual=read_json('results/audit/scene_components.json')
    assert len(rs)==obj['remaining']
    assert len({(v['split'],v['group']) for v in seen.values()})==len({v['group'] for v in seen.values()})
    for seq in actual['related'].values():
        for a,b in seq:
            if a in seen and b in seen:
                assert seen[a]['group']==seen[b]['group'] and seen[a]['split']==seen[b]['split']
    stats=dict(by_split=dict(Counter(r['split'] for r in rs)),assignments=len(seen),excluded=len(obj['excluded']),
               identified_components=len(actual['clusters']),groups=len({v['group'] for v in seen.values()}),
               full_groups=len({r['group'] for r in whole_rows()}),cross_partition_edges_remaining=0)
    write_json('results/audit/scene_checks.json',stats)
    print(stats)
if __name__=='__main__':
    import sys
    if 'verify' in sys.argv:verify()
    else:
        p=freeze()
        if Path('code/split_lock.json').exists():assert p==read_json('code/split_lock.json')
