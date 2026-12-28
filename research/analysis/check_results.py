"""Cross-check the published aggregates against the included individual decisions.
Does not replace solver replay. It reads the archived masks, ledgers and checks.
"""
import hashlib,json
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent

def main():
 def get(name):
  f=pd.read_csv(ROOT/(name+'.csv'))
  if 'status' in f:assert f.status.eq('pass').all()
  if 'sample' in f and 'cohort' in f:assert not f.duplicated(['cohort','sample']).any()
  return f
 c=get('data/cooccurrence')
 assert (len(c),c.id.nunique(),c.group.nunique(),sorted(c.seed.unique()))==(13506,4502,1536,[42,2026,3407])
 assert c.groupby('id').size().eq(3).all()
 assert (int(c.new_link.sum()),int((c.new_link&c.gain).sum()),int((c.new_link&c.repair).sum()))==(341,233,151)
 both=c[c.new_link]
 assert (both.id.nunique(),both.group.nunique())==(227,177)
 r=get('dense_checks');t=get('cut_checks')
 assert len(r)==172 and r.plans.sum()==2757248
 assert len(t)==87 and t.plans.sum()==30812
 p=get('exact');assert len(p)==87
 proof=get('pixel_checks')
 q=get('grounding_checks')
 assert len(proof)==87 and len(q)==14
 assert np.array_equal(np.sort(proof.minimum),np.sort(p.pixel_changes))
 k=get('contact_summary');z=get('matched_checks')
 assert len(k)==len(z)==49
 h=get('toy_checks')
 assert (len(h),h.states.sum(),(h.minimum>0).sum(),h.rooted.sum())==(160,32192,13,8)
 def sub(g,name):return g[g.cohort==name].set_index('sample').sort_index()
 for name,stem in [('six',''),('Pave','Pave/')]:
  folder=ROOT/stem;spec=json.loads((folder/'summary.json').read_text('utf8'))['mixed']
  allrows=get(stem+'separation').set_index('sample').sort_index()
  exclude=allrows[allrows.free_n==0]
  cuts=get(stem+'cuts').set_index('sample').sort_index()
  ex=get(stem+'conflicts').set_index('sample').sort_index()
  full=sub(r,name);cp=sub(t,name)
  px=sub(p,name);pxc=sub(proof,name);kept=sub(k,name)
  for frame in (ex,cuts,cp,px,pxc):assert np.array_equal(frame.index,exclude.index)
  assert np.array_equal(kept.index,px[px.rooted==1].index)
  assert np.array_equal(px[px.pixel!=px.rooted].index,sub(q,name).index)
  assert np.array_equal(px.pixel_changes,pxc.minimum)
  assert np.array_equal(kept.minimum,px.loc[kept.index,'pixel_changes'])
  assert (kept.contact>=kept.minimum).all()
  assert np.array_equal(full.index,allrows.index)
  assert np.array_equal(full.plans,allrows.plans) and np.array_equal(full.sha256,allrows.state_sha256)
  assert np.array_equal(cp.plans,cuts.cuts) and np.array_equal(cp.feasible,cuts.feasible)
  assert np.array_equal(cp.nondecreasing,cuts.no_iou_loss)
  assert ex.minimum.eq(2).all() and ex.two_conflicts.gt(0).all()
  for x,row in allrows.iterrows():
   raw=folder/'data'/(x+'.npz');assert hashlib.sha256(raw.read_bytes()).hexdigest()==row.sha256
   assert row.plans==(1<<row.n)
   if x in exclude.index:assert row.sha256==pxc.loc[x].source_sha256
  assert (len(allrows),allrows.id.nunique(),allrows.group.nunique(),allrows.plans.sum())==(spec['runs'],spec['images'],spec['groups'],spec['plans'])
  assert spec['free_n']['ok']==(allrows.free_n>0).sum()
  if name=='six':
   assert (len(allrows),len(exclude),len(kept))==(161,78,46)
   assert (allrows.undo_n.gt(0).sum(),allrows.extend_n.gt(0).sum(),allrows.free_n.gt(0).sum(),allrows.free_same_iou.gt(0).sum())==(81,4,83,69)
   assert (ex.repair_implies_new_link>0).sum()==75
   assert (cuts.feasible.gt(0).sum(),cuts.no_iou_loss.gt(0).sum())==(44,23)
   assert sum(px.pixel)==56 and (px.pixel_changes==1).sum()==3
   assert ((px.cut_ok>0)&(px.pixel>0)&(px.rooted==0)).sum()==6
   bound=sub(get('cut_bound'),name)
   assert (bound['bound'].loc[px.pixel==1]==px.pixel_changes[px.pixel==1]).sum()==37
   assert (len(kept),kept.id.nunique(),kept.group.nunique())==(46,38,35)
   assert kept.retain_matches.value_counts().to_dict()=={-1:1,0:8,1:37}
   assert (kept.minimum.sum(),kept.contact.sum(),kept.forced.sum(),kept.residual.sum())==(233,766,305,228)
   assert ((kept.extra>0).sum(),kept[kept.extra>0].extra.median())==(16,17)
  else:
   assert (len(allrows),len(exclude),len(kept))==(11,9,3)
   assert cuts.feasible.gt(0).sum()==7 and sum(px.pixel)==7 and (px.pixel_changes==4).sum()==7
   assert kept.retain_matches.value_counts().to_dict()=={0:1,1:2}
  print(name,'mixed',len(allrows),'complete regions suffice',len(allrows)-len(exclude),'pixel solutions among remaining',int(px.pixel.sum()),'contact',len(kept),'both matched',int((kept.retain_matches==1).sum()),'of',int((kept.new_links>0).sum()))
 print('Source hashes and counts verified.')
if __name__=='__main__':main()
