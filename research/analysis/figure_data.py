"""Reduce the exact replay to figure inputs. No photographs are needed."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from check_pixels import reference,evaluate,components,ROOT
def case(row):
 path=ROOT/('Pave' if row.cohort=='Pave' else '')
 with np.load(path/'data'/(row['sample']+'.npz'),allow_pickle=False) as z:d=dict(z)
 A,M=reference(d)
 B=M.copy();idx=json.loads(row.pixel_indices);B.flat[idx]=A.flat[idx]
 L=components(B);island=(L>0)&~np.isin(L,np.unique(L[A]))
 assert not row.rooted or row.pixel
 return d,A,M,B,island
def main():
 path=ROOT.parent/'Figures'/'FigS19'/'data'
 second=ROOT.parent/'Figures'/'Fig08'/'data'
 for x in (path,second):x.mkdir(exist_ok=True,parents=True)
 f=pd.read_csv(ROOT/'exact.csv')
 sub=f[f.cohort=='six']
 assert (len(sub),sub.id.nunique(),sub.group.nunique())==(78,61,56)
 assert (sub.pixel.sum(),sub.rooted.sum(),sub.cut_ok.sum())==(56,46,44)
 e=sub[sub['sample']=='s42_069'].iloc[0]
 d,A,M,B,detached=case(e)
 proof=json.loads(e.root_certificate)
 assert proof['clique']==[238677,238678]
 assert e.pixel_changes==4 and not e.rooted
 group=np.zeros_like(A,dtype=np.uint8)
 for j,k in enumerate([6,2],1):
  v=d['pix'][d['ptr'][k]:d['ptr'][k+1]]
  group.flat[v]=j
  assert not d['a'][k] and d['m'][k] and evaluate(d,B)[0][k]
 for j in [10,12,18]:assert not d['a'][j] and d['m'][j] and not evaluate(d,B)[0][j]
 roi=np.s_[390:500,75:95]
 np.savez_compressed(path/'detached.npz',base=A[roi],selected=M[roi],witness=B[roi],unrooted=detached[roi],routes=group[roi],ends=d['anchors'][[6,2,10,12,18]],gate=np.array(proof['clique']))
 fields='cohort sample ds id seed group mutable cut_ok pixel pixel_changes rooted'.split()
 sub[fields].to_csv(path/'outcomes.csv',index=False)
 (path/'crossing.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
 f[fields].merge(pd.read_csv(ROOT/'cut_bound.csv')).merge(pd.read_csv(ROOT/'fixed_support.csv')[['cohort','sample','forced','grounded']]).to_csv(second/'outcomes.csv',index=False)
 # Fig. S18 plots the same exact solutions against independent lower bounds.
 bound=ROOT.parent/'Figures'/'FigS18'/'data'
 bound.mkdir(exist_ok=True,parents=True)
 (bound/'outcomes.csv').write_bytes((second/'outcomes.csv').read_bytes())
 z=sub[sub['sample']=='s3407_021'].iloc[0]
 d,A,M,B,I=case(z)
 assert z.id=='SZCrack_external_1287' and z.pixel_changes==5 and z.rooted
 C=M.copy();C[(d['regions']==1)&(np.indices(A.shape)[1]<=269)]=A[(d['regions']==1)&(np.indices(A.shape)[1]<=269)]
 assert (C!=M).sum()==63
 for v in (B,C):
  links=evaluate(d,v)[0]
  assert np.all(links[d['anchors'][:,2]==0]>=np.maximum(d['a'],d['m'])[d['anchors'][:,2]==0])
  assert np.all(links[d['anchors'][:,2]==1]<=np.minimum(d['a'],d['m'])[d['anchors'][:,2]==1])
 roi=np.s_[426:490,236:300]
 np.savez_compressed(second/'changes.npz',base=A[roi],selected=M[roi],split=C[roi],pixel=B[roi],region=d['regions'][roi],detached=I[roi],anchors=d['anchors'][[5,26]])
 print('detached',I.sum(),'cuts and reversals in crop',np.sum(C[roi]!=M[roi]),np.sum(B[roi]!=M[roi]))
 print(f.groupby(['cohort','cut_ok','pixel','rooted']).size().to_string())
if __name__=='__main__':main()
