"""Scene bootstrap for the descriptive opening comparison. All three seeds stay together."""
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
def main():
 f=pd.read_csv(ROOT/'data'/'cooccurrence.csv')
 assert len(f)==13506 and f.group.nunique()==1536
 rng=np.random.default_rng(24122026)
 original=f.groupby('group',sort=True)
 n=original.size().size
 cases={'new':f.new_link,'also':f.new_link&f.repair,'only':f.new_link&~f.repair,'any':np.ones(len(f),dtype=bool)}
 T=np.column_stack([t.groupby(f.group).sum().to_numpy() for v in cases.values() for t in (f.gain&v,pd.Series(v).astype(int))])
 batches=[]
 for i in range(100):
  m=rng.integers(0,n,size=(100,n));sub=T[m].sum(axis=1)
  batches.append(sub[:,::2]/sub[:,1::2])
 z=np.vstack(batches);out=[]
 for j,(k,v) in enumerate(cases.items()):
  u=f[v]
  out.append(dict(scope=k,images=u.id.nunique(),groups=u.group.nunique(),runs=len(u),gains=int(u.gain.sum()),share=u.gain.mean(),low=np.quantile(z[:,j],.025),high=np.quantile(z[:,j],.975)))
 dest=ROOT.parent/'Figures'/'Fig01'/'data'/'rates.csv'
 pd.DataFrame(out).to_csv(dest,index=False,float_format='%.12g')
 print(pd.DataFrame(out).round(5).to_string(index=False))
if __name__=='__main__':main()
