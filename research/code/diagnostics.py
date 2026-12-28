"""Path-state, non-additivity and model calibration checks on validation and CFD development sets."""
from common import *
from protocol import DIAG_ROOT
import csv,gzip,sys
from learn import *
from policy import *
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
def reg(y,p,eps=1.e-5):
    k=np.abs(y)>eps
    def rho(y,p):
        if len(y)<3 or p.std()==0 or y.std()==0:return None
        r=spearmanr(y,p).statistic;return float(r) if np.isfinite(r) else None
    return dict(n=len(y),mae=float(np.abs(y-p).mean()),rho=rho(y,p),nontrivial=int(k.sum()),
                nontrivial_sign_accuracy=float(np.mean(np.sign(p[k])==np.sign(y[k]))) if k.any() else None,
                nontrivial_rho=rho(y[k],p[k]),actual_positive=int((y>eps).sum()),actual_negative=int((y<-eps).sum()))
@torch.inference_mode()
def run(seed,split):
    torch.set_num_threads(1);net,budget=load_heads(seed)
    direct=load_direct(seed);d=load_data(seed,split,'cpu')
    ids=[r['id'] for r in select(split)]
    rows=[];states=[];traces=[];out=[]
    for i in range(0,len(ids),64):
        b=minibatch(d,slice(i,i+64));z=net(**graph_args(b))
        output=policy_scores(budget,direct,b)
        u=utility_estimate(net,z).numpy()
        node=invgain(z['node'][...,0],N_GAIN).numpy()
        edge=invgain(z['inter'][...,0],E_GAIN).numpy()
        state=z['state'].softmax(-1).numpy()
        for j,key in enumerate(ids[i:i+64]):
            n,e,s=[int(b[f][j]) for f in ['n','e','s']]
            rewards=b['rewards'][j,:,0].numpy()
            for k in range(n):
                rows.append((key,'node',int(b['sub'][j,k+1]),rewards[k+1]-rewards[0],node[j,k]))
                for typ in range(2):
                    v=b['votes'][j,k,typ].numpy()
                    if v.sum():states.append((key,k,typ,*v.tolist(),*state[j,k,typ].tolist()))
            for k in range(e):
                rows.append((key,'interaction',int(b['sub'][j,n+1+k]),float(b['inter'][j,k]),edge[j,k]))
            for k in range(1+n+e,s):
                rows.append((key,'joint',int(b['sub'][j,k]),rewards[k]-rewards[0],u[j,k]))
            for name,pred,idx in [('restore_gain','raw_restore_gain',0),('reconnect','reconnect',1),('break_risk','break_risk',2),('false_risk','false_risk',3),('clear_false','clear_false',4),('cost','cost_ms',5)]:
                if b['support'][j,idx]>0:traces.append((key,name,0,float(b['labels'][j,idx]),float(output[pred][j])))
    dest=DIAG_ROOT/str(seed);dest.mkdir(exist_ok=True,parents=True)
    with gzip.open(dest/f'{split}_predictions.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['id','head','operation_mask','target','prediction']);w.writerows(rows);w.writerows(traces)
    with gzip.open(dest/f'{split}_state.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['id','node','negative','votes00','votes01','votes10','votes11','prob00','prob01','prob10','prob11']);w.writerows(states)
    comparisons={}
    for name in sorted(set(r[1] for r in rows+traces)):
        y,p=np.array([r[3:] for r in rows+traces if r[1]==name],float).T
        comparisons[name]=reg(y,p)
    for typ in (0,1):
        mat=np.zeros((4,4))
        for r in states:
            if r[2]!=typ:continue
            mat[:,np.argmax(r[7:11])]+=np.array(r[3:7])
        diag=mat.diagonal()
        f1=2*diag/np.maximum(1,mat.sum(0)+mat.sum(1))
        comparisons[['true_paths','negative_paths'][typ]]=dict(matrix=mat.astype(int).tolist(),class_f1=f1.tolist(),macro_f1=float(f1.mean()))
    write_json(dest/f'{split}.json',comparisons)
    print(seed,split,{k:v.get('rho',v.get('macro_f1')) for k,v in comparisons.items()})
if __name__=='__main__':
    for split in ['val','dev']:run(int(sys.argv[1]),split)
