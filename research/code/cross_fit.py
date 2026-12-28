"""Downstream replay for three ways of making training examples and two supervision formulas."""
from cross_lock import *
from cross_labels import folder
import refit_fit as rr
from refit_fit import load,stage,restore,create,BudgetNet,gain_labels,init_state,PROTOCOL,CFG,torch
assert CFG==PLAN['training']
def run(s,arm,mode,trial):
    assert PROTOCOL==2 and s in SEEDS and arm in ARMS and mode in MODES_X
    mark='trial' if trial else fit()
    source=folder(s,arm,trial);ctrl=folder(s,'validation',trial)
    dest=Path('tmp/cross_fit')/str(s)/arm/mode if trial else head(s,arm,mode)
    if not trial and (dest/'done.json').exists():
        rec=read_json(dest/'done.json');assert rec['lock']==mark
        assert all(sha(dest/k)==v for k,v in rec['files'].items())
        return
    space(11.5)
    sign='trial' if trial else labels()
    for group,src in [(arm,source),('validation',ctrl)]:
        inputs=read_json(src/'done.json')
        assert (inputs['seed'],inputs['arm'],inputs['trial'])==(s,group,trial)
        assert inputs['lock']==sign and all(sha(src/k)==v for k,v in inputs['files'].items())
    dest.mkdir(parents=True,exist_ok=True)
    torch_setup(s,.16)
    torch.cuda.reset_peak_memory_stats()
    train,val=load('train',source,trial),load('val',ctrl,trial)
    g=create('full').cuda();p=BudgetNet().cuda()
    before=[init_state(v) for v in [g,p]]
    g.fit_norm(train);p.fit_norm(train)
    setup=dict(seed=s,arm=arm,mode=mode,lock=mark,trial=trial,starts=before,source=sha(source/'done.json'),validation=sha(ctrl/'done.json'),
        fit=CFG,graph_parameters=sum(a.numel() for a in g.parameters()),budget_parameters=sum(a.numel() for a in p.parameters()))
    write_json(dest/'config.json',setup)
    (dest/'records.jsonl').write_text('')
    seq=[]
    for j in range(3):
        if j==1:
            for d in (train,val):d['gain']=gain_labels(g,d)
        seq.append(stage(dest,s,arm,mode,g,p,train,val,j,trial))
    end=[init_state(a) for a in (g,p)]
    assert end==[init_state(v) for v in restore(s,arm,mode,dest)]
    files={k:sha(dest/k) for k in ('config.json','graph.pt','budget.pt','joint.pt','records.jsonl')}
    write_json(dest/'done.json',dict(lock=mark,stages=seq,files=files,states=end))
    print('complete',s,arm,mode,trial,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3],'--trial' in sys.argv)
