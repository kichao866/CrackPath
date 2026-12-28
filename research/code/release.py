"""Freeze development choices and record study endpoints before held-out scoring."""
from common import *
from protocol import RUN_ROOT,PROTOCOL
from paired import model_hash
from gate_selection import calibrate
from learn import load_heads
import pandas as pd
import torch
def sha(f):
    with Path(f).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def versions():
    summaries=[];cg=[]
    for v,d in [(1,Path('runs/crackpath')),(2,Path('runs/crackpath2'))]:
        grid=read_json(d/'grid.json')
        key=grid[0]['key']
        for seed in SEEDS:
            for split in ('val','dev'):
                rows=select(split)
                q=np.load(d/str(seed)/('cal_'+split+'.npz'))
                assert q['ids'].tolist()==[r['id'] for r in rows]
                base=q['actions'][:,0]
                for j in range(q['actions'].shape[1]-1):
                    mat=q['actions'][:,j+1]
                    a=(mat-base)
                    pos=(base[:,3]>=0);neg=(base[:,4]>=0)
                    cg.append(dict(version=v,key=j,selected=int(j==key),seed=seed,split=split,delta_u=a[:,0].mean(),
                             delta_iou=a[:,1].mean(),delta_dice=a[:,2].mean(),delta_connect=a[pos,3].mean(),
                             delta_false_link=a[neg,4].mean(),active=(q['choices'][:,j]>0).mean()))
                for m,y in [('bicubic',base),('real',q['sr']),('crackpath',q['actions'][:,key+1])]:
                    summaries.append(dict(version=v,seed=seed,split=split,method=m,images=len(rows),u=y[:,0].mean(),
                              iou=y[:,1].mean(),dice=y[:,2].mean(),connected=y[y[:,3]>=0,3].mean(),false_link=y[y[:,4]>=0,4].mean(),
                              delta_u=(y[:,0]-base[:,0]).mean(),delta_iou=(y[:,1]-base[:,1]).mean(),
                              delta_connected=(y[base[:,3]>=0,3]-base[base[:,3]>=0,3]).mean(),
                              delta_false_link=(y[base[:,4]>=0,4]-base[base[:,4]>=0,4]).mean()))
    out=Path('results/development_report');out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(cg).to_csv(out/'grid_contrasts.csv',index=False)
    df=pd.DataFrame(summaries)
    df.to_csv(out/'development.csv',index=False)
    print(df[df.method=='crackpath'].groupby(['version','split'])[['delta_u','delta_iou','delta_connected','delta_false_link']].mean().to_string())
def run():
    assert PROTOCOL==2
    if (RUN_ROOT/'release.json').exists():
        print('already frozen');return
    assert not any(Path('results/main').glob('*/*/complete.json'))
    assert not any(Path('results/transfer').glob('*/*/complete.json'))
    assert not any(Path('results/segmentation').glob('*/*/complete.json'))
    while Path('tmp/review_pending').exists():time.sleep(10)
    summary=read_json('results/audit/data.json')
    assert not summary['cross_split_dihedral_matches']
    assert summary['masks_rechecked']==len(select()) and summary['replayed_views']==21*len(select())
    assert len(select('train'))==read_json('code/split_lock.json')['splits']['train'] and not read_json('results/audit/photometric.json')['flagged']
    assert read_json('results/audit/scene_checks.json')['cross_partition_edges_remaining']==0
    assert read_json('results/audit/scene_checks.json')['by_split']==read_json('code/split_lock.json')['splits']
    assert (Path('results/audit/supervision.json')).is_file()
    for s in SEEDS:
        assert (RUN_ROOT/str(s)/'full/done.json').exists()
        assert model_hash('segformer',s)==read_json(f'runs/direct_lr/{s}/calibration.json')['checkpoint']
    assert read_json(RUN_ROOT/'grid.json')[0]['params']==read_json(RUN_ROOT/'search.json')
    replay=read_json(RUN_ROOT/'replay_choice.json')
    calibrate();versions()
    assert read_json(RUN_ROOT/'gate.json')==replay['candidates']['replay' if replay['adopt'] else 'joint']
    extension=read_json('runs/extension/decision.json')
    protocol=dict(protocol=PROTOCOL,reason='Masked padded edges, auxiliary pixel and risk supervision, joint rank loss.',
        link_extension=dict(params=extension['params'],exploratory=True,max_links=5,controls=['geometry','geometry_after','link_independent','crackpath','bicubic']),
        gap_filter=dict(exploratory=True,thresholds=[0.,.2],where=['pre','after crackpath'],uses='mask, input LR luminance, segmentation probability'),
        date_utc=time.strftime('%F %T',time.gmtime()),development=['source validation','CFD development'],
        inference_networks=['SegFormer-B0','Real-ESRGAN','GINEConv','BudgetNet'],
        heldout=['test','external'],seeds=SEEDS,source_train=len(select('train')),source_val=len(select('val')),cfd=len(select('dev')),
        source_test=len(select('test')),external_test=len(select('external',PRIMARY_EXTERNAL)),
        external_datasets=list(PRIMARY_EXTERNAL),supplemental={d:len(select('external',d)) for d in SUPPLEMENTAL},
        official_UAV_CrackX_public_train='external testing only',official_UAV_CrackX_val='300 unlabelled inference images only',
        search=read_json(RUN_ROOT/'search.json'),gate=read_json(RUN_ROOT/'gate.json'),
        endpoints=['IoU','Dice','clDice','APLS','positive path connection','new break','false link','utility'],
        report_groups=['per dataset','ID','OOD','ALL'],quotas=[0,25,50,75,100],basis='round half up per data set by priority',
        segmentation=[a for a in ('segformer','unet','unetpp','fpn','deeplab','cldice','scnp','geo','facs','upper_hr','finetune')],
        modifiers=['no_state','no_I','matched','no_graph','plain','separate'],
        transfers=['x1','x2','x8','blur','noise','jpeg','dark','motion','compound','swin','unet','fpn','unetpp','deeplab'],
        treatment='paired regional selection vs bicubic at 100 percent; policy comparison at 25/50/75 percent',
        development_criteria='0.65 delta utility, 0.25 delta IoU, 0.10 delta Dice, averaged 70% source validation and 30% CFD, penalty 0.2 across-seed sd',
        replay=replay,hashes={})
    for s in SEEDS:
        for f in [Path(f'runs/segformer/{s}/best.pt'),Path(f'runs/fusion/{s}/best.pt'),RUN_ROOT/str(s)/'full/joint.pt',RUN_ROOT/str(s)/'full/direct.pt',Path(f'runs/direct_lr/{s}/calibration.json')]:
            protocol['hashes'][str(f)]=sha(f)
    for file in ['data/index/manifest.json','code/policy.py','code/crackpath.py','code/operations.py','code/paths.cpp','code/common.py','code/calibrate.py','code/gate_selection.py','code/metrics.py','code/split_lock.json']:
        protocol['hashes'][file]=sha(file)
    for f in [Path('code/learn.py'),Path('code/decision_replay.py'),Path('code/eval_graph.py'),Path('code/budgets.py'),
              RUN_ROOT/'replay_choice.json',RUN_ROOT/'gate.json',RUN_ROOT/'search.json']:
        protocol['hashes'][str(f)]=sha(f)
    for s in SEEDS:
        for k in ('direct','budget'):
            f=RUN_ROOT/str(s)/'full/replay'/(k+'.pt')
            protocol['hashes'][str(f)]=sha(f)
    for f in ['code/link_graph.py','code/link_evaluation.py','code/raw.py','runs/extension/decision.json',
              'code/analysis_plan.json','code/operation_trace.py','code/operation_review.py','code/operation_stats.py',
              'code/networks.py','code/paired.py','code/baseline_eval.py','code/restore.py','code/train.py','code/deployment.py',
              'code/protocol.py','code/cluster_stats.py','code/schedule.py','code/whole.py','code/field.py','code/uav_native.py',
              'code/iso_topology.py','code/analysis_tables.py',
              'code/gap_filter.py','code/gap_evaluation.py',*(f'runs/gap_filter/{s}/trees.npz' for s in SEEDS),
              *(f'runs/extension/{s}/net/graph.pt' for s in SEEDS)]:
        protocol['hashes'][f]=sha(f)
    write_json(RUN_ROOT/'release.json',protocol);write_json('logs/release.json',protocol)
    print('sealed',protocol['date_utc'],protocol['search'],protocol['gate']['weights'])
if __name__=='__main__':run()
