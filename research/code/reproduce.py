"""Finite serial replay from a separate new_experiment directory.
Use --plan to inspect the commands. Training, selection and evaluation never overwrite
the published frozen study. All calls use project-local paths.
"""
from common import *
import argparse,sys,shlex
from extension_steps import followup
PHASES=['inputs','train','pairs','development','ablation','freeze','test','additional','support','scale','confirmation','complement','dam','grid','noise','journal','live','profile','summaries','frontier','coherent','field_design','specialist','before_acquisition','acquisition','exchange','optical','after_acquisition','refit','inspection','integral','cross','laser','allowance','figures','audit']
def actions(stage,gpu):
    seeds=(3407,42,2026)
    def py(file,*args):return [sys.executable,'-u','code/'+file+'.py',*map(str,args)]
    yield from followup(stage,gpu,py)
    if stage=='inputs':
        yield ['bash','code/build_native.sh']
        yield ['bash','code/build_subset.sh']
        yield ['bash','code/build_anchor.sh']
        yield ['bash','code/build_guard.sh']
        yield py('guard_check')
        yield py('anchor_check')
        yield py('subset_check')
        yield py('bootstrap','models','weights','check','data','whole')
        yield py('metrics')
        yield py('group_union','verify')
        yield py('audit_data')
        yield py('data_profile')
        yield py('near_audit')
        yield py('verify_release','--inputs')
        yield py('reindex_test')
        yield py('restore','real','--batch',8)
        yield py('restore','swin','--batch',4,'--split','val','dev','test','external')
        yield py('verify')
        yield py('env_report')
    if stage=='train':
        yield py('jobs',gpu,'code/queue0.json')
        yield py('jobs',gpu,'code/queue1.json')
    if stage=='pairs':
        for s in seeds:
            yield py('stage_pairs',s)
            yield py('examples',s)
            yield py('fusion',s)
        yield py('direct_calibration')
        yield py('check_supervision')
    if stage=='development':
        yield ['bash','code/train_heads.sh','primary',str(gpu)]
        yield ['bash','code/dev_stages.sh']
        yield ['bash','code/refine.sh',str(gpu)]
        yield ['bash','code/replay_stages.sh',str(gpu)]
        yield py('link_graph','sample',*seeds)
        yield ['bash','code/link_stages.sh',str(gpu)]
        yield py('gap_filter',*seeds)
    if stage=='ablation':
        for s in seeds:yield py('learn',s,'--variants','no_state','no_I','matched','no_graph','plain')
    if stage=='freeze':
        yield py('verify_release','--preflight')
        # Only the supplementary no-risk sweep assumes a zero auxiliary penalty.
        if not Path('runs/crackpath2/search.json').exists() or read_json('runs/crackpath2/search.json')['safety']==0.:
            yield py('sensitivity_risk','freeze')
        yield py('release')
        yield py('verify_release')
        yield py('check_supervision','--heads')
        yield py('interaction_audit')
        yield py('check_pipeline')
        yield py('precision_audit')
        yield py('cfd_sensitivity')
        yield py('context_model')
        yield py('context_search')
    if stage=='test':
        yield py('schedule',gpu,'main','seg','transfer','whole','field','native')
    if stage=='additional':
        yield py('dense_paths',*seeds,'analyse')
        yield py('tolerance_stats','--stamp')
        yield py('tolerance')
        yield py('tolerance_stats')
        yield py('link_evaluation','batch')
        yield py('gap_evaluation','batch')
        yield py('operation_trace','batch')
        yield py('iso_topology','batch')
        if Path('runs/crackpath2/risk_plan.json').exists() or not Path('runs/crackpath2/release.json').exists():
            yield py('sensitivity_risk','batch')
        yield py('context_evaluation',*seeds,'stats')
        yield py('branch_run',gpu)
        yield py('exhaustive','batch')
        # The exploratory count model used the frozen 0.30 setting. It has its own signed study plan.
        setting=Path('runs/crackpath2/search.json')
        if not setting.exists() or read_json(setting)==dict(mix=.3,l2=0.,sign=0.,edge_scale=1.,safety=0.):
            yield py('anchor_data',*seeds)
            yield py('anchor_train','freeze',*seeds,'seal')
            yield py('anchor_eval','dev','test')
            yield py('anchor_stats_fix')
        else:print('New search setting differs. Original conditional study is inapplicable to this run.',flush=True)
    if stage=='support':
        yield py('support_dev','develop')
        yield py('confirm_fetch')
        yield py('confirm_data','extract','features','vote','confirm')
        yield py('support_apply','seal','dev','test')
        yield py('support_stats','dev','test')
        yield py('confirm_sensitivity','freeze')
        yield py('guard_eval','stamp','seal','dev','test')
        yield py('guard_stats','dev','test')
        for s in seeds:yield py('fp_extension','extras',s)
        yield py('fp_run',gpu)
        yield py('fp_stats')
    if stage=='scale':
        yield py('multi_run',gpu)
        yield py('multi_graph','lock','native',3407)
        yield py('multi_execute',gpu,'train')
        yield py('multi_eval','seal')
    if stage=='confirmation':
        yield py('confirm_pairs',*seeds)
        yield py('support_apply','confirm')
        yield py('support_stats','confirm')
        yield py('confirm_sensitivity','evaluate')
        yield py('guard_eval','confirm')
        yield py('guard_stats','confirm')
        yield py('multi_execute',gpu,'dev','test','confirm')
        yield py('sensor_scale','freeze')
        yield py('sensor_scale','full','native','--gpu',gpu)
        yield py('sensor_stats')
        yield py('direct512_check')
    if stage=='complement':
        yield py('complement_run',gpu)
        yield py('extended_queue',gpu)
        yield py('extended_stats')
    if stage=='grid':
        yield py('grid_eval','lock')
        yield py('grid_run',gpu)
        yield py('grid_stats')
    if stage=='noise':
        yield py('noise_gate','unit')
        yield py('noise_shift','trial','--gpu',gpu)
        yield py('noise_stats','--trial')
        yield py('noise_gate','lock','fit')
        yield py('noise_grid_inputs')
        yield py('noise_shift','all','--gpu',gpu)
        yield py('noise_stats')
        for s in seeds:yield py('noise_live','--replay','--seed',s)
        yield py('noise_verify','--record')
    if stage=='dam':
        yield py('dam_lock')
        yield py('dam_fetch')
        yield py('dam_extract')
        yield py('dam_screen','features','vote','confirm')
        yield py('dam_run','--gpu',gpu)
    if stage=='journal':
        yield py('journal_lock','plan','topology')
        yield py('component_audit','test')
        yield py('event_cost')
        yield py('component_audit','main')
        yield py('component_stats','main')
        yield py('journal_fit','check')
        yield py('journal_stats','--check')
        yield py('journal_lock','joint')
        yield py('journal_queue',gpu)
    if stage=='field_design':
        yield py('capture_lock','plan')
        yield py('capture_data','hanoi')
        yield py('capture_ranges')
        yield py('capture_data','unpack','features','vote','confirm')
        yield py('capture_groups','--test')
        yield py('capture_groups','--plan')
        yield py('exchange_lock','design')
        yield py('exchange_build')
        yield py('exchange_test')
        yield py('exchange_lock','seal')
        yield py('exchange_eval','main')
        yield py('optical_lock','plan')
        yield py('optical_pairs','--test')
        yield py('optical_lock','geometry')
        yield py('optical_pairs')
        yield py('optical_checks')
        yield py('optical_lock','seal')
        yield py('capture_lock','seal')
        yield py('exchange_lock','later')
    if stage=='acquisition':
        yield py('capture_queue',gpu)
        yield py('capture_groups','--write')
    if stage=='specialist':
        yield py('specialist_lock','design')
        yield py('specialist_lock','program')
        yield py('specialist_queue',gpu)
        yield py('specialist_stats')
        yield py('specialist_verify')
    if stage=='live':
        yield py('online_stage',gpu)
        if Path('runs/support/seal.json').exists() or not Path('runs/crackpath2/release.json').exists():
            yield py('infer_check','cpu','cuda','replay','branch','guard_cpu','guard')
        if Path('runs/multiscale/seal.json').exists() or not Path('runs/crackpath2/release.json').exists():
            yield py('infer_check','matched','multiscale','union','regional')
        if Path('runs/complement/seal.json').exists() or not Path('runs/crackpath2/release.json').exists():
            yield py('infer_check','complement')
    if stage=='profile':
        yield py('runtime_suite',gpu)
        yield py('variant_stats')
    if stage=='summaries':
        yield py('analysis_tables','graph','segmentation','fp','whole','budget')
        yield py('transfer_support','--record')
        yield py('check_allocation')
        yield py('selection_stats')
        yield py('operation_stats')
        yield py('exhaustive_stats')
        yield py('project_interactions')
        yield py('utility_parts')
        yield py('support_limits')
        yield py('cluster_stats')
        yield py('uav_stats')
        yield py('engineering_stats')
        yield py('efficiency_tables')
        yield py('matched_compute')
        yield py('systems_comparison')
        yield py('paired_endpoints')
        yield py('branch_effects')
        yield py('online_stats')
        yield py('pair_events','all')
        yield py('case_review','plate','all')
        yield py('case_marginals')
    if stage=='frontier':
        yield py('frontier_lock','plan')
        yield py('frontier_build')
        yield py('frontier_lock','seal')
        yield py('frontier_eval')
        yield py('frontier_stats')
        yield py('frontier_read')
    if stage=='exchange':
        yield py('exchange_eval','extra')
        yield py('exchange_stats','all')
        yield py('exchange_verify')
    if stage=='optical':
        yield py('optical_eval')
        yield py('optical_stats')
        yield py('optical_recompute')
        yield py('optical_verify')
    if stage=='figures':
        yield py('figure_trace')
        yield py('explore_data')
        yield py('path_examples')
        yield py('figure_evidence')
        yield py('figure_comparisons')
        yield py('figure_budget')
        yield py('figure_robust')
        yield py('figure_pairs')
        for file in ['figure_field','figure_efficiency','figure_diagnostics','figure_controls']:
            if Path('code/'+file+'.py').is_file():yield py(file)
        if Path('results/stats/observed_seeds.csv').exists() or not Path('runs/crackpath2/release.json').exists():yield py('figure_observed')
        for file in ['figure_support','figure_confirm','figure_multiscale','figure_controlled']:
            if Path('code/'+file+'.py').is_file():yield py(file)
        yield py('figure_tolerance')
        yield py('figure_guard')
        yield py('figure_components')
        yield py('figure_sensor')
        yield py('figure_complement')
        yield py('figure_dam')
        yield py('figure_grid')
        yield py('training_review','--weights')
        yield py('training_review','--verify')
        yield py('review_board')
    if stage=='audit':
        yield py('verify_release','--final')
        yield py('audit_results','--with-truth')
        yield py('review_verify','--paths','--save-audit')
        yield py('recompute','--final')
        yield py('transfer_support','--verify')
        yield py('verify_statistics','--record')
        # The released completeness record also binds the exact historical witnesses.
        if Path('results/audit/negative/nearest/rooted/completion/certificate.json').is_file():yield py('completeness')
def ready(stage):
    if stage=='inputs':
        if (Path('runs/crackpath2/release.json')).is_file():raise RuntimeError('Create a fresh directory first')
    if stage in ['train','pairs','development','ablation','freeze']:
        if (Path('runs/crackpath2/release.json')).is_file():raise RuntimeError('Do not modify a frozen run')
    if stage in ['pairs','development','ablation','freeze','test']:
        for s in SEEDS:
            assert Path(f'runs/segformer/{s}/done.json').exists(),'complete segmentation training first'
    if stage=='development':
        for s in SEEDS:assert Path(f'runs/graph_data/{s}/dev.npz').exists(),'generate paired graphs first'
    if stage in ['test','live','additional','support','scale','confirmation','profile']:
        assert Path('runs/crackpath2/release.json').exists(),'freeze the configuration first'
    if stage in ['test','profile']:
        for k in read_json('runs/crackpath2/release.json')['segmentation']:
            for s in SEEDS:assert Path(f'runs/{k}/{s}/done.json').exists(),(k,s)
        for s in SEEDS:
            for v in ['full','no_state','no_I','matched','no_graph','plain']:
                assert Path(f'runs/crackpath2/{s}/{v}/done.json').exists(),(s,v)
    if stage in ['additional','support']:
        for s in SEEDS:assert Path(f'results/main/segformer_x4_plain_real/{s}/complete.json').exists()
    if stage=='scale':assert Path('runs/support/sensitivity.json').exists()
    if stage=='confirmation':assert Path('runs/multiscale/seal.json').exists()
    if stage=='grid':assert Path('runs/crackpath2/release.json').is_file()
    if stage=='dam':assert Path('runs/complement/seal.json').exists()
    if stage=='noise':assert Path('results/stats/factor_grid_sources.csv').is_file()
    if stage=='complement':assert Path('runs/support/seal.json').exists() and Path('runs/branchstudy/seal.json').exists()
def go():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stages',nargs='+',choices=PHASES+['all'])
    p.add_argument('--gpu',type=int,default=0,choices=[0,1]);p.add_argument('--plan',action='store_true')
    a=p.parse_args()
    chosen=PHASES if a.stages==['all'] else a.stages
    assert 'all' not in chosen
    env=dict(os.environ,CP_PROTOCOL='2',CUDA_VISIBLE_DEVICES=str(a.gpu))
    for stage in chosen:
        print('###',stage,flush=True)
        if not a.plan:ready(stage)
        for cmd in actions(stage,a.gpu):
            print(shlex.join(cmd),flush=True)
            if a.plan:continue
            space(10);subprocess.run(cmd,env=env,check=True)
        if not a.plan and stage=='train':
            for q in [0,1]:
                for kind,s,n,*extras in read_json(f'code/queue{q}.json'):
                    flags=extras[0] if extras else []
                    name=flags[flags.index('--tag')+1] if '--tag' in flags else kind
                    assert Path(f'runs/{name}/{s}/done.json').is_file(),(name,s)
if __name__=='__main__':go()
