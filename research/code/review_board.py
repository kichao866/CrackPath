"""Self-contained local HTML review with paired seed-level values and interactive exact regional edits."""
from common import *
from budgets import MAIN,main_folder
import base64,numpy as np,pandas as pd,sys
from pathlib import Path
from collections import OrderedDict
METRICS=['iou','dice','precision','recall','cldice','boundary_f1','apls','connected','new_break','false_link','recovered','new_false','false_removed',
         'longest_gap','length_error','relative_length_error','fp','fn','utility','micro_iou','micro_connected','micro_false_link']
GROUPS=['ALL','ID','OOD',*DOMAINS,*EXTERNAL,'CRACK500_full','Masonry','YTU-CrackIS','DamCrack']
LABELS=OrderedDict([
    ('repair','修复与消融'),('segmentation','分割网络'),('policies','恢复策略'),('factors','模块组合'),
    ('transfer','迁移条件'),('grid','分辨率与退化'),('noise_switch','输入分支选择'),('strata','分层结果'),('fp','等误报'),('dense_paths','密集路径'),('whole','整图测试'),('uav','航拍倍率'),
    ('online','在线执行'),('risk_sweep','风险强度'),('context','上下文融合'),('gap_filter','几何扩展'),
    ('post_branch','恢复分支与损失'),('observed','局部特征与计数'),('exhaustive','全组合诊断'),
    ('support','增补区域'),('guard','连通约束'),('tolerance','路径标准'),('scale','多尺度训练'),('confirm','追加实拍复核'),('sensor','原图尺度复查'),('complement','恢复分支漏检'),('dam','大坝现场复核')])
NOTES={
    'repair':'SegFormer-B0 和 Real-ESRGAN，×4，100% 恢复。每种局部修复均以双三次上采样分割为起点。消融项保持相同的测试集。',
    'segmentation':'各网络使用各自的源验证阈值。HR 参考可见高分辨率输入。各自分割的变化率没有共同起点，表中留空。',
    'policies':'每个数据集分别按恢复前的分数排序。每档预算在每个种子中使用相同恢复数量。这里的随机策略采用实际固定随机排列。',
    'factors':'S 为状态学习，G 为图建模，D 为学习式恢复决策。D 关闭时按预定随机序列选图。满预算时决策不改变入选集合。',
    'grid':'3 档分辨率与 7 种观测条件交叉，共 21 种。选择具体条件查看绝对分数。满预算栏包含相应条件的未恢复参照，50% 栏按数据集内选图排名重放。各条件使用同一组图像。',
    'noise_switch':'仅看观测图的通道差分，在已恢复的图像上切换仅恢复或图修复。下拉选择源验证或 CFD 开发可查看七种新增扰动。其余各库沿用原始 21 种观测。开关是在看到交叉实验后提出的探索性方法。0% 为双三次参照。部分预算含两种排序，宜在相同排序下比较。',
    'transfer':'每行计算同一输入条件下的 CrackPath 减基础分割。数值为配对变化，正负需按指标方向解释。图网络和决策参数保持不变。在六库、域内或 S2DS 范围下，另可查看空白图占比变化。',
    'strata':'按真值宽度、骨架长度、基础结果相对真值的缺口、背景边缘密度分层。基础缺口数可随种子变化。每个分层单独计数。',
    'whole':'CRACK500 的 200 张原尺寸照片，176 个场景组。与裁块测试共享部分来源。各行分别使用未恢复、50% 和 100% 预算。',
    'post_branch':'冻结主方案后追加的两因素实验。按恢复分支和联合阶段的风险损失交叉训练，沿用固定主方案。只作探索性对照。',
    'fp':'源验证校准只在验证集上选阈值。逐库匹配用各测试集的参考标注，在相邻阈值的完整输出间混合，使误报像素数的期望与基础分割相等。此项仅供诊断。阈值改变时保持原有选区，锚点保证仅在原阈值成立。',
    'uav':'每档拍摄倍率有 400 张带标注图，全部保留在外部测试。原生网格与合成 ×4 使用不同的观测和评分网格，宜在同一档内部比较。未标注的 300 张图仅输出预测。',
    'online':'按各测试集实际选择恢复图像，再执行超分与修复。与同一配额的离线重放逐图对照。批次大小和数值舍入会影响概率、排序和候选区域。',
    'risk_sweep':'在固定主模型上改变附加收益和风险修正的强度。主方案为 0。较高强度可降低部分误连，也可能放弃有效修复。',
    'context':'在训练区域上拟合额外树模型，检查区域上下文补充图网络得分的效果。冻结主方案后的探索性实验。',
    'gap_filter':'分别考察直接几何接续、过滤接续、图选择，以及在 CrackPath 之后再做接续。粗线和交叉点的误连会抵消路径收益。',
    'complement':'以普通六轮微调为参照。外观扰动与局部缺口监督构成两个训练因素。四个恢复分支共用相同的基础分割。按开发集选出一个新增分支重训图和预算模块。此处各域均为探索性结果。',
    'dam':'单个场址，三种模型分别使用各自的基础分割。以微平均 IoU、接通和误连为预设指标。半预算为推理结果重放。区间只表示种子波动。',
    'support':'原主实验后追加的候选区研究。未列入的区域指筛选时遗漏或超出 14 个节点上限的新增区域。纳入规则仅用源验证与 CFD 选定。切换条件可查看固定输出与五种排序。',
    'scale':'在相同的微调轮数和每轮样本数下，比较常规样本与混入 2×2、4×4 拼图的多尺度训练。恢复分支和基础分支独立训练。半预算条件可比较四种选图策略。追加实拍数据保持单独统计。',
    'sensor':'在原图标注网格上进行的追加诊断。×4 分块先将原图降采样再重叠拼接，原生分块直接用实拍像素作为低分辨率输入。标准化结果由先前的整图 512 硬掩码按最近邻投回原图。各表的状态均以本表双三次分割为起点。50% 行为同批推理的配额重放。',
    'confirm':'主协议后独立取得的 100 张英国砌体照片和 469 张 YTU-CrackIS 实拍验证图块。独立锁定候选规则及模型后评分。图块有场景相关性，图 21 另做场景等权和排除最大场景的复核。',
    'guard':'沿用同一恢复排序与增补规则。分量约束防止原有分量合并，锚点约束还保留原已匹配位置的分量身份，固定范围进一步禁止新匹配。约束分别以图模型或基础分割为起点，适用于单窗评分网格。',
    'tolerance':'固定预测和真值路径，仅改变评估条件。主口径为 4 像素匹配、2 像素膨胀、70% 覆盖和八邻域。间距条件仅过滤负对。组合收紧采用 2 像素匹配、1 像素膨胀、90% 覆盖、不同匹配像素和大于 8 像素的负对间距。',
    'observed':'四组 300,527 参数的配对训练。交叉比较局部观测特征与像素计数估算的重叠收益。半预算均沿用原决策网络的选图结果。仅作追加分析。',
    'dense_paths':'固定掩码，在参考骨架上增加到最多 48 个控制点，复查路径取样对结果的影响。正路径最多 1,128 对。',
    'exhaustive':'限定在每图至多 14 个候选区域中。带有“真值”的行使用参考答案，只能用于诊断。它们不能作为部署或模型排名成绩。'}
def local_preview():
    # Exercise the presentation on one real seed without filling any missing replicates.
    from analysis_tables import reduce_frame
    from budgets import assemble
    x=pd.read_csv(main_folder(3407)/'images.csv.gz')
    x=x[x.split.isin(['external','test'])]
    yield pd.DataFrame(list(reduce_frame(x,3407,'repair')))
    frames=[]
    for f in assemble(3407):
        frames.extend(reduce_frame(f,3407,f.experiment.iloc[0],int(f.budget.iloc[0])))
    yield pd.DataFrame(frames)
    for kind in ['exhaustive','whole']:
        p=Path('results',kind,'3407','images.csv.gz')
        if p.is_file():yield pd.DataFrame(list(reduce_frame(pd.read_csv(p),3407,kind)))
def available(partial=False):
    for name in ['graph','segmentation','budget','whole','branch','exhaustive','observed','controlled','uav_zoom','online','context','risk_sweep','gap_filter','dense_paths','support','multiscale_test','multiscale_confirm','confirm','guard_test','guard_confirm','tolerance','sensor','complement_test','complement_confirm','dam','extended_fp','factor_grid','noise_route']:
        if not (Path('results/stats')/(name+'_seeds.csv')).is_file() and partial:
            if name=='controlled':name='topology_fp'
            else:continue
        t=pd.read_csv('results/stats/'+name+'_seeds.csv',dtype={'level':str})
        if name=='extended_fp':
            # Include only the added programs. Rows shared with the initial calibration have an identical reference.
            q=t.method.str.startswith(('comp_','multi_','native_','guard_','fixed_'))
            t=t[q].copy()
            assert t.method.nunique()==35
        if name=='tolerance':
            t['experiment']='tolerance';t['budget']=100
            t['n_route_images']=t.n_connected;t['n_negative_route_images']=t.n_false_link
            for f in METRICS:
                if f not in t:t[f]=np.nan
        t['book']=dict(noise_route='noise_switch',support='support',confirm='confirm',multiscale_test='scale',multiscale_confirm='scale',complement_test='complement',complement_confirm='complement',dam='dam').get(name,'')
        yield t
def finite(x,precision=9):
    return round(float(x),precision) if np.isfinite(x) else None
def table(preview=False,partial=False):
    rows={}
    for data in (local_preview() if preview else available(partial)):
        for _,a in data.iterrows():
            group=a.experiment;scope=a.scope
            if scope not in GROUPS and not (a.get('book','')=='noise_switch' and scope in ('val','dev')):continue
            sub='common';method=a.method
            if group.startswith('segformer_x') and group.endswith('_real'):
                sub=group;group='grid'
            if group=='tolerance':sub='definition_'+a.setting
            if group=='strata':sub=str(a.stratum)+'|'+str(a.level)
            if group.startswith('transfer_'):sub=group[9:];group='transfer'
            if group in ['source_calibrated','within_dataset_iso_fp']:sub=group;group='fp'
            if group.startswith('online_bs'):sub=group;group='online'
            if group.startswith(('synthetic_x4_zoom','sensor_grid_zoom')):sub=group;group='uav'
            if group in ('full','native') and not a.get('book',''):
                sub='opt_sensor_'+group;group='sensor'
                method={'crackpath':'crackpath100'}.get(method,method)
            if a.get('book','')=='noise_switch':
                sub='segformer_'+group+'_real' if group.startswith('x') else group
                group='noise_switch'
            elif a.get('book',''):
                sub=('opt_dam_' if a.book=='dam' else 'opt_')+group;group=a.book
            if group not in LABELS:raise ValueError(group)
            q=100 if group=='dam' and method=='bicubic' else int(a.budget)
            key=(group,scope,sub,q,method,int(a.seed))
            assert key not in rows,key
            n=[int(a[v]) for v in ['n_images','n_groups','n_route_images','n_negative_route_images']]
            rows[key]=n+[finite(a[k]) for k in METRICS]
    # Use paired per-seed contrasts for the transfer panel; match the corresponding base for each backbone.
    for k,v in list(rows.items()):
        group,ds,sub,b,m,s=k
        if group in ['repair','transfer'] and m=='crackpath':
            other=rows[(group,ds,sub,b,'bicubic',s)]
            name='segformer_x4_plain_real' if group=='repair' else sub
            diff=[finite(x-y) if x is not None and y is not None else None for x,y in zip(v[4:],other[4:])]
            rows[('transfers',ds,'common',b,name,s)]=v[:4]+diff
        if group=='transfer' and sub=='segformer_x4_plain_swin' and m=='swinir':
            rows[('repair',ds,'common',b,'swinir',s)]=v
        if group=='repair' and m=='crackpath':
            if not preview:rows[('segmentation',ds,sub,b,m,s)]=v
    obj=OrderedDict()
    for group in LABELS:
        values=[]
        for (page,scope,sub,q,method,seed),v in rows.items():
            if page!=('transfers' if group=='transfer' else group):continue
            values.append([scope,sub,q,method,seed,*v])
        if values:
            note=NOTES[group]
            if group=='dam':
                info=read_json('results/audit/dam_annotation.json')
                note=('裂缝类别单独计分。' if info['target']=='crack' else '该标注包含裂缝和剥落，只用于混合损伤复核。')+note
            if group=='complement':note+='本次重训分支为 '+{'appearance':'外观扰动','gaps':'局部缺口监督','both':'两因素合用'}[read_json('runs/complement/choice.json')['choice']]+'。'
            obj[group]=dict(name=LABELS[group],note=note,entries=values)
            if not preview:
                assert {r[4] for r in values}==set(SEEDS)
                assert len(values)==3*len({tuple(r[:4]) for r in values}),group
        elif not preview and not partial:raise RuntimeError('empty category '+group)
    return obj
def examples():
    dest=Path('results/cases')
    info=read_json(dest/'explorer.json')
    assert info['columns']==['utility','iou','dice','connected','false_link','covered','longest_gap','fp','fn']
    with np.load(dest/'explorer.npz') as z:
        for v in info['cases']:
            k=v['key']
            v['base']=np.flatnonzero(z[k+'_base']).tolist()
            ids=z[k+'_regions'].ravel()
            v['pixels']=[np.flatnonzero(ids==i+1).tolist() for i in range(v['n'])]
            v['node']=z[k+'_node'].round(8).tolist()
            v['pairs']=z[k+'_pairs'].tolist()
            assert z[k+'_rewards'].shape==(v['plans'],9)
            v['values']=base64.b64encode(np.ascontiguousarray(z[k+'_rewards'],dtype='<f4').tobytes()).decode('ascii')
    return info
def plots():
    out=[]
    for p in sorted(Path('results/plots').glob('*.json')):
        d=read_json(p)
        if 'name' in d and (p.with_suffix('.png')).is_file():
            assert not d['overflow']
            out.append(p.stem)
    return out
def performance(partial=False):
    rows=[]
    online=pd.read_csv('results/stats/online_wall.csv')
    ev=pd.read_csv('results/stats/online_seeds.csv')
    ev=ev[(ev.method=='online')&(ev.scope=='ALL')].set_index(['seed','experiment','budget'])
    for (bs,s,q),g in online.groupby(['batch','seed','budget']):
        assert g.tiles.sum()==4502
        ms=g.wall_ms.sum()/g.tiles.sum()
        info=ev.loc[(s,'online_bs'+str(bs),q)]
        rows.append(dict(series='online',seed=int(s),method='quota_'+str(q),bs=int(bs),ms=finite(ms),fps=finite(1000/ms),
                 peak=finite(g.peak_mib.max()),params=None,flops=None,**{v:finite(info[v]) for v in METRICS}))
    fn=TABLE/'inference_seeds.csv'
    if partial and not fn.is_file():return rows
    seg=pd.read_csv(TABLE/'segmentation_seeds.csv')
    graph=pd.read_csv(TABLE/'graph_seeds.csv')
    budget=pd.read_csv(TABLE/'budget_seeds.csv')
    for d in pd.read_csv(fn).itertuples(index=False):
        key=d.method
        if key in ('crackpath50','crackpath100'):
            tab=budget[(budget.experiment=='policies')&(budget.method=='budget')&(budget.budget==int(key.removeprefix('crackpath')))]
        elif key=='swinir':tab=graph[(graph.experiment=='transfer_segformer_x4_plain_swin')&(graph.method==key)]
        elif key in seg.method.unique():tab=seg[seg.method==key]
        else:tab=graph[(graph.experiment=='repair')&(graph.method==key)]
        z=tab[(tab.scope=='ALL')&(tab.seed==d.seed)]
        assert len(z)==1,key
        rows.append(dict(series='system',seed=int(d.seed),method=key,bs=int(d.bs),ms=finite(d.ms_image),fps=finite(d.fps),
                  peak=finite(d.peak_mib),params=finite(d.weights_M),flops=finite(d.neural_gflop),**{v:finite(z.iloc[0][v]) for v in METRICS}))
    assert len(rows)==150
    return rows
TABLE=Path('results/stats')
def blank_mix(preview,partial):
    src=TABLE/'transfer_support_seeds.csv'
    if preview or (partial and not src.is_file()):return []
    frame=pd.read_csv(src)
    assert len(frame)==135
    values=[]
    for t in frame.itertuples(index=False):
        k='segformer_x4_plain_real' if t.experiment=='repair' else t.experiment.removeprefix('transfer_')
        assert abs(t.delta_iou-t.positive_part-t.blank_part)<1.e-8
        values.append(dict(setting=k,scope=t.scope,seed=int(t.seed),total=int(t.n_images),empty=int(t.n_empty),
            positive=float(t.delta_positive_iou),blank=float(t.delta_correct_blank),original=float(t.delta_iou),
            added=int(t.newly_flagged),removed=int(t.cleared)))
    return values
def create(preview=False,partial=False):
    manifest=select()
    records=table(preview,partial)
    info=examples()
    data=dict(groups=GROUPS+['val','dev'],blank_mix=blank_mix(preview,partial),pages=records,metrics=METRICS,seeds=[3407] if preview else list(SEEDS),cases=info['cases'],plots=plots(),trace=read_json('results/cases/path_examples.json'),
         counts={d:sum(r['ds']==d and r['split'] in ['test','external'] for r in manifest) for d in DOMAINS+EXTERNAL},preview=preview,performance=[] if preview else performance(partial))
    template=Path('code/board.html').read_text(encoding='utf-8')
    assert template.count('@@DATA@@')==1
    html=template.replace('@@DATA@@',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
    path=Path('tmp/preview_board.html' if preview or partial else 'reports/CrackPath.html')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(html,encoding='utf-8')
    print(path,path.stat().st_size,{k:len(v['entries']) for k,v in records.items()})
if __name__=='__main__':create('--preview' in sys.argv,'--partial' in sys.argv)
