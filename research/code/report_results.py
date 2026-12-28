"""Numerical results pages. Read released tables, including paired tests, without accessing images or model outputs."""
from report_style import *
from functools import lru_cache

@lru_cache(maxsize=128)
def csvfile(loc):
    return pd.read_csv(loc,low_memory=False)
def dat(b,name,scope='ALL',**criteria):
    t=csvfile(b.root/'results/stats'/(name+'.csv'))
    if scope is not None and 'scope' in t: criteria['scope']=scope
    for k,v in criteria.items():t=t[t[k].eq(v)]
    assert len(t),(name,criteria)
    return t
def avg(b,name,by='method',scope='ALL',**what):
    t=dat(b,name+'_seeds',scope,**what)
    gb=t.groupby(by,dropna=False)
    assert (gb.size()==3).all() and (gb.seed.nunique()==3).all(),(name,by,what)
    return gb.mean(numeric_only=True)
def main_table(b,scope='ALL'):
    return avg(b,'graph',scope=scope,experiment='repair')
def num(v,d=2,*,scale=100,sign=False):
    if not np.isfinite(v):return 'NA'
    return format(v*scale,('+' if sign else '')+'.'+str(d)+'f')
def signed(v):return num(v,3,sign=True)
def prob(v):
    if not np.isfinite(v):return 'NA'
    if v<.0001:return format(v,'.1e').replace('e-0','e-')
    return format(v,'.4f')
def raw(v,d=5):return num(v,d,scale=1)
def span(a,c,scale=100,d=3):
    return '['+num(a,d,scale=scale)+', '+num(c,d,scale=scale)+']'
def periods(b):
    t=main_table(b);p=t.loc['crackpath'];d=p-t.loc['bicubic']
    lab=[('IoU',d.iou),('路径接通率',d.connected),('新增断裂率',d.new_break),('虚假连接率',d.false_link)]
    b.pos.append(('研究摘要','裂缝路径修复与恢复决策'))
    b.md.append('## 01　研究摘要')
    b.box(0,0,W,260,NAVY)
    b.box(L,36,29,3,'#76D3BD')
    b.text(L+39,41,'计算机视觉研究报告     /     低分辨率裂缝分割',9,'#CAE7E4',True)
    b.text(R,41,'主实验    ×4',9,'#CAE7E4',True,'r')
    b.text(L,112,'CrackPath',48,WHITE,True)
    b.text(L,154,'裂缝路径修复与恢复决策',24,WHITE,True)
    b.text(L,202,'SegFormer-B0    /    Real-ESRGAN    /    GINEConv',11.2,'#9FE2CE',True)
    b.text(L,229,'六个正式测试集     ·     4,502 张图像     ·     1,536 个场景组     ·     三个训练种子',9.5,'#DEE9EB')
    b.md.append('主实验采用 ×4 低分辨率观测，在六个正式测试集共 4,502 张图上评估。')
    y=b.heading(300,'相对双三次上采样分割的变化','满预算主实验，单位为百分点')
    for j,(desc,value) in enumerate(lab):
        x=L+AREA*j/4
        if j:b.line(x-7,323,x-7,382)
        b.text(x+2,339,desc,9.35,GRAY,True)
        b.text(x+2,371,signed(value),20,TEAL if j<2 else RED,True)
        b.md.append('**'+desc+'**　'+signed(value)+' 个百分点')
    y=b.heading(418,'主要发现')
    y=b.para(y+6,'图像经过恢复后直接分割，部分原本连续的裂缝会断开。CrackPath 在两个分支之间选择局部操作，保留了更多原有连接。与基础预测相比，重叠和接通均值提高，同时误连及新增断裂也增加。',10.5,18.7)
    y=b.para(y+4,'以两分支掩码并集作为简单对照，平均 IoU 和效用更高，但每张图产生的误报像素更多。若把每个测试集的预期误报像素数对齐，CrackPath 对基础分割的 IoU 优势大幅缩小。',10.5,18.7)
    y=b.para(y+4,'直接收益回归在半预算的平均效用略高于主决策头。面对新的拍摄条件，建议同时报告未恢复、直接收益排序、独立区域评分与掩码并集，并先在本地验证集选定误报容限。',10.5,18.7)
    y=b.panel(y+13,'证据边界','主结果按预先固定的方案报告。查看主测试汇总后追加的模型、损失、候选扩展和多尺度训练均单独标出。英国砌体、土耳其遗迹和美国大坝的数据按来源分别复核。')
    assert y<=744,y
    b.line(L,764,R,764)
    b.text(L,785,'随附内容     /     交互审阅页、图册、数学说明、训练与评估代码、模型权重、逐图与逐路径记录',8.5,GRAY)
    b.text(R,810,'01',10.4,NAVY,True,'r')
    b.footer('',custom=True)
def toc(b,outline):
    y=b.top('如何复核这组实验','阅读指南',
       '点击下表跳转到正文，点击各页左下方的目录返回。也可从 PDF 书签定位。复核数值时，先在 results/stats 下查找相同实验的逐种子记录，再沿页脚路径追溯原始预测。')
    y=b.heading(y+12,'按研究问题定位','页码')
    b.toc_page=len(b.pos)
    h=min(24.2,294/(len(outline)+1))
    for i,row in enumerate(outline):b.link_row(y+h*(i+1),h,int(row[2][:2]))
    y=b.table(y,['研究问题','证据','页码'],outline,[209,239,52],align='llr',height=h,
        colours={(i,2):TEAL for i in range(len(outline))})
    y=b.heading(y+28,'保留原始决策，区分结果用途')
    y=b.para(y+4,'主实验在独立测试评分前固定索引、分割器、恢复器、图和预算权重、搜索参数及评价计划。优先阅读主实验表和预定义的五个指标。其余比较用来解释适用范围、机制与工程成本。')
    y=b.para(y+4,'追加研究没有回写主实验。即使某种改动在既有测试集上得到更高均值，也需要在新的采样地点独立验证。补充数据来源在各页单独标注。')
    y=b.heading(y+12,'三个复核入口')
    for a,s in [
        ('交互阅读','在 reports/CrackPath.html 检查路径变化、区域组合和失败样本。另在 reports/Training.html 按阶段查看三种子曲线和权重选轮依据。'),
        ('数值重算','检查 results/stats 中的 *_seeds、*_summary 与 paired_* 表。逐图行、位压缩掩码与路径索引的关联方式详见 docs/07。'),
        ('复现与使用','从 docs/06 进入，按原始数据来源重建实验，或直接加载随附权重处理自己的照片。图册的 PDF、SVG、PNG 和源数据由同一份脚本导出。')]:
        b.text(L,y+4,a,9.35,TEAL,True)
        b.md.append('**'+a+'**')
        y=b.para(y+4,s,9.1,15,INK,L+78,AREA-78)+4
    assert y<789,y
    b.footer('入口   /   reports/CrackPath.html     ·     docs/06     ·     docs/07')
def outcomes(b):
    t=main_table(b);a=t.loc['bicubic'];z=t.loc['crackpath'];r=t.loc['real'];u=t.loc['union']
    v=dat(b,'graph_seeds',experiment='repair',method='crackpath')
    y=b.top('接通率提高，误连和新增断裂也增加','主结果   /   满预算',
        '以下均为六个正式测试集上的逐图均值，先在种子内计算，再对三个种子等权。像素和长度均以 512 × 512 输出为准。变化列为主模型减去双三次分割。')
    measures=[('IoU','iou'),('Dice','dice'),('Precision','precision'),('Recall','recall'),('clDice','cldice'),('Boundary F1','boundary_f1'),('APLS','apls'),('路径接通率','connected'),('新增断裂率','new_break'),('虚假连接率','false_link'),('断裂恢复率','recovered'),('新增误连率','new_false'),('误连消除率','false_removed'),('最长缺口 / px','longest_gap'),('长度误差 / px','length_error'),('FP / 像素','fp'),('FN / 像素','fn'),('效用 U','utility')]
    rows=[]
    for j,(label,key) in enumerate(measures):
        prec=2 if j<13 else 1 if j<17 else 5
        sc=100 if j<13 else 1
        rows.append([label,*[num(o[key],prec,scale=sc) for o in [a,r,u,z]],num(v[key].std(),prec+int(j<13),scale=sc),num(z[key]-a[key],prec+int(j<13),sign=True,scale=sc)])
    y=b.table(y+7,['逐图均值','双三次','恢复直出','掩码并集','CrackPath','主模型 SD','变化'],rows,[115,63,64,62,72,65,63],height=19.1,focus=[0,7,8,9,17],breaks=[4,7,13,17])
    y=b.para(y+17,'前 13 行用百分数，变化用百分点。恢复直出使用 Real-ESRGAN 和同一分割器。SD 是三个种子均值之间的样本标准差。基础分割与自身比较时，四个变化率在分母有效时均为零。',8.8,14,GRAY)
    y=b.heading(y+15,'改变加权方式后的结果')
    y=b.para(y+4,f'合计所有像素后计算，双三次分割和主模型的微平均 IoU 分别为 {num(a.micro_iou)}% 和 {num(z.micro_iou)}%。按所有正路径计，接通从 {num(a.micro_connected)}% 变为 {num(z.micro_connected)}%。按所有负样本计，误连从 {num(a.micro_false_link)}% 变为 {num(z.micro_false_link)}%。')
    y=b.panel(y+4,'缺口与误连需一起核查',f'相较掩码并集，主模型平均每图减少 {raw(u.fp-z.fp,1)} 个误报像素，同时多漏掉 {raw(z.fn-u.fn,1)} 个真实裂缝像素。只看连接率会偏好扩张前景，单看误连率又会奖励漏检。')
    assert y<789,y
    b.footer('数据   /   graph_seeds.csv     ·     graph_summary.csv     ·     指标口径详见 docs/02')
def uncertainty(b):
    y=b.top('哪些变化在配对分析中保持一致','主结果   /   不确定性',
        '完整模型与双三次分割在相同图像上配对。五个预先指定的指标置于表格上方。IoU、接通、断裂及误连用百分点，效用列使用原始数值。')
    c=dat(b,'paired_graph',experiment='repair',A='crackpath',B='bicubic').set_index('metric')
    k=dat(b,'cluster_bootstrap',experiment='repair',A='crackpath',B='bicubic').set_index(['weight','metric'])
    order=[('IoU','iou'),('接通率','connected'),('新增断裂','new_break'),('虚假连接','false_link'),('效用 U','utility'),('Dice','dice'),('clDice','cldice'),('APLS','apls')]
    rows=[];other=[]
    for label,key in order:
        r=c.loc[key];v=k.loc[('images',key)];q=k.loc[('datasets',key)]
        sc=1 if key=='utility' else 100;d=5 if sc==1 else 3
        rows.append([label,num(r.delta_A_minus_B,d,scale=sc,sign=True),span(r.delta_lo95,r.delta_hi95,sc,d),prob(r.p_paired_seed_t),f'{int(r.n_original_groups):,}',int(r.nonzero_groups),prob(r.p_holm)])
        other.append([label,f'{int(v.images_eligible):,}',num(v.delta,d,scale=sc),span(v.lo95_group,v.hi95_group,sc,d),num(q.delta,d,scale=sc),span(q.lo95_group,q.hi95_group,sc,d)])
    y=b.heading(y+11,'同一训练设置下的重复性','双侧配对检验')
    y=b.table(y,['指标','差值','种子 95% CI','种子 p','场景组','非零组','Holm p'],rows,[73,63,119,65,54,55,74],height=19.4,focus=[1,2,3],breaks=[5])
    y=b.para(y+16,'种子区间为三组配对差的 t 区间，自由度 2。另一项检验先取同图三种子完整配对，再按场景取均值并做双侧 Wilcoxon 符号秩检验，按同一实验及范围内的各对比和指标作 Holm 校正。两种检验对应的重复单位不同。',9.05,15)
    y=b.heading(y+17,'换一组拍摄场景时的敏感性','数据集内按场景组重采样 10,000 次')
    y=b.table(y,['指标','完整图数','按图加权','场景 95% CI','域等权','场景 95% CI'],other,[73,59,68,118,69,117],height=19.2,focus=[1,2,3],breaks=[5])
    y=b.para(y+17,'先保留三种子都可评价的图，再在每个数据集内有放回地抽取完整场景组。两列分别按原始合格图数和按六个数据集等权合并。新增断裂需要基础预测已经接通，合格图像随种子改变，因此两表的估计量有差别。',9.05,15)
    y=b.panel(y+4,'如何判断方向','主模型的接通和重叠改善可重复，新增断裂与误连也都呈显著增加。相较基础分割，两个风险指标的方向与原假设相反。只有三个种子时，对小差异应保留不确定性。')
    assert y<789,y
    b.footer('数据   /   paired_graph.csv     ·     cluster_bootstrap.csv     ·     code/analysis_plan.json')
def domains(b):
    y=b.top('域内和外部数据呈现不同的权衡','主结果   /   按来源',
       '正式结果按 1,454 张域内测试图和 3,048 张独立外部测试图汇总。PaveCrack1300 单列为补充外测。总样本数以图像计，指标按可评价图像分别计算。')
    sources={'DeepCrack':'DeepCrack','CRACK500':'CRACK500','S2DS':'S2DS','ID':'域内合计','SZCrack':'SZCrack','SegCODEBRIM':'SegCODEBRIM','UAV-CrackX':'UAV-CrackX','OOD':'外部合计','ALL':'正式合计','PaveCrack1300':'PaveCrack1300'}
    q=[];other=[]
    for k,name in sources.items():
        m=main_table(b,k);a=m.loc['bicubic'];p=m.loc['crackpath'];delta=p-a
        q.append([name,f'{a.n_images:,.0f}',num(a.iou),num(p.iou),*[signed(delta[x]) for x in ['iou','connected','false_link','new_break']]])
        other.append([name,*[raw(m.loc[n].utility) for n in ['bicubic','real','geometry','union','crackpath']],num(p.utility-m.loc['union'].utility,5,scale=1,sign=True)])
    y=b.heading(y+10,'主模型的 IoU 和相对基础分割的百分点变化')
    y=b.table(y,['来源','图数','基础 IoU','主模型','ΔIoU','Δ接通','Δ误连','Δ断裂'],q,[100,46,60,58,61,61,61,61],focus=[3,7,8],height=19.7,breaks=[4,8,9])
    y=b.para(y+17,'域内接通增幅较大，误连上升也较多。CRACK500 的图数约占域内的四分之三，对域内平均 IoU 的影响较大。外部三个数据集的 IoU 均值都提高，但 SegCODEBRIM 上的接通变化很小。',9.1,15)
    y=b.heading(y+12,'固定效用函数下各方法的实际得分','最右列为主模型减去掩码并集')
    y=b.table(y,['来源','双三次','恢复直出','几何接续','掩码并集','主模型','ΔU'],other,[98,65,69,69,69,69,69],focus=[3,7,8],height=18.4,breaks=[4,8,9])
    y=b.para(y+17,'域内总体上，保守的区域选择略好于直接取并集，这一差距主要来自 S2DS。三个独立外测集都更偏向并集。效用的权重是实验设置的一部分，换成更高的误连代价，方法排序可能改变。',9.1,15)
    y=b.para(y+6,'同一图像上两分支都没有检出的裂缝，翻转差异区域无法修复。外域漏检较多时，应先检查基础召回和候选覆盖。',9.15,15,TEAL)
    assert y<789,y
    b.footer('数据   /   graph_seeds.csv     ·     paired_graph.csv     ·     六个正式测试集及一个补充测试集')
def repairs(b):
    y=b.top('选择哪些局部改动值得保留','主结果   /   恢复与修复',
        '分割主干固定为 SegFormer-B0。各恢复方法使用相同的 128 × 128 输入。前两种方法不调用超分辨率网络，形态学与几何方法直接修改基础掩码。')
    t=main_table(b)
    w=avg(b,'graph',experiment='transfer_segformer_x4_plain_swin')
    assert abs(w.loc['bicubic'].iou-t.loc['bicubic'].iou)<1e-6
    t.loc['swinir']=w.loc['swinir']
    order={'direct_lr':'直接低分辨率分割','bicubic':'双三次上采样','real':'Real-ESRGAN','swinir':'SwinIR-S','learned_fusion':'学习式融合','union':'两掩码并集','closing':'形态学闭运算','geometry':'几何接续','independent':'独立区域评分','pair':'双区域交互','crackpath':'多区域 CrackPath'}
    rows=[]
    for key,name in order.items():
        p=t.loc[key]
        rows.append([name,*[num(p[k]) for k in ['iou','dice','cldice','connected','new_break','false_link']],raw(p.utility)])
    y=b.table(y+6,['方法','IoU','Dice','clDice','接通','新断裂','误连','效用 U'],rows,[121,50,50,56,52,56,50,68],height=20.8,focus=[1,10],breaks=[2,6,8])
    y=b.para(y+17,'除效用外均用百分数。独立、双区域、多区域三种方案使用同一图网络和相同的 14 个候选上限，只改变方案评分与搜索方式。学习式融合由两张概率图、差值和不确定性图学习残差。',8.9,14.5,GRAY)
    y=b.heading(y+13,'从基础掩码到多区域方案的路径计数','同图同路径配对，跨种子重复出现')
    counts=[]
    z=dat(b,'graph_seeds',experiment='repair',method='crackpath').set_index('seed')
    for s in (42,3407,2026):
        counts.append([s,*[f'{z.loc[s,k]:,.0f}' for k in 'p00 p01 p10 p11 n00 n01 n10 n11'.split()]])
    y=b.table(y,['种子','仍断','接通','新断','仍通','仍分离','新误连','消误连','仍误连'],counts,[49,60,52,45,63,62,58,57,59],height=21.2)
    y=b.para(y+17,'前四列为正路径，后四列为负样本。三个种子共恢复 {:,} 条、断开 {:,} 条正路径，新增 {:,} 条、消除 {:,} 条误连。各图符合要求的路径数不同，直接相除得到的比例和逐图宏平均会有差异。'.format(*[int(z[k].sum()) for k in ['p01','p10','n01','n10']]))
    y=b.panel(y+6,'推理规则的增益很小',f'主模型相较独立区域评分，平均效用相差 {raw(t.loc["crackpath"].utility-t.loc["independent"].utility,6)}。几何接续带来更高接通率，误连率也达到 {num(t.loc["geometry"].false_link)}%。选择规则时需要明确允许的误连成本。')
    assert y<789,y
    b.footer('数据   /   graph_seeds.csv     ·     图 03     ·     图 10     ·     docs/04')
def ablations(b):
    y=b.top('交互建模的收益能否单独复现','主结果   /   消融',
      '上表比较完整模型与各自训练的对照。下表在半预算下对状态、图与决策做完整的八格组合，分别估计三个主效应与四项交互。')
    t=main_table(b);w=dat(b,'paired_graph',experiment='repair',A='crackpath',metric='utility').set_index('B')
    settings={'crackpath':'完整模型','separate':'联合优化前','no_state':'去掉状态监督','no_I':'去掉交互损失','matched':'等参数自消息','no_graph':'仅节点与状态','plain':'仅节点'}
    rows=[]
    for key,label in settings.items():
        p=t.loc[key]
        cells=['基准',''] if key=='crackpath' else [num(w.loc[key].delta_A_minus_B,5,scale=1,sign=True),span(w.loc[key].delta_lo95,w.loc[key].delta_hi95,1,5)]
        rows.append([label,num(p.iou),num(p.connected),num(p.false_link),raw(p.utility),*cells])
    y=b.heading(y+10,'全预算下的逐项消融','差值为完整模型减去各对照')
    y=b.table(y,['训练设置','IoU','接通','误连','效用 U','ΔU','种子 95% CI'],rows,[97,52,52,52,63,66,123],focus=[0],height=20.3)
    y=b.para(y+17,'等参数对照仍有 260,972 个图网络参数，邻居消息改为自身消息。去掉交互损失时保留图网络和其他预测损失，仍允许间接梯度。每一项效用差的三种子区间都覆盖零。',9.2,15)
    y=b.heading(y+16,'半预算的完整因子设计','正值表示按对应编码计算的增加')
    g=avg(b,'factorial',by='effect',budget=50)
    eff={'S':'S   状态监督','G':'G   交互图','D':'D   学习式决策','SG':'S × G','SD':'S × D','GD':'G × D','SGD':'S × G × D'}
    rows=[]
    for key,name in eff.items():
        r=g.loc[key];rows.append([name,*[signed(r[k]) for k in ['iou','connected','new_break','false_link']],num(r.utility,6,scale=1,sign=True)])
    y=b.table(y,['效应','ΔIoU','Δ接通','Δ新断裂','Δ误连','ΔU'],rows,[116,70,75,80,75,89],height=19,breaks=[3,6])
    y=b.para(y+17,'正负一编码时，把符号相同的四格均值与相反的四格均值相减。D 关闭时同额随机分配。满预算全选，涉及 D 的效应均为零。效用用原始单位，其他效应用百分点。',9.2,15)
    y=b.panel(y+4,'结论限于当前的分割器和候选设置','方向明确的变化主要出现在基础分割到局部修复之间。现有结果不足以把净收益归因于状态、交互图或其联合建模。图模块提高了部分路径的接通率，但也会引入额外错误。')
    assert y<789,y
    b.footer('数据   /   paired_graph.csv     ·     factorial_seeds.csv     ·     budget_seeds.csv     ·     图 06')
def budgets(b):
    y=b.top('恢复一半图像时，选图能多带来多少收益','主结果   /   预算分配',
        '每个数据集独立分配配额并四舍五入。所有策略共用相同基础掩码和满预算修复方案，只改变进入恢复分支的图像集合。')
    pol={'random':'固定随机','global_entropy':'全局熵','local_entropy':'局部熵','low_confidence':'低置信度','direct_gain':'直接收益回归','budget':'CrackPath 决策'}
    u=avg(b,'budget',by=['method','budget'],experiment='policies')
    a=avg(b,'random_expectation',metric='utility',budget=50)
    rows=[];detail=[]
    for key,name in pol.items():
        rows.append([name,*[raw(u.loc[(key,m)].utility,6) for m in (0,25,50,75,100)]])
        r=u.loc[(key,50)]
        detail.append([name,*[num(r[k],3) for k in ['iou','connected','new_break','false_link']],raw(r.fp,1),num(a.loc[key].advantage,6,scale=1,sign=True)])
    y=b.heading(y+9,'五档预算下的平均效用 U','固定配额下，越大越好')
    y=b.table(y,['方法','0%','25%','50%','75%','100%'],rows,[115,77,77,77,77,77],focus=[5],height=21)
    y=b.heading(y+26,'半预算下的误差和收益','最右为相对随机分配理论期望的效用增量')
    y=b.table(y,['方法','IoU','接通','新断裂','误连','FP / 图','ΔU'],detail,[107,65,62,62,62,65,82],focus=[5],height=20.3)
    d=dat(b,'paired_budget',experiment='policies50',metric='utility',A='budget').set_index('B')
    y=b.para(y+18,f'固定随机是每个种子的一次确定性排列。随机期望对同一额度下的所有等概率分配取平均，半预算为 {raw(a.loc["budget"].random_expectation,6)}。两者应分别报告。各数据集独立取整，实际选中 2,253 张。',9.35,15.5)
    y=b.heading(y+14,'两种检验回答不同的问题')
    p=d.loc['random'];q=d.loc['direct_gain']
    y=b.para(y+4,f'与固定随机相比，主决策的配对效用差为 {num(p.delta_A_minus_B,6,scale=1,sign=True)}，三种子 95% 区间 {span(p.delta_lo95,p.delta_hi95,1,6)}。按场景组的符号秩检验 Holm p 为 {prob(p.p_holm)}。图像差在场景维度上有系统变化，种子间的差异仍然较大。')
    y=b.para(y+4,f'与直接收益回归相比，配对效用差为 {num(q.delta_A_minus_B,6,scale=1,sign=True)}，三种子 95% 区间 {span(q.delta_lo95,q.delta_hi95,1,6)}。在当前训练设置下，没有观察到主决策稳定超越直接回归。')
    gate=avg(b,'gate_audit',by='output')
    y=b.panel(y+5,'恢复前排序的可辨识性',f'以实际效用提高超过十万分之一为阳性，直接收益回归的 AUROC 为 {raw(gate.loc["direct_gain"].auroc,3)}，主决策为 {raw(gate.loc["budget"].auroc,3)}。只关心单一效用且成本接近固定时，直接收益回归是值得保留的对照。')
    assert y<789,y
    b.footer('数据   /   budget_seeds.csv     ·     random_expectation_seeds.csv     ·     paired_budget.csv     ·     gate_audit_seeds.csv')
def strata(b):
    y=b.top('基础预测已经连续时，额外修改更容易出错','主结果   /   形态分层',
        '在每个分层内使用同图、同种子的双三次分割作对照。图数是三个种子的均值，效用用原始数值，其余变化用百分点。每种分层单独统计。')
    g=avg(b,'graph',by=['level','method'],experiment='strata')
    chunks=[
         ('thin_le3','宽度 ≤ 3 px'),('medium_3_10','3 < 宽度 ≤ 10'),('wide_gt10','宽度 > 10 px'),
         ('short_le250','长度 ≤ 250 px'),('medium_250_650','250 < 长度 ≤ 650'),('long_gt650','长度 > 650 px'),
         ('zero','无缺口'),('1_2','1 至 2 个缺口'),('3_plus','至少 3 个缺口'),
         ('low_le03','边缘 ≤ 3%'),('mid_03_12','3% < 边缘 ≤ 12%'),('high_gt12','边缘 > 12%')]
    rows=[]
    for key,title in chunks:
        r=g.loc[(key,'crackpath')];v=r-g.loc[(key,'bicubic')]
        rows.append([title,f'{r.n_images:,.1f}' if key in ('zero','1_2') else f'{r.n_images:,.0f}',*[signed(v[k]) for k in ['iou','connected','new_break','false_link']],num(v.utility,5,scale=1,sign=True)])
    y=b.table(y+6,['分层','图数','ΔIoU','Δ接通','Δ新断裂','Δ误连','ΔU'],rows,[115,58,62,60,68,62,79],height=21.9,focus=[6,8],breaks=[3,6,9])
    y=b.para(y+17,'宽度、长度和缺口分层只包含有前景参考标注的 4,436 张图。背景按裂缝外的边缘比例描述。缺口由参考路线被基础掩码覆盖的情况确定，缺口分组随训练种子改变。',9.2,15,GRAY)
    y=b.heading(y+17,'三个可核查的失败条件')
    y=b.para(y+4,'没有参考缺口时，编辑可能损伤已有连接或把相邻分量相连。这一层的效用、接通与 IoU 同时下降。仅看外观无法直接获知参考缺口，在部署时不能用该分组充当选图条件。')
    y=b.para(y+5,'较宽裂缝的接通率上升较明显，虚假连接上升幅度也接近。短裂缝只有 192 张，少数端点已经足以改变每图比例。分层比较要考虑有效路径的数量。')
    y=b.para(y+5,'高背景边缘密度组包含测试集中多数图像。该组仍有接通收益，但误连增加高于低密度组。边缘密度只是纹理复杂度的代用指标，不能区分接缝、阴影、锈蚀和其他真实干扰。')
    y=b.panel(y+5,'分层适合诊断，无法单独证明原因','宽度、长度、拍摄倍率和数据来源有关联。同一图会同时出现在四种分层里，不能把不同分层的图数相加，也不能将分层差异解释成某一属性的因果效应。')
    assert y<789,y
    b.footer('数据   /   graph_seeds.csv 中 experiment=strata     ·     图 07     ·     分层规则见 code/analysis_plan.json')
def mechanism(b):
    y=b.top('穷举所有候选组合后，瓶颈仍在收益预测','机制复核   /   组合搜索',
         '对每个种子和每张测试图，固定主模型最多 14 个区域，把空集也计入，逐一执行所有可选子集。分别比较预测收益最高的方案和有标注才可确定的真实效用上界。')
    v=avg(b,'exhaustive');s=dat(b,'search_seeds')
    selected={'bicubic':'基础预测','independent':'单点收益为正','pair':'局部搜索，双点打分','crackpath':'局部搜索，多点打分','exact_pair':'穷举双点预测分数','exact_multi':'穷举多点预测分数','ideal_singles':'真值单点收益相加','ideal_edges':'真值单点与建边交互','ideal_library':'候选库内真值最优','ideal_full':'全部子集真值效用最优','ideal_iou':'全部子集真值 IoU 最优'}
    rows=[]
    for key,label in selected.items():
        r=v.loc[key]
        rows.append([label,*[num(r[k],3) for k in ['iou','connected','false_link']],raw(r.utility,6),num(r.utility-v.loc['bicubic'].utility,6,scale=1,sign=True)])
    y=b.table(y+5,['方案依据','IoU','接通','误连','效用 U','相对基础 ΔU'],rows,[153,58,62,62,80,86],height=19.7,focus=[3,5,9],breaks=[4,6])
    a=s.mean(numeric_only=True)
    y=b.para(y+16,f'正式集合的三个种子累计执行 {s.subsets.sum():,} 个子集。含 PaveCrack1300 时共 {int(dat(b,"search_seeds","PaveCrack1300").subsets.sum()+s.subsets.sum()):,} 个。后五行读取了标注，推理时不可用。穷举预测分数只改变搜索范围。',9.1,15,GRAY)
    y=b.heading(y+14,'扩大搜索范围可以取回多少效用')
    y=b.para(y+4,f'相对于局部搜索，穷举多点预测分数改变了 {num(a.exact_changed)}% 的方案。实际效用提高的图占 {num(a.exact_help_fraction)}%，降低的图占 {num(a.exact_harm_fraction)}%。全部图的平均实际变化只有 {num(a.mean_utility_effect_of_exact,8,scale=1,sign=True)}。')
    y=b.para(y+4,f'若每次都能识别效用最佳的真实方案，固定候选下的平均增益上限为 {raw(a.gain_ideal,6)}，目前取得 {raw(a.gain_actual,6)}。训练中的有限组合库相对全部子集损失 {raw(a.loss_from_library,6)}。')
    y=b.heading(y+15,'交互能否抵消单点选择误差')
    y=b.para(y+4,f'从独立决策切换到多区域方案后，平均实测的单点贡献变化为 {raw(a.true_linear,6)}，建边交互贡献变化为 {raw(a.true_pair,6)}，其他项为 {raw(a.true_other,6)}。其他项同时包含未建边交互和更高阶影响。')
    y=b.panel(y+4,'下一步先改什么','如果资源有限，优先提高单点收益的校准精度，检查未进入候选集的区域，并在多场景上约束误连。当前分数下，更深的组合搜索带来的平均改进接近零。')
    assert y<789,y
    b.footer('数据   /   exhaustive_seeds.csv     ·     search_seeds.csv     ·     图 12     ·     docs/09')
def diagnostics(b):
    y=b.top('局部收益、误连约束和端点修复','机制复核   /   预测误差',
        '收益回归按候选记录评估。同一张图可以有多个候选，不能把它们作为独立图像做显著性检验。下表的规则扩展与风险强度在主方案之外单独报告。')
    z=avg(b,'local_regression',by='head')
    labels={'node':'单区域收益','interaction':'双区域交互项','pair_additive':'双区域单点求和','pair_interactive':'双区域加入交互','multi_pred':'多区域集合头','score':'最终组合打分'}
    rows=[]
    for key,name in labels.items():
        r=z.loc[key]
        rows.append([name,f'{r.n:,.0f}',raw(r.mae,5),raw(r.rho,4),f'{r.nontrivial:,.0f}',num(r.nontrivial_sign_accuracy,2)])
    y=b.heading(y+11,'三种子平均预测误差','方向正确率只统计真实绝对值 > 0.00001 的记录')
    y=b.table(y,['预测量','每种子记录','平均绝对误差','秩相关','有效记录','方向正确率 %'],rows,[111,78,88,61,78,87],height=19.3,focus=[1,5])
    y=b.para(y+16,'双区域加上显式交互后，平均绝对误差略有降低，秩相关仅有很小变化。预测交互方向有一定信息，但候选排序、效用值偏差和高阶项均可能导致最终选择偏离最佳方案。',9.2,15)
    y=b.heading(y+13,'误连和接通的取舍','与六个正式测试集的主实验共用基础分割')
    items=[('risk_sweep','bicubic','双三次分割'),('risk_sweep','crackpath','主模型'),('risk_sweep','risk025','风险强度 0.25'),('risk_sweep','risk065','风险强度 0.65'),('risk_sweep','risk125','风险强度 1.25'),('context','tree_only','树模型单独选择'),('context','context','图与树模型加风险约束'),('gap_filter','geometry','几何接续'),('gap_filter','geometry_after','主模型后几何接续'),('gap_filter','guarded_after','主模型后保守过滤'),('gap_filter','link_graph','几何候选与图网络')]
    rows=[]
    for table,key,title in items:
        r=avg(b,table).loc[key]
        rows.append([title,*[num(r[m]) for m in ['iou','apls','connected','new_break','false_link']],raw(r.utility)])
    y=b.table(y,['方案','IoU','APLS','接通','新断裂','误连','效用 U'],rows,[143,55,54,60,62,60,71],height=18,focus=[1],breaks=[2,5,7])
    y=b.para(y+16,'随着风险约束加重，新增错误和可获得的接通收益同时减少。直接接续端点可提高接通率，也可能跨越真实断裂边界。需要人工复核的样例可从图 08 和图 10 进入。',9.1,15)
    d=avg(b,'dense_paths');v=d.loc['crackpath']-d.loc['bicubic']
    y=b.panel(y+6,'改变路径采样密度',f'将每图最多 18 个控制点增加到 48 个后，主模型接通率相对基础分割变化 {signed(v.connected)} 个百分点，虚假连接率变化 {signed(v.false_link)} 个百分点。收紧或扩大参考采样范围会改变绝对分数。')
    assert y<789,y
    b.footer('数据   /   local_regression、risk_sweep、context、gap_filter、dense_paths 的逐种子表     ·     图 16 和 18')
def live(b):
    y=b.top('严格按配额执行恢复器的在线复核','工程评估   /   条件推理',
        '用同一批 4,502 张图，分两种推理批量、五档配额和三个种子，从低分辨率输入重新执行。每次记录实际进入恢复器的图数和调用数，与离线缓存逐图对照。')
    a=avg(b,'online_agreement',by=['batch','budget'])
    w=dat(b,'online_wall',None)
    p=avg(b,'online',by=['experiment','budget','method'])
    assert len(w)==180 and w.tiles.sum()==135060
    assert w.observed_sr_images.eq(w.restored_tiles).all()
    assert w.observed_calls.eq((w.restored_tiles+w.batch-1)//w.batch).all()
    groups=w.groupby(['batch','budget','seed']).agg({'tiles':'sum','wall_ms':'sum','observed_sr_images':'sum','observed_calls':'sum'})
    groups['ms']=groups.wall_ms/groups.tiles
    groups['fps']=1000/groups.ms
    means=groups.groupby(['batch','budget']).mean()
    rows=[]
    for (bs,k),r in a.iterrows():
        v=means.loc[(bs,k)]
        assert r.restored==v.observed_sr_images and v.tiles==4502
        rows.append([bs,f'{k}%',f'{int(r.restored):,}',int(v.observed_calls),raw(r.changed_allocations,1),num(r.identical_mask,3),raw(1e6*r.mean_pixel_disagreement,3),raw(v.ms,2),raw(v.fps,2)])
    y=b.heading(y+9,'缓存和在线分配的一致性','每个条件均为三个种子的平均')
    y=b.table(y,['批量','预算','实恢复','调用','选图变动','掩码同 %','像素差 ppm','ms / 图','FPS'],rows,[42,45,53,40,60,68,75,65,55],height=19.9,focus=[2,7],breaks=[5])
    y=b.para(y+16,'选图变动以图像计。掩码同表示整张掩码逐像素完全相同的比例。像素差统计每百万个像素里有多少个改变。即使只有一个阈值附近的像素改变，整张掩码也会被计作不同。',9.1,15,GRAY)
    y=b.heading(y+13,'半预算下的绝对结果','在线与同一批量下复放的固定方案比较')
    items=[]
    for bs,kind in [(8,'cached'),(4,'online'),(8,'online')]:
        r=p.loc[(f'online_bs{bs}',50,kind)]
        items.append(['缓存重放' if kind=='cached' else f'在线，批量 {bs}',*[num(r[m],4) for m in ['iou','connected','new_break','false_link']],raw(r.utility,6)])
    y=b.table(y,['执行方式','IoU','接通','新断裂','误连','效用 U'],items,[116,77,74,75,75,86],height=21)
    y=b.para(y+17,'推理批量改变时，混合精度下的数值差可能影响二值阈值、区域排序和最终组合。半预算、批量 8 的选图与缓存一致。批量 4 平均有 12 张图改变选择，约占 0.27%。')
    y=b.panel(y+6,'耗时的适用范围','计时包含模型前向、预算排名、数据传输与局部组合搜索。图像读取和离线评分不计入。每个数据集作为独立队列排序，末尾批次单独计数。显卡与其他任务共享，正式部署需按目标设备和批量重新测量。')
    assert y<789,y
    b.footer('数据   /   online_wall.csv     ·     online_agreement_seeds.csv     ·     online_seeds.csv     ·     图 17')
def engineering(b):
    y=b.top('将裁块接回原图后，接通与误连同步增加','工程评估   /   真实尺寸',
        'CRACK500 使用 200 张有标注原图，共 176 个场景组。先对整图降采样四倍，在 128 像素窗口上以 112 像素步长推理，再重叠拼接至原始尺寸评分。')
    t=avg(b,'whole',scope='CRACK500_full')
    y=b.heading(y+10,'整图级精度','每张照片等权，百分数')
    keys={'bicubic':'基础分割','crackpath50':'半预算','crackpath100':'满预算'}
    rows=[[label,*[num(t.loc[k,c],3) for c in ['iou','dice','cldice','apls','connected','new_break','false_link']]] for k,label in keys.items()]
    y=b.table(y,['方法','IoU','Dice','clDice','APLS','接通','新断裂','误连'],rows,[87,59,59,59,59,59,61,61],height=22,focus=[1])
    u=avg(b,'whole_components',by='budget',scope=None)
    y=b.heading(y+26,'端到端时间和分项开销','均值，毫秒 / 整图')
    rows=[]
    for key,label in [(50,'半预算'),(100,'满预算')]:
        r=u.loc[key]
        rows.append([label,f'{r.restored:,.0f}',*[raw(r[f],1) for f in ['base_ms','decision_ms','sr_and_segment_ms','graph_ms','whole_ms','p90_ms']],raw(r.fps,3)])
    y=b.table(y,['配额','恢复窗','基础','选窗','恢复再分割','图修复','整体','P90','FPS'],rows,[57,56,51,50,73,50,60,59,50],height=21.5,focus=[0])
    y=b.para(y+16,f'每个种子共处理 {int(u.loc[50].tiles):,} 个窗口。整体还包含预处理、分块拼接及最终阈值开销。半预算平均减少 {num(1-u.loc[50].whole_ms/u.loc[100].whole_ms,1)}% 的耗时。全选时跳过排名，半预算仍需对所有输入做基础分割和选窗。',9.1,15.2)
    y=b.para(y+5,'与基础分割相比，两档预算都提高了整图接通率，IoU 和 APLS 都略有下降。整幅图中多处相隔较远的裂缝可能经局部错误接续而串联，局部收益不能保证完整路线正确。',9.1,15.2)
    y=b.heading(y+12,'东海大桥三张 8,192 × 6,144 实拍图片','无标注，半预算')
    f=avg(b,'field_detailed',by='case',scope=None)
    table=[]
    for key,r in f.iterrows():
        table.append([f'照片 {key}',f'{r.tiles:,.0f}',f'{r.restored:,.0f}',num(r.foreground_post,4),raw(1e6*r.changed_pixel_fraction,2),raw(r.wall_seconds,2),raw(r.throughput_mpix_s,3)])
    y=b.table(y,['整图','窗口','恢复','前景 %','改变 ppm','秒 / 图','百万像素 / 秒'],table,[80,59,59,73,78,71,86],height=21)
    e=dat(b,'field_stability',None,method='crackpath50')
    y=b.para(y+17,f'三次种子两两比较，平均有 {num(e.selection_disagreement.mean())}% 的窗口在选择上不一致。预测前景集合的平均交并比为 {num(e.predicted_set_agreement.mean())}%。背景像素占绝大多数，仅凭全部像素的一致率容易高估稳定性。')
    y=b.panel(y+5,'这组照片可检验部署流程','拍摄图没有人工掩码。保留原网格预测、窗口分配、换种子后的差异和运行时间。任何预测区域都需要人工或其他现场证据复核。')
    assert y<789,y
    b.footer('数据   /   whole_seeds.csv     ·     whole_components_seeds.csv     ·     field_detailed_seeds.csv     ·     图 09 和 11')
def uav(b):
    y=b.top('航拍倍率和人工降采样应分开解读','实拍评估   /   UAV-CrackX',
      '使用官方公开的 1,200 张带标注图。4 倍、8 倍、16 倍拍摄倍率各 400 张。公开目录标为 train，本项目只用于外部测试。两套观察条件分别评分。')
    t=avg(b,'uav_zoom',by=['experiment','method'],scope='UAV-CrackX')
    for mode,key,desc in [('sensor_grid','crackpath100','以相机原始图块为观测，在原生网格评分'),('synthetic_x4','crackpath','统一 512 网格后人工降采样四倍，恢复至 512 评分')]:
        section=[]
        for z in ('4','8','16','all'):
            name=mode+'_zoom'+z
            a=t.loc[(name,'bicubic')];p=t.loc[(name,key)]
            section.append(['合计' if z=='all' else z+' 倍',*[num(r[f],3) for f in ['iou','connected','false_link'] for r in [a,p]],num(p.new_break,3)])
        y=b.heading(y+(11 if mode=='sensor_grid' else 27),desc,'单位为百分数')
        y=b.table(y,['拍摄倍率','基础 IoU','最终 IoU','基础接通','最终接通','基础误连','最终误连','新增断裂'],section,[71,64,64,61,61,61,61,61],focus=[3],height=22)
    y=b.para(y+17,'基础指双三次上采样后的分割，最终指相同输入下的满预算 CrackPath。原生评估直接处理相机提供的窗口，预测投影回原始标注坐标。第二张表来自正式六域的 ×4 实验。两次评估使用同一批图，不能简单相加。')
    y=b.heading(y+13,'拍摄倍率改变了目标在图像中的宽度')
    y=b.para(y+4,'在原生观测下，16 倍图块的基础 IoU 最高。该组满预算处理后的 IoU 均值略低于基础分割。倍率较低时，主模型可带来较多重叠改善。样本来源和视野也随倍率变化，无法把全部差异归于倍率本身。')
    y=b.para(y+4,'原生输入不经过人工模糊和缩小。域迁移仍包含成像条件、标注习惯、位置和视野差异。合成实验可以控制退化操作，原生实验更接近评估现场影像。两种证据都不能单独代表新桥梁上的精度。')
    y=b.panel(y+6,'300 张公开验证图的处理','这部分没有公开真值。仅保留本地预测和观察范围统计，没有提交到外部评测平台，也没有纳入任何准确率分母。')
    assert y<789,y
    b.footer('数据   /   uav_zoom_seeds.csv     ·     uav_prediction_extent_seeds.csv     ·     results/uav_native     ·     图 15')
BACKBONES={'unet':'U-Net','unetpp':'U-Net++','fpn':'FPN','deeplab':'DeepLabV3+'}
SEGMENTERS={'segformer':'SegFormer-B0',**BACKBONES,'cldice':'SegFormer + clDice','scnp':'SegFormer + SCNP','facs':'FACS-Net','geo':'CrackGeoFM','finetune':'恢复域微调','crackpath':'CrackPath','upper_hr':'高分辨率参考'}
def segmentation(b):
    y=b.top('用相同样本训练和评价分割模型','比较实验   /   分割与拓扑损失',
      '九种分割或损失设定各训练 16 轮。另有 16 轮高分辨率参考和 6 轮恢复输入微调。所有种子各自初始化和选取最佳轮次。高分辨率参考享有更高信息量。')
    g=avg(b,'segmentation',by=['scope','method'],scope=None)
    assert len(g)==110
    test={s:main_table(b,s).loc['crackpath'] for s in ['ID','OOD','ALL']}
    def cell(m,s='ALL'):return g.loc[(s,m)] if m!='crackpath' else test[s]
    rows=[]
    for k,title in SEGMENTERS.items():
        r=cell(k)
        rows.append([title,*[num(cell(k,s).iou) for s in ('ID','OOD','ALL')],*[num(r[f]) for f in ('dice','cldice','connected','false_link')]])
    y=b.heading(y+9,'默认工作点的三种子均值','前三列为 IoU，其余为六个测试集合计，单位为百分数')
    y=b.table(y,['方法','域内','外部','合计','Dice','clDice','接通','误连'],rows,[126,54,54,54,54,55,54,54],height=20.3,focus=[0,10],breaks=[5,7,9,11])
    pool=list(SEGMENTERS)[:9]
    wins=[max(pool,key=lambda m:cell(m,s).iou) for s in ['ID','OOD','ALL']]
    y=b.para(y+17,f'前九个单次分割对照中，域内 IoU 均值最高的是 {SEGMENTERS[wins[0]]}，外部最高的是 {SEGMENTERS[wins[1]]}。按正式测试图合并后，{SEGMENTERS[wins[2]]} 的 IoU 为 {num(cell(wins[2]).iou)}%。排名按照事后均值描述，需结合训练波动判断。',9.3,15.5)
    y=b.heading(y+14,'训练和预训练权重的适用范围')
    y=b.para(y+4,'四种常规编码器与解码器组合共用 ImageNet 预训练 ResNet-34。clDice 和 SCNP 的推理骨干为 SegFormer-B0，训练中分别加入软骨架损失和同类邻居惩罚。主模型以共享分割器执行两次前向。')
    y=b.para(y+4,'FACS-Net 采用作者的独立训练流程，使用 ImageNet 预训练 ResNet-50，先预训练 5 轮边缘网络。历史 CV12 存档访问返回 HTTP 403。CrackGeoFM 使用冻结的 DINOv2-L/14，训练增强与适配模块和任务头。作者代码版本未提供裂缝任务检查点链接。')
    y=b.panel(y+6,'比较时应保留的条件','所有方法都在统一的数据与输入设置下运行。训练损失、预训练来源、可更新参数和计算成本各不相同。高分辨率参考与其他组不可直接解释为纯架构效应，恢复域微调还包含额外训练。')
    assert y<789,y
    b.footer('数据   /   segmentation_seeds.csv     ·     paired_segmentation.csv     ·     图 02     ·     docs/04 和 10')
def transfer(b):
    y=b.top('更换成像条件、骨干和恢复器后的变化','比较实验   /   迁移',
      '主设置为 ×4、SegFormer-B0 和 Real-ESRGAN。其余每行各改变一个因素，复用原有的图网络和搜索规则。每行都对照相同观测及分割器的双三次分支。')
    items=[('repair','主设置 ×4')]
    for q in (1,2,8):items.append((f'transfer_segformer_x{q}_plain_real',f'分辨率 ×{q}'))
    for key,label in [('blur','高斯模糊'),('noise','噪声'),('jpeg','JPEG 压缩'),('dark','低照度'),('motion','运动模糊'),('compound','复合退化')]:
        items.append(('transfer_segformer_x4_'+key+'_real',label))
    items.append(('transfer_segformer_x4_plain_swin','恢复器 SwinIR-S'))
    for method,label in BACKBONES.items():items.append(('transfer_'+method+'_x4_plain_real',label))
    rows=[]
    for k,name in items:
        d=avg(b,'graph',experiment=k);a=d.loc['bicubic'];r=d.loc['crackpath'];v=r-a
        rows.append([name,num(a.iou),num(r.iou),*[signed(v[m]) for m in ['iou','connected','new_break','false_link']],num(v.utility,5,scale=1,sign=True)])
    y=b.table(y+7,['变动条件','基础 IoU','最终 IoU','ΔIoU','Δ接通','Δ新断裂','Δ误连','ΔU'],rows,[101,56,58,54,54,59,54,69],height=20.3,focus=[0,10],breaks=[1,4,10,11])
    y=b.para(y+17,'IoU 为百分数，效用 U 为原始数值，其余变化用百分点。×1 保留 512 网格输入，执行四倍恢复后回到原尺度。×2 和 ×8 分别从 256 和 64 网格生成观测。低照度等六项在 ×4 下单独合成。',9.1,15,GRAY)
    y=b.heading(y+13,'相对改善与绝对可用性')
    y=b.para(y+4,'噪声条件下 IoU 相对提高超过一个百分点，绝对值仍不到 12%。复合退化下新增断裂率高于主设置，接通增幅较小。分辨率、噪声类型和原始拍摄环境需要分开验证。')
    y=b.para(y+4,'改用 SwinIR-S 时，主模型的平均 IoU 仍高于相应基础分割，接通和误连增量均较 Real-ESRGAN 小。该对照保持图模型参数不变，可以检验换恢复器后迁移的效果。')
    y=b.panel(y+4,'跨骨干的范围','四项跨骨干均替换分割器，并使用各自的源验证阈值。它们采用相同的 ResNet-34 编码器和不同的解码器。每种输入和骨干都有单独的基础参照，各行之间的差异还包含基础性能变化。')
    subset='transfer_unet_x4_plain_real'
    e=avg(b,'transfer_support',by='scope',scope=None,experiment=subset)
    m=e.loc['S2DS'];u=e.loc['ALL']
    assert m.n_positive==27 and m.n_empty==66 and m.cleared==0
    new=int(round(3*m.newly_flagged))
    y=b.heading(y+23,'同一 U-Net 在 S2DS 上的反例','另见交互审阅页的迁移条件与手册第 5 章')
    y=b.para(y+3,f'S2DS 的逐图 IoU 变化为 {signed(m.delta_iou)} 个百分点。有裂缝的 27 张图只贡献 {signed(m.positive_part)} 个百分点。另 66 张的标注为空，三种子共新增 {new} 次从零到非零的误报，贡献 {signed(m.blank_part)} 个百分点。合并像素后变化为 {signed(m.delta_micro_iou)} 个百分点。',9.15,15.2)
    y=b.para(y+2,f'六库合计的空白图占比为 {num(u.n_empty/u.n_images)}%。若将其重加权为 5%，均值差变为 {signed(u.delta_at_5pct)} 个百分点。该推演固定了两类图像的原有均值。',9.15,15.2)
    assert y<789,y
    b.footer('数据   /   graph_seeds.csv     ·     paired_graph.csv     ·     transfer_support_seeds.csv     ·     图 05')
def support(b):
    y=b.top('候选列表外也有可恢复的有效像素','追加实验   /   增补区域',
      '并集在外部域表现较强，引出一项诊断。保留清理与训练设置不变，区分图网络候选列表内外的新增区域，再在源验证和 CFD 上选择一条简单的纳入规则。')
    d=avg(b,'support',experiment='outputs')
    names={'bicubic':'双三次分割','only_listed':'只加入候选内的新增区','only_unlisted':'只加入候选外的新增区','crackpath':'原主模型','add_unlisted':'主模型加候选外新增区','expanded_no_graph':'基础分割加增补规则','expanded':'主模型加增补规则','union':'掩码并集'}
    rows=[]
    for k,name in names.items():
        r=d.loc[k]
        rows.append([name,*[num(r[m],3) for m in ['iou','connected','false_link']],raw(r.fp,1),raw(r.fn,1),raw(r.utility)])
    y=b.table(y+7,['满预算方案','IoU','接通','误连','FP / 图','FN / 图','效用 U'],rows,[135,62,62,60,60,60,65],focus=[3,6],height=21.3,breaks=[3,5,7])
    z=avg(b,'support_pixels',by='subset')
    y=b.para(y+17,f'以分支新增的像素为单位，候选内有 {num(z.loc["listed"].extra_precision)}% 属于真实裂缝，候选外有 {num(z.loc["unlisted"].extra_precision)}%。应用增补规则后，相对主模型新增的像素有 {num(z.loc["expanded_delta"].extra_precision)}% 属于真实裂缝。')
    y=b.heading(y+12,'增补规则如何选定')
    y=b.para(y+4,'在 73 个方案中按源验证与 CFD 的效用和 IoU 综合得分选择，并约束误连增量。最终条件为基础掩码面积至少 32 像素，面积除以骨架像素数不超过 8。满足时加入恢复分支的所有新增区域。未满足时维持原决策。')
    y=b.para(y+4,'开发网格使用多点权重 0.50 的开发记录，正式复算统一采用主模型最终的 0.30。规则的选择过程、复算和两组额外测试均可分别核查。')
    y=b.heading(y+11,'半预算下的选图效果','固定同一输出，表内为效用 U')
    v=avg(b,'support',by=['experiment','method'],budget=50)
    rec=[[label,*[raw(v.loc[(m,k)].utility,6) for k in ['random','budget','direct_gain','regressed','adjusted']]] for m,label in [('crackpath','原主模型'),('expanded','主模型加增补')]]
    y=b.table(y,['输出','随机','原决策','直接回归','树回归','树修正'],rec,[107,79,79,79,79,79],height=20.6,focus=[1])
    z=d.loc['expanded'];a=d.loc['union'];c=d.loc['expanded_no_graph']
    y=b.panel(y+13,'独立对照限制了可作出的结论',f'相比并集，增补模型的每图 FP 减少 {num(1-z.fp/a.fp,1)}%，IoU 相差 {signed(z.iou-a.iou)} 个百分点。只在基础分割上应用相同规则时，IoU 达到 {num(c.iou)}%。增益不能全部归因于图网络。')
    assert y<789,y
    b.footer('数据   /   support_seeds.csv     ·     support_pixels_seeds.csv     ·     图 20     ·     docs/12')
def adaptation(b):
    y=b.top('专用分割分支有收益，风险损失效果有限','追加实验   /   恢复域适配',
        '原主模型在两个分支使用相同的 SegFormer-B0。追加实验将第二分支替换为在恢复图上微调六轮的分割器，再用相同的步骤训练图模型，并交叉比较两种损失。')
    t=avg(b,'branch',budget=100);h=avg(b,'branch',budget=50)
    names={'crackpath':'封存主模型','finetune':'恢复域微调直出','transfer_only':'只替换恢复分支','shared_standard':'共享，标准损失','shared_guard':'共享，风险损失','specialized_standard':'专用，标准损失','specialized_guard':'专用，风险损失'}
    rows=[]
    for k,label in names.items():
        r=t.loc[k]
        rows.append([label,*[num(r[m],3) for m in ['iou','connected','new_break','false_link']],raw(r.utility,6),raw(h.loc[k].utility,6) if k in h.index else 'NA'])
    y=b.heading(y+10,'专用恢复域分割器的效果','前五个指标为全预算，最后一列为半预算')
    y=b.table(y,['方法','IoU','接通','新断裂','误连','满预算 U','半预算 U'],rows,[108,61,61,60,57,78,79],height=20.8,focus=[0,5],breaks=[3,5])
    y=b.para(y+17,'四组联合优化对照使用第六轮末权重。标准损失与风险损失的比较从相同初值出发，保持批次顺序和随机数状态一致。原主模型在源验证集选轮次。只替换恢复分支时不重训图模型。直接输出对照只在全预算评估。',9.15,15)
    y=b.heading(y+13,'分支与损失的主效应及交互','效用差用原始值，其余差用百分点')
    p=avg(b,'branch_effects',by=['budget','effect'])
    rows=[]
    for q in (50,100):
        for k,label in [('specialized','专用分支'),('guard','风险损失'),('interaction','两者交互')]:
            r=p.loc[(q,k)]
            rows.append([f'{q}%',label,*[signed(r[c]) for c in ['iou','connected','new_break','false_link']],num(r.utility,6,scale=1,sign=True)])
    y=b.table(y,['配额','效应','ΔIoU','Δ接通','Δ新断裂','Δ误连','ΔU'],rows,[57,86,70,70,71,68,82],align='llrrrrr',height=19.6,focus=[0,3],breaks=[3])
    y=b.para(y+17,'专用分支效应是在两种损失下分别作差后取平均。风险损失效应同理。交互项是专用分支中的损失增量减去共享分支中的损失增量。新增风险项惩罚候选操作增加的误连、失去的接通和减少的 IoU。',9.2,15.1)
    v=dat(b,'paired_branch_effects',experiment='branch_2x2_100',A='specialized_high',metric='utility').iloc[0]
    y=b.panel(y+6,'专用分支的代价',f'全预算下，专用分支平均效用提高 {raw(v.delta_A_minus_B,6)}，三种子 95% 区间 {span(v.delta_lo95,v.delta_hi95,1,6)}。该选择需要额外保存一套分割器权重，误连也增加。风险损失对效用的平均作用接近零。')
    assert y<789,y
    b.footer('数据   /   branch_seeds.csv     ·     branch_effects_seeds.csv     ·     paired_branch_effects.csv     ·     图 14')
def observed(b):
    y=b.top('局部观测和像素计数能否改进操作估值','追加实验   /   等容量对照',
        '以相同的 300,527 个参数、初始化、批次顺序和 18 轮训练，检查两个因素。对照模型具有相同的额外预测目标，区别在于输入观测和评分时对预测值的使用。')
    n={'crackpath':'原主模型','plain_score':'两项都关闭','local_score':'只加入局部观测','plain_counts':'只加入计数修正','local_counts':'两项都启用','local_single':'双开，单区域决策','local_pair':'双开，双区域决策','local_then_geometry':'双开，追加几何接续'}
    z=avg(b,'observed',budget=100);h=avg(b,'observed',budget=50)
    rows=[]
    for k,label in n.items():
        r=z.loc[k]
        rows.append([label,*[num(r[m],3) for m in ['iou','connected','new_break','false_link']],raw(r.utility,6),raw(h.loc[k].utility,6)])
    y=b.table(y+7,['方法','IoU','接通','新断裂','误连','满预算 U','半预算 U'],rows,[114,59,60,59,60,76,76],height=20.6,focus=[0,4],breaks=[1,5])
    y=b.para(y+17,'局部观测由 24 × 24 的区域图像与编辑前后稳定分量的连通变化构成。计数修正用每个候选覆盖的真实前景比例预测值，重建操作后预计重叠变化。所有方法复用原主模型的预算排序。',9.15,15.3)
    x=avg(b,'observed_effects',by='effect',budget=100)
    y=b.heading(y+13,'满预算效应','配对变化，单列平均主效应与差中之差')
    rows=[]
    for k,label in [('local','局部观测'),('counts','计数修正'),('interaction','交互')]:
        r=x.loc[k]
        rows.append([label,*[signed(r[m]) for m in ['iou','connected','new_break','false_link']],num(r.utility,6,scale=1,sign=True)])
    y=b.table(y,['效应','ΔIoU','Δ接通','Δ新断裂','Δ误连','ΔU'],rows,[111,75,75,80,75,88],height=20.7)
    ref=dat(b,'paired_observed',experiment='observed_q100',A='local_counts',B='crackpath',metric='utility').iloc[0]
    y=b.para(y+17,f'两项都启用后，相对于原主模型的效用差为 {num(ref.delta_A_minus_B,6,scale=1,sign=True)}，三种子 95% 区间 {span(ref.delta_lo95,ref.delta_hi95,1,6)}。与原主模型相比，本组同时改变了模型容量、训练目标和轮次，单项归因应看组内四个单元。')
    y=b.panel(y+6,'计算校验和预测误差分开检查','对 35,369 个候选子集独立重建像素连通分量并复算 12 个字段。将真实前景比例代入公式时，像素计数与实测结果一致。部署仍要估计这些比例，误差见图 19。')
    assert y<789,y
    b.footer('数据   /   observed_seeds.csv     ·     observed_effects_seeds.csv     ·     observed_heads_seeds.csv     ·     docs/11')
def tolerance(b):
    t=avg(b,'tolerance',by=['setting','method'])
    def row(key,m='crackpath'):return t.loc[(key,m)]
    base=row('default')
    z=dat(b,'tolerance_seeds',method='crackpath',setting='default')
    counts=z[['n01','n10','new_false_same_pixel','new_false_close','new_false_far']].sum()
    assert counts.n01==counts.new_false_close+counts.new_false_far
    y=b.top('如何界定一次接通与误连','度量敏感性   /   追加分析',
        f'六域合计 {base.positive:,.0f} 条正路径、{base.negative:,.0f} 对负锚点。在相同掩码上改变判定条件，观察主模型相对双三次上采样分割的差值是否稳定。')
    y=b.heading(y+12,'改变匹配与覆盖条件','差值为百分点，计数为每个种子共同的参考路径数')
    terms=[('default','原定义'),('at_anchor','精确匹配'),('snap2','匹配半径 2 px'),('snap6','匹配半径 6 px'),('thin0','覆盖不膨胀'),('cover100','全路径覆盖'),
       ('four_neighbors','预测四邻域'),('two_pixels','两端匹配像素不同'),('margin8','负对间距 >8 px'),('margin24','负对间距 >24 px'),('strict','组合收紧')]
    rows=[]
    for k,l in terms:
        p=row(k);d=p-row(k,'bicubic')
        rows.append([l,num(p.connected),signed(d.connected),signed(d.new_break),str(f'{p.negative:,.0f}'),num(p.false_link),signed(d.false_link)])
    y=b.table(y,['条件','接通 %','接通差','新增断裂差','负对数','误连 %','误连差'],rows,[115,62,59,73,60,63,58],height=19.6,focus=(0,10),breaks=(4,8))
    y=b.para(y+17,'组合收紧使用 2 px 端点匹配、1 px 覆盖膨胀、90% 最小覆盖率、两个不同的匹配像素，并要求负对间距超过 8 px。间距越大，有适用负对的图像和每图分母也会变化。',9.1,15.5)
    y=b.heading(y+13,'新增误连发生在哪里','合计图像与训练种子，不能按独立观测解释')
    rows=[]
    for m,lab in [('crackpath','CrackPath'),('union','并集'),('geometry','几何接续')]:
        ss=dat(b,'tolerance_seeds',method=m,setting='default')
        grouped=ss[['n01','n10','new_false_same_pixel','new_false_close','new_false_far']].sum()
        rows.append([lab,str(grouped.n01),str(grouped.new_false_same_pixel),str(grouped.new_false_close-grouped.new_false_same_pixel),str(grouped.new_false_far),str(grouped.n10)])
    y=b.table(y,['方法','新增总数','同一像素','不同点且 ≤8 px','间距 >8 px','消除误连'],rows,[98,70,74,99,80,76],height=20,focus=(0,))
    y=b.panel(y+16,'相近锚点只能解释部分变化',
        f'在原口径下，两个匹配位置完全重合的事件占主模型新增误连的 {num(counts.new_false_same_pixel/counts.n01)}%。间距超过 8 px 的事件占 {num(counts.new_false_far/counts.n01)}%。在严格组合下，接通与误连同时增加，区域修复的取舍仍然存在。')
    z=dat(b,'paired_tolerance',A='crackpath',B='bicubic',experiment='strict').set_index('metric')
    y=b.heading(y+22,'严格组合条件下的配对差','主模型减基础分割，95% 区间取三种子差值')
    rows=[]
    for metric,name in [('connected','接通率'),('false_link','误连率')]:
        r=z.loc[metric]
        rows.append([name,f'{r.n_complete_images:,.0f}',f'{r.n_original_groups:,.0f}',signed(r.delta_A_minus_B),
                     span(r.delta_lo95,r.delta_hi95),prob(r.p_paired_seed_t),prob(r.p_holm_all_settings)])
    y=b.table(y,['指标','图数','场景组','差值','区间（百分点）','种子 p','组校正 p'],rows,[73,49,54,54,122,62,78],height=20)
    y=b.para(y+16,'场景组检验对六域合并下的全部有效条件、对照与端点作 Holm 校正。条件并非独立重复实验。',8.65,14.3,GRAY)
    assert y<789,y
    b.footer('数据   /   tolerance_seeds    ·    paired_tolerance    ·    图 24    ·    docs/15')
def guard(b):
    t=avg(b,'guard_test',budget=100)
    z=dat(b,'guard_test_relative_seeds').groupby('method')
    rows=[
        ('bicubic','双三次分割'),('crackpath','CrackPath'),('expanded','自由增补'),('guard_drop','排除整块'),
        ('guard_forest','保护分量'),('guard_expand','保护锚点'),('fixed_expand','固定范围'),
        ('expanded_no_graph','基础 + 自由增补'),('guard_base','基础 + 保护锚点'),('fixed_base','基础 + 固定范围')]
    y=b.top('保护既有锚点可以避免哪些错误','规则干预   /   追加分析',
      '即使没有合并两个分量，新增像素也可能让原来的锚点改为匹配另一条裂缝。我们对额外增补施加局部约束，要求每个已匹配位置的最近分量保持身份。')
    y=b.heading(y+12,'满预算、六域合并的最终输出','全部比例用 % 表示，U 为原始值')
    data=[]
    for key,name in rows:
        v=t.loc[key]
        data.append([name,*[num(v[metric],3 if metric=='new_break' else 2) for metric in ['iou','cldice','apls','connected','new_break','false_link']],raw(v.utility,4)])
    y=b.table(y,['输出','IoU','clDice','APLS','接通率','新增断裂','误连率','U'],data,
        [117,46,53,46,54,61,56,58],height=20.4,focus=(1,5,8),breaks=(2,7))
    y=b.para(y+17,'前两行为原始输出。中间五项从图模型结果出发，末三项从基础分割出发。表中的新增断裂率统一相对基础分割计算。保护锚点只能控制增补步骤自身引入的错误。',9.15,15.5)
    y=b.heading(y+12,'只检查增补步骤','三种子事件总数，计时只含额外算子')
    seq=[];totals={}
    for key,name in rows[2:7]:
        g=z.get_group(key);r=g[['p01','p10','n01','n10']].sum()
        totals[key]=r
        seq.append([name,num(g.acceptance.mean()),*[f'{int(r[j]):,}' for j in ['p01','p10','n01','n10']],num(g.added_precision.mean()),raw(g.ms.mean(),3) if key!='expanded' else '—'])
    y=b.table(y,['策略','采纳 %','接通','断裂','误连','消除误连','新增像素精确率 %','毫秒'],seq,
         [86,54,49,42,43,61,102,51],focus=(3,),height=21.5)
    a=totals['expanded'];c=totals['guard_expand']
    y=b.panel(y+15,'新增断裂归零，新增误连仍然存在',
        f'对比自由增补，保护锚点后，新增断裂从 {a.p10} 次降到 {c.p10} 次，新增误连从 {a.n01} 次降到 {c.n01} 次。接通事件也减少了 {a.p01-c.p01} 次。失去的一部分接通机会来自禁止连接原先分开的预测分量。')
    y=b.heading(y+22,'适用范围')
    y=b.para(y+3,'固定范围进一步保持每个位置原有的可匹配性，理论上不会让负对发生状态转移。约束适用于单窗 512 网格，使用相同的阈值、4 px 匹配半径和八邻域。叠窗融合、缩放或改阈值后，需在所得网格上另行复核。')
    assert y<789,y
    b.footer('数据   /   guard_test_seeds    ·    guard_test_relative_seeds    ·    图 25    ·    docs/16')
def confirmation(b):
    aa=dat(b,'confirm_contrasts',scope=None)
    domains=[('Masonry','英国砌体'),('YTU-CrackIS','YTU')]
    y=b.top('新增拍摄来源上的绝对精度依然很低','追加实拍复核   /   标准 512 网格',
       '独立锁定增补与多尺度方案后，对英国住宅的 100 张砌体照片和土耳其遗迹的 469 个验证图块评分。原图先变为 512 × 512，再合成 128 × 128 观测。两组结果分别报告。')
    y=b.heading(y+11,'模型与增补规则','按图平均，比例为 %，FP 为每图误报像素数')
    rows=[]
    for ds,label in domains:
        z=avg(b,'confirm',scope=ds,experiment='outputs')
        for name,lab in [('bicubic','基础分割'),('real','恢复直出'),('crackpath','CrackPath'),('expanded','筛选增补'),('expanded_no_graph','仅增补规则'),('union','并集')]:
            v=z.loc[name]
            rows.append([label,lab,*[num(v[m],3) for m in ['iou','dice','connected','false_link']],raw(v.fp,1),raw(v.utility,5)])
    y=b.table(y,['来源','方法','IoU','Dice','接通率','误连率','FP','U'],rows,[68,93,53,55,57,57,52,65],height=18.9,focus=(2,8),breaks=(6,),align='llrrrrrr')
    y=b.para(y+17,'两组中，基础输出和主模型的 IoU 都很低。并集提高召回，也增加误报。英国砌体图像中，原始分辨率与标准化尺寸差距大，缩小后多数路径无法接通。YTU 中最大的合并场景占 243 个图块，超过该组的一半。',9.25,15.5)
    y=b.heading(y+12,'换一种场景权重再计算','IoU 配对差，单位为百分点')
    rows=[]
    for ds,label in domains:
        for a,v in [('crackpath','主模型'),('expanded','增补后'),('union','并集')]:
            q=aa[(aa.scope==ds)&(aa.A==a)&(aa.B=='bicubic')&(aa.metric=='iou')].set_index('weight')
            if not len(q):continue
            x=q.loc['equal_images'];g=q.loc['equal_scenes']
            rows.append([label,v,signed(x.estimate),span(x.lo95,x.hi95,d=4),signed(g.estimate),signed(x.omit_largest)])
    y=b.table(y,['来源','对基础分割','逐图差','场景抽样 95% 区间','场景等权','去最大场景'],rows,[72,78,68,132,72,82],height=20,align='llrrrr',breaks=(len(rows)//2,))
    y=b.para(y+17,'每图先在三个种子内配对，再按 53 或 16 个场景组做 10,000 次有放回重抽样。场景等权列先在组内取均值。去除最大组后，对其余图像等权。置信区间只反映场景抽样的不确定性。',9.25,15.5)
    y=b.panel(y+6,'解读下限效应','英国数据中，三个种子都有可用基础接通路径的图仅一张。新增断裂率接近零在这里不能说明模型保持了广泛的裂缝连通性。结果也不支持用航拍或道路域的精度推断住宅砌体上的性能。')
    assert y<789,y
    b.footer('数据   /   confirm_seeds     ·     confirm_contrasts     ·     confirm_by_scene     ·     图 21     ·     docs/12')
def components(b):
    y=b.top('交互收益中有多少来自路径变化','机制复核   /   全部子集的效用分解',
         '对每张图等概率开关各个候选操作。将每一阶的正交系数平方在图内求和，再将所有图的分量与总方差分别相加后取比。表中给出三个种子的比例均值。')
    v=avg(b,'interaction_projection',by='scope',scope=None)
    q=v.loc['ALL']
    a=avg(b,'utility_parts',by=['scope','subset'],scope=None)
    scopes=['DeepCrack','CRACK500','S2DS','SZCrack','SegCODEBRIM','UAV-CrackX','ALL']
    rows=[]
    y=b.heading(y+10,'真实效用在不同阶次的分布','单位 %，前三个比例之和为 100%')
    for key in scopes:
        r=v.loc[key]
        rows.append([key if key!='ALL' else '六库合计',f'{r.images:,.0f}',*[num(r[t],3) for t in ['single_share','pairs_share','higher_share','edge_density','graph_pair_coverage']]])
    y=b.table(y,['来源','图数','一阶','二阶','三阶以上','建边比例','二阶覆盖率'],rows,[104,52,62,55,69,73,81],height=19.8,focus=[6])
    y=b.para(y+18,f'主图网络只对 {num(q.edge_density)}% 的区域对建边。这些边覆盖二阶方差的 {num(q.graph_pair_coverage)}%。若能精确恢复一阶与建边二阶的全部投影，仍有 {num(q.graph_projection_residual,3)}% 的方差不能表示。这里描述所有子集的均方变化，无法直接推断最优集合是否选对。',9.3,15.6)
    y=b.heading(y+15,'像素项也会产生双点交互','两项效用可同向或相消，平方比可以超过 100%')
    rows=[]
    for ds,sub,lab in [('ALL','all','六库全量'),('ALL','with_crack','六库有裂缝'),('S2DS','all','S2DS 全量'),('S2DS','with_crack','S2DS 有裂缝')]:
        r=a.loc[(ds,sub)]
        rows.append([lab,f'{r.images:,.0f}',*[num(r[k],3) for k in ['pixels_share','routes_share','twice_cov_share','route_given_active','pair_intensity_routes']]])
    y=b.table(y,['样本','图数','像素方差比','路径方差比','协变项比','含路径交互','路径平方比'],rows,[110,45,72,72,62,70,72],height=20.2,breaks=[2])
    y=b.para(y+17,'前三个比值是像素项方差、路径项方差和两倍协方差分别除以总效用方差。后两列只看实际建边且其他操作都关闭的情形。含路径交互指非零总交互中，路径交互也非零的比例，零值容差为 0.00001。路径平方比是路径交互的平方和除以总交互的平方和。',9.18,15.7)
    r=a.loc[('ALL','with_crack')];u=a.loc[('ALL','all')]
    y=b.para(y+5,f'去掉空标注后，含路径交互的比例从 {num(u.route_given_active)}% 到 {num(r.route_given_active)}%，路径平方比却从 {num(u.pair_intensity_routes)}% 增至 {num(r.pair_intensity_routes)}%。这说明少量幅度很大的像素项变化足以左右平方和。',9.25,15.8)
    y=b.panel(y+5,'为何 66 张空标注图能改变结论','空标注上，删净全部误报可把效用从 0 变成 0.60。若三项操作恰好只有一种组合能清空掩码，一阶和二阶各解释 3/7，三阶解释 1/7。此时整张图没有真实裂缝路径。正式评分仍保留全部空图。')
    assert y<789,y
    b.footer('数据   /   interaction_projection_seeds.csv     ·     utility_parts_seeds.csv     ·     图 26     ·     docs/09')
def ceilings(b):
    y=b.top('两条分割分支共同漏掉了什么','机制复核   /   二值掩码能达到的上限',
        '假设推理时已知真值，依次放宽可用操作。先允许任意选择整块区域，再允许区域内部逐像素选择，最后允许在两条分支有分歧的全部像素上自由选择。每一步都优化 IoU。')
    s=avg(b,'support_limits',by='scope',scope=None,subset='all')
    names=['DeepCrack','CRACK500','S2DS','SZCrack','SegCODEBRIM','UAV-CrackX','ID','OOD','ALL','PaveCrack1300']
    titles={'ID':'域内','OOD':'外部','ALL':'六库合计','PaveCrack1300':'Pave（补充）'}
    rows=[]
    for name in names:
        r=s.loc[name]
        rows.append([titles.get(name,name),*[num(r[k],2) for k in ['base','model','region','pixel_list','pixel_box','invisible_share']]])
    y=b.heading(y+11,'依次放宽操作约束','前五列为平均 IoU，末列为无法用两分支选择消除的误差占比，单位 %')
    y=b.table(y,['来源','双三次','主模型','整块选择','块内选择','全图选择','剩余占比'],rows,[110,58,58,66,66,68,68],height=19.4,focus=[8],breaks=[3,6,9])
    r=s.loc['ALL']
    y=b.para(y+16,f'即便在全图逐像素正确选择，六库 IoU 也只有 {num(r.pixel_box,3)}%。对一个真实裂缝像素，如果两条分支都判它为背景，它无法由两者重组恢复。两支都预测的假阳性也无法消除。',9.2,15.6)
    y=b.heading(y+11,'每图按同一公式还原剩余误差','六库正式测试，百分点')
    rows=[]
    for k,name,meaning in [('unreachable_fn','共同漏检','两支都判为背景的真实裂缝'),('fixed_fp','共同误报','两支都判为裂缝的背景'),('unlisted','未列入图网络的区域','由全图选择限缩至候选像素'),('grouped','整块绑定','同一候选区域只能一起修改'),('objective','效用与 IoU 目标差异','IoU 最优和真实效用最优之间的差'),('selection','选择差异','真实效用最优方案与部署方案的 IoU 差')]:
        rows.append([name,meaning,num(r[k],3)])
    rows.append(['合计','100% 减去主模型平均 IoU',num(1-r.model,3)])
    y=b.table(y,['原因','含义','平均损失'],rows,[142,270,78],height=18.9,align='llr',focus=[6])
    y=b.para(y+15,'两项共同错误的分母都是标注面积加上两支共同误报数。每个种子按图平均后再求占比。最后一项可以为负，表示某些部署方案的 IoU 高于效用最优方案。',9.15,15.3)
    y=b.panel(y+3,'这个上限随分割结果而变','改变分割训练、阈值或加入分歧区域以外的几何连接，都可能超过这里的上限。利用单点计数和整数比值独立求最优，17,403 个图与种子组合的最大 IoU 均和实际穷举一致。')
    assert y<789,y
    b.footer('数据   /   support_limits_seeds.csv     ·     results/audit/interactions/support_limits.csv.gz     ·     docs/09')
def multiscale(b):
    y=b.top('多尺度微调提高六库均值，种子差异仍大','追加实验   /   训练尺度与恢复分支',
        '两组都使用一对专用分割器，每条分支均额外训练六轮。常规组使用原训练网格，混合组将约一半的训练图换成拼图。图网络与决策器按各自分支重新训练。')
    methods=[('bicubic','基础'),('real','恢复直出'),('geometry','几何接续'),('union','并集'),('transferred','迁移图网络'),('adapted','重训图网络'),('expanded','重训后增补'),('expanded_no_graph','增补规则')]
    t=avg(b,'multiscale_test',by=['experiment','method'],budget=100)
    rows=[]
    for k,name in methods:
        a=t.loc['native',k];d=t.loc['multi',k]
        rows.append([name,num(a.iou,3),num(d.iou,3),signed(d.iou-a.iou),num(d.connected,3),num(d.false_link,3),raw(d.utility)])
    y=b.heading(y+11,'标准测试六库','IoU、接通率、误连率为 %，变化为百分点')
    y=b.table(y,['方法','常规 IoU','混合 IoU','IoU 变化','混合接通','混合误连','混合效用'],rows,[104,64,64,65,65,65,72],height=20.3,focus=[5],breaks=[4])
    q=dat(b,'paired_multiscale_test',experiment='scale_transfer',metric='iou',A='multi_adapted',B='native_adapted').iloc[0]
    y=b.para(y+17,f'重训图网络后，混合相对常规的 IoU 变化为 {signed(q.delta_A_minus_B)} 个百分点。三个种子配对差的 95% 区间为 {span(q.delta_lo95,q.delta_hi95)}，包含零。两组使用同等更新次数，混合组训练过程中的原图曝光次数更多，影响不能完全归于尺度。',9.25,15.6)
    y=b.heading(y+14,'各范围内的变化','同一方法在两组训练尺度下的 IoU 差，百分点')
    rows=[]
    for key,title in [('ID','域内'),('OOD','外部'),('PaveCrack1300','Pave 补充'),('Masonry','英国砌体'),('YTU-CrackIS','YTU')]:
        c=avg(b,'multiscale_'+('confirm' if key in ['Masonry','YTU-CrackIS'] else 'test'),by=['experiment','method'],scope=key,budget=100)
        rows.append([title,*[signed(c.loc['multi',k].iou-c.loc['native',k].iou) for k in ('bicubic','real','union','transferred','adapted','expanded')]])
    y=b.table(y,['范围','基础','恢复直出','并集','迁移图网络','重训图网络','重训后增补'],rows,[90,54,64,55,78,78,78],height=19.8,breaks=[2,3])
    h=avg(b,'multiscale_test',experiment='multi_adapted',budget=50)
    y=b.heading(y+16,'只恢复一半时使用哪种排序','混合组，重训后的图网络')
    rows=[]
    for k,tit in [('random','随机'),('transferred_budget','迁移预算策略'),('adapted_direct_gain','重训直接收益'),('adapted_budget','重训预算策略')]:
        v=h.loc[k]
        rows.append([tit,*[num(v[t],3) for t in ['iou','recall','connected','false_link']],raw(v.utility,6)])
    y=b.table(y,['选择依据','IoU','召回率','接通率','误连率','效用 U'],rows,[140,66,66,66,66,87],height=18.6,focus=[3])
    y=b.para(y+15,'混合组的直接收益回归在半预算下保持较高均值。两条分支各用一套权重，部署时需额外考虑分割器的常驻显存。',9.1,15.6)
    assert y<789,y
    b.footer('数据   /   multiscale_test、multiscale_confirm 的逐种子表     ·     paired_multiscale_test.csv     ·     图 22     ·     docs/13')
PIPELINE_NAMES={'bicubic':'双三次 + SegFormer','direct_lr':'低分辨率直分','real':'Real-ESRGAN','swinir':'SwinIR-S',
                'learned_fusion':'学习式融合','closing':'形态学闭运算','geometry':'几何接续','union':'掩码并集',
                'crackpath50':'CrackPath 50%','crackpath100':'CrackPath 100%',
                'unet':'U-Net','unetpp':'U-Net++','fpn':'FPN','deeplab':'DeepLabV3+','cldice':'clDice','scnp':'SCNP',
                'facs':'FACS-Net','geo':'CrackGeoFM','finetune':'恢复域微调','upper_hr':'高分辨率参考'}
def efficiency(b):
    y=b.top('端到端推理的时间与资源需求','工程评估   /   20 种完整流程',
        '在同一张共享 RTX 3090 上逐种子随机排列方法。每个种子使用相同的 128 张源验证图，按 16 张一组计时。每种方法分别执行微批 1 和 4，分开预热。')
    d=avg(b,'inference',by=['method','bs'])
    assert len(d)==40 and (d.images==128).all()
    rows=[]
    for key,title in PIPELINE_NAMES.items():
        one=d.loc[key,1];four=d.loc[key,4]
        assert np.isclose(one.neural_gflop,four.neural_gflop)
        rows.append([title,raw(four.weights_M,3),raw(four.neural_gflop,2),raw(one.ms_image,2),
                     raw(four.ms_image,2),raw(four.fps,2),raw(four.peak_mib,0)])
    y=b.heading(y+10,'逐图均值','微批 4 的吞吐量和峰值显存，耗时为毫秒')
    y=b.table(y,['流程','参数 M','GFLOPs','耗时 B1','耗时 B4','图 / 秒','MiB'],rows,
              [128,62,66,61,61,64,58],height=19.6,focus=[8,9],breaks=[2,5,8,10,14,16,18],sz=8.4)
    y=b.heading(y+24,'计算和时间边界')
    y=b.para(y+4,'输入已解码。计时包含数据传输、上采样或恢复、分割和产生最终二值结果所需的后处理。每组执行前后同步 CUDA。B1 表示组内按单图前向，仍可在 16 张图之间分配配额。时间和吞吐量各自在种子内汇总后取平均，二者不必严格互为倒数。',9.2,15.5)
    y=b.para(y+1,'参数为部署中各网络的参数总数，复用同一权重仅计一次。主模型保留预算头。计算量为可计数神经算子的估计，每次乘加按两次浮点操作计。图计算取固定样本，连通域分析、搜索与插值的实际代价计入耗时。',9.2,15.5)
    y=b.para(y+1,'峰值显存取本进程的 PyTorch 分配统计。外部占用、系统缓存和 CUDA 驱动开销另计。三次测量的同期负载记录在 results/efficiency/hardware.csv，可据此判断时段差异。',9.2,15.5)
    assert y<789,y
    b.footer('数据   /   inference_seeds.csv     ·     components_seeds.csv     ·     results/efficiency     ·     图 11')
def variants(b):
    y=b.top('推理时哪些模块实际产生开销','工程评估   /   可部署的 31 个变体',
        '用同一个推理入口执行，分别测量 50% 和 100% 两档恢复比例。每次测量都记录了恢复器实际处理的图数。表中均用微批 4，模型规模按本档执行时所需的权重计算。')
    labels=[
        ('primary','主模型'),('independent','独立区域评分'),('pair','双区域交互'),
        ('no_state','去状态监督'),('no_I','去交互监督'),('no_graph','去图结构'),('matched','等参数替代'),
        ('primary_union','原分支并集'),('expanded','图网络后增补'),('guard_expand','锚点保护后增补'),
        ('fixed_expand','固定匹配位置'),('specialized_standard','专用分支 / 常规损失'),('specialized_guard','专用分支 / 风险损失'),
        ('native_pair','常规双分支重训'),('multi_pair','多尺度双分支重训'),('multi_union','多尺度并集'),
        ('complement','新恢复分支重训'),('complement_union','新恢复分支并集')]
    d=avg(b,'variant_runtime',by=['method','budget'],bs=4)
    assert len(d)==62 and (d.images==128).all()
    rows=[]
    for k,title in labels:
        half=d.loc[k,50];full=d.loc[k,100]
        assert half.observed_sr_images==64 and full.observed_sr_images==128
        rows.append([title,raw(half.parameters_M,3),raw(full.parameters_M,3),raw(full.neural_gflop,2),
                     raw(half.ms_image,2),raw(full.ms_image,2),raw(full.peak_mib,0)])
    y=b.heading(y+9,'选取 18 种结构','各档参数以百万为单位，末列和 GFLOPs 为满预算值')
    y=b.table(y,['方案','半档 M','全档 M','GFLOPs','半档 ms','全档 ms','MiB'],rows,[138,60,60,64,62,62,53],
                height=19.5,focus=[0,6,14,16],breaks=[3,7,11,13,16],sz=8.3)
    y=b.heading(y+22,'如何读参数和显存')
    y=b.para(y+4,'半预算时需先计算排序分数。满预算直接恢复所有输入，省去选图前向。表中按实际参与的模型计参数。推理程序为了切换策略还会保留部分闲置模块，显存包含这部分常驻成本。完整表另列常驻参数和图网络阶段耗时。',9.35,15.7)
    t=d.loc['primary',100];q=d.loc['matched',100]
    assert t.parameters_M==q.parameters_M
    y=b.panel(y+5,'等参数对照的实测结果',
              f'两套系统的图模块均有 {int(t.graph_parameters):,} 个参数。满预算主模型每图图阶段平均耗时 {raw(t.graph_ms,2)} ms，等参数对照 {raw(q.graph_ms,2)} ms。阶段包含特征构造、候选筛选和搜索，不能由参数量直接推算。')
    y=b.para(y+20,'本轮采用可切换结构的推理程序。上一页采用逐算法独立实例，运行时段、容器与常驻网络均可能不同。比较变体时以本轮的主模型为参照。',9.25,15.7)
    assert y<789,y
    b.footer('数据   /   variant_runtime_seeds.csv     ·     paired_variant_runtime.csv     ·     code/infer.py')
POLICY_TITLES={'random':'随机','global_entropy':'全局熵','local_entropy':'局部熵','low_confidence':'低置信度',
               'direct_gain':'直接收益回归','budget':'主决策头'}
def cost(b):
    y=b.top('策略成本相同时，选图效用怎样变化','公平性诊断   /   相同恢复成本',
        '在每个种子内以主决策头恢复一半图像的成本为目标。分别匹配可计数神经算子的计算量与验证图像上的实测耗时。只用代价确定混合权重，再把权重用于同一批测试图。')
    t=dat(b,'equal_cost_seeds')
    assert len(t)==36
    for exp,title,unit in [('matched_estimated_gflop','匹配可计数运算量','GFLOPs / 图'),('matched_observed_ms','匹配端到端耗时','ms / 图')]:
        a=t[t.experiment==exp]
        refs=a[a.method=='budget'].set_index('seed')
        assert len(refs)==3 and refs.matched.all()
        y=b.heading(y+14,title,'三个目标值的均值为 '+raw(refs.target.mean(),3)+' '+unit)
        rows=[]
        for k,label in POLICY_TITLES.items():
            sub=a[(a.method==k)&a.matched].set_index('seed')
            if len(sub)<3:
                rows.append([label,str(len(sub))+'/3',*['—']*6]);continue
            v=sub.mean(numeric_only=True)
            delta=sub.utility-refs.utility
            rows.append([label,'3/3',raw(v.matched_percent,3),num(v.iou,3),num(v.connected,3),num(v.false_link,3),
                         raw(v.utility,6),num(delta.mean(),3,scale=1000,sign=True)])
        y=b.table(y,['排序依据','可配对','配额 %','IoU','接通率','误连率','效用 U','效用差'],rows,
            [111,49,63,54,55,55,69,55],height=20.3,focus=[5])
        y+=11
    y=b.heading(y+13,'效用差按千分之一计','策略减去主决策头，比例指标为 %')
    y=b.para(y+4,'在每个候选策略的五个配额中，找到成本位于目标两侧且最近的两次完整实验。按两端距离反比分配概率。表中期望配额因此可以偏离 50%。需要超出实测范围或不足三个种子时不报告综合均值。',9.35,15.9)
    y=b.panel(y+5,'如何用于部署','运算量匹配可以控制主要神经算子的工作量。实测时间还包含排序、数据传输和 CPU 搜索。两者都给出完整策略之间的随机混合期望，不保证单图延迟满足上限。')
    y=b.para(y+19,'配对表内的差值沿用主决策头减对照的方向。跨方法的成本区间、混合系数和逐种子配额均可从下方原表追溯。',9.25,15.3)
    assert y<789,y
    b.footer('数据   /   equal_cost_seeds.csv     ·     paired_equal_cost.csv     ·     图 13     ·     docs/14')
def system_cost(b):
    y=b.top('将整套处理流程放在同一成本下比较','公平性诊断   /   跨分割系统',
        '每个对照系统分别设定可比较成本。CrackPath 在 0%、50% 或 100% 的完整运行之间按概率混合。本页所有变化都是等成本的 CrackPath 减去该行对照，单位为百分点。')
    settings=dat(b,'system_cost_settings')
    src=dat(b,'system_cost_seeds')
    keys=[k for k in PIPELINE_NAMES if k not in ['bicubic','crackpath50','crackpath100']]
    assert len(keys)==17 and len(settings)==102
    rows=[]
    for k in keys:
        cells=[PIPELINE_NAMES[k]]
        for metric in ['neural_gflop','ms_image']:
            controls=settings[(settings.method==k)&(settings.metric==metric)&settings.matched]
            sub=src[(src.method==k)&(src.cost==metric)]
            if len(controls)!=3:cells+=['—','—','—'];continue
            result=sub.groupby('metric').delta.agg(['mean','count'])
            values=[]
            for endpoint in ['iou','connected','false_link']:
                r=result.loc[endpoint] if endpoint in result.index else None
                values.append(signed(r['mean']) if r is not None and r['count']==3 else '—')
            cells.extend(values)
        rows.append(cells)
    y=b.heading(y+11,'左侧三列匹配 GFLOPs，右侧三列匹配毫秒','同一测试范围，微批 4')
    y=b.table(y,['对照','IoU','接通','误连','IoU','接通','误连'],rows,
                [119,66,65,65,66,65,65],height=19.7,breaks=[3,7,11,13,15],sz=8.4)
    y=b.heading(y+24,'如何判定可比较范围')
    y=b.para(y+4,'先检查同一种子下主模型三个预算点的成本是否依次上升。若对照低于主模型基础成本，或测量顺序倒置，则该种子没有合格比较。缺少任一种子的单元格留空。',9.3,15.7)
    y=b.para(y+3,'对照的成本在主模型区间内时，保持对照系统原样。高于主模型满预算时，对照系统按概率与基础分割混用，直到平均成本与主模型满预算相同。因此，不同行的比较目标可能不同。',9.3,15.7)
    y=b.panel(y+3,'差值的方向','IoU、接通率为正表示主模型较高。误连率为正表示主模型误连较多。高分辨率参考使用了更多原始图像信息，匹配计算不能消除信息量差异。')
    assert y<789,y
    b.footer('数据   /   system_cost_settings.csv     ·     system_cost_seeds.csv     ·     paired_system_cost.csv     ·     docs/14')
def fp(b):
    y=b.top('控制误报数后，重叠和连通能保留多少','公平性诊断   /   同一误报水平',
        '在六库中按图等权。第一组在源验证中校准误报。第二组在每个测试库内匹配期望误报像素总数，使用了测试标注。两种口径都以双三次参考为对照。')
    arms=[('bicubic','双三次参考'),('real','Real-ESRGAN'),('swinir','SwinIR-S'),('learned_fusion','学习式融合'),
          ('geometry','几何接续'),('union','掩码并集'),('independent','独立区域评分'),('pair','双区域交互'),
          ('crackpath','CrackPath'),('unet','U-Net'),('unetpp','U-Net++'),('fpn','FPN'),('deeplab','DeepLabV3+'),
          ('cldice','clDice'),('scnp','SCNP'),('facs','FACS-Net'),('geo','CrackGeoFM'),('finetune','恢复域微调'),
          ('expanded','图网络后增补'),('guard_expand','锚点保护后增补'),('multi_adapted','多尺度重训'),
          ('multi_union','多尺度并集'),('comp_adapted','新恢复分支重训')]
    x=dat(b,'controlled_seeds')
    z=dat(b,'extended_fp_seeds')
    a=pd.concat([x,z[~z.method.isin(set(x.method))]],ignore_index=True)
    assert a.method.nunique()==65 and len(a)==390
    src,iso=[a[a.experiment==name].groupby('method').mean(numeric_only=True) for name in ['source_calibrated','within_dataset_iso_fp']]
    assert np.allclose(iso.fp,iso.loc['bicubic'].fp)
    rows=[]
    for k,name in arms:
        u=src.loc[k];v=iso.loc[k];delta=v-iso.loc['bicubic']
        rows.append([name,num(u.iou,3),raw(u.fp,1),num(v.iou,3),signed(delta.iou),signed(delta.connected),signed(delta.false_link)])
    y=b.heading(y+9,'左二列为源校准，右四列为库内匹配','IoU 为 %，三项差值为百分点')
    y=b.table(y,['模型','源 IoU','FP / 图','等 FP IoU','IoU 差','接通差','误连差'],rows,
              [118,60,61,75,65,65,65],height=17.55,sz=8.1,focus=[0,8],breaks=[4,9,13,15,18])
    y=b.heading(y+23,'等误报比较的含义',f'各库匹配后，六库平均每图 {raw(iso.loc["bicubic"].fp,2)} 个误报像素')
    y=b.para(y+4,'每个方法在固定分数图上选择能从两侧最接近目标误报数的阈值。用独立于图像身份的随机混合权重，计算整张掩码指标的期望。这样可以同时复核边界、路径和接通变化。',9.2,15.8)
    y=b.para(y+2,'最后五项为追加方案。此页选取 23 个系统，其余方法、实际阈值、混合比例及配对结果见原表。测试库内的阈值不能直接用于陌生现场。',9.2,15.8)
    assert y<789,y
    b.footer('数据   /   controlled_seeds.csv     ·     extended_fp_seeds.csv     ·     图 13 与图 23     ·     docs/14')
def sensor(b):
    y=b.top('分块时保留的现场细节影响精度','追加实拍复核   /   原始标注网格',
        '为区分拍摄来源与处理尺度的影响，固定同一批原图和原始真值。将标准处理结果映回原尺寸，再与三种原图分块方法比较。所有条件在相同的原始像素上计分。')
    d=avg(b,'sensor',by=['scope','experiment','method'],scope=None)
    assert len(d)==28
    rules=[('full','standard_bicubic','整图统一后映回','基础'),('full','standard_crackpath','整图统一后映回','主模型'),
           ('full','bicubic','原图缩小四倍','基础'),('full','crackpath','原图缩小四倍','主模型'),
           ('full','union','原图缩小四倍','并集'),('native','bicubic','原始观测','基础'),
           ('native','crackpath','原始观测','主模型'),('native','union','原始观测','并集'),
           ('full','direct512','原图 512 分块','直接分割')]
    rows=[]
    for view,method,title,m in rules:
        values=[num(d.loc[(source,view,method),f],3) for source in ['Masonry','YTU-CrackIS'] for f in ['iou','connected','false_link']]
        rows.append([title,m,*values])
    y=b.heading(y+10,'左侧三列为英国砌体，右侧三列为 YTU','逐图平均，单位为 %')
    y=b.table(y,['输入','处理','IoU','接通','误连','IoU','接通','误连'],rows,[105,56,60,57,57,60,57,57],
              align='llrrrrrr',height=19.2,focus=[3,6],breaks=[2,5,8])
    y=b.para(y+19,'整图统一时，从 512 标准图缩至 128 后执行主流程。原图缩小四倍时，先把原图每边缩小四倍，再以 128 窗口处理。原始观测条件直接使用照片中的 128 窗口，输出再按面积缩回原网格。最后一行取原图 512 窗口直接分割。',9.25,15.8)
    q=dat(b,'sensor_occupancy',None).groupby('ds').mean(numeric_only=True)
    rows=[]
    for key,title in [('Masonry','英国砌体'),('YTU-CrackIS','YTU')]:
        x=q.loc[key]
        rows.append([title,*[num(x[scale+'_'+stat]) for scale in ['standard','quarter'] for stat in ['mean_occupancy','share_ge025']]])
    y=b.heading(y+11,'裂缝在低分辨率单元中的占比','均值与超过指定占比的前景质量，单位为 %')
    y=b.table(y,['来源','统一均值','统一 ≥ 25%','四倍均值','四倍 ≥ 25%'],rows,[125,85,95,85,101],height=20.5)
    y=b.para(y+17,'先计算前景位置所在低分辨率像素内的前景平均占比，再统计落入占比至少为 25% 单元的前景比例。两项只用标注几何。英国原图按边长缩小四倍时，两项均高于整图统一条件。YTU 原图为 640 方块，这两种缩放的占比较接近。',9.3,15.7)
    measures=dat(b,'paired_sensor',None,metric='iou',experiment='observed_vs_quarter',A='native_crackpath',B='full_crackpath').set_index('scope')
    rows=[]
    for src,ds in [('Masonry','英国砌体'),('YTU-CrackIS','YTU')]:
        r=measures.loc[src]
        rows.append([ds,int(r.n_original_groups),signed(r.delta_A_minus_B),f'[{signed(r.delta_lo95)}, {signed(r.delta_hi95)}]',prob(r.p_holm)])
    y=b.heading(y+11,'直接用原始观测时，两个来源变化方向不同','主模型，原始观测减每边缩小四倍')
    y=b.table(y,['来源','组数','IoU 差值 / 百分点','三种子 95% 区间','按组检验 Holm p'],rows,[92,48,116,136,108],height=19.0)
    y=b.para(y+15,'YTU 的三个种子平均下降超过 5 个百分点。按视觉关联组复核并校正多重检验后，此差异未达 0.05 水平。两种推断分别反映训练种子波动和场景组变异。',9.1,15.1)
    y=b.panel(y+4,'窗口对应的实际工作量','每个种子在四倍与原始观测条件下分别处理 8,309 和 116,271 个窗口。此处为计算所有对照，恢复了每一个窗口。半预算由逐图排名回放，真实节省的时间另见在线和工程评估。')
    y=b.para(y+19,'精度依然受拍摄条件、数据分布与阈值影响。两组照片没有匹配的高清和低清双曝光，无法分离每一种因素对真实低分辨率采集的影响。',9.15,15.5)
    assert y<789,y
    b.footer('数据   /   sensor_seeds.csv     ·     sensor_occupancy.csv     ·     paired_sensor.csv     ·     图 27     ·     docs/12')
def dam(b):
    screen=json.loads((b.root/'results/audit/dam_screen.json').read_text(encoding='utf-8'))
    info=json.loads((b.root/'results/audit/dam_annotation.json').read_text(encoding='utf-8'))
    tag='按精修多边形取裂缝类' if info['target']=='crack' else '使用混合损伤标注'
    d=avg(b,'dam',by=['experiment','method'],scope='DamCrack')
    keys=[('primary','原主模型'),('multi','多尺度重训'),('complement','新恢复分支')]
    m=[('bicubic','基础'),('real','仅恢复'),('union','并集'),('graph','图网络'),('expanded','图后增补'),('guarded','锚点保护')]
    empty=int(d.loc['primary','bicubic'].blank_gt)
    y=b.top('封存模型后在新坝址检验','独立场址   /   DamCrack',
       f'美国斯波坎一处混凝土坝。{tag}，筛重后保留全部 {screen["kept"]:,} 张图块，其中 {empty:,} 张没有裂缝标注。以标准 ×4 观测配对比较三个系统。')
    y=b.heading(y+9,'同一图块上的满预算比较','合并像素的 IoU 与逐图平均分列，其余为逐图 %')
    rows=[]
    for k,label in keys:
        for j,(method,name) in enumerate(m):
            v=d.loc[k,method]
            rows.append([label if j==0 else '',name,*[num(v[q],3) for q in ['micro_iou','iou','positive_iou','connected','false_link']]])
    y=b.table(y,['系统','输出','合并 IoU','平均 IoU','有裂缝 IoU' if info['target']=='crack' else '有损伤 IoU','接通率','误连率'],
              rows,[83,77,68,68,76,69,69],height=16.95,focus=[3,9,15],breaks=[6,12],align='llrrrrr',sz=8.2,header=8)
    directions=dat(b,'dam_directions',None)
    ok=int((directions.all_favourable==True).sum())
    y=b.para(y+17,f'按预先设定的方向判据，图网络须提高合并 IoU，接通率同时不降，误连率不升。与各自的基础分割和并集比较，共六次配对，三种子均值同时满足这三项条件的有 {ok} 次。该判据只检查方向。',9.2,15.6)
    rows=[]
    y=b.heading(y+9,'半预算按哪种方式选择图块','合并 IoU，单位为 %')
    for k,title in keys:
        row=[title]
        for mode in ['random','direct_gain','budget']:row.append(num(d.loc[k,mode].micro_iou,3))
        rows.append(row)
    y=b.table(y,['系统','固定随机排列','直接收益回归','学习排序'],rows,[145,131,121,109],height=18.9)
    y=b.heading(y+23,'空图与漏检对工程判断的影响')
    a=d.loc['primary','graph'];z=d.loc['multi','graph']
    y=b.para(y+3,f'原主模型在含裂缝图块中有 {num(a.foreground_miss_rate,2)}% 未命中任何标注像素。在无裂缝标注图中有 {num(a.blank_fp_image_rate,2)}% 至少报出一个前景像素。多尺度图网络对应为 {num(z.foreground_miss_rate,2)}% 和 {num(z.blank_fp_image_rate,2)}%。',9.25,15.5)
    y=b.para(y+3,'两空计为满分会提高逐图平均 IoU。合并像素与仅含裂缝图的重叠都很低，现有模型不足以在此场址独立排除裂缝。以上仅描述该现场，筛重后的分组不能作为独立坝址。',9.25,15.5)
    assert y<789,y
    b.footer('数据   /   dam_seeds.csv     ·     dam_directions.csv     ·     results/audit/dam_seal.json     ·     图 29     ·     docs/18')
def complement(b):
    y=b.top('改变恢复分支能否减少共同漏检','追加实验   /   训练数据和损失',
        '固定原有基础分割器与恢复图。每个种子从基础权重出发，仅给恢复图上的分割器增加外观变化、缺口损失或两者。四种训练采用相同的六轮更新和相同的验证选择规则。')
    spec=json.loads((b.root/'runs/complement/choice.json').read_text(encoding='utf-8'))
    arm=spec['choice']
    names={'regular':'常规微调','appearance':'外观增强','gaps':'缺口损失','both':'两者结合'}
    d=avg(b,'complement_test',experiment='specialists')
    limits=avg(b,'complement_test_boxes',by='arm')
    y=b.heading(y+10,'仅改变恢复后的分割器','六库平均，IoU 和逐像素选择上界为 %')
    rows=[]
    for key,title in names.items():
        r=limits.loc[key]
        rows.append([title,raw(spec['scores'][key],6),*[num(d.loc[key+'_'+m].iou,3) for m in ['real','union','transferred']],
                     num(r.iou_bound,3),raw(r.unreachable_fn/r.images,1)])
    y=b.table(y,['训练','开发得分','仅恢复','并集','迁移图','上界','共同 FN / 图'],rows,
        [96,76,62,62,62,62,90],height=21.5,focus=[list(names).index(arm)])
    result='高于常规微调' if spec['improved'] else '未超过常规微调，仍按预定规则保留该项用于诊断'
    y=b.para(y+18,f'开发得分同时考虑并集和图网络的表现，给源验证与 CFD 分别赋权 55% 和 45%，并扣除波动惩罚。三种新增方案中选中“{names[arm]}”，该项开发得分{result}。最后一列是每图同时被两条分支漏掉的真值像素数。',9.3,15.7)
    y=b.heading(y+11,'在选中分支上重新训练图网络','同一基础分割器，满预算')
    ref=main_table(b)
    rows=[]
    for name,q in [('双三次参考',d.loc['bicubic']),('原主模型',ref.loc['crackpath']),('选中分支并集',d.loc[arm+'_union']),
               ('迁移原图网络',d.loc[arm+'_transferred']),('重训图网络',d.loc['adapted'])]:
        rows.append([name,*[num(q[k],3) for k in ['iou','recall','connected','false_link']],raw(q.fp,1),raw(q.utility,5)])
    y=b.table(y,['方案','IoU','召回率','接通率','误连率','FP / 图','效用 U'],rows,[119,64,64,64,64,64,72],height=19.4,focus=[4])
    a=avg(b,'complement_test',experiment='restoration',budget=50)
    y=b.heading(y+23,'同步重训的决策器','半预算')
    rows=[]
    for k,name in [('random','随机'),('transferred_budget','迁移原决策器'),('adapted_direct_gain','重训直接收益'),('adapted_budget','重训主决策器')]:
        v=a.loc[k]
        rows.append([name,*[num(v[x],3) for x in ['iou','connected','false_link']],raw(v.utility,6)])
    y=b.table(y,['排序依据','IoU','接通率','误连率','效用 U'],rows,[154,81,81,87,102],height=18.5,focus=[3])
    y=b.heading(y+23,'共同漏检减少后，哪些改进来自重新拟合')
    dx=limits.loc[arm]-limits.loc['regular']
    delta=d.loc['adapted']-d.loc[arm+'_transferred']
    change=d.loc['adapted']-ref.loc['crackpath']
    y=b.para(y+4,f'相对常规微调，入选恢复分支使每图共同漏检减少 {-dx.unreachable_fn/limits.loc[arm,"images"]:.1f} 像素，同时多带来 {dx.added_false/limits.loc[arm,"images"]:.1f} 个可选误报像素。逐像素选择的理想上界增加 {dx.iou_bound*100:.3f} 个百分点。',9.25,15.8)
    y=b.para(y+4,f'将更换分支和重训图网络一并计算，IoU 相对原主模型变化 {signed(change.iou)} 个百分点，误连率变化 {signed(change.false_link)} 个百分点。保持两分支不变，仅比较重训与迁移时，IoU 差为 {signed(delta.iou)} 个百分点，配对区间包含零。',9.25,15.8)
    y=b.para(y+4,'该研究在查阅此前测试及追加实拍结果后启动。外观与损失对照的主效应、交互以及所有种子保留在配套表内。新的坝址检查在完成选型和重训后执行。',9.25,15.8)
    assert y<789,y
    b.footer('数据   /   complement_test_seeds.csv     ·     complement_test_boxes_seeds.csv     ·     图 28     ·     docs/17')
def grid(b):
    d=avg(b,'factor_grid',by=['experiment','method'])
    assert len(d)==126
    scales=[2,4,8]
    labels={'plain':'仅降采样','blur':'模糊','noise':'噪声','jpeg':'JPEG','dark':'低照度','motion':'运动模糊','compound':'复合退化'}
    y=b.top('恢复优势是否随倍率和退化共同变化','追加实验   /   分辨率与退化',
        '每种条件均在相同 4,502 张图上评分，固定主模型、恢复器和阈值。原实验已经完成 ×4 的七项及 ×2、×8 的纯降采样。本页补齐另外 12 种条件，统一复算配对差。')
    def gain(r,m,metric='iou',a='crackpath',ref='bicubic'):
        label=f'segformer_x{r}_{m}_real'
        return d.loc[label,a][metric]-d.loc[label,ref][metric]
    y=b.heading(y+12,'满预算相对本条件的基础预测','左三列为 IoU 变化，右三列为接通率变化，单位为百分点')
    rows=[[title,*[signed(gain(r,m,key)) for key in ['iou','connected'] for r in scales]] for m,title in labels.items()]
    y=b.table(y,['退化','×2','×4','×8','×2','×4','×8'],rows,[116,66,66,66,66,66,66],height=20.3,focus=[0],breaks=[1])
    wins=sum(gain(r,m)>0 for r in scales for m in labels)
    risk=sum(gain(r,m,'false_link')>0 for r in scales for m in labels)
    half=sum(gain(r,m,'utility','budget','direct_gain')>0 for r in scales for m in labels)
    assert (wins,risk,half)==(21,21,0)
    y=b.para(y+17,'相对双三次基础分割，全部条件的平均 IoU、接通和误连均上升。半预算下，直接收益回归的平均效用在全部条件中高于主决策头。各条件使用同一批图像，计数只描述方向。',9.35,15.7)
    y=b.heading(y+11,'倍率与附加退化的交互','对四个配对变化再次作差，单位为百分点')
    z=avg(b,'factor_grid_interactions',by=['scale','mode'],contrast='crackpath_minus_bicubic')
    rows=[]
    for m,title in list(labels.items())[1:]:
        values=[]
        for metric in ['iou','connected','false_link']:
            for r in [2,8]:
                q=gain(r,m,metric)-gain(r,'plain',metric)-gain(4,m,metric)+gain(4,'plain',metric)
                assert np.isclose(q,z.loc[r,m][metric],atol=2.e-10)
                values.append(signed(q))
        rows.append([title,*values])
    y=b.table(y,['退化','×2 IoU','×8 IoU','×2 接通','×8 接通','×2 误连','×8 误连'],rows,
              [110,66,66,66,66,66,66],height=20)
    y=b.para(y+17,'先算当前倍率下增加退化前后，主模型相对基础分割的优势改变了多少。再减去 ×4 下的同一变化。正值表示该相对变化比 ×4 更大。误连的增加代表额外风险。',9.25,15.8)
    y=b.heading(y+7,'噪声条件下，直接采用恢复结果的表现更好','逐图平均 IoU，单位为 %')
    rows=[]
    for r in scales:
        name=f'segformer_x{r}_noise_real'
        rows.append([f'×{r}',*[num(d.loc[name,k].iou,3) for k in ['bicubic','crackpath','real']],
                     signed(gain(r,'noise','iou','crackpath','real'))])
    y=b.table(y,['倍率','双三次','图网络','仅恢复','图网络减仅恢复，百分点'],rows,[63,86,86,86,181],height=18.7)
    y=b.para(y+15,'其余 18 个条件下，图修复的平均 IoU 均高于仅恢复。观察这一现象后，我们仅用训练图拟合彩色高频分数的阈值。在已获恢复配额的图像上，达到阈值时直接使用恢复分割。',9.3,15.8)
    switch=avg(b,'noise_route',experiment='x4_noise',budget=100)
    assert np.isclose(switch.loc['route'].iou,switch.loc['real'].iou)
    delta=switch.loc['route']-switch.loc['crackpath']
    for split in ['val','dev']:
        z=avg(b,'noise_route',scope=split,by=['experiment','method'],budget=100).iou.unstack()
        assert len(z)==7
        wrong=z.index[~np.isclose(z.route,z[['real','crackpath']].max(axis=1))].tolist()
        assert sorted(wrong)==['shift_correlated10','shift_rgb4']
    y=b.para(y+9,'探索性结果　原 21 项中只有三种独立加噪条件触发开关。×4 加噪时 IoU 和误连率分别变化 '+signed(delta.iou)+' 和 '+signed(delta.false_link)+' 个百分点。新增七种扰动中，源验证与 CFD 都漏掉了弱独立噪声和相关噪声。',9.3,15.8)
    assert y<789,y
    b.footer('数据   /   factor_grid 和 noise_route 各种子表     ·     图 30     ·     docs/19')
def recommend(b):
    top=main_table(b)
    p=top.loc['crackpath']
    y=b.top('怎样选择恢复和修复方法','研究结论   /   使用条件',
       '先确定误报容限和计算预算，再用当地的有标注图做独立校准。下面列出本组数据能支持的选择依据。不同来源上的排序会改变。')
    y=b.heading(y+12,'按实际目标选择对照')
    groups=[
       ('减少误报和误连',f'以基础分割作为起点。CrackPath 平均每图增加 {raw(p.fp-top.loc["bicubic"].fp,1)} 个误报像素。主结果对齐预期误报数后，IoU 增益已很小。另报误连频次、长度误差和空图结果。'),
       ('优先找回缺口',f'比较并集、几何接续和增补区域。并集相对主模型平均 IoU 高 {num(top.loc["union"].iou-p.iou,3)} 个百分点，也多报 {raw(top.loc["union"].fp-p.fp,1)} 个像素。几何接续还要检查新连线是否跨越独立裂缝。'),
       ('只能恢复部分图','把直接收益回归和固定随机排列同时作为基准，按来源控制配额。批量排序适合已收齐的图块。流式检测要另外校准阈值，并评估到达次序、队列长度和最坏延迟。'),
       ('图像分辨率较高','保留原始网格，对重叠窗口和整图统一缩放分别测量。先核对相机倍率与物理尺度，再解释最长缺口。没有标尺时，像素长度不能直接换算为实际裂缝尺寸。'),
       ('已有连通结果需保留','限定只增补操作时，可用固定锚点规则控制分量合并和近邻漂移。该性质仅覆盖定义内的已有匹配。对新出现的匹配、后续缩放和拼接仍须重新评分。')]
    for tag,msg in groups:
        b.line(L,y+1,R,y+1)
        b.text(L,y+17,tag,9.25,TEAL,True)
        b.md.append('**'+tag+'**')
        y=b.para(y+17,msg,9.25,15.55,INK,L+117,AREA-117)+5
    y=b.heading(y+12,'对三个核心模块的判断')
    y=b.para(y+4,'状态转移标注可以把接通、新增断裂、误连和消除误连分开。关闭状态监督后，主模型与消融之间的均值差很小，现有证据不能把总体变化归因于这一项监督。',9.35,16)
    y=b.para(y+1,'存在协同、冗余和冲突的路径实例。不过，大部分组合效用方差由单区域项解释，独立区域评分已接近或超过联合决策。后续实验应先提高两条分割分支对真实漏检的互补性，再检验复杂搜索是否必要。',9.35,16)
    y=b.para(y+1,'预算头能用恢复前信息执行指定配额，直接收益回归在半预算下的平均效用略高。选择器应与真实恢复开销、误连风险共同评价。',9.35,16)
    y=b.heading(y+10,'在同一张新照片上做并列检查','code/infer.py 的参数示例，输入输出路径另传')
    y=b.table(y,['检查目标','参数'],[
        ['保留未恢复结果','--variant primary --grid native --budget 0'],
        ['控制一半恢复调用','--variant primary --grid native --budget 50 --selector direct_gain'],
        ['查看多尺度并集','--variant multi_union --grid native --budget 100']],
        [145,367],height=18.5,align='ll',sz=8.2)
    y=b.panel(y+13,'适用范围','这些结果评估二维图像中的分割与连通。现场结构状况还需要尺度标定、拍摄质量检查及专业复核。无标注整图只用于检查执行与种子一致性。')
    assert y<789,y
    b.footer('复查   /   图 03、04、08、12、13、25、26     ·     docs/08、09、14、16')
def integrity(b):
    def get(k):return json.loads((b.root/k).read_text(encoding='utf-8'))
    protocol=get('runs/crackpath2/release.json')
    t=get('results/audit/completeness.json')
    raw_a=t['raw'];counts=t['verification']['recomputed'];fit=t['training']
    assert t['complete'] and raw_a['checked_rows']==counts['rows'] and raw_a['stored_paths']==counts['paths']
    main=get('results/audit/review_primary.json')
    correction=get('results/audit/anchor_stats_fix.json')
    n=sum(correction['verified_edges'].values())
    y=b.top('从存档重算每张图和每条路径','研究留痕   /   复核记录',
       '以下计数来自统一评分矩阵。按方法和种子重复的行代表同一输入的多次测量。另有激光实测的 532,759 条路径在独立网格上复核，见追加实验第 15 节。')
    y=b.heading(y+11,'完整矩阵的检查范围','明确区分图像数、指标行数和实际存储量')
    rows=[
       ['分割训练','11 个训练条件，每个三个种子',fit['segmentation_models']],
       ['分割轮次','含高分辨率参照与恢复域微调',fit['segmentation_epochs']],
       ['评分目录','检查方法数、样本数、签名和路径引用',counts['folders']],
       ['逐图指标行','从标签和预测重算全部列，核对存档精度',counts['rows']],
       ['独立掩码记录','按图合并相同输出，含对应别名引用的原记录',counts['unique_masks']],
       ['正向正路径','同一分量上的参考路线',raw_a['positive_paths']],
       ['正向负样本','不同分量之间的参考端点对',raw_a['negative_paths']],
       ['反向路径','由预测骨架向真值进行距离复核',raw_a['reverse_paths']],
       ['全部路径行','逐条重放，解压后的字节流与存档一致',counts['paths']],
       ['主实验预算索引','独立检查实际选择的图像和路径引用',sum(v['checked_allocations'] for v in main['records'])]]
    y=b.table(y,['项目','核对内容','计数'],[[k,r,f'{v:,}'] for k,r,v in rows],[111,283,113],
              height=19.7,align='llr',focus=[3,8],breaks=[2,5,9])
    y=b.heading(y+24,'冻结和追加研究的先后顺序')
    y=b.para(y+4,'主实验在 '+protocol['date_utc']+' UTC 固定第二版模型、代码和评估范围。主结果依照这套规则报告。封存记录为项目内文件及哈希，可检查当前副本的一致性，未向外部平台预注册。',9.25,15.7)
    y=b.para(y+2,'之后进行了分支微调、局部计数、增补与保护、多尺度训练等对照。查看早期结果后增加的实验用于检验新的假设。英国、土耳其和美国数据按各自获取与封存顺序分列，保持原有测试集不变。',9.25,15.7)
    y=b.panel(y+4,'一项有记录的统计修正',f'局部连通实验的统计程序把取值下标和 NumPy 轴次序写反，首次汇总报错。保留已锁定原件，另存更正程序，并逐一核查 {n:,} 个边位置。模型、分割预测和样本保持不变。详见第 11 章。')
    y=b.para(y+19,'逐路径的全面重算复用了同一版评分定义，可发现错位和存档不一致。纯标准库脚本另行核对主实验差值及其统计量。这些检查无法排除标注本身的错误和评分定义共有的偏差。',9.15,15.65)
    assert y<789,y
    b.footer('证据   /   results/audit/completeness.json     ·     recomputed.json     ·     review_primary.json     ·     docs/06')
