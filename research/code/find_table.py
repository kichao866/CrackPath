"""Offline index and bounded row reader for the study's statistical exports.
Run from either extracted edition. A copy of this program can also read --archive
without extracting the ZIP. Only --build writes, and then only to reports/.
"""
import argparse,contextlib,csv,gzip,hashlib,io,json,sys,zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FOLDER='results/stats/'
LIST='reports/tables.csv'
PAGE='reports/Tables.html'
TEMPLATE='code/tables.html'

# Longest matching name prefix wins. H designates a handbook chapter, S a section
# in the separate Chinese reproduction note. Paired and expanded series stay together.
GROUPS=[
 ('主比较与区域修复','Region edits and restoration','H1','graph primary local utility_parts search gate_audit link_usage gap_usage'),
 ('分割与受控对照','Segmentation and controls','H4','segmentation controlled'),
 ('路径定义和分母','Routes and denominators','H15','tolerance dense_paths risk_sweep'),
 ('交互、部分搜索和消融','Interactions and ablations','H9','factorial exhaustive interaction link_extension gap_filter context'),
 ('骨架、分量与配对','Components and topology','H11','components component'),
 ('恢复配额与在线调用','Quotas and online execution','H2','budget random_expectation online quota_flops'),
 ('误报、算量和耗时配平','Matched false positives and cost','H14','equal_cost topology_fp extended_fp matched system_cost'),
 ('运行开销与实测延时','Computation and latency','H5','timing inference variant_runtime runtime_contrasts'),
 ('整幅和航拍图像','Whole images and aerial views','H5','whole field uav transfer'),
 ('原始传感器与输入尺度','Camera inputs and scale','H8','sensor'),
 ('场景与重复测量','Groups and repeated measures','S1','cluster_bootstrap'),
 ('从连通变化到代价','Link changes and their cost','S2','event'),
 ('恢复器、分割器与分支','Restorer and branch comparisons','S3','joint branch observed'),
 ('训练背景与交互','Context for interaction training','S4','background'),
 ('工程增补与独立复核','Additional coverage and checks','H12','support confirm'),
 ('多尺度训练','Multiscale training','H13','multiscale'),
 ('锚点约束','Anchor protection','H16','guard'),
 ('共同漏检和缺口','Shared misses and gaps','H17','complement'),
 ('大坝场址','Dam site','H18','dam'),
 ('退化、倍率与分配','Degradation and scale','H19','factor_grid noise grid_allocation transfer_support'),
 ('匹配和几何约束','Matching and geometric constraints','S5','coherent certified closure envelope negative sharp frontier relay'),
 ('复核位置与覆盖','Review locations and coverage','S6','inspection'),
 ('新场景与光学配对','New sites and optical pairs','S7','capture exchange optical'),
 ('公开权重迁移','Published checkpoints','S8','csbsr specialist'),
 ('上游更新与再拟合','Refitting after upstream changes','S9','refit'),
 ('同等复核负担','Matched review load','S10','workload'),
 ('最近匹配与上界','Nearest matching and bounds','S11','nearest rooted'),
 ('路径积分损失','Integrated route loss','S12','integral'),
 ('折外预测与轮换对照','Held-out and rotated training','S13','cross'),
 ('单帧复核上限','Hard per-frame limits','S14','allowance'),
 ('激光路面与矢量','Laser and vector branches','S15','laser'),
 ('更换参考标注','Alternative annotations','S16','rater'),
]
KIND=[('逐种子','Seeds'),('汇总','Summary'),('差异与检验','Effects'),('分配记录','Allocations'),('专题','Other')]
PREFIX={name:i for i,(*_,keys) in enumerate(GROUPS) for name in keys.split()}
def classify(rel):
    name=rel.split('.')[0]
    base=name.removeprefix('paired_').removeprefix('expanded_tests_')
    def matches(key):
        return base==key or base.startswith((key+'_',key+'/'))
    options=[k for k in PREFIX if matches(k)]
    if not options:raise ValueError(rel)
    idx=PREFIX[max(options,key=len)]
    if '/' in rel:kind=3
    elif base.endswith('_seeds'):kind=0
    elif base.endswith(('_summary','_mean')):kind=1
    elif name.startswith(('paired_','expanded_tests_')) or base.endswith(('_effects','_contrasts','_swaps')):kind=2
    else:kind=4
    return idx,kind

@contextlib.contextmanager
def library(archive=None):
    if archive:
        with zipfile.ZipFile(archive) as z:
            keys=[i.filename.removeprefix('CrackPath/') for i in z.infolist() if i.filename.startswith('CrackPath/')]
            if len(keys)!=len(set(keys)):raise ValueError('Duplicate names')
            yield sorted(keys),lambda path:z.read('CrackPath/'+path)
    else:
        paths=sorted(f.relative_to(ROOT).as_posix() for f in (ROOT/FOLDER).rglob('*') if f.is_file())
        def read(path):
            f=(ROOT/path).resolve()
            if not f.is_relative_to(ROOT):raise ValueError(path)
            return f.read_bytes()
        yield paths,read

def series(keys):
    return [p[len(FOLDER):] for p in keys if p.startswith(FOLDER) and p.endswith(('.csv','.csv.gz'))]
def records(get,name):
    data=get(FOLDER+name)
    source=gzip.GzipFile(fileobj=io.BytesIO(data)) if name.endswith('.gz') else io.BytesIO(data)
    return io.TextIOWrapper(source,encoding='utf-8-sig',newline=''),len(data),hashlib.sha256(data).hexdigest()

META=('experiment','scope','ds','method','seed','budget','stratum','arm','mode','metric','contrast','A','B','sensor','grid','kind','source','target','stage')
def index(keys,get):
    result=[]
    for name in series(keys):
        stream,size,h=records(get,name)
        with stream:
            rows=csv.reader(stream)
            columns=next(rows)
            assert columns and len(set(columns))==len(columns) and all(columns),name
            track={columns.index(k):set() for k in META if k in columns}
            n=0
            for n,r in enumerate(rows,1):
                assert len(r)==len(columns),(name,n)
                for i,v in track.items():
                    if len(v)<41 and r[i]:v.add(r[i])
            assert n,name
            values={columns[i]:sorted(v) for i,v in track.items() if 0<len(v)<=40 and max(map(len,v))<=64}
            idx,kind=classify(name)
            result.append([name,idx,kind,n,columns,values,size,h])
    assert result
    return result

def generate(keys,get):
    rows=index(keys,get)
    data=dict(groups=[x[:3] for x in GROUPS],kinds=KIND,files=rows)
    buf=io.StringIO(newline='')
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow(['relative_path','主题','topic','资料','kind','reference','rows','columns','bytes','sha256','fields','levels_json'])
    for name,i,k,n,cols,v,b,h in rows:
        zh,en,source,_=GROUPS[i]
        writer.writerow([FOLDER+name,zh,en,*KIND[k],source,n,len(cols),b,h,' '.join(cols),json.dumps(v,ensure_ascii=False,separators=(',',':'))])
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    template=get(TEMPLATE).decode('utf-8-sig').replace('\r\n','\n')
    assert template.count('@@DATA@@')==1
    print(len(rows),'tables',sum(r[3] for r in rows),'physical data rows',len(set(r[1] for r in rows)),'topics')
    return {PAGE:template.replace('@@DATA@@',payload).encode('utf-8'),LIST:buf.getvalue().encode('utf-8-sig')}

def query(keys,get,args):
    options=series(keys)
    table=args.name
    aliases=[p for p in options if p in [table,table+'.csv',table+'.csv.gz']]
    if len(aliases)!=1:raise ValueError('Use an exact table path below results/stats/. See --list.')
    name=aliases[0]
    filters={}
    for expr in args.where or []:
        key,eq,value=expr.partition('=')
        if not eq or not key or key in filters:raise ValueError(expr)
        filters[key]=value
    stream,_,h=records(get,name)
    with io.TextIOWrapper(io.BytesIO(get(LIST)),encoding='utf-8-sig',newline='') as f:
        entry,=[r for r in csv.DictReader(f) if r['relative_path']==FOLDER+name]
    if entry['sha256']!=h:raise ValueError('SHA-256 mismatch for '+name)
    with stream:
        reader=csv.DictReader(stream)
        cols=args.fields.split(',') if args.fields else reader.fieldnames
        if len(set(cols))!=len(cols):raise ValueError('Duplicate columns')
        bad=(set(cols)|set(filters))-set(reader.fieldnames)
        if bad:raise ValueError('Unknown fields '+str(sorted(bad)))
        target=csv.writer(sys.stdout,lineterminator='\n')
        if not args.json:target.writerow(cols)
        found=0
        for r in reader:
            if all(r[k]==v for k,v in filters.items()):
                row={k:r[k] for k in cols}
                if args.json:print(json.dumps(row,ensure_ascii=False))
                else:target.writerow(row.values())
                found+=1
                if args.limit and found>=args.limit:break
    if not found:raise SystemExit('No matching data rows')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',nargs='?',help='relative statistics table path without .csv or .csv.gz')
    p.add_argument('--archive',type=Path)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--verify',action='store_true')
    g.add_argument('--build',action='store_true')
    g.add_argument('--list',nargs='?',const='',metavar='SUBSTRING',help='find by name or field')
    p.add_argument('--where',nargs='+',metavar='FIELD=VALUE',help='exact text, joined by AND')
    p.add_argument('--fields',help='comma-separated field names')
    p.add_argument('--limit',type=int,default=20,help='20 rows by default, zero for all')
    p.add_argument('--json',action='store_true',help='one JSON object per line, strings unchanged')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    if a.limit<0 or (a.archive and a.build):p.error('Invalid option')
    if a.name and (a.verify or a.build or a.list is not None):p.error('Use one mode at a time')
    if not a.name and (a.where or a.fields or a.json):p.error('Choose one table first')
    with library(a.archive) as (keys,get):
        if a.build or a.verify:
            for name,b in generate(keys,get).items():
                if a.verify:
                    assert get(name)==b,name
                else:
                    path=ROOT/name
                    path.parent.mkdir(exist_ok=True,parents=True)
                    path.write_bytes(b)
            print('Verified' if a.verify else 'Created',LIST,PAGE)
        elif a.name:query(keys,get,a)
        else:
            part=(a.list or '').casefold()
            with io.TextIOWrapper(io.BytesIO(get(LIST)),encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):
                    if part in ' '.join(r[k] for k in ('relative_path','主题','topic','fields')).casefold():
                        print(r['relative_path'][len(FOLDER):],r['rows'],r['columns'],r['reference'],sep='\t')
if __name__=='__main__':main()
