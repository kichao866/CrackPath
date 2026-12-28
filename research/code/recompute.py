"""Recreate all image metrics and both directions of the route table from original labels.
The released scorer is run a second time from archived binary outputs, independent
of any training, threshold selection or table summarization. This is a replay of
the scorer, not an alternative definition. Use --trial, no flags for incremental
runs, or --final after the whole raw-result inventory has been reconciled.
"""
from common import *
from raw import evaluate_rows,rounded,FIELDS
from metrics import binary,skeleton,Reference,reference
from predictions import Reader
from operations import make_graph,apply
from group_union import whole_rows
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from collections import Counter
from zipfile import ZipFile
import csv,gzip,zstandard,cv2,argparse,sys,multiprocessing
cv2.setNumThreads(0)
STORE=Path('results/audit/recomputed')
AUDIT=Path('results/audit/integrity')
INVENTORY=Path('results/audit/recomputed.json')
MAIN='segformer_x4_plain_real'
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def source_stamp():
    return {f:sha('code/'+f) for f in ('raw.py','common.py','metrics.py','paths.cpp','predictions.py','recompute.py','operations.py')}
def decode_dev(row,rgb,record,reader,seed,level):
    # Two developmental runs predate the per-folder mask writer. Recover their original
    # decisions from fixed image pairs, never using current graph weights.
    pair=Path('cache/pairs')/f'segformer_{seed}_x4_plain_real'/(row['id']+'.zst')
    data=zstandard.ZstdDecompressor().decompress(pair.read_bytes())
    assert data[:5]==b'CPv01'
    p,q=np.frombuffer(data,dtype='uint8',count=2*512**2,offset=5).reshape(2,512,512)
    f,h=np.frombuffer(data,dtype='<f2',offset=5+2*512**2).reshape(2,4,16,16).astype('float32')
    graph,regions,a,b=make_graph(p,q,f,h,degrade(rgb,row['id']),level)
    assert len(graph['nodes'])==int(record['n_nodes']) and len(graph['edges'])==int(record['n_edges'])
    masks={k:reader.read(row['id'],k) for k in ['bicubic','real','union','closing','geometry']}
    assert np.array_equal(a,masks['bicubic']) and np.array_equal(b,masks['real'])
    for k in ['crackpath','pair','independent']:
        flags=int(record['bits_'+k]);assert flags>>len(graph['nodes'])==0
        masks[k]=apply(a,regions,flags)
    return masks
def grouped(folder):
    with gzip.open(folder/'images.csv.gz','rt',newline='') as f:
        for uid,part in groupby(csv.DictReader(f),key=lambda r:r['id']):yield uid,list(part)
def load_index(folder,key):
    with gzip.open(folder/(key+'.csv.gz'),'rt',newline='') as f:
        return {r['id']:r for r in csv.DictReader(f)}
def single(task):
    f,trial=task
    check=read_json(f);folder=Path(check['folder']);area=folder.parts[1];seed=int(folder.name)
    assert folder.resolve().is_relative_to(ROOT/'results')
    cfg=read_json(folder/'complete.json')
    t0=time.monotonic()
    status=STORE/f.name
    signature=dict(raw=check['sha256'],program=STAMP,source=area)
    if area in ['dev','dev2','dense']:
        parent=Path('results/main')/MAIN/str(seed)
        signature['main_masks']=sha(parent/'masks.zst')
    if not trial and status.exists():
        old=read_json(status)
        if old['signature']==signature:return old
    for fn,expected in check['sha256'].items():
        assert sha(folder/fn)==expected,(folder,fn)
    entries=ORIGINAL if area=='whole' else REFERENCE
    native=area in ('whole','uav_native','sensor_full','sensor_native','capture_full')
    counts=Counter()
    gt_hash=hashlib.sha256();paths_hash=hashlib.sha256()
    with ExitStack() as stack:
        if area=='uav_native':
            ref=load_index(folder,'index')
            store=stack.enter_context(ZipFile(folder/'predictions.zip'))
        else:
            source=parent if area in ['dev','dev2','dense'] else folder
            masks=stack.enter_context(Reader(source))
            if area in ['dev','dev2']:decisions=load_index(folder,'decisions')
        path_stream=stack.enter_context(gzip.open(folder/'paths.csv.gz','rb'))
        header=path_stream.readline()
        assert header==(','.join(FIELDS)+'\n').encode()
        paths_hash.update(header)
        for uid,rows in grouped(folder):
            row=entries[uid]
            rgb,y=read_pair(row,native=native)
            gt_hash.update(uid.encode()+b'\0');gt_hash.update(np.packbits(y,bitorder='little').tobytes())
            if area in ['dev','dev2']:
                cases=decode_dev(row,rgb,decisions[uid],masks,seed,cfg['threshold'])
            elif area=='uav_native':
                cases={}
                for r in rows:
                    k=r['method']
                    raw=store.read(ref[uid][k+'_file'])
                    z=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
                    assert z.shape==y.shape and z.max()<=1
                    cases[k]=z
            else:
                cases={}
                for r in rows:
                    key=r['path_key']
                    a=cases.get(key)
                    if a is None:a=masks.read(uid,r['method'])
                    cases[r['method']]=a
            assert list(cases)==[r['method'] for r in rows]
            obj=reference(y) if area!='dense' else Reference(binary(y),skeleton(y),48,1128)
            values,routes,*_=evaluate_rows(row,rgb,y,cases,rows[0]['method'],ref_override=obj)
            for v,stored in zip(values,rows,strict=True):
                assert v.keys()==stored.keys()
                for k,a in v.items():
                    z=str(rounded(a,9))
                    if z!=stored[k]:raise ValueError((folder,uid,v['method'],k,z,stored[k]))
                counts['unique_masks']+=int(v['method']==v['path_key'])
            output=routes.encode()
            if path_stream.read(len(output))!=output:raise ValueError(('route text mismatch',folder,uid))
            paths_hash.update(output)
            counts.update(images=1,rows=len(rows),paths=routes.count('\n'))
            if trial and counts['images']>=trial:break
        if not trial:
            assert not path_stream.read(1),folder
            assert counts['images']==check['images']
            assert counts['rows']==check['checked_rows']
            assert counts['unique_masks']==check['unique_masks']
            assert counts['paths']==check['stored_paths']
    record=dict(folder=str(folder),signature=signature,**dict(counts),seconds=time.monotonic()-t0,
         truth_digest=gt_hash.hexdigest(),decoded_path_table_sha256=paths_hash.hexdigest(),exact=True)
    if not trial:write_json(status,record)
    return record
def run():
    global REFERENCE,ORIGINAL,STAMP
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trial',type=int,default=0,metavar='IMAGES')
    cli.add_argument('--workers',type=int,default=5)
    cli.add_argument('--final',action='store_true')
    cli.add_argument('--areas',nargs='+')
    args=cli.parse_args()
    assert args.trial>=0 and 1<=args.workers<=12 and not (args.final and (args.areas or args.trial))
    files=sorted(AUDIT.glob('*.json'))
    if args.areas:files=[f for f in files if Path(read_json(f)['folder']).parts[1] in args.areas]
    assert files
    conf=Path('results/audit/confirmation.json')
    primary=select(['val','dev','test','external'])
    have_extra=any(Path(read_json(f)['folder']).parts[1] in ('confirmatory','multiscale_confirm','guard_confirm','complement_confirm','sensor_full','sensor_native') for f in files)
    REFERENCE={r['id']:r for r in primary+(read_json(conf) if have_extra else [])}
    if any(Path(read_json(f)['folder']).parts[1]=='dam' for f in files):
        dam=read_json('results/audit/dam_manifest.json')
        assert not any(r['id'] in REFERENCE for r in dam)
        REFERENCE.update({r['id']:r for r in dam})
    if any(Path(read_json(f)['folder']).parts[1] in ('acquisition','capture_full') for f in files):
        additions=read_json('results/audit/capture_index.json')
        assert not any(r['id'] in REFERENCE for r in additions)
        REFERENCE.update({r['id']:r for r in additions})
    ORIGINAL={r['id']:dict(r,ds='CRACK500_full',split='test') for r in whole_rows()}
    STAMP=source_stamp()
    STORE.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    output=[]
    def priority(f):
        cat=read_json(f)['folder'].split('/')[1]
        return ({'main':0,'whole':1,'dense':2,'dev':3,'dev2':4,'uav_native':5}.get(cat,6),f.name)
    files.sort(key=priority)
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for j,v in enumerate(pool.map(single,((f,args.trial) for f in files)),1):
            print(j,len(files),v['folder'],v['rows'],v['paths'],round(v['seconds'],2),round(time.monotonic()-t,2),flush=True)
            output.append(v)
    summary=dict(folders=len(files),**{k:sum(z[k] for z in output) for k in ('images','rows','unique_masks','paths')})
    if args.final:
        x=read_json('results/audit/integrity_summary.json')
        assert (summary['folders'],summary['rows'],summary['paths'])==(x['folders'],x['checked_rows'],x['stored_paths'])
        assert len(list(STORE.glob('*.json')))==len(files)
        write_json(INVENTORY,dict(summary,program=STAMP,parts={f.name:sha(STORE/f.name) for f in files}))
    print('recomputed',summary,flush=True)
if __name__=='__main__':run()
