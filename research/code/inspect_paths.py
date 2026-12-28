"""Look up a case by image ID without CUDA or original data. Examples:
python code/inspect_paths.py --examples break --route 0
python code/inspect_paths.py --examples false --event new_false --json
python code/inspect_paths.py SZCrack_external_798 --budget 50 --policy budget --route 0
python code/inspect_paths.py SZCrack_external_798 --method geometry --mask out.png
Run --help for options. Forward rows point from GT to the prediction. The 'pred'
rows describe separate paths from the prediction skeleton to GT. Raw CSV values
are preserved exactly. When a forward row has negative=1, only the endpoints and
connection state are meaningful. Zero gaps and coverage there are placeholders.
"""
import argparse,base64,csv,gzip,hashlib,json,struct,sys,zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=ROOT/'results/cases'
EVENTS=(('broken','recovered','new_break','connected'),('apart','new_false','removed','false'))
def rows(path,uid):
    """Stream rows; no need to load the full path table."""
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf-8-sig',newline='') as f:
        rd=csv.reader(f);head=next(rd)
        i=head.index('id')
        for values in rd:
            if values[i]==uid:yield dict(zip(head,values))
def single(sequence,context):
    matches=list(sequence)
    if len(matches)!=1:raise ValueError(f'{context}: found {len(matches)} records, expected 1')
    return matches[0]
def png(path,data,w,h,expected=None):
    if path.suffix.lower()!='.png':raise ValueError('--mask needs a new PNG filename')
    if len(data)!=(w*h+7)//8:raise ValueError('Length mismatch')
    decode=[bytes((v>>i)&1 for i in range(8)) for v in range(256)]
    binary=b''.join(map(decode.__getitem__,data))[:w*h]
    if expected and hashlib.blake2b(binary,digest_size=16).hexdigest()!=expected:raise ValueError('Mask content mismatch')
    binary=binary.replace(b'\x01',b'\xff')
    raw=b''.join(b'\0'+binary[y*w:(y+1)*w] for y in range(h))
    def chunk(tag,buf):
        return struct.pack('>I',len(buf))+tag+buf+struct.pack('>I',zlib.crc32(tag+buf))
    with path.open('xb') as out:
        out.write(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,0,0,0,0))+
            chunk(b'IDAT',zlib.compress(raw,7))+chunk(b'IEND',b''))
def save_mask(folder,uid,key,sample,output):
    if sample:
        png(output,base64.b64decode(sample['masks'][key]['mask'],validate=True),512,512)
        return
    index=folder/'mask_index.csv.gz'
    if not index.exists():raise ValueError('No stored mask in this result folder')
    x=single((r for r in rows(index,uid) if r['key']==key),'Mask index')
    w,h=int(x['width']),int(x['height'])
    with (folder/'masks.zst').open('rb') as f:
        f.seek(int(x['offset']));block=f.read(int(x['bytes']))
    try:
        from compression import zstd
        data=zstd.decompress(block)
    except ImportError:
        try:import zstandard
        except ImportError:raise ValueError('Install zstandard or use Python 3.14+ to extract a full-release mask')
        data=zstandard.ZstdDecompressor().decompress(block,max_output_size=(w*h+7)//8)
    png(output,data,w,h,x['blake2b_128'])
def get(args):
    sample=None
    folder=args.folder or ROOT/'results/main/segformer_x4_plain_real'/str(args.seed)
    if args.examples:
        if args.id or args.folder or args.seed!=3407:raise ValueError('--examples uses only the five illustrated images at seed 3407')
        sample=json.loads((SAMPLES/'path_examples.json').read_text(encoding='utf-8'))['cases'][args.examples]
        uid=sample['id']
    else:
        if not args.id:raise ValueError('Specify IMAGE_ID or --examples')
        uid=args.id
    def find(n):
        return rows(SAMPLES/f'example_{n}.csv' if sample else folder/f'{n}.csv.gz',uid)
    alloc=None
    if args.budget is not None:
        if args.method:raise ValueError('Choose either --method or --budget')
        policy=args.policy or 'budget'
        alloc=single((r for r in find('allocation') if r['experiment']==args.experiment and
                r['policy']==policy and int(r['budget'])==args.budget),'Budget assignment')
        method=alloc['used_method']
    else:
        if args.policy or args.experiment!='policies':raise ValueError('Please provide --budget')
        method=args.method or 'crackpath'
    images=list(find('images'))
    if not images:raise ValueError('Unknown image ID for this run')
    record=single((r for r in images if r['method']==method),'Method, available: '+', '.join(r['method'] for r in images))
    key=record['path_key']
    if alloc and key!=alloc['chosen_path_key']:raise ValueError('Inconsistent budget assignment')
    if sample and key!=sample['alias'][method]:raise ValueError('Example map mismatch')
    width=int(record['width_px'])
    results=[]
    for r in find('paths'):
        if r['key']!=key:continue
        if args.direction!='both' and r['direction']!=args.direction:continue
        if args.route is not None and int(r['route'])!=args.route:continue
        event=None
        if r['direction']=='gt':
            event=EVENTS[int(r['negative'])][int(r['state'])]
        if args.event and event!=args.event:continue
        start,end=map(int,[r['start_flat'],r['end_flat']])
        results.append(dict(event=event,xy_a=[start%width,start//width],xy_b=[end%width,end//width],raw=r))
    if args.route is not None and not results:raise ValueError('No row matches this route/direction/event')
    if args.mask:save_mask(folder,uid,key,sample,args.mask)
    return dict(image=record,allocation=alloc,paths=results)
def display(result):
    x=result['image'];a=result['allocation']
    print(x['id'],x['ds'],x['split'],f"method={x['method']} path_key={x['path_key']}")
    if a:print(' '.join(k+'='+v for k,v in a.items() if k in ('experiment','policy','budget','restored')))
    print(' '.join(k+'='+(x[k] or 'NA') for k in ['iou','dice','apls','connected','false_link','new_break','fp','fn','utility']))
    print('paths',len(result['paths']))
    for entry in result['paths']:
        r=entry['raw']
        print(r['direction'],r['route'],entry['event'] or 'reverse',entry['xy_a'],entry['xy_b'],
            'same_group='+r['endpoint_match'] if r['direction']=='gt' else '',
            ('coverage='+r['coverage']+' gap_px='+r['max_gap']) if r['negative']=='0' else '',
            'APLS='+r['apls_score'] if r['negative']!='1' else '')
def cli():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('id',nargs='?',metavar='IMAGE_ID')
    p.add_argument('--examples',choices=['trace','connect','break','false','miss'])
    p.add_argument('--seed',type=int,default=3407,choices=[42,3407,2026])
    p.add_argument('--folder',type=Path,help='alternate raw result directory, including seed')
    p.add_argument('--method')
    p.add_argument('--budget',type=int,choices=[0,25,50,75,100])
    p.add_argument('--policy',help='e.g. budget, random, direct_gain, or S1G1D0 for --experiment factors')
    p.add_argument('--experiment',default='policies',choices=['policies','factors'])
    p.add_argument('--direction',default='gt',choices=['gt','pred','both'])
    p.add_argument('--event',choices=EVENTS[0]+EVENTS[1])
    p.add_argument('--route',type=int,help='zero-based index within a direction')
    p.add_argument('--json',action='store_true')
    p.add_argument('--mask',type=Path,help='write only to a new PNG file')
    args=p.parse_args()
    try:
        result=get(args)
        if args.json:print(json.dumps(result,indent=2))
        else:display(result)
    except (KeyError,OSError,ValueError) as exc:p.error(str(exc))
if __name__=='__main__':cli()
