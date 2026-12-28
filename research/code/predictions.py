"""Lossless compact prediction store. One independent checksummed Zstandard frame per distinct mask.
Use: python code/predictions.py RESULT_FOLDER IMAGE_ID METHOD OUTPUT.png
Requires only NumPy, pandas, zstandard and Pillow. No original input or GPU is necessary.
"""
from pathlib import Path
import numpy as np
import zstandard as zstd
import hashlib,gzip,csv
def compress(mask):
    a=np.packbits(mask.reshape(-1),bitorder='little')
    return zstd.ZstdCompressor(level=5,write_checksum=True).compress(a)
def decode(block,h,w,expected=None):
    n=h*w
    raw=zstd.ZstdDecompressor().decompress(block,max_output_size=(n+7)//8)
    assert len(raw)==(n+7)//8
    a=np.unpackbits(np.frombuffer(raw,dtype='uint8'),count=n,bitorder='little').reshape(h,w)
    if expected is not None:assert hashlib.blake2b(a,digest_size=16).hexdigest()==expected
    return a
class Writer:
    def __init__(self,path,stack):
        self.path=path
        self.data=stack.enter_context((path/'masks.zst.part').open('wb'))
        self.csv=csv.writer(stack.enter_context(gzip.open(path/'mask_index.csv.gz.part','wt',compresslevel=4,newline='')))
        self.csv.writerow('id key height width offset bytes blake2b_128'.split())
        self.n=0
    def add(self,uid,blocks):
        for key,h,w,digest,block in blocks:
            self.csv.writerow((uid,key,h,w,self.data.tell(),len(block),digest))
            self.data.write(block);self.n+=1
    def finish(self):
        (self.path/'masks.zst.part').replace(self.path/'masks.zst')
class Reader:
    def __init__(self,folder):
        import pandas as pd
        self.path=Path(folder)
        img=pd.read_csv(self.path/'images.csv.gz',usecols=['id','method','path_key'])
        if not (self.path/'mask_index.csv.gz').exists():raise FileNotFoundError('No indexed masks in '+str(self.path)+'. For dense results use the matching main directory. For native UAV results open predictions.zip.')
        self.mapping={(r.id,r.method):r.path_key for r in img.itertuples(index=False)}
        idx=pd.read_csv(self.path/'mask_index.csv.gz')
        self.index={(r.id,r.key):r for r in idx.itertuples(index=False)}
        assert len(self.mapping)==len(img) and len(self.index)==len(idx)
        self.stream=(self.path/'masks.zst').open('rb')
    def read(self,uid,method):
        key=self.mapping[uid,method]
        r=self.index[uid,key]
        self.stream.seek(r.offset)
        return decode(self.stream.read(r.bytes),r.height,r.width,r.blake2b_128)
    def __enter__(self):return self
    def __exit__(self,*args):self.stream.close()
if __name__=='__main__':
    import argparse
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','id','method','output'):p.add_argument(k)
    a=p.parse_args()
    with Reader(a.folder) as f:
        m=f.read(a.id,a.method)
        file=Path(a.output)
        if file.exists():raise FileExistsError(str(file))
        Image.fromarray(m*255).save(file,format='PNG')
        print(a.id,a.method,m.shape,int(m.sum()),file)
