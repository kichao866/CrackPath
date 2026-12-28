"""Download only the authors' semantic / instance annotation package. No training on this collection."""
from common import *
from confirm_fetch import get,DEST
ITEM=(17274707,'Damage Segmentaion.zip',359401957,'f193ad7c45c7a7ee31786562513f76ce')
def obtain():
    DEST.mkdir(parents=True,exist_ok=True)
    info=get(ITEM)
    info.update(authors=['Vahidreza Gharehbaghi','Jian Li'],doi='10.5281/zenodo.17274707',license='CC BY 4.0')
    write_json('results/audit/dam_archive.json',info)
    return info
if __name__=='__main__':print(obtain())
