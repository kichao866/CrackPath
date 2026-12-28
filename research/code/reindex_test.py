"""Re-run raw data processing from the retained originals in a separate workspace.
Skip downloads and do not alter any released data or results.
"""
from common import *
from new_experiment import init
import tempfile,sys
def check():
    space(12)
    with tempfile.TemporaryDirectory(dir='tmp',prefix='reindex_') as tmp:
        stage=ROOT/tmp/'CrackPath'
        init(stage,raw=True,links=True)
        assert not (stage/'data/ready').exists()
        cmd='set -eu; source code/activate.sh; python code/bootstrap.py check data whole; python code/group_union.py verify; python code/verify_release.py --inputs'
        print(cmd,flush=True)
        subprocess.run(['bash','-c',cmd],cwd=stage,env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH=''),check=True)
        report={}
        for fname in ['manifest.json','exclusions.json','uav_unlabeled.json','before_orientation_audit.json','before_registration.json','counts.json','whole.json']:
            f=Path('data/index')/fname
            src=read_json(f);dst=read_json(stage/f)
            identical=src==dst
            if fname=='whole.json':
                key=lambda x:x['id']
                assert sorted(src,key=key)==sorted(dst,key=key)
            else:assert identical,f
            report[fname]=dict(count=len(src),ordered_equal=identical)
            print(fname,report[fname],flush=True)
        write_json('results/audit/reindex_test.json',report)
if __name__=='__main__':check()
