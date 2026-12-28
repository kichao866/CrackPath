"""Load every code path using only staged, exported inputs. No network access is permitted.
The test fails immediately if a model attempts a hidden download or requires a missing vendor file.
"""
from common import *
import gc,sys,tempfile,socket
def check():
    import torch
    from unittest.mock import patch
    torch.set_num_threads(1)
    from networks import Segment,MODELS,Objective
    from restore import restore_model
    from facs.losses import EdgeNetwork
    def forbidden(*args,**kw):raise RuntimeError('unexpected network access during offline smoke test')
    report={}
    with patch.object(socket.socket,'connect',forbidden),patch.object(socket.socket,'connect_ex',forbidden),torch.inference_mode():
        for kind in MODELS:
            model=Segment(kind,pretrain=True).eval()
            edge=EdgeNetwork() if kind=='facs' else None
            objective=Objective(kind,edge)
            record=dict(parameters=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
            if kind in ('unet','unetpp','fpn','deeplab','segformer'):
                y=torch.zeros((1,3,512,512),dtype=torch.float32)
                direct=model(y);prob,features=model(y,features=True)
                assert direct.shape==(1,1,512,512) and features.shape==(1,4,16,16)
                assert torch.isfinite(features).all() and torch.isfinite(prob).all()
                delta=float((direct-prob).abs().max())
                assert delta<1e-5,delta
                record['feature_route_max_error']=delta
            report[kind]=record
            print(kind,record,flush=True)
            del model,edge,objective;gc.collect()
        for kind in ('real','swin'):
            model=restore_model(kind,'cpu')
            report[kind]=dict(parameters=sum(p.numel() for p in model.parameters()))
            print(kind,report[kind],flush=True)
            del model;gc.collect()
    assert len(report)==11
    write_json('results/audit/standalone_models.json',report)
def isolated():
    from new_experiment import init
    with tempfile.TemporaryDirectory(dir='tmp',prefix='offline_model_check_') as tmp:
        stage=ROOT/tmp/'CrackPath';init(stage,links=True)
        subprocess.run(['bash','-c','set -eu; source code/activate.sh; python code/models_smoke.py --inside'],
           cwd=stage,env=dict(os.environ,PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=''),check=True)
        shutil.copyfile(stage/'results/audit/standalone_models.json','results/audit/standalone_models.json')
if __name__=='__main__':
    if '--inside' in sys.argv:check()
    else:isolated()
