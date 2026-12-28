"""Minimal environment capture, excluding hostnames, process names, tokens and GPU identifiers."""
from common import *
import sys,platform,importlib.metadata as metadata
def run():
    import torch
    if Path('tmp/pdfdeps').is_dir():sys.path.insert(0,str(ROOT/'tmp/pdfdeps'))
    libs={}
    for line in Path('code/requirements.txt').read_text().splitlines():
        if '==' in line:
            name,asked=line.split('==')
            libs[name]=metadata.version(name)
    def cmd(args):return subprocess.check_output(args,text=True).strip()
    cpu=[k.split(':',1)[1].strip() for k in Path('/proc/cpuinfo').read_text().splitlines() if k.startswith('model name')]
    device=[]
    for i in range(torch.cuda.device_count()):
        p=torch.cuda.get_device_properties(i)
        device.append(dict(name=p.name,major=p.major,minor=p.minor,multiprocessors=p.multi_processor_count,vram_bytes=p.total_memory))
    def control(name):
        f=Path('/sys/fs/cgroup')/name
        if not f.exists():return None
        return f.read_text().strip()
    env=dict(utc=time.strftime('%F %T',time.gmtime()),log_offset_hours=round((time.mktime(time.localtime())-time.mktime(time.gmtime()))/3600,1),
      python=platform.python_version(),system=platform.system(),kernel=platform.release(),machine=platform.machine(),
      compiled_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=device,
      driver=cmd(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).splitlines()[0],
      compiler=cmd(['g++','--version']).splitlines()[0],opencv_cpp=cmd(['pkg-config','--modversion','opencv4']),
      processor=cpu[0],cpu_limit=control('cpu.max'),memory_limit_bytes=control('memory.max'),packages=libs,
      disk_bytes=shutil.disk_usage(ROOT).total,shared_gpu=True,
      timing='Cohort-level elapsed wall time on shared GPUs. No exclusivity claim.',
      amp_segmentation='bfloat16',amp_sr='float16',float32_tf32=True)
    write_json('config/environment.json',env)
    print('captured',len(device),'devices,',len(libs),'dependencies',env['processor'],env['log_offset_hours'],flush=True)
if __name__=='__main__':run()
