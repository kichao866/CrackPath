"""Give each seed a fresh process. exchange_eval clears GPU visibility before the CPU part."""
import os,sys,subprocess
from pathlib import Path
def run():
    root=Path(__file__).resolve().parents[1]
    for s in (42,3407,2026):
        print('Additional acquisition',s,flush=True)
        subprocess.run([sys.executable,'-u','-c',f'from exchange_eval import run;run({s},True,False,5)'],
             cwd=root,env={**os.environ,'PYTHONPATH':str(root/'code'),'CP_PROTOCOL':'2'},check=True)
if __name__=='__main__':run()
