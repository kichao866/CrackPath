"""Recompute a stage on a disposable working copy. See README.md for inputs and time."""
from pathlib import Path
import subprocess,os,sys,csv,argparse
root=Path(__file__).resolve().parent
def call(x):
 print('\n###',x,flush=True)
 subprocess.run([sys.executable,'-B','-u']+x.split(),check=True,cwd=root,
  env={**os.environ,'PYTHONUTF8':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
def count(x,n):
 with (root/x).open(encoding='utf8') as f:rows=list(csv.DictReader(f))
 assert len(rows)==n and all(t.get('status','pass')=='pass' for t in rows),(x,len(rows),n)
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('stage',choices=['audit','regions','cuts','pixels','contact','all'])
 ap.add_argument('--workers',type=int,default=2)
 args=ap.parse_args()
 if args.stage in ['regions','all']:
  call('cooccurrence.py')
  for which in ('',' --pave'):
   call('separate.py'+which)
   call('conflicts.py'+which)
  call('verify_all.py --fresh --workers '+str(args.workers))
  count('dense_checks.csv',172)
 if args.stage in ['cuts','all']:
  call('cuts.py')
  call('cuts.py --pave')
  call('verify_cuts.py')
  count('cut_checks.csv',87)
 if args.stage in ['pixels','all']:
  for mod in ['fixed_support.py','lower_bound.py','pixels.py --fresh','terminal_test.py','verify_pixel_bounds.py --fresh','verify_support.py','figure_data.py']:
   call(mod)
  count('exact.csv',87);count('pixel_checks.csv',87)
 if args.stage in ['contact','all']:
  for mod in ['contact_cost.py --fresh --seconds 20','contact_layers.py --seconds 300','cycle_bounds.py --record','check_cycle.py']:
   call(mod)
  count('contact_cost.csv',49)
  call('optimise_contact.py --fresh --seconds 240')
  count('contact_maxsat.csv',48)
  call('matched.py --fresh')
  count('matched.csv',49)
  call('check_matched.py')
  count('matched_checks.csv',49)
  call('contact_data.py')
 if args.stage in ['audit','all']:
  for mod in ['verify_support.py','toy_tests.py','cycle_bounds.py','check_cycle.py','check_matched.py','contact_data.py']:
   call(mod)
  count('toy_checks.csv',160);count('grounding_checks.csv',14)
  count('dense_checks.csv',172);count('cut_checks.csv',87)
  count('exact.csv',87);count('pixel_checks.csv',87)
  count('contact_cost.csv',49);count('contact_maxsat.csv',48)
  count('matched.csv',49);count('matched_checks.csv',49)
 print('Stage complete',args.stage,flush=True)
if __name__=='__main__':main()
