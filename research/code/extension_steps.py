"""Stages following frontier. The printed plan always expands to argument vectors.
No shell evaluation. Late model protocols refer to the historical proof by digest
in a new study, never to the original evaluation images or numerical findings.
"""
from pathlib import Path
import sys
# These stages create new records, including their own timings and program hashes.
COMMANDS={
'coherent':"""
coherent_lock plan
coherent_build
coherent_lock seal
coherent_eval
coherent_stats
coherent_verify --write
""",
'before_acquisition':"""
background_lock design
background_labels
background_lock fit
background_fit
background_lock seal
background_eval main
background_stats main
certified_lock design
extension_steps envelope
certified_build
certified_check
certified_lock seal
certified_eval main
certified_stats main
certified_replay seal
certified_replay main
closure_lock plan seal
closure_score main
closure_patch --write
closure_stats2 main
negative_lock plan freeze
negative_build
negative test
negative main
negative_stats main
csbsr_public trial
csbsr_public source
csbsr_public lock
""",
'after_acquisition':"""
background_eval extra
background_stats all
background_replay --write
background_verify --signs --write
certified_eval extra
certified_stats all
certified_replay extra
certified_verify --signs --write
closure_score extra
closure_stats2 all
closure_verify
negative extra
negative_stats all
negative_verify
relay --write
csbsr_public test
csbsr_stats
csbsr_verify
""",
'refit':"""
refit_lock design labels
refit_queue {gpu} pairs
refit_lock fit
refit_queue {gpu} fit
refit_lock completion
refit_queue {gpu} forest
refit_lock seal
refit_queue {gpu} eval
refit_stats
refit_replay --write
refit_verify --signs --write
refit_check --write
refit_cache finish
""",
'inspection':"""
inspection_lock design
inspection_build
inspection_lock seal
inspection_eval
inspection_stats
inspection_verify --signs --write
inspection_cases --write
extension_steps workload
workload --write
inspection_view
inspection_view --verify
""",
'integral':"""
integral_lock design
integral_build
integral_test --source --write
integral_lock fit
integral_queue {gpu} train
integral_lock seal
integral_queue {gpu} evaluate
integral_stats
integral_verify --signs --write
integral_check --write
""",
'cross':"""
cross_lock design base
cross_queue {gpu} source
cross_verify --sources
cross_lock labels
cross_queue {gpu} examples
cross_lock fit
cross_queue {gpu} train
cross_lock seal
cross_queue {gpu} evaluate
cross_stats
cross_verify --signs --write
cross_check --write
rater_index --fetch --write
rater_cases {gpu}
rater_score
rater_stats --write
rater_overlay --write
rater_verify --write
rater_joint --write
""",
'laser':"""
laser_lock design screen
laser_fetch tmp/laser
laser_decode amend unpack features vote confirm clean
laser_eval seal
laser_eval 42
laser_eval 3407
laser_eval 2026
laser_stats
laser_check
laser_recompute
laser_precision --write --signs
""",
'allowance':"""
allowance_lock design
allowance_build
allowance_test --write
allowance_lock seal
allowance_eval
allowance_stats
allowance_check
allowance_recompute
allowance_verify --write --signs
""",
}
# Exact witnesses in the submitted study include coordinates, immutable locks,
# particular misses and selected IDs. Check them against the delivered records.
ARCHIVE="""
sharp
nearest_verify --raster
nearest_resolution
rooted_verify --raster
rooted_certificate --solve
laser_resolve --raw
laser_exact --raw --solve
cvm_reader --verify
rater_reader --verify
"""
def followup(stage,gpu,py):
    for line in COMMANDS.get(stage,'').format(gpu=gpu).splitlines():
        if line.strip():yield py(*line.split())
def lock(which,create=True):
    from journal_lock import bind,SEEDS
    root=Path('results/audit')
    if which=='envelope':
        p=root/'certified/envelope_plan.json'
        return bind(p,['code/envelope_plan.json',p.parent/'design.json'],
                    'Opportunity bound under geometric certificates',create)
    if which=='workload':
        p=root/'inspection/workload_plan.json'
        files=['code/workload_plan.json',p.parent/'validated.json']
        files.extend(f'results/{part}certified/{s}/images.csv.gz' for part in ('','acquisition/') for s in SEEDS)
        return bind(p,files,'Exploratory post-inspection workload comparisons',create)
    raise KeyError(which)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable Python assertions')
    if sys.argv[1]=='archive':
        from common import subprocess,ROOT
        for line in ARCHIVE.strip().splitlines():
            name,*args=line.split()
            subprocess.run([sys.executable,'-u',ROOT/'code'/(name+'.py'),*args],check=True)
    else:
        print(lock(sys.argv[1],'--verify' not in sys.argv))
