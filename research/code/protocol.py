"""Protocol 1 is the original development model. Protocol 2 uses auxiliary impact supervision."""
import os
from pathlib import Path
PROTOCOL=int(os.environ.get('CP_PROTOCOL','2'))
assert PROTOCOL in (1,2)
REVISION=PROTOCOL==2
RUN_ROOT=Path('runs/crackpath2' if REVISION else 'runs/crackpath')
DIAG_ROOT=Path('results/diagnostics2' if REVISION else 'results/diagnostics')
DEV_ROOT='dev2' if REVISION else 'dev'
def search_file():return RUN_ROOT/'search.json'
