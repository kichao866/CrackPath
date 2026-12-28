"""Compile the existing read-only enumerator with two extra result columns. No source overwritten."""
from pathlib import Path
import os,shlex,subprocess,sys,sysconfig,tempfile
SRC=Path(__file__).resolve().parent
def build():
    source=(SRC/'subset_paths.cpp').read_text()
    def update(a,b):
        nonlocal source
        assert source.count(a)==1,a
        source=source.replace(a,b)
    update('PYBIND11_MODULE(_subset_paths,m){','\n#include "frontier_solve.cpp"\nPYBIND11_MODULE(_frontier,m){\n  m.def("solve",&solve_frontier);')
    update('plans,8','plans,10')
    update('double cover=0.;','double cover=0.;\n    int positive=0,negative=0,pi=0,ni=0;\n    check(np<=24 && nn<=12, "route cap exceeded");')
    update('wrong+=linked;continue;', 'wrong+=linked;negative|=int(linked)<<ni++;continue;')
    update('cover+=r;connected+=linked&&r>=.70;','cover+=r;connected+=linked&&r>=.70;positive|=int(linked&&r>=.70)<<pi++;')
    update('array<double,8> row','array<double,10> row')
    update('double(fp),double(fn)}};', 'double(fp),double(fn),double(positive),double(negative)}};')
    update('val+toggle*8','val+toggle*10')
    update('FP and FN.','FP, FN, linked positive and negative bitsets.')
    includes=shlex.split(subprocess.check_output([sys.executable,'-m','pybind11','--includes'],text=True))
    cv=shlex.split(subprocess.check_output(['pkg-config','--cflags','opencv4'],text=True))
    ext=sysconfig.get_config_var('EXT_SUFFIX')
    with tempfile.TemporaryDirectory(dir=SRC) as d:
        file=Path(d)/'compiled.cpp';file.write_text(source)
        out=Path(d)/('_frontier'+ext)
        subprocess.run([os.getenv('CXX','g++'),'-O3','-DNDEBUG','-std=c++17','-fPIC','-shared','-I'+str(SRC),*includes,*cv,str(file),'-o',str(out),'-lopencv_imgproc','-lopencv_core'],check=True)
        out.replace(SRC/out.name)
        print('Built',out.name)
if __name__=='__main__':build()
