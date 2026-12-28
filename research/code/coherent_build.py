"""Build the new route test against the earlier immutable region contraction."""
from pathlib import Path
import os,shlex,subprocess,sys,sysconfig,tempfile
SRC=Path(__file__).resolve().parent
def build():
    source=(SRC/'subset_paths.cpp').read_text().split(' // For a snap point,')[0]
    assert source.rstrip().endswith('adj(links.begin(),links.end());')
    source=source.replace('py::array_t<double> utility(', 'py::array_t<int> links_for_all(')
    source=source.replace('py::array_t<double>({plans,8})','py::array_t<int>({plans,2})')
    source=source.replace('exact U','linked route bits')
    source=source.replace('Snap ties use raster order.','Intersections use all matches.')
    source+=(SRC/'coherent.cpp').read_text()
    includes=shlex.split(subprocess.check_output([sys.executable,'-m','pybind11','--includes'],text=True))
    cv=shlex.split(subprocess.check_output(['pkg-config','--cflags','opencv4'],text=True))
    ext=sysconfig.get_config_var('EXT_SUFFIX')
    with tempfile.TemporaryDirectory(dir=SRC) as d:
        file=Path(d)/'compiled.cpp';file.write_text(source)
        out=Path(d)/('_coherent'+ext)
        subprocess.run([os.getenv('CXX','g++'),'-O3','-DNDEBUG','-std=c++17','-fPIC','-shared','-I'+str(SRC),*includes,*cv,str(file),'-o',str(out),'-lopencv_imgproc','-lopencv_core'],check=True)
        out.replace(SRC/out.name)
        print('Built',out.name)
if __name__=='__main__':build()
