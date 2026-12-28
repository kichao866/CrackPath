"""Compile the threshold sweep for training and verification. No weights or input data required."""
from pathlib import Path
import os,shlex,subprocess,sys,sysconfig,tempfile
SRC=Path(__file__).resolve().parent
def build():
    source=(SRC/'integral.cpp').read_text()
    includes=shlex.split(subprocess.check_output([sys.executable,'-m','pybind11','--includes'],text=True))
    cv=shlex.split(subprocess.check_output(['pkg-config','--cflags','opencv4'],text=True))
    ext=sysconfig.get_config_var('EXT_SUFFIX')
    with tempfile.TemporaryDirectory(dir=SRC) as d:
        file=Path(d)/'compiled.cpp';file.write_text(source)
        out=Path(d)/('_integral'+ext)
        subprocess.run([os.getenv('CXX','g++'),'-O3','-DNDEBUG','-std=c++17','-fPIC','-shared','-I'+str(SRC),*includes,*cv,str(file),'-o',str(out),'-lopencv_imgproc','-lopencv_core'],check=True)
        out.replace(SRC/out.name)
        print('Built',out.name)
if __name__=='__main__':build()
