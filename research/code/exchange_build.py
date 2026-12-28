from pathlib import Path
import os,shlex,subprocess,sys,sysconfig,tempfile
def build():
    src=Path(__file__).resolve().parent
    includes=shlex.split(subprocess.check_output([sys.executable,'-m','pybind11','--includes'],text=True))
    cv=shlex.split(subprocess.check_output(['pkg-config','--cflags','opencv4'],text=True))
    with tempfile.TemporaryDirectory(dir=src) as d:
        out=Path(d)/('_exchange'+sysconfig.get_config_var('EXT_SUFFIX'))
        subprocess.run([os.getenv('CXX','g++'),'-O3','-DNDEBUG','-std=c++17','-fPIC','-shared',*includes,*cv,
            str(src/'exchange.cpp'),'-o',str(out),'-lopencv_imgproc','-lopencv_core'],check=True)
        out.replace(src/out.name)
        print(out.name)
if __name__=='__main__':build()
