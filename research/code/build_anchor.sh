#!/usr/bin/env bash
set -eu
g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared $(python -m pybind11 --includes) $(pkg-config --cflags opencv4) code/anchor_links.cpp -o "code/_anchor_links$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')" -lopencv_imgproc -lopencv_core
