#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python results/verify.py

