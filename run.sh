#!/usr/bin/env bash
# Linux: one command for everything.   bash run.sh          bash run.sh --test = a short test of the whole program
# The first start installs the libraries. After a stop, start the same command again and it continues.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
python steps/install.py
python main.py "$@"
