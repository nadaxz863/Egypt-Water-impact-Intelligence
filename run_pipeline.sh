#!/usr/bin/env bash
# Rebuild everything from the raw CSVs (about 2 minutes on a laptop). Stages are separate because each is slow on small machines.
set -e
python -m src.data.prep
for s in yield production electricity assemble; do python -m src.models.train $s; done
python -m src.models.report
python -m pytest -q tests
