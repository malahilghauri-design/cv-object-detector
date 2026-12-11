#!/bin/bash
# Run the whole project: video generation, pipeline, figures,
# whitepaper and dashboard. Uses the project venv if it exists.
set -e
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
else
  PY=python3
fi
$PY run.py
