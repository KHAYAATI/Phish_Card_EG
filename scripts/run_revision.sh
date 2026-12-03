#!/usr/bin/env bash
# Revision analyses (after run_full_chain.sh). Same seeds and splits as the main run.
set -e
cd "$(dirname "$0")/.."
python scripts/run_all.py --mode full --steps xai_audit
python scripts/run_all.py --mode full --steps operational
