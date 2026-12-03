#!/bin/bash
# Second half of the chain (re-ordered so that the multimodal IEEE-CIS runs finish first).
cd "$(dirname "$0")/.."
set -e
R="python3 scripts/run_all.py --mode full"
for s in 0 1 2 3 4; do $R --steps ieee --seeds $s; done
for s in 1 2 3 4; do $R --steps paysim --seeds $s; done
$R --steps figures derived_manifest
echo CHAIN_DONE
