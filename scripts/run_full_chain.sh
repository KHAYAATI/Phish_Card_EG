#!/bin/bash
# Full experiment chain (paper results). Every step/seed is deterministic and writes its own
# outputs, so the chain can be interrupted and resumed in any order (seed-wise merging).
# In the build environment it was executed in parts (see README, section 3).
cd "$(dirname "$0")/.."
set -e
R="python3 scripts/run_all.py --mode full"
$R --steps files manifest audit_uci audit_sms audit_tx
$R --steps uci uci_dup sms
$R --steps ulb
for s in 0 1 2 3 4; do $R --steps ieee --seeds $s; done
for s in 0 1 2 3 4; do $R --steps paysim --seeds $s; done
$R --steps figures derived_manifest
python3 paper/make_paper_assets.py
echo CHAIN_DONE
