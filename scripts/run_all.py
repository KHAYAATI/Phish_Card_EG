"""Command-line driver:  python scripts/run_all.py --mode quick|full [--steps ...]"""
import argparse
import os
import sys

# use all logical CPUs but two (threads must be set before NumPy / scikit-learn are imported)
_N = str(max(1, (os.cpu_count() or 2) - 2))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _N)
os.environ.setdefault("PHISHCARD_N_JOBS", _N)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phishcard import pipeline as P  # noqa: E402
from phishcard import pipeline_extra as PX  # noqa: E402

STEPS = ["files", "manifest", "audit_uci", "audit_sms", "audit_tx", "uci", "uci_dup", "sms", "ulb",
         "paysim", "ieee", "xai_audit", "operational", "revision_figures", "figures", "derived_manifest"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=None)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--profile", default=None, help="paper (default) or extended")
    ap.add_argument("--steps", nargs="*", default=STEPS)
    ap.add_argument("--seeds", nargs="*", type=int, default=None,
                    help="run only these seeds (results are merged into existing files)")
    a = ap.parse_args()
    ctx = P.Ctx(ROOT, mode=a.mode, data_dir=a.data_dir, profile=a.profile)
    if a.seeds is not None:
        ctx.seeds = a.seeds
    fns = {"files": P.check_files, "manifest": P.step_manifest, "audit_uci": P.step_audit_uci,
           "audit_sms": P.step_audit_sms, "audit_tx": P.step_audit_tx, "uci": P.step_uci,
           "uci_dup": P.step_uci_dup_leakage, "sms": P.step_sms, "ulb": P.step_ulb,
           "paysim": P.step_paysim, "ieee": P.step_ieee, "figures": P.step_all_figures,
           "derived_manifest": P.step_derived_manifest,
           "xai_audit": PX.step_xai_audit, "operational": PX.step_operational,
           "revision_figures": PX.step_revision_figures}
    for s in a.steps:
        print(f"===== step {s} =====", flush=True)
        with P.timer(s):
            fns[s](ctx)
