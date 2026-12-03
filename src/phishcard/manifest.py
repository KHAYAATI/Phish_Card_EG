"""Data provenance and integrity manifest.

Dates: ``documentation_date`` is the date this manifest was produced. The actual
download date is NOT inferable from the files and is recorded as ``unknown`` unless
the user supplies it in config.yaml. File-system modification times are recorded
separately and must not be confused with download dates.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
from pathlib import Path

import pandas as pd

from .utils import md5_file, save_json, sha256_file


def count_csv_rows(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        header = f.readline().decode("utf-8", errors="replace")
        n = sum(1 for _ in f)
    return n, len(next(csv.reader([header])))


def file_record(path: Path, registry_entry: dict, documentation_date: str) -> dict:
    st = os.stat(path)
    rec = {
        "dataset": registry_entry.get("dataset"),
        "local_filename": path.name,
        "source_url": registry_entry.get("source_url"),
        "doi": registry_entry.get("doi") or "none",
        "version": registry_entry.get("version") or "unknown",
        "download_date": registry_entry.get("download_date") or "unknown",
        "documentation_date": documentation_date,
        "filesystem_mtime_utc": dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(),
        "size_bytes": st.st_size,
        "sha256": sha256_file(path),
        "md5": md5_file(path),
    }
    if path.suffix.lower() == ".csv":
        rec["rows"], rec["columns"] = count_csv_rows(path)
    elif path.suffix.lower() == ".arff":
        data_lines = 0
        attrs = 0
        in_data = False
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("%"):
                    continue
                if s.lower().startswith("@attribute"):
                    attrs += 1
                elif s.lower().startswith("@data"):
                    in_data = True
                elif in_data:
                    data_lines += 1
        rec["rows"], rec["columns"] = data_lines, attrs
    elif path.name.startswith("SMSSpamCollection"):
        with open(path, encoding="utf-8", errors="replace") as f:
            rec["rows"] = sum(1 for l in f if l.strip())
        rec["columns"] = 2
    expected_md5 = registry_entry.get("expected_md5", {}).get(path.name)
    if expected_md5:
        rec["expected_md5"] = expected_md5
        rec["md5_matches_reference"] = rec["md5"] == expected_md5
    return rec


def build_raw_manifest(data_dir, registry: dict, documentation_date: str, out_dir) -> pd.DataFrame:
    data_dir = Path(data_dir)
    rows = []
    for key, entry in registry.items():
        for fname in entry["files"]:
            p = data_dir / fname
            if not p.exists():
                rows.append({"dataset": entry["dataset"], "local_filename": fname,
                             "status": "MISSING"})
                continue
            r = file_record(p, entry, documentation_date)
            r["status"] = "ok"
            rows.append(r)
    df = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "raw_manifest.csv", index=False)
    save_json(rows, out_dir / "raw_manifest.json")
    return df
