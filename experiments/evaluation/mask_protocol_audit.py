# -*- coding: utf-8 -*-
"""
DSH mask-protocol assertion audit.

Reads saved R3 mask .npz files (mask_2d + blocks_json), counts the number of
simultaneously dropped stations per shared outage window, and asserts that every
window lies in the protocol range:
    min_k = ceil(0.4 * S),  max_k = floor(0.6 * S)
(BeijingAir S=12 -> 5..7; Electricity S=20 -> 8..12).

Also reports the realized masked rate and fails with non-zero exit code if any
window violates the protocol. Outputs JSON next to this file.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
ROOT = AUDIT_DIR.parents[1]  # Desktop/论文

MASK_SETS = [
    # (key, mask_dir, dataset, S, archived_expected_fail)
    ("BeijingAir_strict57", ROOT / "02_数据与预处理" / "processed" / "masks_v4_strict_5_7", "BeijingAir", 12, False),
    ("BeijingAir_legacy_4_8", ROOT / "02_数据与预处理" / "processed" / "masks", "BeijingAir", 12, True),
    ("Electricity", ROOT / "02_数据与预处理" / "processed_electricity" / "masks", "Electricity", 20, False),
    ("BeijingAir_v4_copy", ROOT / "03_代码与实验" / "results_v4" / "masks", "BeijingAir", 12, False),
]


def window_station_counts(blocks_json, S):
    blocks = json.loads(str(blocks_json))
    by_win = {}
    for b in blocks:
        by_win.setdefault(int(b["window_id"]), set()).add(int(b["station"]))
    return {w: sorted(s) for w, s in by_win.items()}


def main():
    report = {"protocol": "min_k=ceil(0.4*S), max_k=floor(0.6*S)", "datasets": {}, "failures": []}
    for key, mask_dir, ds_name, S, archived in MASK_SETS:
        if not mask_dir.exists():
            continue
        min_k = math.ceil(0.4 * S)
        max_k = math.floor(0.6 * S)
        files = sorted(mask_dir.glob("R3_L*_seed*.npz"))
        if not files:
            continue
        ds_rep = report["datasets"].setdefault(key, {
            "S": S, "expected_k_range": [min_k, max_k], "mask_dir": str(mask_dir),
            "files_checked": 0, "windows_checked": 0, "k_distribution": {},
            "realized_rate_range": [1.0, 0.0], "pass": True, "details": [],
            "archived_legacy": archived
        })
        k_counter = Counter()
        bad_windows = []
        for f in files:
            d = np.load(f, allow_pickle=True)
            mask = d["mask_2d"]
            blocks_json = d["blocks_json"]
            by_win = window_station_counts(blocks_json, S)
            # realize windows may be truncated at T; blocks_json only lists selected windows
            for wid, stations in by_win.items():
                k = len(stations)
                k_counter[k] += 1
                ds_rep["windows_checked"] += 1
                if k < min_k or k > max_k:
                    bad_windows.append({"file": f.name, "window_id": wid, "k": k})
            rate = float(mask.mean())
            ds_rep["realized_rate_range"][0] = min(ds_rep["realized_rate_range"][0], rate)
            ds_rep["realized_rate_range"][1] = max(ds_rep["realized_rate_range"][1], rate)
            ds_rep["files_checked"] += 1
        ds_rep["k_distribution"] = {str(k): v for k, v in sorted(k_counter.items())}
        if bad_windows:
            ds_rep["pass"] = False
            ds_rep["details"] = bad_windows[:10]
            n_bad = sum(v for k, v in k_counter.items() if k < min_k or k > max_k)
            ds_rep["n_out_of_protocol_windows"] = n_bad
            ds_rep["fraction_out_of_protocol"] = round(n_bad / max(1, ds_rep["windows_checked"]), 4)
            if not archived:
                report["failures"].append(f"{key}: {n_bad}/{ds_rep['windows_checked']} windows outside {min_k}-{max_k}")
        else:
            ds_rep["n_out_of_protocol_windows"] = 0
            ds_rep["fraction_out_of_protocol"] = 0.0
    report["verdict"] = "PASS" if not report["failures"] else "FAIL"
    out = AUDIT_DIR / "20261224_dsh_mask_protocol_audit.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote {out}")
    return 0 if not report["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
