"""
Automated Integrity, Mask-Protocol, and Dashboard Regression Tests for PeakGuard-TS.
Run from repository root:
  python -X utf8 tests/verify_core_results.py
"""

import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "dashboard"))

from project_config import MASKS_DIR, RESULTS_DIR, SRC_DIR, DASHBOARD_DIR  # noqa: E402
from metrics import aggregate_pooled_from_raw  # noqa: E402

EXPECTED_PLUG_SHA = "6c4afadf5030055f20e5660fe99fe7b82f44ffc4938d91ab81b79a72df769f72"


def test_plugin_sha():
    sha = hashlib.sha256((SRC_DIR / "cs_peak_plug.py").read_bytes()).hexdigest()
    assert sha == EXPECTED_PLUG_SHA, f"Plugin SHA mismatch: {sha} != {EXPECTED_PLUG_SHA}"
    print(f"[PASS] Frozen src/cs_peak_plug.py SHA-256 verified: {sha[:16]}...")


def test_mask_protocol_assertions():
    bj_files = sorted((MASKS_DIR / "beijing_strict_5_7").glob("R3_L*_seed*.npz"))
    assert len(bj_files) == 9, f"Expected 9 Beijing strict 5-7 masks, found {len(bj_files)}"
    for fp in bj_files:
        m2d = np.load(fp)["mask_2d"]
        nz = m2d.sum(axis=1)
        nz = nz[nz > 0]
        assert int(nz.min()) >= 5 and int(nz.max()) <= 7, f"{fp.name} violated [5,7]: [{nz.min()},{nz.max()}]"
    print(f"[PASS] BeijingAir strict R3 masks ({len(bj_files)} files): all outage hours in [5, 7] stations.")

    el_files = sorted((MASKS_DIR / "electricity_8_12").glob("R3_L*_seed*.npz"))
    assert len(el_files) == 9, f"Expected 9 Electricity 8-12 masks, found {len(el_files)}"
    for fp in el_files:
        m2d = np.load(fp)["mask_2d"]
        nz = m2d.sum(axis=1)
        nz = nz[nz > 0]
        assert int(nz.min()) >= 8 and int(nz.max()) <= 12, f"{fp.name} violated [8,12]: [{nz.min()},{nz.max()}]"
    print(f"[PASS] Electricity R3 masks ({len(el_files)} files): all outage hours in [8, 12] clients.")


def test_audited_results_match_raw():
    bj_raw = pd.read_csv(RESULTS_DIR / "beijing" / "20261224_v4_beijing_strict57_raw.csv")
    primary = pd.read_csv(RESULTS_DIR / "v4_audited" / "20261225_v4_primary_table.csv")

    bj_sub = bj_raw[(bj_raw["regime"] == "R3") & (bj_raw["block_len"].isin([12, 24])) & (bj_raw["threshold"] == "P95")]
    agg = aggregate_pooled_from_raw(bj_sub).set_index("model")
    p_bj = primary[primary["dataset"] == "BeijingAir"].set_index("model")

    for m in ["SAITS_Vanilla", "SAITS_+C1+C2", "SAITS_+C1+C2+C3", "Linear", "ImputeFormer", "StemGNN"]:
        assert abs(float(agg.loc[m, "Micro_F1"]) - float(p_bj.loc[m, "MicroF1"])) < 1e-3, f"MicroF1 mismatch on {m}"
        assert abs(float(agg.loc[m, "PeakBias_weighted"]) - float(p_bj.loc[m, "PeakBias"])) < 0.05, f"PeakBias mismatch on {m}"
    print("[PASS] BeijingAir v4 raw results reconcile with audited v4_primary_table.csv (MicroF1 & peak-weighted PeakBias).")


def test_dashboard_standalone_pipeline():
    import app as pg_app

    df = pd.read_csv(DASHBOARD_DIR / "demo.csv")
    cols = [c for c in df.columns if c != "timestamp"]
    site_df, sync_df = pg_app.detect_missing_blocks(df[cols], sync_min_sites=4)
    assert len(site_df) == 8 and len(sync_df) == 3
    imps = pg_app.run_online_imputers(df[cols], ["Linear", "LOCF", "Mean", "Cross-Site KNN"])
    assert len(imps) == 4 and all(not v.isna().any().any() for v in imps.values())
    md = pg_app.build_diagnostic_markdown("demo.csv", site_df, sync_df, "Site_01", 239.0, imps, df["Site_01"])
    assert "PeakGuard-TS V2.0" in md
    print("[PASS] Standalone dashboard/app.py pipeline verified on dashboard/demo.csv.")


def test_p0_unified_and_val_selection():
    p0 = pd.read_csv(RESULTS_DIR / "v4_audited" / "20261226_p0_unified_primary.csv")
    el_p95 = p0[(p0["dataset"] == "Electricity") & (p0["threshold"] == "P95")].set_index("model")
    assert abs(float(el_p95.loc["KNN", "MacroF1"]) - 0.1413) < 1e-3, "Electricity P95 KNN MacroF1 mismatch"
    assert abs(float(el_p95.loc["SAITS_Tuned_+CS-PeakPlug", "MacroF1"]) - 0.0890) < 1e-3, "Electricity P95 Tuned+Plug MacroF1 mismatch"

    vs = pd.read_csv(RESULTS_DIR / "v5_selection" / "20261225_val_selection_summary.csv")
    assert len(vs) == 24, f"Expected 24 val-selection summary rows, got {len(vs)}"
    bj_mcar = vs[(vs["dataset"] == "BeijingAir") & (vs["threshold"] == "P95") & (vs["selection_criterion"] == "Val_MCAR_MAE")].iloc[0]
    bj_r3 = vs[(vs["dataset"] == "BeijingAir") & (vs["threshold"] == "P95") & (vs["selection_criterion"] == "Val_R3_MAE")].iloc[0]
    assert float(bj_r3["test_MicroF1_mean"]) - float(bj_mcar["test_MicroF1_mean"]) > 0.09
    print("[PASS] P0 unified Layer-3 (P95/P90 active-site Macro-F1) & 24-row validation-selection tables verified.")


def test_p1_v030_results():
    p1_dir = RESULTS_DIR / "v6_p1"
    cells = pd.read_csv(p1_dir / "20261226_p1a_5x10_cells.csv")
    decomp = pd.read_csv(p1_dir / "20261226_p1a_variance_decomp.csv")
    assert len(cells) == 1320 and len(decomp) == 144, f"Unexpected P1-A shapes: {len(cells)}, {len(decomp)}"

    emp = pd.read_csv(p1_dir / "20261226_p1b_beijing_empirical_summary.csv")
    assert len(emp) == 80, f"Unexpected P1-B summary rows: {len(emp)}"

    coh = pd.read_csv(p1_dir / "20261226_p1c_electricity_cohorts_summary.csv")
    e60 = coh[(coh["cohort"] == "Expanded_60_1_60") & (coh["threshold"] == "P95")].set_index("model")
    assert abs(float(e60.loc["KNN", "MicroF1"]) - 0.3083) < 1e-3
    assert abs(float(e60.loc["KNN", "MacroF1"]) - 0.1888) < 1e-3
    assert abs(float(e60.loc["SAITS_Tuned_+CS-PeakPlug", "MicroF1"]) - 0.2244) < 1e-3
    print("[PASS] P1 (v0.3.0) 5x10 variance decomp, Beijing empirical outages, and Electricity 60-client cohorts verified.")


def main():
    test_plugin_sha()
    test_mask_protocol_assertions()
    test_audited_results_match_raw()
    test_p0_unified_and_val_selection()
    test_p1_v030_results()
    test_dashboard_standalone_pipeline()
    print("\nALL PEAKGUARD-TS REPOSITORY CHECKS PASSED.")


if __name__ == "__main__":
    main()
