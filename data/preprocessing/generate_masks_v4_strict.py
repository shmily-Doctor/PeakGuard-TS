"""
Strict Protocol BeijingAir R3 Mask Generator (v4: strictly 5-7 of 12 stations).
Fixes the floor(0.4*12)=4 / ceil(0.6*12)=8 bug in 20261222_generate_masks.py
while keeping the original 4-8 masks untouched as R3-extended robustness masks.
"""

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_代码与实验"))
from project_config import DATA_DIR

PROC_DIR = DATA_DIR / "processed"
OLD_MASK_DIR = PROC_DIR / "masks"
NEW_MASK_DIR = PROC_DIR / "masks_v4_strict_5_7"
NEW_MASK_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024]
BLOCK_LENS = [6, 12, 24]
TARGET_RATE = 0.20


def gen_r3_strict_5_7(T: int, S: int, L: int, target_rate: float, rng: np.random.Generator):
    """Shared outage time windows where strictly 50% +/- 10% (ceil(0.4S)..floor(0.6S) = 5..7 for S=12) drop."""
    mask_2d = np.zeros((T, S), dtype=bool)
    blocks = []
    stride = L + 1
    n_slots = T // stride
    n_windows = int(round((target_rate * T * S) / (L * (S * 0.5))))
    n_windows = min(n_windows, n_slots)

    chosen_windows = np.sort(rng.choice(n_slots, size=n_windows, replace=False))
    min_k = max(1, int(np.ceil(S * 0.4)))   # 5 for S=12 (41.7%)
    max_k = min(S, int(np.floor(S * 0.6)))  # 7 for S=12 (58.3%)
    assert min_k == 5 and max_k == 7, f"Expected [5, 7] for S=12, got [{min_k}, {max_k}]"

    k_counts = {5: 0, 6: 0, 7: 0}
    for w_idx, slot in enumerate(chosen_windows):
        start = int(slot * stride)
        end = min(start + L, T)
        k = int(rng.integers(min_k, max_k + 1))
        assert 5 <= k <= 7, f"Protocol violation: k={k}"
        k_counts[k] += 1
        stations = np.sort(rng.choice(S, size=k, replace=False))
        for s in stations:
            mask_2d[start:end, s] = True
            blocks.append({"window_id": int(w_idx), "station": int(s), "start": start, "end": end})
    return mask_2d, blocks, k_counts


def main():
    data = np.load(PROC_DIR / "beijing_air_split.npz")
    test_raw = data["test_raw"]  # (T_test, 12, 11)
    T, S, _ = test_raw.shape
    obs_pm25 = ~np.isnan(test_raw[:, :, 0])
    assert S == 12, f"Expected 12 stations, got {S}"

    manifest = {
        "dataset": "BeijingAir",
        "protocol": "v4_strict_5_7",
        "formula": "min_k = ceil(0.4 * S) = 5, max_k = floor(0.6 * S) = 7",
        "seeds": SEEDS,
        "block_lens": BLOCK_LENS,
        "target_rate": TARGET_RATE,
        "masks": [],
    }

    for seed in SEEDS:
        rng = np.random.default_rng(seed + 4000)  # independent deterministic offset for v4 strict
        for L in BLOCK_LENS:
            m2d, blocks, k_counts = gen_r3_strict_5_7(T, S, L, TARGET_RATE, rng)
            eval_2d = m2d & obs_pm25

            # Hard verification on the saved mask itself
            active_rows = m2d.sum(axis=1)
            nonzero_k = active_rows[active_rows > 0]
            assert int(nonzero_k.min()) >= 5 and int(nonzero_k.max()) <= 7, (
                f"Mask audit failed for seed={seed} L={L}: k in [{nonzero_k.min()}, {nonzero_k.max()}]"
            )

            name = f"R3_L{L}_seed{seed}"
            out_npz = NEW_MASK_DIR / f"{name}.npz"
            blocks_str = json.dumps(blocks)
            np.savez_compressed(out_npz, mask_2d=m2d, eval_2d=eval_2d, blocks_json=blocks_str)
            v4_mask_dir = ROOT / "03_代码与实验" / "results_v4" / "masks"
            v4_mask_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(v4_mask_dir / f"{name}.npz", mask_2d=m2d, eval_2d=eval_2d, blocks_json=blocks_str)

            rate = float(m2d.mean())
            eval_rate = float(eval_2d.sum() / obs_pm25.sum())
            manifest["masks"].append({
                "name": name,
                "seed": seed,
                "block_len": L,
                "n_windows": sum(k_counts.values()),
                "k_distribution": k_counts,
                "k_min_verified": int(nonzero_k.min()),
                "k_max_verified": int(nonzero_k.max()),
                "mask_rate": round(rate, 5),
                "eval_rate_on_obs_pm25": round(eval_rate, 5),
            })
            print(f"  [{name}] rate={rate:.4f} eval_rate={eval_rate:.4f} k_dist={k_counts}")

    with open(NEW_MASK_DIR / "masks_v4_strict_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Saved strict 5-7 Beijing R3 masks to {NEW_MASK_DIR}")


if __name__ == "__main__":
    main()
