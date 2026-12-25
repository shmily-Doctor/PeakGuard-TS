"""
Portable path configuration for the PeakGuard-TS repository.
Resolves REPO_ROOT automatically from file location or PEAKGUARD_ROOT env var.
"""

import os
from pathlib import Path


def get_repo_root() -> Path:
    env_root = os.environ.get("PEAKGUARD_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


REPO_ROOT = get_repo_root()
PROJECT_ROOT = REPO_ROOT
DATA_DIR = REPO_ROOT / "data"
MASKS_DIR = DATA_DIR / "masks"
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
RESULTS_DIR = REPO_ROOT / "results"
DASHBOARD_DIR = REPO_ROOT / "dashboard"
FIGURES_DIR = REPO_ROOT / "figures"
DOCS_DIR = REPO_ROOT / "docs"
TESTS_DIR = REPO_ROOT / "tests"


def configure_pypots_home() -> None:
    """Redirect PyPOTS/TSDB cache to data/cache for portable runs."""
    cache_home = DATA_DIR / "cache"
    cache_home.mkdir(parents=True, exist_ok=True)
    os.environ["USERPROFILE"] = str(cache_home)
    os.environ["HOME"] = str(cache_home)
