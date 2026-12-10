"""Project paths and experiment configuration.

Paths resolve from the repository root so the same code runs locally, on Colab and on Kaggle.
Point ``XTRIAGE_<DATASET>_DIR`` (e.g. ``XTRIAGE_UNSW_NB15_DIR=/kaggle/input/unsw-nb15``) at the
folder holding the raw CSVs when they are not stored inside the repository.
"""
from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
CLEAN_DIR = ROOT / "data" / "clean"
SPLIT_DIR = ROOT / "data" / "splits"
RESULTS_DIR = Path(os.environ.get("XTRIAGE_RESULTS_DIR", ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("XTRIAGE_FIGURES_DIR", ROOT / "figures"))


@dataclass
class DatasetConfig:
    dataset: str
    raw_dir: str
    label_col: str
    benign_label: str
    drop_cols: list[str]
    categorical_cols: list[str]
    shortcut_cols: list[str]
    seeds: list[int]
    train_file_candidates: list[str] = field(default_factory=list)
    binary_label_col: str | None = None
    drop_shortcuts: bool = True
    val_frac: float = 0.15
    # Datasets without an official partition get one fixed stratified train/test split.
    test_frac: float | None = None
    split_seed: int | None = None
    # When True, a fold's test set holds every flow of the unseen class, not only its test share:
    # the class is excluded from training anyway, and tiny classes (e.g. Heartbleed) need every flow.
    unseen_from_all_sources: bool = False
    corr_threshold: float = 0.98
    max_categories: int = 20
    min_category_freq: float = 0.001
    clip_value: float = 10.0

    @property
    def raw_path(self) -> Path:
        override = os.environ.get(f"XTRIAGE_{self.dataset.upper()}_DIR")
        return Path(override) if override else ROOT / self.raw_dir

    def save(self, path: Path) -> None:
        """Store the config together with the exact library versions that produced a result."""
        from importlib.metadata import PackageNotFoundError, version

        env = {"python": platform.python_version()}
        for pkg in ("numpy", "pandas", "scikit-learn", "pyarrow", "matplotlib"):
            try:
                env[pkg] = version(pkg)
            except PackageNotFoundError:
                env[pkg] = None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**asdict(self), "environment": env}, indent=2))


def load_config(dataset: str) -> DatasetConfig:
    return DatasetConfig(**json.loads((CONFIG_DIR / f"{dataset}.json").read_text()))
