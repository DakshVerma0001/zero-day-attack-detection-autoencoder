"""Publication style for IEEE two-column papers (single column 3.5 in, double column 7.16 in)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SINGLE_COL, DOUBLE_COL = 3.5, 7.16

# Validated categorical order (adjacent-pair CVD-safe); assign in this order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
TEXT, TEXT_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def use_paper_style() -> None:
    plt.rcParams.update({
        # STIX ships with matplotlib and matches the Times body text of IEEE templates.
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": TEXT_MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 2,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save_figure(fig, path_stem: Path) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path_stem.with_suffix(f".{ext}"))
    plt.close(fig)
