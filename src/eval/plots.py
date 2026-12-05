from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.plotting import DOUBLE_COL, SERIES, save_figure, use_paper_style
from .summary import MACRO


def per_class_bars(summary: pd.DataFrame, models: list[str], threshold: str, path_stem: Path) -> None:
    use_paper_style()
    models = [m for m in models if m in set(summary["model"])]
    classes = sorted(set(summary["unseen_class"]) - {MACRO}) + [MACRO]
    width = 0.8 / len(models)
    fig, axes = plt.subplots(2, 1, figsize=(DOUBLE_COL, 4.2), sharex=True)
    for ax, (metric, label) in zip(axes, [("auroc", "AUROC"), ("dr", f"Detection rate @ {threshold}")]):
        for i, model in enumerate(models):
            sub = summary[(summary["model"] == model) & (summary["threshold"] == threshold)]
            sub = sub.set_index("unseen_class").reindex(classes)
            x = np.arange(len(classes)) + (i - (len(models) - 1) / 2) * width
            ax.bar(x, sub[f"{metric}_mean"], width, yerr=sub[f"{metric}_std"].fillna(0),
                   color=SERIES[i], label=model.replace("_", " "), error_kw={"elinewidth": 0.6, "capsize": 1})
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.02)
    axes[1].set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    axes[0].legend(ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save_figure(fig, path_stem)
