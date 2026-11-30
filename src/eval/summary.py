from __future__ import annotations

import pandas as pd

METRICS = ["dr", "fpr", "precision", "f1", "auroc", "auprc"]
MACRO = "Macro avg"


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "model", "threshold"]
    macro = raw.groupby(keys + ["seed"])[METRICS].mean().reset_index().assign(unseen_class=MACRO)
    both = pd.concat([raw, macro], ignore_index=True)
    out = both.groupby(keys + ["unseen_class"])[METRICS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def pivot(summary: pd.DataFrame, metric: str, threshold: str, models: list[str], sep: str = r"\textpm{}") -> pd.DataFrame:
    sub = summary[(summary["threshold"] == threshold) & summary["model"].isin(models)]
    cell = sub.assign(cell=sub[f"{metric}_mean"].map("{:.3f}".format) + sep
                      + sub[f"{metric}_std"].fillna(0).map("{:.3f}".format))
    table = cell.pivot(index="unseen_class", columns="model", values="cell")
    order = [c for c in table.index if c != MACRO] + [MACRO]
    return table.loc[order, [m for m in models if m in table.columns]].reset_index()
