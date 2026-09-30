"""Booktabs LaTeX tables without the jinja2 dependency that ``DataFrame.to_latex`` requires."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

_ESCAPE = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}


def _escape(value) -> str:
    text = f"{value:,}" if isinstance(value, int) else str(value)
    return "".join(_ESCAPE.get(ch, ch) for ch in text)


def write_latex_table(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    align = "l" + "r" * (df.shape[1] - 1)
    lines = [
        r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
        " & ".join(_escape(c) for c in df.columns) + r" \\", r"\midrule",
    ]
    lines += [" & ".join(_escape(v.item() if hasattr(v, "item") else v) for v in row) + r" \\"
              for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")
