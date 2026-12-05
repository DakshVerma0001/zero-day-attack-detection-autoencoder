from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR  # noqa: E402
from src.eval.summary import MACRO  # noqa: E402

METRICS = {"auroc": "AUROC", "auprc": "AUPRC", "dr": "Detection rate", "fpr": "FPR", "f1": "F1", "precision": "Precision"}

st.set_page_config(page_title="Phase 2 baselines", layout="wide")
st.title("Zero-day baselines")

runs = sorted(p.parent.name for p in (RESULTS_DIR / "phase2").glob("*/summary.csv"))
if not runs:
    st.warning("No results found. Run `python scripts/run_phase2.py --dataset <name>` first.")
    st.stop()

dataset = st.sidebar.selectbox("Dataset", runs)
summary = pd.read_csv(RESULTS_DIR / "phase2" / dataset / "summary.csv")
raw = pd.read_csv(RESULTS_DIR / "phase2" / dataset / "raw_results.csv")

thresholds = sorted(summary["threshold"].unique())
threshold = st.sidebar.selectbox("Threshold", thresholds, index=thresholds.index("p95") if "p95" in thresholds else 0)
metric = st.sidebar.selectbox("Metric", list(METRICS), format_func=METRICS.get)
models = st.sidebar.multiselect("Models", sorted(summary["model"].unique()), default=sorted(summary["model"].unique()))

sub = summary[(summary["threshold"] == threshold) & summary["model"].isin(models)]
mean = sub.pivot(index="unseen_class", columns="model", values=f"{metric}_mean")
std = sub.pivot(index="unseen_class", columns="model", values=f"{metric}_std")
order = [c for c in mean.index if c != MACRO] + [MACRO]
mean, std = mean.loc[order], std.loc[order]

st.subheader(f"{METRICS[metric]} per unseen class ({threshold})")
st.bar_chart(mean.drop(index=MACRO))
table = mean.map("{:.3f}".format) + " ± " + std.fillna(0).map("{:.3f}".format)
st.dataframe(table, use_container_width=True)

st.subheader("Cost")
cost = raw[raw["model"].isin(models)].groupby("model")["fit_time"].agg(["mean", "std"]).round(2)
st.dataframe(cost.rename(columns={"mean": "fit seconds (mean)", "std": "fit seconds (std)"}), use_container_width=True)
