"""Choose one variant per (seed, unseen class) on validation data and build the ablation tables."""
from __future__ import annotations

import pandas as pd
from scipy.stats import wilcoxon

FOLD = ["seed", "unseen_class"]
FACTORS = ["kind", "depth", "latent", "scoring", "ensemble"]
SCORES = ["auroc", "auprc", "dr", "fpr"]
IFOREST = "isolation_forest"


def _autoencoders(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["variant"] != IFOREST]


def pick_by_known_attacks(val: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Fold k is selected on the mean validation AUROC over the known attack classes, k excluded."""
    rows = []
    for seed, group in _autoencoders(val).groupby("seed"):
        for k in classes:
            criterion = group[group["val_class"] != k].groupby("variant")["val_auroc"].mean()
            rows.append({"seed": seed, "unseen_class": k, "variant": criterion.idxmax(),
                         "val_auroc": criterion.max()})
    return pd.DataFrame(rows)


def pick_by_benign_loss(test: pd.DataFrame) -> pd.DataFrame:
    """Label-free alternative: the candidate that reconstructs benign validation flows best."""
    ae = _autoencoders(test)
    ae = ae[(ae["scoring"] == "mse") & ~ae["ensemble"].astype(bool)]
    best = ae.loc[ae.groupby("seed")["benign_val_loss"].idxmin(), ["seed", "variant"]]
    return ae[FOLD].drop_duplicates().merge(best, on="seed")


def pick_oracle(test: pd.DataFrame) -> pd.DataFrame:
    """Upper bound that reads test AUROC. Diagnostic only, never a reported detector."""
    ae = _autoencoders(test).reset_index(drop=True)
    return ae.loc[ae.groupby(FOLD)["auroc"].idxmax(), FOLD + ["variant"]]


def take(test: pd.DataFrame, picks: pd.DataFrame, name: str) -> pd.DataFrame:
    return test.merge(picks[FOLD + ["variant"]], on=FOLD + ["variant"]).assign(model=name)


def final_results(val: pd.DataFrame, test: pd.DataFrame, baseline: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    picks = pick_by_known_attacks(val, sorted(test["unseen_class"].unique()))
    rows = [
        take(test, picks, "proposed"),
        test[test["variant"] == f"{baseline}-mse"].assign(model="plain_ae"),
        test[test["variant"] == IFOREST].assign(model=IFOREST),
        take(test, pick_by_benign_loss(test), "benign_loss_selection"),
        take(test, pick_oracle(test), "oracle_upper_bound"),
    ]
    return pd.concat(rows, ignore_index=True), picks


def _compare(rows: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Paired over unseen classes, each class averaged over seeds first."""
    a = rows.groupby("unseen_class")["auroc"].mean()
    diff = a - reference.groupby("unseen_class")["auroc"].mean().loc[a.index]
    changed = diff.abs() > 1e-12
    return {"delta_auroc": diff.mean(), "wins": int((diff > 1e-12).sum()), "classes": len(diff),
            "wilcoxon_p": wilcoxon(diff).pvalue if changed.any() else 1.0}


def stepwise_ablation(test: pd.DataFrame, final: pd.DataFrame, baseline: str, threshold: str = "p95") -> pd.DataFrame:
    """Change one component of the baseline at a time, then compare the validation-selected model."""
    at = test[test["threshold"] == threshold]
    arch = baseline.split("-", 1)[1]
    steps = {
        "Plain AE (baseline)": f"{baseline}-mse",
        "Denoising AE": f"denoising-{arch}-mse",
        "Variational AE": f"vae-{arch}-mse",
        "Mahalanobis score": f"{baseline}-maha",
        "IForest ensemble": f"{baseline}-mse+if",
    }
    frames = {name: at[at["variant"] == variant] for name, variant in steps.items()}
    frames["Proposed (validation selected)"] = final[(final["model"] == "proposed") & (final["threshold"] == threshold)]
    reference = frames["Plain AE (baseline)"]
    rows = []
    for name, frame in frames.items():
        if frame.empty:
            continue
        per_seed = frame.groupby("seed")[SCORES].mean()
        rows.append({"setting": name,
                     **{f"{m}_mean": per_seed[m].mean() for m in SCORES},
                     **{f"{m}_std": per_seed[m].std() for m in SCORES},
                     **_compare(frame, reference)})
    return pd.DataFrame(rows)


def factor_ablation(val: pd.DataFrame, test: pd.DataFrame, threshold: str = "p95") -> pd.DataFrame:
    """Mean of each factor level over all settings of the other factors, seeds and classes."""
    at = _autoencoders(test[test["threshold"] == threshold])
    ae_val = _autoencoders(val)
    rows = []
    for factor in FACTORS:
        test_means = at.groupby(at[factor].astype(str))[SCORES].mean()
        val_means = ae_val.groupby(ae_val[factor].astype(str))["val_auroc"].mean()
        rows += [{"factor": factor, "level": level.removesuffix(".0"), "val_auroc": val_means.loc[level],
                  **means.to_dict()} for level, means in test_means.iterrows()]
    return pd.DataFrame(rows)
