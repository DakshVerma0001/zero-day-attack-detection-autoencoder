# Explain-then-Triage

**Explainable zero-day attack detection and unsupervised attack-family discovery.**

An autoencoder trained only on benign traffic detects unseen attacks. SHAP explains every alert.
The explanations are then validated for faithfulness and clustered, grouping unseen attacks into a
few explainable families for SOC analysts.

## Status

| Phase | UNSW-NB15 | CICIDS2017 (Engelen et al. 2021) |
|---|---|---|
| 1. Data pipeline | done | done |
| 2. Baselines | done | done |
| 3. Improved detector | done | done |
| 4. Explanations | done | done |
| 5. Explanation quality | done | done |
| 6. Explain-then-Triage | done | done |
| 7. Cross-dataset comparison | done (Phase 2 seeds pending) | done (Phase 2 seeds pending) |
| 8. Demo | — | — |

## Repository layout

```
configs/      one JSON config per dataset (seeds, split ratios, dropped columns)
dataset/      raw CSVs (not versioned)
data/clean/   cleaned flows (parquet) + metadata
data/splits/  train/val/test assignment per seed
src/          library code (config, data pipeline, utilities)
scripts/      one entry point per phase
notebooks/    Colab/Kaggle notebooks that call the scripts
results/      CSV + LaTeX tables and the config that produced them
figures/      publication figures (PDF + PNG)
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_phase1.py --dataset unsw_nb15    # ~1 min
python scripts/run_phase1.py --dataset cicids2017   # ~6 min
python scripts/run_phase2.py --dataset unsw_nb15    # baselines, 5 seeds
python scripts/run_phase2.py --dataset cicids2017
python scripts/run_phase3.py --dataset unsw_nb15    # detector sweep, resumable
python scripts/run_phase3.py --dataset cicids2017
python scripts/run_phase4.py --dataset unsw_nb15    # SHAP, LIME, per-feature error
python scripts/run_phase5.py --dataset unsw_nb15    # fidelity, stability, agreement, sanity
python scripts/run_phase6.py --dataset unsw_nb15    # alert triage by clustering explanations
python scripts/run_phase7.py                        # cross-dataset tables and figures (needs Phases 2-6)
```

Raw data is read from `dataset/UNSW_NB15/` and `dataset/CICIDS2017_corrected/`. Set
`XTRIAGE_UNSW_NB15_DIR` or `XTRIAGE_CICIDS2017_DIR` to read it from somewhere else, for example a
Kaggle input folder.

## Zero-day protocol (leave-one-attack-class-out)

For each seed s ∈ {0,…,4}, the cleaned training file is split 85/15 into train and validation,
stratified per class. For each attack class k:

| Role | Contents | Used for |
|---|---|---|
| `ae_train` | benign train | autoencoder / one-class models |
| `ae_val` | benign val | early stopping, anomaly threshold (95th/99th percentile) |
| `sup_train` | benign + all attack classes except k | supervised baselines |
| `sup_val` | benign val + known-class val | supervised model selection |
| `test` | benign test + class k only | reporting |

The scaler (signed log1p, then a z-score clipped to ±10) and the top-20 one-hot vocabulary are
fitted per seed on `ae_train` only. Correlation pruning (|ρ| > 0.98) is fitted once on the benign
flows of the training partition. It never sees test data, and every seed therefore shares one
feature set, which cross-seed explanation stability needs. Class k never touches training,
thresholds, scaling or feature selection. `scripts/run_phase1.py` checks this for every seed and
fold: 8 checks per fold, and the script aborts if any fails.

In CICIDS2017 (`"unseen_from_all_sources": true`), a fold's test set holds **all** flows of the
unseen class. The class is excluded from training either way, and tiny classes such as Heartbleed
(11 flows) need every flow. In UNSW-NB15, the test set stays within the official test file.

Later phases read the folds like this:

```python
from src.config import load_config
from src.data.splits import iter_folds
for fold in iter_folds(load_config("unsw_nb15")):
    fold.X["ae_train"], fold.X["ae_val"], fold.X["test"], fold.y["test"], fold.feature_names
```

## Phase 3: improved detector

- **Grid:** plain, denoising and variational autoencoders × encoder depth {1, 2, 3} × latent size
  {4, 8, 16}, each scored by mean squared error or by the Mahalanobis distance of the residuals, with
  and without a rank-averaged Isolation Forest ensemble (`configs/phase3.json`).
- **Selection:** for unseen class k, the variant with the highest mean validation AUROC (benign
  validation flows against validation flows of every *other* attack class). No detector trains on
  attacks, and class k and the test set play no part. This assumes some attack types are already
  known when the detector is configured, which the paper must state.
- **References:** the plain autoencoder with the Phase 2 architecture, Isolation Forest, a label-free
  selection rule (lowest benign validation loss) and a test-set oracle that is reported only as an
  upper bound.
- **Training cap:** every Phase 3 autoencoder uses at most 200,000 benign flows, so the CICIDS2017
  plain AE here is not identical to the Phase 2 run, which used all of them.
- **Statistics:** Wilcoxon signed-rank test over unseen classes (seed-averaged), exploratory
  because there are only 8–9 classes and no multiple-comparison correction.

## UNSW-NB15 data decisions

- **File swap:** the partitions are identified by their published sizes (175,341 train, 82,332
  test), because common mirrors swap the file names.
- **Dropped columns:** `id` (identifier), `label` (redundant with `attack_cat`) and
  `stcpb`/`dtcpb`. The last two are TCP initial sequence numbers, which are random by design, so
  they are noise for the detector and would give meaningless SHAP attributions. There are no IP,
  port or timestamp columns in the official partitions.
- **Shortcut features:** `sttl`, `dttl` and `ct_state_ttl` are dropped as testbed artefacts. They
  are the most label-separable single features on the training file
  (`results/phase1/unsw_nb15/shortcut_audit.csv`). Set `"drop_shortcuts": false` for the ablation.
- **Duplicates:** removed inside each file. Test flows identical to any training flow are also
  removed.
- **Label conflicts:** flows labelled both benign and attack are dropped. Flows labelled with two
  attack classes keep the majority class.

## CICIDS2017 data decisions (corrected version, Engelen et al. 2021)

- **Source:** a parquet export of the DistriNet re-extraction and relabelling. Flow ID, IPs, ports
  and timestamps are already removed. It contains 1,787,358 flows over 5 days.
- **Attempted attacks:** the 8,966 flows labelled `Attempted-relabel-as-Benign` are **dropped**.
  They are failed attack attempts, and training the benign-only model on them would teach it that
  attack attempts are normal.
- **Classes:** 8 attack families, used as the LOAO classes:
  - DoS (Hulk, GoldenEye, Slowloris, Slowhttptest)
  - DDoS
  - PortScan
  - BruteForce (FTP-Patator, SSH-Patator)
  - WebAttack (brute force, XSS, SQL injection)
  - Botnet
  - Infiltration (including the port scan from the compromised host)
  - Heartbleed

  The fine-grained label is kept in `label_fine` for Phase 6.
- **Dropped columns:** `Avg Fwd/Bwd Segment Size` and `Avg Packet Size`, which are exact copies of
  the matching packet-length means.
- **Shortcut features:** `Init Fwd Win Bytes`, `Init Bwd Win Bytes` and `Fwd Seg Size Min` are
  dropped. They fingerprint the attacker's operating system, not the attack. For example, the
  forward window is 29,200 (the Linux default) in 98–100% of DoS, BruteForce and WebAttack flows,
  and 8,192 (the Windows default) in 99–100% of Botnet and DDoS flows.
- **Train/test split:** there is no official partition, so a fixed stratified 70/30 split is drawn
  after de-duplication (`split_seed` = 2017) and shared by all seeds.
- **Cleaning:** 0 NaN or Inf rows, 1,494 benign-vs-attack conflicts and 39,355 duplicates were
  removed. 1,737,543 flows remain.

## Threats to validity (running list)

- Both datasets are synthetic testbed captures from 2015 (UNSW-NB15) and 2017 (CICIDS2017), so
  current traffic mixes and attack tooling differ.
- Some unseen classes are tiny: Heartbleed (11), WebAttack (104), Worms (43 test flows), Analysis
  (58) and Backdoor (60). Their per-class metrics carry wide uncertainty.
- De-duplication changes class sizes sharply (e.g. UNSW Generic falls from 40,000 to 3,914 train
  flows), so the numbers are not directly comparable with papers that keep duplicates.
- Shortcut features are identified by domain reasoning plus a single-feature audit. Other subtler
  testbed artefacts may remain.
