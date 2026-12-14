# Cryptocurrency Transaction Fraud & Anomaly Detection

![tests](https://github.com/Guddetivasudha/crypto-fraud-detection/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

This project detects illicit Bitcoin transactions (scams, ransomware, dark markets) in the **Elliptic** transaction graph: **203,769 transactions and 234,355 payment flows**. It combines the dataset's features with **NetworkX graph features** and an **Isolation Forest** anomaly score, trains **XGBoost**, and analyses the **concept drift** that breaks every model after a dark-market shutdown.

## Results

The split is temporal, as in the Elliptic paper: models train on time steps 1-34 and are tested on steps 35-49. The test set has 16,670 labeled transactions, 1,083 of them illicit. All metrics are for the illicit class.

| Model | Features | PR-AUC | Precision | Recall | F1 | False alerts |
|---|---|---|---|---|---|---|
| Logistic Regression | 93 local | 0.228 | 17.8% | 17.5% | 0.176 | 875 |
| Isolation Forest (unsupervised) | 93 local | 0.038 | n/a | n/a | n/a | n/a |
| Random Forest (paper benchmark) | 165 | 0.775 | 89.1% | 72.4% | 0.799 | 96 |
| XGBoost | 93 local | 0.789 | 86.3% | 71.0% | 0.779 | 122 |
| XGBoost | 165 | 0.801 | 92.6% | 72.5% | 0.813 | 63 |
| **XGBoost + graph + Isolation Forest** | **175** | **0.803** | **94.6%** | **72.4%** | **0.820** | **45** |

Precision, recall, F1 and false alerts are measured at a 0.5 threshold.

- The final model reaches **0.82 illicit F1 at 94.6% precision**, ahead of the Random Forest benchmark from [Weber et al. (2019)](https://arxiv.org/abs/1908.02591). The paper reports F1 0.788 for that model; my rerun gives 0.799.
- Adding the graph and anomaly features cut **false alerts by 29% (63 to 45) at the same recall**, which raised precision from 92.6% to 94.6%.
- **Isolation Forest on its own does worse than random** (ROC-AUC 0.21). Illicit transactions in this data look *more* regular than licit ones, so "unusual" does not mean "illicit". The anomaly score only helps as one input to a supervised model.
- **Tuning the threshold did not carry over to the test period.** The F1-optimal threshold on steps 30-34 (0.386) produced 82% more false alerts on the test steps and a lower F1 (0.809). This is another sign that the data drifts over time.

| Concept drift per time step | Top features (orange = graph / anomaly) |
|---|---|
| ![drift](reports/figures/drift_by_time_step.png) | ![importance](reports/figures/feature_importance.png) |

**Drift.** A large dark market shut down at time step 43.

- Before step 43, the model caught **86% of illicit transactions at 96% precision**.
- From step 43 on, it caught **1.8%**. New illicit actors behaved differently, and no model trained on the earlier data recognises them. This matches the finding in the Elliptic paper.
- The label-free monitor (PSI of the score distribution) rose above 0.1 at step 43, but it also crossed 0.1 in three earlier steps (38, 39 and 41) where the model still worked. Score drift alone is too noisy to trigger retraining.
- For monitoring, I'd combine recall on delayed labels per time step with an alert on illicit-alert volume (only 50 alerts in steps 43-49 compared with 823 in steps 35-42). Retraining would be triggered on those.

Per-step numbers are in [`reports/per_time_step.csv`](reports/per_time_step.csv), and every metric is in [`reports/metrics.json`](reports/metrics.json).

## Data

The [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., KDD 2019 workshop) is downloaded automatically from the PyTorch Geometric mirror.

- Nodes are Bitcoin transactions and edges are flows of BTC between them, split into 49 time steps of about two weeks each.
- Each transaction has 93 local features and 72 one-hop aggregated features. The features are anonymised.
- Labels: 4,545 illicit (2%), 42,019 licit (21%) and 157,205 unknown.

## Method

1. **Graph features with NetworkX:** in- and out-degree, PageRank, clustering coefficient, average neighbour degree, and two-hop in/out reach computed with sparse adjacency products. No labels are used, so these features exist for brand-new transactions.
2. **Anomaly features:** an Isolation Forest is fit on the training period only, using both labeled and unlabeled transactions. Each transaction gets its own anomaly score plus the mean score of the transactions that paid into it and that it paid into.
3. **Models:** Logistic Regression, Random Forest (paper settings), and XGBoost on three feature sets. XGBoost uses early stopping on steps 30-34 and is then refit on steps 1-34.
4. **Evaluation:** PR-AUC, illicit precision, recall and F1, and false alerts. The best-F1 threshold from validation is reported next to 0.5.
5. **Drift analysis:** recall, precision and F1 per test step, plus PSI of the score distribution against training.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows PowerShell: $env:PYTHONPATH="src"
python -m cryptofraud.train     # downloads about 150 MB once, then about 2 minutes
pytest -q
```

## Project layout

```
src/cryptofraud/
  data.py             download + load the Elliptic graph
  graph_features.py   NetworkX structural features, neighbour aggregation
  evaluate.py         illicit-class metrics, F1 threshold, PSI
  train.py            pipeline, model comparison, drift analysis, figures
tests/                graph features on a toy graph, PSI, thresholds
reports/              metrics.json, per_time_step.csv, figures
```

## Next steps

- A GNN (GCN / GraphSAGE) over the same temporal split, to compare against the hand-built graph features.
- Active learning on the 157K unlabeled transactions: send the most uncertain ones to an analyst after a drift alert.
