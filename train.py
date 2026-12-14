"""Pipeline: load Elliptic -> graph + anomaly features -> compare models -> tune threshold -> drift analysis.

    python -m cryptofraud.train        (with PYTHONPATH=src)
"""
from __future__ import annotations

import json
import time

import matplotlib
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (DARK_MARKET_SHUTDOWN_STEP, FIGURE_DIR, REPORT_DIR, SEED, TEST_STEPS, TRAIN_STEPS,
                     VAL_STEPS)
from .data import AGG_COLS, LOCAL_COLS, load
from .evaluate import at_threshold, best_f1_threshold, psi, summarize
from .graph_features import build_graph, neighbor_mean, structural_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRAPH_COLS = ["g_in_degree", "g_out_degree", "g_pagerank", "g_clustering", "g_avg_neighbor_degree",
              "g_two_hop_out", "g_two_hop_in"]
ANOMALY_COLS = ["iforest_score", "nbr_in_iforest_mean", "nbr_out_iforest_mean"]
FEATURE_SETS = {
    "local": LOCAL_COLS,
    "all": LOCAL_COLS + AGG_COLS,
    "all+graph+anomaly": LOCAL_COLS + AGG_COLS + GRAPH_COLS + ANOMALY_COLS,
}


def add_features(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    t0 = time.perf_counter()
    g = build_graph(nodes, edges)
    struct = structural_features(g, nodes["tx_id"].tolist())
    nodes = nodes.join(struct, on="tx_id").copy()  # copy() defragments the wide frame
    print(f"NetworkX graph: {g.number_of_nodes():,} nodes, {g.number_of_edges():,} edges "
          f"({time.perf_counter() - t0:.0f}s)")

    # Isolation Forest is fit on the training period only (labeled and unlabeled transactions), without labels.
    train_mask = nodes["time_step"].isin(TRAIN_STEPS)
    iforest = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1)
    iforest.fit(nodes.loc[train_mask, LOCAL_COLS])
    nodes["iforest_score"] = -iforest.score_samples(nodes[LOCAL_COLS])  # higher = more anomalous
    score = nodes.set_index("tx_id")["iforest_score"]
    nodes["nbr_in_iforest_mean"] = nodes["tx_id"].map(neighbor_mean(edges, score, "in"))
    nodes["nbr_out_iforest_mean"] = nodes["tx_id"].map(neighbor_mean(edges, score, "out"))
    return nodes


def xgb_model(n_estimators: int = 2_000, early_stopping: bool = True) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=n_estimators, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5,
        min_child_weight=2, tree_method="hist", eval_metric="aucpr", n_jobs=-1, random_state=SEED,
        early_stopping_rounds=100 if early_stopping else None,
    )


def models() -> dict:
    return {
        "Logistic Regression (local)": ("local", lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5_000, C=0.1))),
        "Random Forest (all features)": ("all", lambda: RandomForestClassifier(
            n_estimators=50, max_features=50, n_jobs=-1, random_state=SEED)),  # Weber et al. benchmark
        "XGBoost (local)": ("local", xgb_model),
        "XGBoost (all features)": ("all", xgb_model),
        "XGBoost (all + graph + Isolation Forest)": ("all+graph+anomaly", xgb_model),
    }


def fit_predict(factory, cols, inner, val, train, test):
    """Fit on steps 1-29, choose the threshold on 30-34, refit on 1-34 and score the test steps."""
    m = factory()
    if isinstance(m, xgb.XGBClassifier):
        m.fit(inner[cols], inner["label"], eval_set=[(val[cols], val["label"])], verbose=False)
        threshold = best_f1_threshold(val["label"].to_numpy(), m.predict_proba(val[cols])[:, 1])
        final = xgb_model(n_estimators=m.best_iteration + 1, early_stopping=False)
    else:
        m.fit(inner[cols], inner["label"])
        threshold = best_f1_threshold(val["label"].to_numpy(), m.predict_proba(val[cols])[:, 1])
        final = factory()
    final.fit(train[cols], train["label"])
    return final, threshold, final.predict_proba(test[cols])[:, 1]


def plot_drift(per_step: pd.DataFrame, path) -> None:
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    ax1.bar(per_step["time_step"], per_step["illicit"], color="#cbd5e0", label="illicit transactions")
    ax1.set_xlabel("Time step (about two weeks each)")
    ax1.set_ylabel("Illicit transactions")
    ax2 = ax1.twinx()
    ax2.plot(per_step["time_step"], per_step["recall"], "o-", color="#c53030", label="recall")
    ax2.plot(per_step["time_step"], per_step["f1"], "s--", color="#2b6cb0", label="F1")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Illicit recall / F1")
    ax2.axvline(DARK_MARKET_SHUTDOWN_STEP - 0.5, color="black", ls=":", lw=1)
    ax2.text(DARK_MARKET_SHUTDOWN_STEP - 0.4, 1.0, "dark market\nshutdown", fontsize=8, va="top")
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax2.legend(lines, labels, fontsize=8, loc="lower left")
    ax1.set_title("Model performance per test time step (concept drift)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(model: xgb.XGBClassifier, cols: list[str], path) -> list[dict]:
    gain = model.get_booster().get_score(importance_type="gain")
    imp = pd.Series({c: gain.get(c, 0.0) for c in cols}).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = ["#c05621" if (c.startswith("g_") or "iforest" in c) else "#2b6cb0" for c in imp.index[::-1]]
    ax.barh(imp.index[::-1], imp.values[::-1], color=colors)
    ax.set_xlabel("Total gain")
    ax.set_title("Top features (orange = graph / anomaly features)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [{"feature": k, "gain": float(v)} for k, v in imp.items()]


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    nodes, edges = load()
    print(f"{len(nodes):,} transactions, {len(edges):,} edges, labels: "
          f"{nodes['label'].value_counts().to_dict()}")
    nodes = add_features(nodes, edges)

    labeled = nodes[nodes["label"] >= 0]
    train = labeled[labeled["time_step"].isin(TRAIN_STEPS)]
    test = labeled[labeled["time_step"].isin(TEST_STEPS)]
    val = labeled[labeled["time_step"].isin(VAL_STEPS)]
    inner = train[~train["time_step"].isin(VAL_STEPS)]
    y_test = test["label"].to_numpy()

    results, scores, fitted = {}, {}, {}
    for name, (fs, factory) in models().items():
        t0 = time.perf_counter()
        cols = FEATURE_SETS[fs]
        model, threshold, s = fit_predict(factory, cols, inner, val, train, test)
        results[name] = {"features": fs, "n_features": len(cols), **summarize(y_test, s, threshold),
                         "seconds": round(time.perf_counter() - t0, 1)}
        scores[name], fitted[name] = s, (model, cols, threshold)
        r = results[name]
        print(f"{name:42s} PR-AUC {r['pr_auc']:.3f}  F1@0.5 {r['default_0.5']['f1']:.3f}  "
              f"F1@tuned {r['tuned']['f1']:.3f}  P {r['tuned']['precision']:.3f}  R {r['tuned']['recall']:.3f}")

    # Unsupervised baseline: Isolation Forest score alone (threshold still tuned on validation labels).
    if_thr = best_f1_threshold(val["label"].to_numpy(), val["iforest_score"].to_numpy())
    results["Isolation Forest (unsupervised)"] = {
        "features": "local", "n_features": len(LOCAL_COLS),
        **summarize(y_test, test["iforest_score"].to_numpy(), if_thr, default_threshold=None)}
    print("Isolation Forest PR-AUC", round(results["Isolation Forest (unsupervised)"]["pr_auc"], 3))

    best = "XGBoost (all + graph + Isolation Forest)"
    model, cols, threshold = fitted[best]
    s_best = scores[best]

    # Drift: per-step performance (needs labels) and PSI of the score distribution (label-free monitor).
    all_train = nodes[nodes["time_step"].isin(TRAIN_STEPS)]
    train_scores = model.predict_proba(all_train[cols])[:, 1]
    rows = []
    for step in TEST_STEPS:
        m = test["time_step"].to_numpy() == step
        st = at_threshold(y_test[m], s_best[m], threshold)
        all_step = nodes[nodes["time_step"] == step]
        rows.append({"time_step": step, "illicit": int(y_test[m].sum()), "licit": int((y_test[m] == 0).sum()),
                     "recall": st["recall"], "precision": st["precision"], "f1": st["f1"],
                     "score_psi": psi(train_scores, model.predict_proba(all_step[cols])[:, 1])})
    per_step = pd.DataFrame(rows)
    plot_drift(per_step, FIGURE_DIR / "drift_by_time_step.png")
    importance = plot_importance(model, cols, FIGURE_DIR / "feature_importance.png")

    before = per_step[per_step["time_step"] < DARK_MARKET_SHUTDOWN_STEP]
    after = per_step[per_step["time_step"] >= DARK_MARKET_SHUTDOWN_STEP]

    def pooled_recall(part):
        m = test["time_step"].isin(part["time_step"]).to_numpy()
        return at_threshold(y_test[m], s_best[m], threshold)

    ref = results["XGBoost (all features)"]
    summary = {
        "best_model": best,
        "dataset": {"transactions": int(len(nodes)), "edges": int(len(edges)),
                    "illicit": int((nodes["label"] == 1).sum()), "licit": int((nodes["label"] == 0).sum()),
                    "unknown": int((nodes["label"] == -1).sum()), "train_labeled": int(len(train)),
                    "test_labeled": int(len(test))},
        "threshold_tuning": {
            "default_0.5": results[best]["default_0.5"], "tuned": results[best]["tuned"],
            "false_positive_change_pct": (results[best]["tuned"]["false_positives"]
                                          / max(results[best]["default_0.5"]["false_positives"], 1) - 1) * 100,
        },
        "graph_features_lift": {
            "f1_tuned_without": ref["tuned"]["f1"], "f1_tuned_with": results[best]["tuned"]["f1"],
            "pr_auc_without": ref["pr_auc"], "pr_auc_with": results[best]["pr_auc"],
        },
        "drift": {"before_shutdown": pooled_recall(before), "from_shutdown_on": pooled_recall(after)},
    }
    report = {"summary": summary, "models": results, "per_time_step": rows, "top_features": importance}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    per_step.round(3).to_csv(REPORT_DIR / "per_time_step.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(per_step.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
