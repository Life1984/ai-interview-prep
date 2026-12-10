# trains the best seetung from tune in full training set evaluate once time on test set 
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to file without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from load_data import load_data, TEXT_COL, LABEL_COL
from tfidf_feat import build_vectorizer

RANDOM_STATE = 42
RESULTS_DIR = Path("results")
PARAMS_PATH = RESULTS_DIR / "model1_best_params.json"


def build_best_model():
    if not PARAMS_PATH.exists():
        raise FileNotFoundError(f"{PARAMS_PATH} not found. Run tune.py first.")
    with open(PARAMS_PATH) as f:
        saved = json.load(f)

    params = {k: v for k, v in saved.items() if "__" in k}   # only pipeline settings
    if "tfidf__ngram_range" in params:
        params["tfidf__ngram_range"] = tuple(params["tfidf__ngram_range"])

    model = Pipeline([
        ("tfidf", build_vectorizer()),
        ("clf", LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),
    ])
    model.set_params(**params)
    return model, params


def plot_confusion_matrix(y_true, y_pred, labels, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title("TF-IDF + SVM: confusion matrix (each row sums to 1)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_confusions(y_true, y_pred, labels, n=10):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    for i, true_lab in enumerate(labels):
        for j, pred_lab in enumerate(labels):
            if i != j and cm[i, j] > 0:
                rows.append({"true": true_lab, "predicted": pred_lab,
                             "count": int(cm[i, j]),
                             "share_of_true": round(cm[i, j] / cm[i].sum(), 3)})
    return pd.DataFrame(rows).sort_values("count", ascending=False).head(n)


def main():
    train_df, test_df, official = load_data()
    if not official:
        print("(using TEMPORARY split - rerun on the official split for final numbers)\n")

    X_train, y_train = train_df[TEXT_COL], train_df[LABEL_COL]
    X_test, y_test = test_df[TEXT_COL], test_df[LABEL_COL]

    model, params = build_best_model()
    print("Best settings from tuning:")
    for k, v in params.items():
        print(f"  {k} = {v}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    y_base = baseline.predict(X_test)

    metrics = {
        "model": "TF-IDF + LinearSVC",
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "baseline_accuracy": round(accuracy_score(y_test, y_base), 4),
        "baseline_macro_f1": round(f1_score(y_test, y_base, average="macro", zero_division=0), 4),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "official_split": official,
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
    }

    print(f"\nTEST accuracy:    {metrics['accuracy']:.3f}  (baseline {metrics['baseline_accuracy']:.3f})")
    print(f"TEST macro-F1:    {metrics['macro_f1']:.3f}  (baseline {metrics['baseline_macro_f1']:.3f})")
    print(f"TEST weighted-F1: {metrics['weighted_f1']:.3f}\n")

    labels = sorted(y_train.unique())
    report = classification_report(y_test, y_pred, labels=labels,
                                   output_dict=True, zero_division=0)
    report_df = (pd.DataFrame(report).T.loc[labels]
                 [["precision", "recall", "f1-score", "support"]]
                 .sort_values("f1-score"))
    report_df["support"] = report_df["support"].astype(int)
    print("Per-category results (worst first):")
    print(report_df.to_string(float_format="%.2f"))

    confusions = top_confusions(y_test, y_pred, labels)
    print("\nMost common mix-ups:")
    print(confusions.to_string(index=False))

    # Save everything
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "model1_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    report_df.to_csv(RESULTS_DIR / "model1_classification_report.csv")
    confusions.to_csv(RESULTS_DIR / "model1_top_confusions.csv", index=False)
    plot_confusion_matrix(y_test, y_pred, labels, RESULTS_DIR / "model1_confusion_matrix.png")

    preds = pd.DataFrame({
        "ID": test_df["ID"] if "ID" in test_df.columns else np.arange(len(test_df)),
        "true": y_test.values,
        "predicted": y_pred,
        "correct": y_test.values == y_pred,
        "resume_start": X_test.str[:300].values,
    })
    preds.to_csv(RESULTS_DIR / "model1_test_predictions.csv", index=False)

    print(f"\nSaved metrics, per-category report, confusion matrix and predictions to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()