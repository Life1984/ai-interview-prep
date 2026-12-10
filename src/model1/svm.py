#this is the linar svm on TF_IDF features
# set up
# - load data and run sanity check
# - compare a majprity class baseline with untuned svm
# - tune tf_idf and svm settings with 5 fold stratifies cross vslidation on training set only
# - train the est setting on the full traininf set and eval once on test set 

import argparse
import json
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from tfidf import load_data, sanity_check, build_vectorizer, TEXT_COL, LABEL_COL

# setting
RESULTS_DIR = Path("results")
PARAMS_PATH = RESULTS_DIR/ "model1_best_params.json"
RANDOM_STATE = 42

PARAM_GRID = {"tfidf__ngram_range": [(1,1), (1,2)], "tfidf__min_df": [2,5], "clf__C": [0.1,0.5,1,5], "clf__class_weight": [None, "balanced"],}


#the model, tf_idf plus linear svc. tf is fit on training data only inside the pipline
def build_pipeline(**params):
    pipeline = Pipeline([("tfidf", build_vectorizer()), ("clf", LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),])
    if params:
        pipeline.set_params(**params)
    return pipeline


# baseline, majority class baseline vs untuned svm
def compare_baseline(X_train, Y_train, X_test, Y_test):
    models = { "majority baseline": DummyClassifier(strategy="most_frequent"), "SVM (untuned)": build_pipeline(),}

    print(f"{'Model':<20} {'acuracy':>9} {'macro-f1':>9}")
    print("-" * 40)
    for name, model in models.items():
        model.fit(X_train, Y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(Y_test, y_pred)
        f1 = f1_score(Y_test, y_pred, average="macro", zero_division=0)
        print(f"{name:<20} {acc:>9.3f} {f1:>9.3f}")


# tuning svm, grid search with 5 fold on training set and return the best setting
def tune(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(build_pipeline(), PARAM_GRID, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"}, refit="f1_macro", cv=cv, n_jobs=-1, verbose=1,)
    start = time.time()
    search.fit(X_train, y_train)
    print(f"done in {time.time() - start:.0f} seconds.\n")

    cols = {
        "param_tfidf__ngram_range": "ngrams",
        "param_tfidf__min_df": "min_df",
        "param_clf__C": "C",
        "param_clf__class_weight": "class_weight",
        "mean_test_f1_macro": "cv_macro_f1",
        "std_test_f1_macro": "cv_f1_std",
        "mean_test_accuracy": "cv_accuracy",
    }
    table = (pd.DataFrame(search.cv_results_)[list(cols)].rename(columns=cols).sort_values("cv_macro_f1", ascending=False))
    table["class_weight"] = table["class_weight"].astype(object).where(table["class_weight"].notna(), "none")

    print("top 10 settings (cross-validaion on train):")
    print(table.head(10).to_string(index=False, float_format="%.3f"))
    print(f"\n\nbest CV macro-F1: {search.best_score_:.3f}")

    best = {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()}
    best["cv_macro_f1"] = round(float(search.best_score_), 4)
    with open(PARAMS_PATH, "w") as f:json.dump(best, f, indent=2)
    table.to_csv(RESULTS_DIR / "model1_tuning_results.csv", index=False)

    return search.best_params_

def load_best_params():
    if not PARAMS_PATH.exists():
        raise FileNotFoundError(f"{PARAMS_PATH} not found.")
    with open(PARAMS_PATH) as f:
        saved = json.load(f)
    params = {k: v for k, v in saved.items() if "__" in k}
    if "tfidf__ngram_range" in params:
        params["tfidf__ngram_range"] = tuple(params["tfidf__ngram_range"])
    return params

# evaluation
def plot_confusion_matrix(y_true, y_pred, labels, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("predicted category")
    ax.set_ylabel("true category")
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

# highest weight svm terms for each category
def top_terms(model, n=10):
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    clf = model.named_steps["clf"]
    rows = []
    for cat, weights in zip(clf.classes_, clf.coef_):
        top_idx = np.argsort(weights)[::-1][:n]
        rows.append({"category": cat, "top_terms": ", ".join(vocab[i] for i in top_idx)})
    return pd.DataFrame(rows)

# train best setting on all train and eval once on test then save everything 
def evaluate(params, X_train, y_train, X_test, y_test, test_df):
    model = build_pipeline(**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    y_base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test)

    metrics = {
        "model": "TF-IDF + LinearSVC",
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "baseline_accuracy": round(accuracy_score(y_test, y_base), 4),
        "baseline_macro_f1": round(f1_score(y_test, y_base, average="macro", zero_division=0), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
    }
    print(f"TEST accuracy:    {metrics['accuracy']:.3f}  (baseline {metrics['baseline_accuracy']:.3f})")
    print(f"TEST macro-F1:    {metrics['macro_f1']:.3f}  (baseline {metrics['baseline_macro_f1']:.3f})")
    print(f"TEST weighted-F1: {metrics['weighted_f1']:.3f}\n")

    labels = sorted(y_train.unique())
    report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
    report_df = (pd.DataFrame(report).T.loc[labels] [["precision", "recall", "f1-score", "support"]].sort_values("f1-score"))
    report_df["support"] = report_df["support"].astype(int)
    print("per-category results (worst first):")
    print(report_df.to_string(float_format="%.2f"))

    confusions = top_confusions(y_test, y_pred, labels)
    print("\n\nmost common mix-ups:")
    print(confusions.to_string(index=False))

    with open(RESULTS_DIR / "model1_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    report_df.to_csv(RESULTS_DIR / "model1_classification_report.csv")
    confusions.to_csv(RESULTS_DIR / "model1_top_confusions.csv", index=False)
    top_terms(model).to_csv(RESULTS_DIR / "model1_top_terms.csv", index=False)
    plot_confusion_matrix(y_test, y_pred, labels, RESULTS_DIR / "model1_confusion_matrix.png")
    pd.DataFrame({
        "ID": test_df["ID"] if "ID" in test_df.columns else np.arange(len(test_df)),
        "true": y_test.values,
        "predicted": y_pred,
        "correct": y_test.values == y_pred,
        "resume_start": X_test.str[:300].values,
    }).to_csv(RESULTS_DIR / "model1_test_predictions.csv", index=False)

    print(f"\n\nsaved all results to {RESULTS_DIR}/")


def main():
    parser = argparse.ArgumentParser(description="Model 1: TF-IDF + SVM")
    parser.add_argument("--skip-tuning", action="store_true", help="reuse results/model1_best_params.json instead of re-tuning")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    print("\n1. data ")
    train_df, test_df = load_data()
    sanity_check(train_df, test_df)
    X_train, y_train = train_df[TEXT_COL], train_df[LABEL_COL]
    X_test, y_test = test_df[TEXT_COL], test_df[LABEL_COL]
    print(f"train: {len(train_df)} | test: {len(test_df)} | "
          f"categories: {y_train.nunique()} | sanity checks passed.\n")

    print("\n2. baseline")
    compare_baseline(X_train, y_train, X_test, y_test)

    print("\n\n3. tuning (5-fold CV on train)")
    if args.skip_tuning:
        params = load_best_params()
        print("skipped: using saved settings.")
    else:
        params = tune(X_train, y_train)
    for k, v in params.items():
        print(f"  {k} = {v}")

    print("\n4. final evaluation on test")
    evaluate(params, X_train, y_train, X_test, y_test, test_df)


if __name__ == "__main__":
    main()