
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from load_data import load_data, TEXT_COL, LABEL_COL
from tfidf_feat import build_vectorizer

RANDOM_STATE = 42
RESULTS_DIR = Path("results")

PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [2, 5],
    "clf__C": [0.1, 0.5, 1, 5],
    "clf__class_weight": [None, "balanced"],
}


def main():
    train_df, _, official = load_data()   # test set deliberately ignored
    if not official:
        print("(using TEMPORARY split)\n")

    X_train, y_train = train_df[TEXT_COL], train_df[LABEL_COL]

    pipeline = Pipeline([
        ("tfidf", build_vectorizer()),
        ("clf", LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipeline,
        PARAM_GRID,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        refit="f1_macro",
        cv=cv,
        n_jobs=-1,        # use all CPU cores
        verbose=1,
    )

    n_combos = 1
    for values in PARAM_GRID.values():
        n_combos *= len(values)
    print(f"Trying {n_combos} combinations x {cv.get_n_splits()} folds...\n")

    start = time.time()
    search.fit(X_train, y_train)
    print(f"\nDone in {time.time() - start:.0f} seconds.\n")

    results = pd.DataFrame(search.cv_results_)
    cols = {
        "param_tfidf__ngram_range": "ngrams",
        "param_tfidf__min_df": "min_df",
        "param_clf__C": "C",
        "param_clf__class_weight": "class_weight",
        "mean_test_f1_macro": "cv_macro_f1",
        "std_test_f1_macro": "cv_f1_std",
        "mean_test_accuracy": "cv_accuracy",
    }
    table = (results[list(cols)].rename(columns=cols)
             .sort_values("cv_macro_f1", ascending=False))
    table["class_weight"] = table["class_weight"].astype(object).where(
        table["class_weight"].notna(), "none")

    print("Top 10 settings (cross-validation on train):")
    print(table.head(10).to_string(index=False, float_format="%.3f"))

    print("\nBest settings:")
    for k, v in search.best_params_.items():
        print(f"  {k} = {v}")
    print(f"Best CV macro-F1: {search.best_score_:.3f}")

    # Save for Task 6 and for the paper.
    RESULTS_DIR.mkdir(exist_ok=True)
    best = {k: (list(v) if isinstance(v, tuple) else v)
            for k, v in search.best_params_.items()}
    best["cv_macro_f1"] = round(float(search.best_score_), 4)
    best["official_split"] = official
    with open(RESULTS_DIR / "model1_best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    table.to_csv(RESULTS_DIR / "model1_tuning_results.csv", index=False)
    print(f"\nSaved {RESULTS_DIR / 'model1_best_params.json'} "
          f"and {RESULTS_DIR / 'model1_tuning_results.csv'}")


if __name__ == "__main__":
    main()