# this files contains data loading and TF-IDF features.
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

#split data into training set and test set
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

TEXT_COL = "Resume_str"
LABEL_COL = "Category"

#loading officalily split data
def load_data():
    for path in (TRAIN_PATH, TEST_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} was not found"
            )
    return pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)

#testing for an leaks btn two sets or any broken data
def sanity_check(train_df, test_df):
    for name, df in [("train", train_df), ("test", test_df)]:
        missing = {TEXT_COL, LABEL_COL} -set(df.columns)
        assert not missing, f"{name} is miising in columns {missing}"
        assert df[TEXT_COL].notna().all(), f"{name} is empty"
        assert df[LABEL_COL].notna().all(), f"{name} has missing labels"
    overlap = set(train_df[TEXT_COL]) & set(test_df[TEXT_COL])
    assert not overlap, f"{len(overlap)} there was a leak, resumes were found in train and test"
    unseen = set(test_df[LABEL_COL]) - set(train_df[LABEL_COL])
    assert not unseen, f"test has categories that are not un trainiing : {unseen}"

#these are feature
#default setting, svmp.py tunes
def build_vectorizer():
    return TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,)

def top_terms_per_cat(X, labels, feature_names, n=10):
    labels = np.asarray(labels)
    rows = []
    for c in sorted(set(labels)):
        mean_scores = np.asarray(X[labels == c].mean(axis=0)).ravel()
        top_idx = mean_scores.argsort()[::-1][:n]
        rows.append({"category": c, "top_terms": ", ".join(feature_names[i] for i in top_idx)})
    return pd.DataFrame(rows)

def main():
    train_df, test_df = load_data()
    sanity_check(train_df, test_df)
    print(f"train: {len(train_df)} | test: {len(test_df)} |"
          f"category: {train_df[LABEL_COL].nunique()} | sanity check passed\n\n")

    vectorizer = build_vectorizer()
    # learns vocab on traininng set only
    X_train = vectorizer.fit_transform(train_df[TEXT_COL])
    X_test = vectorizer.transform(test_df[TEXT_COL])
    feature_names = vectorizer.get_feature_names_out()
    density = X_train.nnz / (X_train.shape[0] * X_train.shape[1])

    print(f"vocaburary size: {len(feature_names):,} terms")
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape} | non-zero: {density:.2%}\n\n")

    print("top TF_IDF terms per category:")
    table = top_terms_per_cat(X_train, train_df[LABEL_COL], feature_names)
    for _, row in table.iterrows():
        print(f"{row['category']}: {row['top_terms']}")

if __name__ == "__main__":
    main()