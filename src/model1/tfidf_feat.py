# leanrs the voculabry frim the train set and apply it to test set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from load_data import load_data, TEXT_COL, LABEL_COL


def build_vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",   # drop "the", "and", "of", ...
        ngram_range=(1, 2),     # single words + two-word phrases ("machine learning")
        min_df=2,               # ignore terms that appear in only 1 resume
        max_df=0.9,             # ignore terms that appear in >90% of resumes
        sublinear_tf=True,      # dampen words repeated many times in one resume
    )

def top_terms_per_category(X, labels, feature_names, category, n=10):
    labels = np.asarray(labels)
    for c in category:
        rows = X[labels == c]
        mean_scores = np.asarray(rows.mean(axis=0)).ravel()
        top_idx = mean_scores.argsort()[::-1][:n]
        terms = ",".join(feature_names[i] for i in top_idx)
        print(f"{c}: {terms}")

def main():
    train_df, test_df, official = load_data()
    if not official:
        print("(using TEMPORARY split)\n")

    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(train_df[TEXT_COL])   # learn vocabulary on train
    X_test = vectorizer.transform(test_df[TEXT_COL])         # only apply it to test

    feature_names = vectorizer.get_feature_names_out()
    density = X_train.nnz / (X_train.shape[0] * X_train.shape[1])

    print(f"Vocabulary size: {len(feature_names):,} terms")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"Non-zero entries in X_train: {density:.2%}\n")

    # Columns must match, or the SVM can't use the test set.
    assert X_train.shape[1] == X_test.shape[1], "Train/test feature counts differ"

    sample = [c for c in ["CHEF", "ACCOUNTANT", "INFORMATION-TECHNOLOGY", "BPO"]
              if c in set(train_df[LABEL_COL])]
    if not sample:
        sample = sorted(train_df[LABEL_COL].unique())[:4]
    print("Top terms per category (sanity check):")
    top_terms_per_category(X_train, train_df[LABEL_COL], feature_names, sample)


if __name__ == "__main__":
    main()