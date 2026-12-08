# model1 tf-idf & svm, loading data file.
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

CLEANED_PATH = Path("data/processed/cleaned_resumes.csv")

#come back here to update after keith merges
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

TEXT_COL = "Resume_str"
LABEL_COL = "Category"
RANDOM_STATE = 42

def load_data():
    if TRAIN_PATH.exists() and TEST_PATH.exists():
        train_df = pd.read_csv(TRAIN_PATH)
        test_df = pd.read_csv(TEST_PATH)
        return train_df, test_df, True

    if not CLEANED_PATH.exists():
        raise FileNotFoundError(
            f"{CLEANED_PATH} not found. please run src/preprocessing.py"
            
        )

    df = pd.read_csv(CLEANED_PATH)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df[LABEL_COL],
        random_state=RANDOM_STATE,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), False

def sanity_check(train_df, test_df):
    for name, df in [("train", train_df), ("test", test_df)]:
        missing = {TEXT_COL, LABEL_COL} - set(df.columns)
        assert not missing, f"{name} is missing columns: {missing}"
        assert df[TEXT_COL].notna().all(), f"{name} has empty resume text"
        assert df[LABEL_COL].notna().all(), f"{name} has missing labels"

    # no cross contaminination. resume should not be both in training and test
    overlap = set(train_df[TEXT_COL]) & set(test_df[TEXT_COL])
    assert not overlap, f"{len(overlap)} resumes appears in both train and test sets"

    # every test category should be in training too 
    unseen = set(test_df[LABEL_COL]) - set(train_df[LABEL_COL])
    assert not unseen, f"test has categories not seen in training: {unseen}"

def main():
    train_df, test_df, offical = load_data()

    # come back and change this after keith pushes
    if offical:
        print("using the offical team split") 
    else:
        print("warning: officla split not found. using a tempory split")
        print("         final results must be rerun on the official split")

    sanity_check(train_df, test_df)
    print("sanity checks passed yayy\n")

    print(f"train: {len(train_df)} resumes | test: {len(test_df)} resumes")
    print(f"category: {train_df[LABEL_COL].nunique()}\n")

    counts = pd.DataFrame({
        "Train": train_df[LABEL_COL].value_counts(),
        "Test": test_df[LABEL_COL].value_counts(),
    }).fillna(0).astype(int).sort_values("Train", ascending=False)
    print("Resume per category:")
    print(counts.to_string())

if __name__ == "__main__":
    main()  
