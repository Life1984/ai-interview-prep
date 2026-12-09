# svm will compare theree models on the same split, majority baseline, 
# svm with default setting and with a balanced class weight

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from load_data import load_data, TEXT_COL, LABEL_COL
from tfidf_feat import build_vectorizer

RANDOM_STATE = 42

def make_models():
    return {
        "Majority baseline": Pipeline([
            ("tfidf", build_vectorizer()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "SVM (default)": Pipeline([
            ("tfidf", build_vectorizer()),
            ("clf", LinearSVC(random_state=RANDOM_STATE)),
        ]),
        "SVM (balanced)": Pipeline([
            ("tfidf", build_vectorizer()),
            ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
    }
def main():
    train_df, test_df, official = load_data()
    if not official:
        print("(using TEMPORARY split)\n")

    X_train, y_train = train_df[TEXT_COL], train_df[LABEL_COL]
    X_test, y_test = test_df[TEXT_COL], test_df[LABEL_COL]

    print(f"{'Model':<20} {'Accuracy':>9} {'Macro-F1':>9}")
    print("-" * 40)
    for name, model in make_models().items():
        model.fit(X_train, y_train)          # TF-IDF is fit on train only, inside the pipeline
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        print(f"{name:<20} {acc:>9.3f} {f1:>9.3f}")


if __name__ == "__main__":
    main()