"""
SBERT + SVM resume classifier

Required Libraries:
    numpy
    pandas
    sentence-transformers
    scikit-learn
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC


# SETTINGS
TRAIN_FILE = Path("data/processed/train.csv")
TEST_FILE = Path("data/processed/test.csv")
RESULTS_DIR = Path("data/outputs")
# https://www.sbert.net/docs/sentence_transformer/pretrained_models.html
MODEL_NAME = "all-MiniLM-L6-v2"  # balance between speed and performance
BATCH_SIZE = 64 # number of resume chunks to process at once with SBERT

C_VALUES = [0.01, 0.1, 1, 10]  # SVM regularization parameter values to try
CV_FOLDS = 5  # number of folds for cross-validation

CHUNK_SIZE = 200  # number of words per chunk   
# split resumes into chunks 
# text input > 256 words is truncated by SBERT - https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
def chunk(text, size=CHUNK_SIZE):
    words = text.split()
    if not words:
        return [""]
    pieces = []
    for i in range(0, len(words), size):
        pieces.append(" ".join(words[i:i + size]))
    return pieces

# Use SBERT to embed resumes into a list of numbers (vectors) for each resume
def embed_resumes(model, resume_texts):
    all_chunks = []
    owner_indices = []
    for resume_num, text in enumerate(resume_texts):
        chunks = chunk(text)
        all_chunks.extend(chunks)
        owner_indices.extend([resume_num] * len(chunks))

    chunk_vectors = model.encode(all_chunks, batch_size=BATCH_SIZE, show_progress_bar=True)

    # Average the chunks for each resume to get a single vector per resume
    num_numbers = chunk_vectors.shape[1]
    resume_vectors = np.zeros((len(resume_texts), num_numbers)) # running sum for each resume
    counts = np.zeros(len(resume_texts))

    # Sum the chunk vectors for each resume
    for chunk_number in range(len(owner_indices)):
        resume_number = owner_indices[chunk_number]
        resume_vectors[resume_number] += chunk_vectors[chunk_number]
        counts[resume_number] += 1

    # Normalize the resume vectors by the number of chunks
    for i in range(len(resume_texts)):
        if counts[i] > 0:
            resume_vectors[i] /= counts[i]

    return resume_vectors

# Train a linear SVM on the embeddings. C controls how strictly it fits the training data
# GridSearchCV is used with several values and we keep the best one
# checked using cross validation on the training data
# LinearSVC documentation: https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html
# GridSearchCV documentation: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV
def train_svm(X_train, y_train):
    search = GridSearchCV(LinearSVC(), {"C": C_VALUES}, cv=CV_FOLDS, scoring="f1_macro")
    search.fit(X_train, y_train) # tries each C, retraining the training data with the best
    return search

# Compare predictions with actual categories, print scores, and save files for the paper
# uses macro f1_score to classify precision and recall that way smaller categories are treated the same as larger ones
# F1_Score documentation: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
# Saves the classification report into a csv file
def evaluate(y_true, y_pred, name="sbert_svm"):
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    labels = sorted(set(y_true) | set(y_pred))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True) # makes results directory if it doesn't exist

    # Precision | Recall | F1 | Support (ie total number of each true category)
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(RESULTS_DIR / f"{name}_report.csv")

    # Create confusion matrix and save as csv
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(RESULTS_DIR / f"{name}_confusion.csv")

    print(f"Accuracy: {accuracy:.4f} | Macro-F1: {macro_f1:.4f}")
    return accuracy, macro_f1


def main():
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)
    print(f"Train Resumes: {len(train_df)} | Test Resumes: {len(test_df)}")
    model = SentenceTransformer(MODEL_NAME)
    X_train = embed_resumes(model, train_df["Resume_str"].tolist())
    X_test = embed_resumes(model, test_df["Resume_str"].tolist())

    search = train_svm(X_train, train_df["Category"])
    print(f"Best C: {search.best_params_['C']}")

    predictions = search.predict(X_test)
    evaluate(test_df["Category"], predictions)

if __name__ == "__main__":
    main()