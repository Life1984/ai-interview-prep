import pandas as pd
import re
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from pathlib import Path

def remove_title(text):
    # Resume section headings
    pattern = (
        r"\b(?:Professional Summary|Executive Summary|"
        r"Executive Profile|Career Focus|Core Qualifications|"
        r"Professional Experience|Summary|Highlights|"
        r"Profile|Skills|Experience|Education|"
        r"Accomplishments|Qualifications|"
        r"Career Overview|Core Strengths)\b"
    )

    match = re.search(pattern, text[:300], re.IGNORECASE)

    if match:
        return text[match.start():]

    return text

def preprocess(text):
  # Normalize Unicode characters
  text = unicodedata.normalize("NFKC", text)

  # Remove Unicode replacement characters
  text = text.replace("\ufffd", " ")

  # Remove invisible characters
  text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)

  #remove job title
  text = remove_title(text)

  #remove URLS
  text = re.sub(r"https?://\S+|www\.\S+", "", text)

  #remove email addresses
  text = re.sub(r"\S+@\S+\.\S+", "", text)

  #remove phone number 
  text = re.sub(
        r"(?<!\w)(?:\+1[\s.-]?)?"
        r"(?:\(\d{3}\)|\d{3})[\s.-]?"
        r"\d{3}[\s.-]?\d{4}(?!\w)",
        " ",
        text
  )

  #normalize whitespace
  text = re.sub(r"\s+", " ", text)

  return text.strip()

def find_near_duplicates(df):
  #convert resume text into vectors
  vectorizer = TfidfVectorizer(ngram_range=(1, 2))
  vectors = vectorizer.fit_transform(df["Resume_str"])

  #calculate similarity btw resumes
  similarity = cosine_similarity(vectors)

  #set similarity threshold
  threshold = 0.95

  #find potential duplicate pairs
  pairs = np.argwhere(np.triu(similarity >= threshold, k=1))

  results = []

  for i, j in pairs:
    results.append({
        "ID_1": df.iloc[i]["ID"],
        "ID_2": df.iloc[j]["ID"],
        "Category_1": df.iloc[i]["Category"],
        "Category_2": df.iloc[j]["Category"],
        "Similarity": round(similarity[i, j], 4)
    })

  duplicates = pd.DataFrame(results, columns=[
      "ID_1", "ID_2", "Category_1", "Category_2", "Similarity"
  ])

  #sort by highest similarity
  duplicates = duplicates.sort_values("Similarity", ascending=False)

  #save results
  duplicates.to_csv("data/processed/near_duplicates.csv", index=False)

  print("Potential duplicate pairs:", len(duplicates))
  return duplicates

def split_dataset(df):
    # Split 70% training and 30% remaining
    train, remaining = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["Category"]
    )

    # Split remaining data into validation and test
    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=42,
        stratify=remaining["Category"]
    )

    # Verify total records
    assert len(train) + len(validation) + len(test) == len(df)

    # Verify category coverage
    assert set(train["Category"]) == set(df["Category"])
    assert set(validation["Category"]) == set(df["Category"])
    assert set(test["Category"]) == set(df["Category"])

    # Save datasets
    train.to_csv("data/processed/train.csv", index=False)
    validation.to_csv("data/processed/validation.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)

    print("\nDataset splitting results:")
    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Testing records:", len(test))
    print("Dataset verification passed!")

    

def main():
  #load original dataset
  df = pd.read_csv("data/raw/Resume.csv")

  print("Original records:", len(df))

  #keep required columns
  df = df[["ID", "Resume_str", "Category"]].copy()

  #remove missing values
  df = df.dropna()

  #clean resume text
  df["Resume_str"] = df["Resume_str"].apply(preprocess)

  #remove empty resumes
  df = df[df["Resume_str"].str.len() >0]

  #remvoe exact duplicates
  before = len(df)
  df = df.drop_duplicates(subset=["Resume_str"])

  #create output folder
  Path("data/processed").mkdir(parents=True, exist_ok=True)


  
  

  # Detect near-duplicates
  duplicates = find_near_duplicates(df)

  remove_ids = set()

  for _, pair in duplicates.iterrows():
    # Only remove duplicates with the same category
    if pair["Category_1"] != pair["Category_2"]:
        continue

    resume1 = df[df["ID"] == pair["ID_1"]].iloc[0]
    resume2 = df[df["ID"] == pair["ID_2"]].iloc[0]

    # Keep the longer resume
    if len(resume1["Resume_str"]) >= len(resume2["Resume_str"]):
        remove_ids.add(resume2["ID"])
    else:
        remove_ids.add(resume1["ID"])

  # Remove near-duplicates
  before = len(df)
  df = df[~df["ID"].isin(remove_ids)].copy()

  print("Near-duplicates removed:", before - len(df))
  print("Final records:", len(df))
  print("Total categories:", df["Category"].nunique())

  #save clean dataset
  df.to_csv("data/processed/cleaned_resumes.csv", index=False)

  # Split final dataset
  split_dataset(df)







if __name__ == "__main__":
  main()