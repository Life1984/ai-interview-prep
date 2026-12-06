import pandas as pd
import re
import unicodedata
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

  #remvoe duplicates
  before = len(df)
  df = df.drop_duplicates(subset=["Resume_str"])

  #print result
  print("Duplicate removed:", before - len(df))
  print("final records:", len(df))
  print("categories:", df["Category"].nunique())

  #create output folder
  Path("data/processed").mkdir(parents=True, exist_ok=True)
  #save clean dataset
  df.to_csv("data/processed/cleaned_resumes.csv", index=False)


if __name__ == "__main__":
  main()