import pandas as pd
import re
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from pathlib import Path
from html.parser import HTMLParser

class _OpeningTitleParser(HTMLParser):
    #Read the export's opening NAME and optional resume-title fields

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.kind = ""
        self.parts = []
        self.headings = []

    def handle_starttag(self, tag, attrs):
        if tag != "div":
            return
        section_id = (dict(attrs).get("id") or "").upper()
        #RTTL is the export's separate resume-title field
        kind = next((name for name in ("NAME", "RTTL")
                     if section_id.startswith("SECTION_" + name)), "")
        if not self.depth and kind:
            self.depth = 1
            self.kind = kind
            self.parts = []
        elif self.depth:
            self.depth += 1

    def handle_endtag(self, tag):
        if tag == "div" and self.depth:
            self.depth -= 1
            if not self.depth:
                heading = unicodedata.normalize("NFKC", " ".join(self.parts))
                heading = heading.replace("\ufffd", " ")
                heading = re.sub(r"[\u200b-\u200d\ufeff]", "", heading)
                heading = " ".join(heading.split())
                if heading:
                    self.headings.append((self.kind, heading))

    def handle_data(self, data):
        if self.depth:
            self.parts.append(data)


def remove_title(text, resume_html=""):
    #Identify headings from HTML, NEVER from Category or ordinary body words
    parser = _OpeningTitleParser()
    parser.feed(resume_html or "")
    parser.close()

    kinds = [kind for kind, _ in parser.headings]
    if (parser.depth or len(kinds) != len(set(kinds))
            or any(len(heading) > 500 for _, heading in parser.headings)):
        return text  #Ambiguous/malformed metadata: preserve the resume

    for _, heading in parser.headings:
        #Escape punctuation and tolerate whitespace/case differences
        #The start anchor prevents matching a job title in employment history
        pattern = r"\A\s*" + r"\s+".join(
            re.escape(word) for word in heading.split()
        ) + r"(?=\s|$)"
        match = re.match(pattern, text, re.IGNORECASE)
        if match:
            text = text[match.end():].lstrip()

    return text

def preprocess(text, resume_html=""):
  #Normalize Unicode characters
  text = unicodedata.normalize("NFKC", text)

  #Remove Unicode replacement characters
  text = text.replace("\ufffd", " ")

  #Remove invisible characters
  text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)

  #remove job title
  text = remove_title(text, resume_html)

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

    #verify no overlapping IDs  
    assert set(train["ID"]).isdisjoint(validation["ID"])
    assert set(train["ID"]).isdisjoint(test["ID"])
    assert set(validation["ID"]).isdisjoint(test["ID"])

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
  df = df[["ID", "Resume_str", "Resume_html", "Category"]].copy()

  #remove missing values
  df = df.dropna(subset=["ID", "Resume_str", "Category"])
  df["Resume_html"] = df["Resume_html"].fillna("")

  #clean resume text
  df["Resume_str"] = df.apply(
      lambda row: preprocess(row["Resume_str"], row["Resume_html"]), axis=1
  )

  #HTML is only used to identify headings
  #keep the original output columns
  df = df[["ID", "Resume_str", "Category"]]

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
