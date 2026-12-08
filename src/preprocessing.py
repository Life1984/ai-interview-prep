import pandas as pd
import re
import unicodedata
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
