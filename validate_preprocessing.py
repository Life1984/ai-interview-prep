"""
Check the CSV file spit out by preprocessing.py

Run from within the repo's root:
python validate_preprocessing.py

Only file that is written is: title_review.csv aside from the clean .csv file.

0 = checks passed
1 = file/data failure
2 = possible titles needs review
"""
import argparse
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
import unicodedata

import pandas as pd


def comparable(text):
    """Normalize formatting for comparisons"""
    text = unicodedata.normalize("NFKC", unescape(text))
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    return " ".join(text.split()).casefold()


class TitleParser(HTMLParser):
    """Read the supplied dataset's NAME section, excluding the employment titles"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.parts = []
        self.headings = []

    def handle_starttag(self, tag, attrs):
        if tag != "div":
            return
        section_id = dict(attrs).get("id") or ""
        if not self.depth and section_id.upper().startswith("SECTION_NAME"):
            self.depth = 1
            self.parts = []
        elif self.depth:
            self.depth += 1

    def handle_endtag(self, tag):
        if tag == "div" and self.depth:
            self.depth -= 1
            if not self.depth:
                heading = " ".join(" ".join(self.parts).split())
                if heading:
                    self.headings.append(heading)

    def handle_data(self, data):
        if self.depth:
            self.parts.append(data)


def starts_with_words(text, prefix):
    # Require a complete prefix; IT must not match the beginning of ITALIAN.
    return re.match(re.escape(prefix) + r"(?=\s|$)", text) is not None


def find_title_candidates(original, cleaned):
    """
    Flag possible full/partial title remnants for human inspection.
    These are review candidates, not proof of an error. 
    DO NOT delete them automatically, please!
    """
    source = original.set_index("ID")
    candidates = []
    checked = 0
    for row in cleaned.to_dict(orient="records"):
        raw = source.loc[row["ID"]]
        parser = TitleParser()
        parser.feed(raw["Resume_html"])
        parser.close()
        if parser.depth or len(parser.headings) != 1:
            continue
        title = parser.headings[0]
        canonical_title = comparable(title)
        if not starts_with_words(comparable(raw["Resume_str"]), canonical_title):
            # Some source texts already start at Summary/Objective/Work History.
            continue
        checked += 1
        output_start = comparable(row["Resume_str"])
        words = canonical_title.split()
        for offset in range(len(words)):
            suffix = " ".join(words[offset:])
            if starts_with_words(output_start, suffix):
                candidates.append({
                    "ID": row["ID"], "Category": row["Category"],
                    "original_title": title, "possible_remaining_title": suffix,
                    "cleaned_start": row["Resume_str"][:250],
                })
                break
    return candidates, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/Resume.csv"))
    parser.add_argument("--cleaned", type=Path,
                        default=Path("data/processed/cleaned_resumes.csv"))
    args = parser.parse_args()

    try:
        # String IDs avoid accidental numeric conversions during source matching.
        original = pd.read_csv(args.raw, dtype=str, keep_default_na=False)
        cleaned = pd.read_csv(args.cleaned, dtype=str, keep_default_na=False)
        required = {"ID", "Resume_str", "Category"}
        if not required | {"Resume_html"} <= set(original.columns):
            raise ValueError("Raw CSV needs ID, Resume_str, Resume_html, Category.")
        if set(cleaned.columns) != required:
            raise ValueError("Cleaned CSV must contain only ID, Resume_str, Category.")
        if original["ID"].str.strip().eq("").any() or original["ID"].duplicated().any():
            raise ValueError("Source IDs are missing or repeated; inspect the source.")

        print(f"Source: {len(original):,} rows")
        print(f"Cleaned: {len(cleaned):,} rows; {cleaned['Category'].nunique()} categories")
        labels = original.set_index("ID")["Category"]
        checks = {
            "Cleaned dataset is nonempty": not cleaned.empty,
            "IDs, labels, and resume text are nonempty": all(
                cleaned[column].str.strip().ne("").all() for column in required),
            "Resume IDs are unique": not cleaned["ID"].duplicated().any(),
            "Every output ID exists in the source": cleaned["ID"].isin(labels.index).all(),
            "Category labels match the original by ID":
                cleaned["Category"].eq(cleaned["ID"].map(labels)).all(),
            "All source categories are retained":
                set(cleaned["Category"]) == set(original["Category"]),
            "No identical cleaned resume texts": not cleaned["Resume_str"].duplicated().any(),
        }
        for description, passed in checks.items():
            print(f"{'PASS' if passed else 'FAIL'}: {description}")
        if not all(checks.values()):
            return 1

        candidates, checked = find_title_candidates(original, cleaned)
        review_path = args.cleaned.with_name("title_review.csv")
        pd.DataFrame(candidates, columns=[
            "ID", "Category", "original_title", "possible_remaining_title", "cleaned_start"
        ]).to_csv(review_path, index=False)
        print(f"Compared {checked:,} retained records with a known source opening title.")
        print(f"Records not covered by that title check: {len(cleaned) - checked}")
        print(f"Possible title remnants: {len(candidates)}; review {review_path}")
        print("Inspect before/after samples for lost body text as well.")
        if candidates:
            print("REVIEW NEEDED: file checks passed; inspect the flagged title openings.")
            return 2
        print("File checks passed; no title-prefix candidates found. Manual review still applies.")
        return 0
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"Validation error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
