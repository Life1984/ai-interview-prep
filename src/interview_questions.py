'''
---------------------------------------------------------------------
File: interview_questions.py
---

Actual file that is run.
Get Resume ID # -> Category -> Questions = Ascii card

Retrieves the practice questions for one predicted resume category. 

Examples (Repo Root):

python src/interview_questions.py --list-ids 
python src/interview_questions.py --resume-id 15479281
python src/interview_questions.py --category "information technology"
---------------------------------------------------------------------
'''
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from shutil import get_terminal_size
from textwrap import wrap

PROJECT = Path(__file__).resolve().parents[1]
BANK_PATH = PROJECT / "data" / "interview_questions.json"
MODEL1_PREDICTIONS = PROJECT / "results" / "model1_test_predictions.csv"
QUESTION_KINDS = ("role", "scenario", "behavioral")


@lru_cache(maxsize=1)
def _bank():
    #Can serve multiple resumes without rereading the file
    with BANK_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def _category_key(category):
    if not isinstance(category, str) or not category.strip():
        raise ValueError("A nonempty predicted category is required.")
    #Keep the classifier's labels, whilst also accepting human input
    return "-".join(category.upper().replace("_", " ").replace("-", " ").split())


def recommend_questions(predicted_category: str) -> dict[str, str]:
    """Return three questions keyed by kind. No resume text or true label needed."""
    key = _category_key(predicted_category)
    bank = _bank()
    if key not in bank:
        raise ValueError(f"No questions for {key!r}. Use --list to see supported categories.")
    #Return a fresh mapping so a caller cannot modify the shared bank by accident
    return {kind: bank[key][kind] for kind in QUESTION_KINDS}


def available_resume_ids(path: Path) -> list[str]:
    """List IDs with a single nonempty prediction, in CSV order."""
    selectable = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"ID", "predicted"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must have ID and predicted columns.")
        for row in reader:
            resume_id = row["ID"]
            if not resume_id or not resume_id.strip():
                continue
            # Keep the ID exactly as written (including leading zeros) for --resume-id.
            if resume_id in selectable:
                selectable[resume_id] = False  # Multiple rows make the lookup ambiguous.
            else:
                selectable[resume_id] = bool((row["predicted"] or "").strip())
    return [resume_id for resume_id, valid in selectable.items() if valid]


def predicted_category_for_id(path: Path, resume_id: str) -> str:
    """Read one prediction by ID. Extra columns, including 'true', are ignored."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"ID", "predicted"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must have ID and predicted columns.")
        labels = [row["predicted"] for row in reader if row["ID"] == resume_id]

    if not labels:
        raise ValueError(f"Resume ID {resume_id!r} was not found in {path}.")
    if len(labels) > 1:
        raise ValueError(f"Multiple predictions for ID {resume_id!r}; use one model's file.")
    return _category_key(labels[0])


def format_question_card(details, questions, width):
    """Draw the selected field and its questions using plain characters."""
    #Each section gets its own divider so a wrapped question stays with its label
    sections = [["INTERVIEW PRACTICE"], details]
    for number, (kind, prompt) in enumerate(questions.items(), start=1):
        sections.append([f"{number}. {kind.title()}", prompt])

    #Row = two border characters/two spaces
    #LEAVE columns for the text instead
    width = max(1, min(width, 64))
    framed = width >= 24
    inner = width - 4 if framed else width
    divider = "+" + "-" * (width - 2) + "+" if framed else ""
    lines = []
    for index, section in enumerate(sections):
        if index or framed:
            lines.append(divider)
        for paragraph in section:
            for line in wrap(paragraph, width=inner, break_on_hyphens=False):
                if framed:
                    line = line.center(inner) if index == 0 else line.ljust(inner)
                    line = f"| {line} |"
                lines.append(line)
    if framed:
        lines.append(divider)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume-id", help="Use a saved prediction for this resume ID.")
    mode.add_argument("--list-ids", action="store_true",
                      help="List resume IDs in the predictions CSV, one per line.")
    mode.add_argument("--category", help="Preview questions for a field you choose.")
    mode.add_argument("--list", action="store_true", help="List supported fields.")
    parser.add_argument("--predictions", type=Path,
                        help="CSV with ID,predicted columns (default: Model 1 results).")
    parser.add_argument("--plain", action="store_true",
                        help="Print questions without the ASCII frame.")
    args = parser.parse_args(argv)
    if args.predictions is not None and args.resume_id is None and not args.list_ids:
        parser.error("--predictions is used with --resume-id or --list-ids.")

    try:
        if args.list:
            print("\n".join(sorted(_bank())))
            return
        if args.list_ids:
            path = args.predictions or MODEL1_PREDICTIONS
            ids = available_resume_ids(path)
            if not ids:
                raise ValueError(f"No resume IDs with a unique, nonempty prediction in {path}.")
            print("\n".join(ids))
            return
        if args.resume_id is not None:
            path = args.predictions or MODEL1_PREDICTIONS
            category = predicted_category_for_id(path, args.resume_id)
            details = [f"Resume {args.resume_id}", f"Predicted category: {category}"]
        else:
            category = _category_key(args.category)
            details = [f"Selected practice category: {category}"]

        questions = recommend_questions(category)
        if args.plain:
            print(" | ".join(details))
            for number, (kind, prompt) in enumerate(questions.items(), start=1):
                print(f"{number}. [{kind.title()}] {prompt}")
        else:
            print(format_question_card(details, questions, get_terminal_size().columns))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
