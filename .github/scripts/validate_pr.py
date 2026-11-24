"""
Check that a PR description contains the required answers and checked items.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterator


REQUIRED_SECTIONS = (
    "What changed",
    "Why this change is needed",
    "How this was tested",
    "Related issue",
    "Reviewer feedback requested",
)

REQUIRED_CHECKS = (
    "I described what changed and why.",
    "I explained how I verified this change.",
    'I linked an issue or wrote "No linked issue."',
    "I identified feedback needed from the reviewer.",
)

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
CHECKBOX = re.compile(r"^ {0,3}[-*+]\s+\[([ xX])\]\s+(.+?)\s*$")
COMMENTS = re.compile(r"<!--.*?(?:-->|$)", re.DOTALL)
PLACEHOLDERS = {
    "todo", "tbd", "n/a", "na", "none", "not applicable", "fill in",
    "fill this in", "replace this", "replace this text", "write here",
    "describe here", "your answer here",
}


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def markdown_lines(text: str) -> Iterator[tuple[str, bool]]:
    """Yield lines plus whether they are fenced code, so examples are not headings."""
    fence_char = ""
    fence_length = 0
    for line in text.splitlines():
        match = FENCE.match(line)
        if match:
            marker, suffix = match.groups()
            if not fence_char:
                fence_char, fence_length = marker[0], len(marker)
                yield line, True
                continue
            if marker[0] == fence_char and len(marker) >= fence_length and not suffix.strip():
                yield line, True
                fence_char, fence_length = "", 0
                continue
        yield line, bool(fence_char)


def sections_from(body: str) -> tuple[dict[str, list[str]], set[str]]:
    sections: dict[str, list[str]] = {}
    duplicates: set[str] = set()
    current: str | None = None
    for line, in_code in markdown_lines(COMMENTS.sub("", body)):
        heading = None if in_code else HEADING.match(line)
        if heading and len(heading[1]) <= 2:
            current = normalize(heading[2]) if len(heading[1]) == 2 else None
            if current is not None:
                if current in sections:
                    duplicates.add(current)
                sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return sections, duplicates


def has_answer(lines: list[str]) -> bool:
    meaningful: list[str] = []
    for line, in_code in markdown_lines("\n".join(lines)):
        if FENCE.match(line) or (not in_code and (CHECKBOX.match(line) or HEADING.match(line))):
            continue
        meaningful.append(line)
    answer = "\n".join(meaningful).strip()
    # Formatting, punctuation, and an instruction comment alone are not answers.
    plain = re.sub(r"[`*_>#]", "", answer).strip(" \t\r\n.-:;")
    return any(char.isalnum() for char in plain) and normalize(plain) not in PLACEHOLDERS


def validate(body: str | None) -> list[str]:
    if not body or not body.strip():
        return ["The PR description is empty. Fill out the pull request template."]
    sections, duplicates = sections_from(body)
    errors: list[str] = []
    for title in REQUIRED_SECTIONS:
        key = normalize(title)
        if key not in sections:
            errors.append(f'Missing required section: "{title}".')
        elif key in duplicates:
            errors.append(f'Keep exactly one "{title}" section.')
        elif not has_answer(sections[key]):
            errors.append(f'Fill in "{title}" with an answer, not a placeholder.')

    checklist_key = normalize("Checklist")
    if checklist_key not in sections:
        errors.append('Missing required "Checklist" section.')
        return errors
    if checklist_key in duplicates:
        errors.append('Keep exactly one "Checklist" section.')
    found: dict[str, list[bool]] = {}
    for line, in_code in markdown_lines("\n".join(sections[checklist_key])):
        match = None if in_code else CHECKBOX.match(line)
        if match:
            state, label = match.groups()
            found.setdefault(normalize(label), []).append(state.casefold() == "x")
    for label in REQUIRED_CHECKS:
        states = found.get(normalize(label), [])
        if not states:
            errors.append(f'Missing required checkbox: "{label}"')
        elif len(states) != 1:
            errors.append(f'Keep exactly one copy of this required checkbox: "{label}"')
        elif not states[0]:
            errors.append(f'Complete this required checkbox: "{label}"')
    return errors


def report(errors: list[str]) -> None:
    summary = ["# PR requirements", "", "Passed." if not errors else "Please update the PR description:"]
    summary.extend(f"- {error}" for error in errors)
    print("\n".join(summary))
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for error in errors:
            escaped = error.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::error title=Incomplete PR description::{escaped}")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--event-file", type=Path, help="GitHub pull request event JSON")
    source.add_argument("--body-file", type=Path, help="Markdown description for a local check")
    args = parser.parse_args()
    try:
        if args.body_file:
            body = args.body_file.read_text(encoding="utf-8")
        else:
            event_file = args.event_file or (Path(os.environ["GITHUB_EVENT_PATH"]) if os.environ.get("GITHUB_EVENT_PATH") else None)
            if event_file is None:
                parser.error("Use --body-file or --event-file, or set GITHUB_EVENT_PATH.")
            event = json.loads(event_file.read_text(encoding="utf-8"))
            pull_request = event.get("pull_request") if isinstance(event, dict) else None
            if not isinstance(pull_request, dict):
                raise ValueError("The event must contain a pull_request object.")
            body = pull_request.get("body")
            if body is not None and not isinstance(body, str):
                raise ValueError("The pull request body must be text or null.")
        errors = validate(body)
    except (OSError, ValueError) as exc:
        report([f"Cannot read the PR description: {exc}"])
        return 1
    report(errors)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

