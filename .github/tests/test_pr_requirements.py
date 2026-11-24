"""Regression tests for the actual validator used by GitHub Actions."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "validate_pr.py"
SPEC = importlib.util.spec_from_file_location("validate_pr", SCRIPT)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)
VALID = (ROOT / "docs" / "PR_EXAMPLE.md").read_text(encoding="utf-8")


class DescriptionTests(unittest.TestCase):
    def test_complete_description_passes(self):
        self.assertEqual(validator.validate(VALID), [])

    def test_blank_and_null_fail(self):
        for body in (None, "", "  \n"):
            with self.subTest(body=body):
                self.assertTrue(validator.validate(body))

    def test_unchanged_template_fails(self):
        template = (ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
        errors = validator.validate(template)
        self.assertEqual(len(errors), len(validator.REQUIRED_SECTIONS) + len(validator.REQUIRED_CHECKS))

    def test_each_missing_section_fails(self):
        for title in validator.REQUIRED_SECTIONS:
            with self.subTest(title=title):
                body = VALID.replace("## " + title, "## Optional notes", 1)
                self.assertTrue(any(title in e for e in validator.validate(body)))

    def test_comment_only_answer_fails(self):
        body = VALID.replace("Added the repository overview, PR template, and automated PR requirements check.", "<!-- This describes what changed, but it is only a comment. -->")
        self.assertTrue(any("What changed" in e for e in validator.validate(body)))

    def test_common_placeholders_fail(self):
        original = "Added the repository overview, PR template, and automated PR requirements check."
        for placeholder in ("TODO", "TBD", "N/A", "...", "**TODO**", "Replace this text"):
            with self.subTest(placeholder=placeholder):
                self.assertTrue(validator.validate(VALID.replace(original, placeholder)))

    def test_uppercase_checked_boxes_pass(self):
        self.assertEqual(validator.validate(VALID.replace("[x]", "[X]")), [])

    def test_each_unchecked_required_box_fails(self):
        for label in validator.REQUIRED_CHECKS:
            with self.subTest(label=label):
                body = VALID.replace("- [x] " + label, "- [ ] " + label)
                self.assertTrue(any(label in e for e in validator.validate(body)))

    def test_deleted_required_box_fails(self):
        label = validator.REQUIRED_CHECKS[0]
        body = VALID.replace("- [x] " + label, "")
        self.assertTrue(any("Missing required checkbox" in e for e in validator.validate(body)))

    def test_checkboxes_outside_checklist_do_not_count(self):
        body = VALID.replace("## Checklist", "## Unrelated notes") + "\n## Checklist\n"
        self.assertEqual(sum("Missing required checkbox" in e for e in validator.validate(body)), 4)

    def test_optional_unchecked_box_is_allowed(self):
        self.assertEqual(validator.validate(VALID + "\n- [ ] Optional: attach a screenshot.\n"), [])

    def test_example_checkboxes_in_code_do_not_count(self):
        body = VALID.replace("## Checklist\n", "## Checklist\n```markdown\n") + "\n```\n"
        self.assertEqual(sum("Missing required checkbox" in e for e in validator.validate(body)), 4)

    def test_example_headings_in_code_do_not_count(self):
        self.assertTrue(validator.validate("```markdown\n" + VALID + "\n```"))

    def test_indented_code_checkboxes_do_not_count(self):
        body = VALID.replace("- [x] ", "    - [x] ")
        self.assertEqual(sum("Missing required checkbox" in e for e in validator.validate(body)), 4)

    def test_code_only_test_evidence_is_allowed(self):
        original = "Ran the validator regression tests and checked one complete and one incomplete PR description locally."
        body = VALID.replace(original, "```bash\npython -m unittest discover -s .github/tests -v\n```")
        self.assertEqual(validator.validate(body), [])

    def test_duplicate_required_heading_fails(self):
        self.assertTrue(any("exactly one" in e for e in validator.validate(VALID + "\n## What changed\nAnother answer.\n")))

    def test_duplicate_required_checkbox_fails(self):
        body = VALID + "\n- [x] " + validator.REQUIRED_CHECKS[0] + "\n"
        self.assertTrue(any("exactly one copy" in e for e in validator.validate(body)))

    def test_required_checkboxes_in_comments_do_not_count(self):
        label = validator.REQUIRED_CHECKS[0]
        body = VALID.replace("- [x] " + label, "<!-- - [x] " + label + " -->")
        self.assertTrue(validator.validate(body))


class CommandLineTests(unittest.TestCase):
    def run_event(self, payload):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "event.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            env = os.environ.copy()
            env.pop("GITHUB_STEP_SUMMARY", None)
            env.pop("GITHUB_ACTIONS", None)
            return subprocess.run([sys.executable, str(SCRIPT), "--event-file", str(path)], capture_output=True, text=True, env=env)

    def test_complete_github_event_exits_zero(self):
        self.assertEqual(self.run_event({"pull_request": {"body": VALID}}).returncode, 0)

    def test_incomplete_github_event_exits_one(self):
        self.assertEqual(self.run_event({"pull_request": {"body": "TODO"}}).returncode, 1)

    def test_null_description_exits_one(self):
        self.assertEqual(self.run_event({"pull_request": {"body": None}}).returncode, 1)

    def test_wrong_event_fails_closed(self):
        self.assertEqual(self.run_event({"action": "opened"}).returncode, 1)

    def test_shell_syntax_is_only_text(self):
        body = VALID.replace("No linked issue.", 'No linked issue. Literal example: $(exit 99); `echo hello`.', 1)
        self.assertEqual(self.run_event({"pull_request": {"body": body}}).returncode, 0)


if __name__ == "__main__":
    unittest.main()

