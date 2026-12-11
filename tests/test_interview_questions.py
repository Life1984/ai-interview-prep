'''
---------------------------------------------------------------------
File: test_interview_questions.py
---

Tests for the handoff between the resume classifier and the questions
bank.
(This runs seperately to check the program. Verifies that the questi-
ons follow the model's prediction even when the prediction is wrong).
---------------------------------------------------------------------
'''
import csv
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "interview_questions.py"
SPEC = importlib.util.spec_from_file_location("interview_questions", SCRIPT)
questions = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(questions)


class PracticeQuestionsTests(unittest.TestCase):
    def test_every_dataset_category_has_three_distinct_prompts(self):
        #Classification from project's per-category classification report
        categories = set(
            "ACCOUNTANT ADVOCATE AGRICULTURE APPAREL ARTS AUTOMOBILE AVIATION "
            "BANKING BPO BUSINESS-DEVELOPMENT CHEF CONSTRUCTION CONSULTANT DESIGNER "
            "DIGITAL-MEDIA ENGINEERING FINANCE FITNESS HEALTHCARE HR "
            "INFORMATION-TECHNOLOGY PUBLIC-RELATIONS SALES TEACHER".split()
        )
        all_prompts = []
        for category in categories:
            found = questions.recommend_questions(category)
            self.assertEqual(list(found), ["role", "scenario", "behavioral"])
            self.assertTrue(all(isinstance(q, str) and q.strip() for q in found.values()))
            all_prompts.extend(found.values())
        self.assertEqual(len(set(all_prompts)), 3 * len(categories))

    def test_manual_and_model_spellings_select_the_same_field(self):
        for name in ("information technology", "information_technology", " Information-Technology "):
            with self.subTest(name=name):
                self.assertEqual(questions.recommend_questions(name),
                                 questions.recommend_questions("INFORMATION-TECHNOLOGY"))

    def test_unknown_or_blank_category_does_not_silently_pick_a_field(self):
        for value in ("UNRECOGNIZED", "", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                questions.recommend_questions(value)

    def test_cli_recommends_for_prediction_even_when_true_label_disagrees(self):
        #iOnly ID and predicted participate
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["ID", "true", "predicted", "correct", "resume_start"])
                writer.writerow(["7", "TEACHER", "TEACHER", "True", "irrelevant"])
                writer.writerow(["007", "HR", "CHEF", "False", "other, text"])
            run = subprocess.run(
                [sys.executable, str(SCRIPT), "--resume-id", "007", "--predictions", str(path)],
                cwd=folder, capture_output=True, text=True, check=True,
                env={**os.environ, "COLUMNS": "48"},
            )
        rows = run.stdout.splitlines()
        self.assertTrue(run.stdout.isascii())
        self.assertTrue(all(len(row) == 48 for row in rows))
        self.assertEqual(rows[0], rows[-1])
        #Read across wrapped lines and separators
        contents = " ".join(row[1:-1].strip() for row in rows if row.startswith("|"))
        self.assertIn("Resume 007 Predicted category: CHEF", contents)
        for prompt in questions.recommend_questions("CHEF").values():
            self.assertIn(prompt, contents)
        self.assertNotIn(questions.recommend_questions("HR")["scenario"], contents)
        self.assertNotIn("other, text", run.stdout)

    def test_selected_field_is_not_presented_as_a_prediction(self):
        for flags in ([], ["--plain"]):
            with self.subTest(flags=flags):
                run = subprocess.run(
                    [sys.executable, str(SCRIPT), "--category", "hr", *flags],
                    capture_output=True, text=True, check=True,
                    env={**os.environ, "COLUMNS": "80"},
                )
                self.assertIn("Selected practice category: HR", run.stdout)
                self.assertNotIn("Predicted category", run.stdout)
                if flags:
                    self.assertEqual(len(run.stdout.splitlines()), 4)
                    self.assertIn("1. [Role] " + questions.recommend_questions("HR")["role"],
                                  run.stdout)
                else:
                    self.assertIn("INTERVIEW PRACTICE", run.stdout)

    def test_very_narrow_terminal_keeps_questions_readable(self):
        prompts = questions.recommend_questions("HR")
        card = questions.format_question_card(["Selected practice category: HR"], prompts, 20)
        rows = card.splitlines()
        self.assertLessEqual(max(map(len, rows)), 20)
        self.assertIn("INTERVIEW PRACTICE", rows)
        for prompt in prompts.values():
            self.assertIn(prompt, " ".join(rows))

    def test_prediction_file_does_not_need_true_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            path.write_text("ID,predicted\n100,ENGINEERING\n", encoding="utf-8")
            self.assertEqual(questions.predicted_category_for_id(path, "100"), "ENGINEERING")

    def test_requires_one_nonempty_prediction_for_the_requested_id(self):
        examples = [
            ("ID,true\n100,HR\n", "ID and predicted"),
            ("ID,Category\n100,HR\n", "ID and predicted"),
            ("ID,predicted\n101,HR\n", "not found"),
            ("ID,predicted\n100,HR\n100,CHEF\n", "Multiple predictions"),
            ("ID,predicted\n100,\n", "nonempty"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            for content, message in examples:
                with self.subTest(message=message):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        questions.predicted_category_for_id(path, "100")


if __name__ == "__main__":
    unittest.main()
