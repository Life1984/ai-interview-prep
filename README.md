# AI Personalized Interview Preparation

A Python project that will turn a resume and a job description into a focused interview preparation plan.

**Project stage:** repository foundation. The application and model comparison are planned; no resume-analysis model is implemented yet.

## Project goals

- Identify skills mentioned in both the resume and the job description.
- Highlight job requirements that are not supported by the resume text.
- Recommend interview topics and practice questions tied to the role.
- Compare classical ML baselines with a Sentence-BERT approach.

## Planned model comparison

| Approach             | Planned role                                  |
| -------------------- | --------------------------------------------- |
| TF-IDF + SVM         | Classical text-classification baseline        |
| TF-IDF + Naive Bayes | Second classical text-classification baseline |
| Sentence-BERT        | Semantic matching approach                    |

Before comparing results, the team will define a shared prediction task, labeled evaluation examples, and a held-out test set. A missing skill mention will be reported as a resume evidence gap, rather than proof that the applicant lacks the skill.

## Roadmap

- [x] Write the project overview and contribution instructions.
- [x] Add a pull request template and automated completion checks.
- [x] Build resume and job-description parsing with sample documents.
- [x] Implement the SVM and Naive Bayes baselines.
- [x] Evaluate matching, gap detection, and interview-question usefulness.
- [x] Build the user interface and document the results.

## Pull request checklist and merge gate

Every pull request must explain:

1. What changed.
2. Why the change is needed.
3. How the change was tested or verified.
4. The related issue, or `No linked issue.`
5. What feedback the reviewer should focus on.

Authors must also complete the four required checkboxes in the PR template. The **PR requirements** check rejects missing sections, placeholder-only answers, missing checkboxes, and unchecked required items. It reruns when a PR description is edited or its branch changes.

(Reviewers still assess whether the description is accurate and whether the change is ready to merge. The automated check verifies completion, not the truth of the explanation).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md), create a branch, and open a pull request using the supplied template.

Run the repository's current tests with Python 3.10 or newer:

```bash
python -m unittest discover -s .github/tests -v
```

The tests currently cover the PR validator. Application tests will be added with the application.

## Repository guide

| File                                      | Purpose                                       |
| ----------------------------------------- | --------------------------------------------- |
| `.github/pull_request_template.md`        | The form shown when someone opens a PR        |
| `.github/workflows/pr-requirements.yml`   | Runs the required description check           |
| `.github/scripts/validate_pr.py`          | Validates the PR description and checklist    |
| `.github/workflows/repository-checks.yml` | Runs the validator's regression tests         |
| `.github/tests/test_pr_requirements.py`   | Tests complete and incomplete descriptions    |
| `docs/GITHUB_SETUP.md`                    | Enables the actual merge restriction          |
| `docs/PR_EXAMPLE.md`                      | A completed PR description authors can follow |

## Dataset Preprocessing

Download the [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset), place `Resume.csv` in `data/raw/`, and run:

```bash
pip install pandas numpy scikit-learn
python3 src/preprocessing.py
python3 validate_preprocessing.py
```

The preprocessing pipeline includes:

- HTML-based resume title removal.
- Text normalization and contact information removal.
- Exact and near-duplicate removal.
- Stratified dataset splitting.
- Dataset integrity and title-removal validation.

The processed dataset contains 2,477 resumes across 24 categories.

- Training: 1,733 resumes (70%)
- Validation: 372 resumes (15%)
- Testing: 372 resumes (15%)

All generated datasets are saved in `data/processed/`.

Both models should use the same dataset splits for a fair comparison.

If the validator reports possible title remnants, review `data/processed/title_review.csv` manually. Flagged records are not necessarily errors.
