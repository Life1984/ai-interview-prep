# Contributing

## Make a focused change

Start from the current default branch, then create a short-lived branch:

```bash
git switch main
git pull
git switch -c feature/short-description
```

Use a name such as `feature/resume-upload`, `fix/empty-description`, or `docs/evaluation-plan`.

## Verify the change

Run the existing validator tests:

```bash
python -m unittest discover -s .github/tests -v
```

As application code is added, also run the tests for the feature you changed. For documentation-only work, describe what you checked, such as links, formatting, or consistency with the implementation.

## Open a pull request

1. Push your branch and open a PR against `main`.
2. Fill in every required section of the template. Keep the level-two headings and required checkbox labels.
3. Complete the four required checkboxes after doing the corresponding work.
4. Check the results in the PR's Checks tab. If **PR requirements** fails, its summary explains what to fix.
5. Edit the PR description to fix missing information. This automatically reruns the check.

An example is available in [PR_EXAMPLE.md](docs/PR_EXAMPLE.md).

`TODO`, `TBD`, `N/A`, comment-only answers, and blank sections do not count as completed answers. If there is no issue, write `No linked issue.` If you have no particular review question, write `No specific feedback requested.`

You may add optional sections or checkboxes. Optional unchecked boxes do not block merging; the four required boxes must remain and be checked.

## Review expectations

Review the explanation, the actual diff, and the verification evidence. A passing description check does not establish that the implementation is correct.

For changes to the template or validator, update their regression tests in the same PR. The description check deliberately uses the trusted version of the validator, not code supplied by the PR being checked.

