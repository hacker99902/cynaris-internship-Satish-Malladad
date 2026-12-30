
# W8D4 — Documentation, Testing & Code Review Starter

This is a **non-invasive documentation and quality-review overlay** for the
AI Capstone Local Assistant. It provides documentation templates, a test plan,
a code-review checklist, and a small optional FastAPI quality-gate test.

**Do not replace your existing `app/`, `tests/`, `requirements.txt`, `.env`,
database, or project README blindly.** Merge the documentation and checklist
files, then adapt the optional test to the actual endpoints and behavior in
your current codebase.

## Suggested workflow

1. Review the existing project structure and current README.
2. Update the documentation templates with the real architecture, commands,
   environment variables, endpoints, and limitations.
3. Run the existing test suite first and save the baseline output.
4. Add/adapt tests for important success and failure cases.
5. Run linting and tests; fix issues rather than hiding or skipping failures.
6. Ask CIA Full Stack Mentor Mode for at least two code-review interactions.
7. Resolve valid findings and record any accepted limitations.
8. Capture evidence and complete `SELF_REVIEW.md`.
9. Make at least two descriptive commits and push the Week 8 branch.

## 1. Documentation

Copy and complete:
- `docs/PROJECT_DOCUMENTATION_TEMPLATE.md`
- `docs/API_DOCUMENTATION_TEMPLATE.md`
- `docs/TESTING_AND_RELEASE_NOTES.md`

Use facts from your actual implementation. Do not claim a feature, endpoint,
test, or deployment works unless you verified it.

## 2. Tests

The optional test file is in `tests_w8d4/`. It checks basic FastAPI app
contracts using `TestClient`. It assumes `app.main:app` exists and that the
application exposes `/health` and `/docs`. If your health route differs, adapt
the test to the real route instead of changing working application behavior.

Install test dependencies if they are not already installed:

```bash
pip install pytest httpx
```

Run the optional tests from the project root:

```bash
pytest -q tests_w8d4
```

Run your existing suite separately:

```bash
pytest -q
```

If your project uses a virtual environment, activate it first. If tests need
Ollama, ChromaDB, network access, or a database, document those dependencies.
Prefer unit tests with mocks for external services and separate integration
tests that clearly state their prerequisites.

## 3. Quality checks

If Ruff is already part of your project:

```bash
ruff check .
```

Do not install or enforce a new formatter/linter without checking the project's
existing conventions. Review secrets and generated files before staging:

```bash
git status --short
git diff --check
```

## 4. Evidence to capture

- Full test command and final pass/fail summary.
- Lint command and result, if linting is configured.
- One example API request/response from the running app.
- Completed code-review checklist and two CIA interaction notes.
- Any known failing or skipped tests with the reason.
