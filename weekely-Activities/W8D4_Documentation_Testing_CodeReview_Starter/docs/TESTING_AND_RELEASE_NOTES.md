
# Testing and Release Notes — W8D4

## Test strategy

| Test level | What to verify | Suggested approach |
|---|---|---|
| Unit | Calculator, date tools, converters, validation | pytest; no network |
| API | Request validation, status codes, response schema | FastAPI TestClient |
| Database | Create/read/update behavior and isolation | Temporary test DB |
| Memory/RAG | Chunking, retrieval, metadata, empty results | Small deterministic fixtures |
| Integration | Ollama and external components | Explicit opt-in tests; service must be running |
| Regression | Previously fixed defects | Keep a test for each important fix |

## Results log

| Date | Command | Result | Notes |
|---|---|---|---|
| [YYYY-MM-DD] | `pytest -q` | [PASS/FAIL] | [Actual output summary] |
| [YYYY-MM-DD] | `ruff check .` | [PASS/FAIL/N/A] | [Actual output summary] |

## Code review findings

| Finding | Severity | File/area | Action taken | Status |
|---|---|---|---|---|
| [Finding from review] | [High/Medium/Low] | [Path] | [Fix or rationale] | [Resolved/Open/Accepted] |

## CIA review log

1. **Interaction 1:** [Prompt/question asked and useful feedback]
2. **Interaction 2:** [Prompt/question asked and useful feedback]

Do not invent review interactions; fill this only after completing them.

## Release checklist
- [ ] All required tests run.
- [ ] No unexplained test failures.
- [ ] Lint/static checks run if configured.
- [ ] Documentation matches actual code.
- [ ] Secrets and generated files excluded.
- [ ] API behavior manually smoke-tested.
- [ ] Git diff reviewed.
- [ ] Changes committed and pushed.
