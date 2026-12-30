
# Optional W8D4 tests

These tests assume your existing FastAPI project exports `app` from
`app.main` and has a `GET /health` endpoint.

Run from the project root:

```bash
pip install pytest httpx
pytest -q tests_w8d4
```

If your app has a different module path or health route, update the import and
test to reflect the actual implementation. Do not change application code just
to make this optional template pass.
