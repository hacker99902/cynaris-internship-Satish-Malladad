
# API Documentation

> Fill this from the actual FastAPI routes and Pydantic schemas. Verify using `/docs`.

## Base URL
- Local: `http://127.0.0.1:8000`
- Deployed: [Add only after deployment is verified]

## Endpoints

### `GET /health`
- **Purpose:** [Describe actual health-check behavior]
- **Success response:** [Paste verified response]
- **Failure behavior:** [Describe if implemented]

### `POST /chat`
- **Purpose:** [Describe actual chat behavior]
- **Request body:** [Copy the actual Pydantic schema]
- **Success response:** [Paste a redacted, verified response]
- **Validation errors:** [Describe actual behavior]
- **External dependencies:** [Ollama, database, retrieval service, etc.]

### `GET /conversations`
- **Purpose:** [Describe actual behavior]
- **Query parameters:** [List actual parameters]
- **Response:** [Paste verified response shape]

Remove endpoint sections that do not exist and add all other implemented endpoints.

## Error handling
| HTTP status | Meaning in this API | Verified example |
|---|---|---|
| 200 | Successful request | [Example] |
| 422 | Request validation error, if FastAPI validation applies | [Example] |
| 500 | Unexpected server error, if returned | [Example] |

## Example request
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Hello"}'
```

Change the path and JSON body to match the actual endpoint schema before using.
