
# AI Capstone Local Assistant — Project Documentation

> Replace every bracketed instruction with verified information from the codebase.

## 1. Overview
- **Purpose:** [What problem does the assistant solve?]
- **Users:** [Intended users]
- **Current status:** [Implemented / in progress / not implemented]

## 2. Architecture
Describe the actual request flow:

1. [Frontend or client sends a request]
2. [FastAPI route validates input]
3. [Conversation or memory layer is called]
4. [RAG retrieval / tools are called, if applicable]
5. [Ollama model generates a response]
6. [Response is returned and persisted, if applicable]

Add a Mermaid diagram after verifying each component:

```mermaid
flowchart TD
    A[User] --> B[Frontend / API Client]
    B --> C[FastAPI]
    C --> D[Assistant Orchestrator]
    D --> E[Memory / Retrieval / Tools]
    E --> F[Ollama Model]
    F --> C
    C --> B
```

## 3. Technology Stack
| Area | Technology | Actual usage |
|---|---|---|
| API | FastAPI | [Routes and validation] |
| LLM | Ollama | [Model and endpoint] |
| Storage | SQLite | [What is stored] |
| Retrieval | ChromaDB / LangChain | [Only if implemented] |
| Embeddings | [Model] | [Only if implemented] |
| Tests | pytest | [Test modules] |

Remove rows for components not present in the current code.

## 4. Repository Structure
[Paste an up-to-date, relevant directory tree. Exclude `.env`, virtual environments,
model files, databases, caches, and generated vector indexes.]

## 5. Setup
```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start required local services (for example, Ollama)
ollama list
```

Add the actual model-pull and startup commands used by this repository.

## 6. Configuration
Document variable names and safe example values only. Never include real API
keys, passwords, tokens, or connection strings.

| Variable | Required? | Purpose | Example |
|---|---|---|---|
| OLLAMA_BASE_URL | [Yes/No] | [Local model endpoint] | http://localhost:11434 |
| OLLAMA_MODEL | [Yes/No] | [Chat model] | llama3.2:3b |

## 7. Running the Application
[Document the exact verified command and local URL.]

## 8. Features and API
[Describe only implemented features. Link to API documentation.]

## 9. Testing
[Document test commands, test scope, and known external dependencies.]

## 10. Security and Privacy
- Keep `.env` and credentials out of Git.
- Validate inputs and handle errors without leaking secrets.
- Do not expose an unauthenticated Ollama endpoint publicly.
- Document what user data is stored and how it can be removed.
- [Add verified project-specific controls.]

## 11. Known Limitations
[List current limitations honestly.]

## 12. Future Improvements
[List realistic next steps.]
