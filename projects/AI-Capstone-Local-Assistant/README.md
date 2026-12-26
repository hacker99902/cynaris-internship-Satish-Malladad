# AI Capstone Project: Local AI Assistant

A locally running AI assistant built with **FastAPI, Ollama, SQLite, and semantic memory**. The application combines a local language model with practical tools so users can perform calculations and conversions, work with dates, check weather, and search the web through one assistant interface.

## 1. Project Overview

The **AI Capstone Local Assistant** is a tool-using conversational assistant. Rather than relying only on a language model, it can use registered tools to handle requests that require calculations, date operations, unit conversions, web search, or weather information.

The project includes:
- A FastAPI backend for assistant APIs.
- Ollama integration for local language-model inference.
- SQLite persistence.
- A semantic-memory module using local embeddings.
- A central registry for assistant tools.
- A browser-based frontend built with HTML, CSS, and JavaScript.
- Automated tests for API, database, memory, and tool components.

## 2. Main Features

### Conversational AI
- Accepts user messages through the API and browser interface.
- Uses the locally hosted Ollama model `llama3.2:3b`.
- Keeps model communication in a dedicated Ollama client module.

### Tool Calling

The project contains seven registered tools:

| Tool | Purpose |
| --- | --- |
| `calculate` | Evaluates mathematical expressions. |
| `get_current_date` | Returns the current date. |
| `get_current_datetime` | Returns the current date and time. |
| `days_between_dates` | Calculates the number of days between dates. |
| `convert_units` | Converts supported measurement units. |
| `web_search` | Performs a web search. |
| `get_weather` | Retrieves weather information. |

The tools are implemented as separate modules and connected through a central registry.

### Persistent and Semantic Memory
- Uses SQLite for local persistent data.
- Includes a database module for data operations.
- Includes a semantic-memory module for meaning-based memory functionality.
- Uses Ollama's `nomic-embed-text` model for embeddings.

### Web Interface
- Browser interface in the `frontend/` directory.
- HTML for structure, CSS for styling, and JavaScript for interaction.
- Communicates with the FastAPI backend.

### API
- FastAPI backend with health, chat, and conversation-related functionality.
- Interactive OpenAPI documentation through `/docs`.

## 3. Architecture and Request Flow

1. **User interface** — The user submits a message through the web frontend or API.
2. **FastAPI application** — Receives and validates the request.
3. **Assistant orchestration** — Processes the request and determines whether a registered tool is needed.
4. **Tool execution** — Invokes the appropriate function through the tool registry.
5. **Local LLM** — The Ollama client communicates with the local model to generate the response.
6. **Memory layer** — Database and semantic-memory modules provide persistence and memory functionality.
7. **Response** — The backend returns the assistant response to the client.

### High-level architecture

```text
                  User
                   |
           Web Frontend / API
                   |
                FastAPI
                   |
        Assistant Orchestration
              /          \
             /            \
       Tool Registry    Ollama Client
            |                |
      Registered Tools    Local LLM
            |
    Calculator, Dates,
    Unit Converter,
    Web Search, Weather

          Memory Layer
           /       \
        SQLite   Semantic Memory
                      |
                Local Embeddings
```

## 4. Technology Stack

| Area | Technologies |
| --- | --- |
| Backend API | Python, FastAPI, Uvicorn |
| Local LLM runtime | Ollama |
| Chat model | `llama3.2:3b` |
| Embedding model | `nomic-embed-text` |
| Database | SQLite |
| Memory | Semantic-memory module and local embeddings |
| Frontend | HTML, CSS, JavaScript |
| Testing | pytest |
| API schemas | Pydantic / FastAPI |

## 5. Project Directory Structure

```text
AI-Capstone-Local-Assistant/
├── app/
│   ├── main.py                  # FastAPI application and API routes
│   ├── config.py                # Application configuration
│   ├── schemas.py               # Request and response schemas
│   ├── llm/
│   │   └── ollama_client.py     # Client for the local Ollama model
│   ├── memory/
│   │   ├── database.py          # SQLite database operations
│   │   └── semantic_memory.py   # Semantic memory functionality
│   └── tools/
│       ├── calculator.py        # Mathematical calculations
│       ├── date_tools.py        # Date and date-time tools
│       ├── registry.py          # Central tool registration
│       ├── unit_converter.py    # Unit conversion
│       ├── web_search.py        # Web search tool
│       └── weather.py           # Weather tool
├── frontend/
│   ├── index.html               # Assistant web interface
│   ├── style.css                # Frontend styling
│   └── script.js                # Frontend interaction logic
├── tests/
│   ├── test_api.py              # API tests
│   ├── test_calculator.py       # Calculator tests
│   ├── test_database.py         # Database tests
│   ├── test_date_tools.py       # Date-tool tests
│   ├── test_semantic_memory.py  # Semantic-memory tests
│   └── test_unit_converter.py   # Unit-converter tests
├── data/
│   ├── sample_dataset.csv       # Sample dataset
│   └── assistant.db             # Local SQLite database (generated locally)
├── docs/
│   ├── week1_day4_dataset_output.png
│   ├── week1_day4_dataset_output.txt
│   └── week1_day5_cli_output.txt
├── .env.example                 # Environment-variable template
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

The `docs/` entries are existing project output/evidence files. This README documents the Capstone application itself and intentionally excludes descriptions of weekly activity tasks.

## 6. Prerequisites

- Python 3.10 or later.
- Ollama installed and running.
- Git, if cloning the repository.

The project has been developed in a WSL/Linux environment. The commands below use a Linux/WSL terminal.

## 7. Installation and Setup

### 7.1 Open the project directory

```bash
cd projects/AI-Capstone-Local-Assistant
```

### 7.2 Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 7.3 Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 7.4 Download the Ollama models

Make sure the Ollama service is running, then pull the models used by the project:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Check the installed models:

```bash
ollama list
```

### 7.5 Configure environment variables

Create a local environment file using the provided template:

```bash
cp .env.example .env
```

Edit `.env` and provide the values required by the project configuration. Never commit `.env` or expose API credentials.

## 8. Running the Application

From the project directory, with the virtual environment activated and Ollama running:

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

The frontend is served at:

```text
http://127.0.0.1:8000/app/
```

If Uvicorn is configured to use another host or port, use the address printed in the terminal.

## 9. API Overview

The backend includes these API capabilities:

| Route | Method | Purpose |
| --- | --- | --- |
| `/health` | `GET` | Checks application health. |
| `/chat` | `POST` | Sends a message to the assistant and receives a response. |
| `/conversations` | `GET` | Retrieves conversation-related data. |

The exact request and response fields are defined in `app/schemas.py` and the route implementations in `app/main.py`. Use `/docs` while the server is running to inspect the live API schema.

## 10. Running Automated Tests

Run the test suite from the project root:

```bash
python -m pytest tests/ -v
```

Run an individual test module when needed:

```bash
python -m pytest tests/test_calculator.py -v
```

The last recorded test run reported **102 tests passed and 2 warnings**. This is a historical result; rerun the tests after code changes to verify the current state.

## 11. Configuration and Local Data

- `app/config.py` contains application configuration.
- `.env.example` documents the environment-variable template.
- `data/assistant.db` is the local SQLite database used by the application.
- `data/sample_dataset.csv` is the sample dataset included with the project.
- Ollama models are managed by the local Ollama installation and are not stored in the Git repository.

Keep local runtime files such as `.env`, the SQLite database, virtual environments, and test caches out of source control unless a particular file is intentionally required.

## 12. Current Project Scope

The project structure and development records show the following implemented components:
- FastAPI backend.
- Local Ollama chat-model integration.
- Central registry containing seven assistant tools.
- Calculator, date, date-time, date-difference, unit-conversion, web-search, and weather tool modules.
- SQLite database module.
- Semantic-memory module and local embedding-model configuration.
- HTML, CSS, and JavaScript frontend.
- Automated tests for API, database, tools, and semantic memory.

External tools such as web search and weather may require network access, valid configuration, or an available external service.

## 13. Security Notes

- Never commit `.env` or publish API keys.
- Do not commit virtual-environment directories.
- Keep generated database files and temporary test artifacts out of source control unless intentionally needed.
- Validate configuration for tools that depend on external services.

## 14. Future Improvements

Potential areas for further development:
- Improve tool selection and execution reliability.
- Expand semantic-memory retrieval and memory management.
- Strengthen error handling and logging for external tools.
- Improve the frontend conversation experience.
- Expand end-to-end test coverage.
- Add configurable model and tool settings.

## 15. Project Summary

**AI Capstone Local Assistant** combines a locally hosted language model, a FastAPI backend, registered utility tools, SQLite persistence, semantic memory, and a browser-based interface. Its modular structure separates model communication, memory management, tool execution, API handling, and frontend interaction, making the application easier to test, maintain, and extend.
