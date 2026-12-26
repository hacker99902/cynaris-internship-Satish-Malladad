# AI Capstone – Local AI Assistant

A locally running AI assistant powered by **Ollama** and **Llama 3.2 3B**. The application supports natural language conversations, semantic memory, and Python-based tools while running locally.

---

## 1. Technology Stack

- **Language:** Python 3.12
- **Backend:** FastAPI
- **LLM Runtime:** Ollama
- **Language Model:** Llama 3.2 3B
- **Embedding Model:** nomic-embed-text
- **Database:** SQLite
- **Numerical Processing:** NumPy
- **Frontend:** HTML, CSS, JavaScript
- **Testing:** Pytest

---

## 2. Project Structure

```text
AI-Capstone-Local-Assistant/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   │
│   ├── llm/
│   │   └── ollama_client.py
│   │
│   ├── memory/
│   │   ├── database.py
│   │   └── semantic_memory.py
│   │
│   └── tools/
│       ├── calculator.py
│       ├── date_tools.py
│       ├── unit_converter.py
│       ├── web_search.py
│       ├── weather.py
│       └── registry.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── tests/
│   ├── test_api.py
│   ├── test_calculator.py
│   ├── test_database.py
│   ├── test_date_tools.py
│   ├── test_semantic_memory.py
│   └── test_unit_converter.py
│
├── data/
│   └── sample_dataset.csv
│
├── docs/
│   ├── week1_day4_dataset_output.png
│   └── week1_day5_cli_output.png
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 3. Important Files and Their Responsibilities

| File | Description |
|---|---|
| `app/main.py` | Main FastAPI application and API endpoints |
| `app/config.py` | Application and environment configuration |
| `app/schemas.py` | Request and response validation |
| `app/llm/ollama_client.py` | Communication with the local Ollama model |
| `app/memory/database.py` | SQLite database operations |
| `app/memory/semantic_memory.py` | Embedding generation and semantic memory retrieval |
| `app/tools/registry.py` | Registration and execution of available tools |
| `app/tools/calculator.py` | Mathematical calculations |
| `app/tools/date_tools.py` | Date and time operations |
| `app/tools/unit_converter.py` | Unit conversion |
| `frontend/index.html` | Frontend structure |
| `frontend/style.css` | Frontend styling |
| `frontend/script.js` | Frontend interactions |
| `tests/` | Automated application tests |

---

## 4. Configuration

The application uses environment variables for configuration.

Example:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
```

The `.env` file contains local configuration and should not be uploaded to GitHub.

---

## 5. Running the Application

Activate the virtual environment:

```bash
source venv/bin/activate
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open the application:

```text
http://127.0.0.1:8000/app/
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 6. Application Data Flow

The application follows this general data flow:

```text
             USER
               |
               v
       FRONTEND INTERFACE
               |
               v
        FASTAPI BACKEND
          (app/main.py)
               |
               v
       RECEIVE USER MESSAGE
               |
               v
      LOAD CONVERSATION HISTORY
               |
               v
       SEARCH SEMANTIC MEMORY
               |
               v
          OLLAMA CLIENT
               |
               v
       PROCESS USER MESSAGE
               |
          +----+----+
          |         |
          v         v
      TOOL CALL   LLM MODEL
          |         |
          v         |
    EXECUTE TOOL    |
          |         |
          +----+----+
               |
               v
      GENERATE RESPONSE
               |
               v
       SAVE MESSAGES
          (SQLite)
               |
               v
       STORE SEMANTIC MEMORY
               |
               v
       RETURN RESPONSE
               |
               v
           FRONTEND
               |
               v
              USER
```

### Data Flow Explanation

1. The user enters a message through the frontend.
2. FastAPI receives the request through the chat endpoint.
3. The backend creates or retrieves the conversation.
4. Previous conversation history is loaded.
5. Semantic memory searches for relevant stored information.
6. The Ollama client processes the message using the local Llama 3.2 model.
7. If a registered tool is required, the relevant Python tool is executed.
8. The assistant generates the response.
9. User and assistant messages are saved in SQLite.
10. The user's message is stored in semantic memory.
11. The response is returned to the frontend.

---

## 7. LLM Integration

The application uses Ollama to run the Llama 3.2 3B model locally.

The main integration is implemented in:

```text
app/llm/ollama_client.py
```

The client prepares the prompt using the user's message, conversation history and relevant semantic memories. It also handles the application's tool execution flow.

The local embedding model is:

```text
nomic-embed-text
```

It generates vector embeddings used for semantic memory retrieval.

---

## 8. Memory Management

The application uses SQLite for persistent storage.

The database contains three main tables:

- `conversations` – Stores conversation information.
- `messages` – Stores user and assistant messages.
- `semantic_memories` – Stores memory content and embeddings.

The semantic memory module generates embeddings and retrieves relevant memories using cosine similarity.

---

## 9. Available Tools

The assistant currently supports seven registered tools:

1. Calculator
2. Get current date
3. Get current date and time
4. Calculate days between dates
5. Unit converter
6. Web search
7. Weather information

The tool registration and execution logic is implemented in:

```text
app/tools/registry.py
```

---

## 10. Testing

The project uses Pytest for automated testing.

Run all tests:

```bash
python -m pytest -q
```

### Test Results

Previously verified test run:

- **102 tests passed**
- 2 warnings

The warnings were related to FastAPI startup event deprecation.

---

# Week 1 – Project Exploration and First Output

## Day 1 – Clone and Run

**Objective:** Set up and run the local AI assistant.

Activities:

- Verified the project environment.
- Checked the required dependencies.
- Verified the Ollama-based local application.
- Started the FastAPI server.
- Verified that the frontend could be accessed.

**Status:** Completed and verified.

## Day 2 – Explore Codebase Structure

**Objective:** Understand the project architecture and identify important files.

Activities:

- Identified `app/main.py` as the main application entry point.
- Explored the LLM integration module.
- Explored database and semantic memory modules.
- Identified the Python tool modules.
- Reviewed configuration files.
- Documented the project structure and important file responsibilities.

**Deliverable:** Project structure and file descriptions documented in this README.

**Status:** Completed.

## Day 3 – Map Data Flow

**Objective:** Understand how information moves through the application.

Activities:

- Traced the flow from user input to assistant response.
- Identified the FastAPI chat endpoint.
- Explored how the Ollama client processes messages.
- Identified where conversation history is retrieved.
- Explored semantic memory retrieval and storage.
- Identified how registered tools are executed.
- Documented the application data flow.

**Deliverable:** Data flow diagram and explanation in this README.

**Status:** Completed.

## Day 4 – Load Sample Data

**Objective:** Create and load a sample CSV dataset using Pandas.

Activities:

- Create a sample dataset containing at least 10 rows.
- Load the CSV file using Pandas.
- Display the dataset shape.
- Display column names.
- Display data types.
- Display the first five rows.

**Deliverables:**

- `data/sample_dataset.csv`
- `docs/week1_day4_dataset_output.png`

**Status:** Completed and verified.

## Day 5 – Create First Output

**Objective:** Run the assistant with multiple test questions and save the results.

Activities:

- Execute at least three test questions.
- Observe the assistant responses.
- Verify the output.
- Save the CLI results.
- Capture a screenshot of the execution.

**Deliverables:**

- `docs/week1_day5_cli_output.png`
- Saved CLI output.
- Updated README with actual test results.

**Status:** Completed and verified.

---

## 11. Week 1 Deliverables Checklist

- [x] Day 1 – Application setup and execution verified.
- [x] Day 2 – Codebase structure documented.
- [x] Day 3 – Application data flow documented.
- [x] Day 4 – Sample CSV dataset created and loaded using Pandas.
- [x] Day 5 – Three or more test questions executed and output saved.
- [ ] README documentation completed.
- [ ] Screenshots saved in the `docs/` folder.
- [ ] Week 1 project files committed and pushed to GitHub.
