
from fastapi import FastAPI, HTTPException

from app.rag import answer_question, ingest_documents
from app.schemas import AskRequest, AskResponse, IngestResponse

app = FastAPI(
    title="Local AI Research Assistant",
    description="A local-first research assistant using Ollama, LangChain, and ChromaDB.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "local-ai-research-assistant"}


@app.post("/ingest", response_model=IngestResponse)
def ingest():
    try:
        result = ingest_documents()
        return IngestResponse(**result, message="Research documents indexed successfully.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        result = answer_question(request.question, request.top_k)
        return AskResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
