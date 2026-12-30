
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.pipeline import answer_question, build_store

app = FastAPI(title="W8D3 Haystack RAG API", version="1.0.0")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    retriever: str = Field(default="bm25", pattern="^(bm25|dense)$")
    top_k: int = Field(default=3, ge=1, le=10)


@lru_cache(maxsize=1)
def get_store():
    return build_store()


@app.get("/health")
def health():
    return {"status": "ok", "service": "w8d3-haystack-api"}


@app.post("/query")
def query(request: QueryRequest):
    try:
        store, pdf_count, document_count = get_store()
        result = answer_question(
            store, request.question, request.retriever, request.top_k
        )
        result["indexed_pdf_count"] = pdf_count
        result["indexed_document_count"] = document_count
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
