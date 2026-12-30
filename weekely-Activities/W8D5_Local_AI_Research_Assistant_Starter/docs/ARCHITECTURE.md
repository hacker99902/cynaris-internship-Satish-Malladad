
# Architecture — Local AI Research Assistant

```mermaid
flowchart TD
    A[Research files: PDF / TXT / MD] --> B[LangChain loaders]
    B --> C[Text splitter]
    C --> D[Ollama embeddings]
    D --> E[ChromaDB vector store]
    F[User question] --> G[FastAPI or CLI]
    G --> H[ChromaDB retriever]
    E --> H
    H --> I[Retrieved passages + source metadata]
    I --> J[Ollama chat model]
    J --> K[Answer with source references]
```

The pipeline is local-first. It does not include public web search or guarantee
that generated statements are correct. Users should verify important claims
against the returned source excerpts.
