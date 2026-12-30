
# Retrieval-Augmented Generation: Research Notes

Retrieval-Augmented Generation (RAG) combines information retrieval with a
generative language model. A retriever searches a collection of documents and
selects passages relevant to a user question. The language model receives the
question and retrieved passages as context when generating an answer.

A typical RAG workflow has five stages: document loading, text chunking,
embedding generation, vector storage and retrieval, and grounded response
generation. Chunking divides long documents into smaller passages. Overlap
between adjacent chunks can preserve information around chunk boundaries.

An embedding model maps text into numerical vectors. A vector store such as
ChromaDB stores vectors and associated text and metadata. At query time, the
question is embedded and similar document chunks are retrieved.

RAG can make answers more connected to a supplied knowledge base, but it does
not guarantee truth. Retrieval can miss relevant evidence, source documents
can be inaccurate, and language models can still misinterpret context. Systems
should expose source references and be evaluated with representative questions.

A local-first research assistant can use Ollama to run a language model and
embedding model on the user's machine. This can reduce dependence on hosted
inference services, although model quality and speed depend on available
hardware and the selected models.
