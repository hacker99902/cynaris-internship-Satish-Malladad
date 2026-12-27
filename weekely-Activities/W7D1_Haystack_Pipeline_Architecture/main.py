from __future__ import annotations
import argparse, csv, shutil
from pathlib import Path
from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack_integrations.components.embedders.sentence_transformers import SentenceTransformersDocumentEmbedder, SentenceTransformersTextEmbedder
from haystack_integrations.document_stores.chroma import ChromaDocumentStore
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.components.readers.transformers import TransformersExtractiveReader

ROOT=Path(__file__).resolve().parent
PDF_DIR=ROOT/"documents"; OUT=ROOT/"outputs"; CHROMA=ROOT/"chroma_db"
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
READER_MODEL="deepset/tinyroberta-squad2"; TOP_K=3

QUESTIONS=[
("What are the main components of a Haystack pipeline?","01_haystack_pipeline_basics.pdf"),
("How does an indexing pipeline differ from a query pipeline?","01_haystack_pipeline_basics.pdf"),
("How does BM25 rank documents?","02_bm25_retrieval.pdf"),
("What is one limitation of BM25 retrieval?","02_bm25_retrieval.pdf"),
("How are embeddings used in dense retrieval?","03_dense_retrieval.pdf"),
("Why is ChromaDB used in dense retrieval?","03_dense_retrieval.pdf"),
("Which Haystack component converts PDF files into Documents?","04_document_processing.pdf"),
("Why should long documents be split into chunks?","04_document_processing.pdf"),
("How is precision at 3 calculated?","05_retrieval_evaluation.pdf"),
("Why should BM25 and dense retrieval use the same questions?","05_retrieval_evaluation.pdf")]

def read_and_split():
    files=sorted(PDF_DIR.glob("*.pdf"))
    if len(files)!=5: raise RuntimeError(f"Expected 5 PDFs in {PDF_DIR}; found {len(files)}")
    converter=PyPDFToDocument(); docs=[]
    for file in files:
        for doc in converter.run(sources=[file])["documents"]:
            doc.meta["source_file"]=file.name
            docs.append(doc)
    if not docs: raise RuntimeError("No text extracted from PDFs.")
    splitter=DocumentSplitter(split_by="word",split_length=180,split_overlap=30)
    chunks=splitter.run(documents=docs)["documents"]
    return chunks, len(docs)

def make_reader():
    reader=TransformersExtractiveReader(model=READER_MODEL,top_k=2,no_answer=False)
    reader.warm_up()
    return reader

def build_bm25(chunks, reader):
    store=InMemoryDocumentStore()
    DocumentWriter(document_store=store).run(documents=chunks)
    p=Pipeline()
    p.add_component("retriever",InMemoryBM25Retriever(document_store=store))
    p.add_component("reader",reader)
    p.connect("retriever.documents","reader.documents")
    return p

def build_dense(chunks, reader):
    if CHROMA.exists(): shutil.rmtree(CHROMA)
    CHROMA.mkdir(parents=True,exist_ok=True)
    store=ChromaDocumentStore(collection_name="w7d1_dense_documents",persist_path=str(CHROMA),distance_function="cosine")
    doc_embedder=SentenceTransformersDocumentEmbedder(model=EMBED_MODEL); doc_embedder.warm_up()
    embedded=doc_embedder.run(documents=chunks)["documents"]
    DocumentWriter(document_store=store).run(documents=embedded)
    query_embedder=SentenceTransformersTextEmbedder(model=EMBED_MODEL); query_embedder.warm_up()
    p=Pipeline()
    p.add_component("query_embedder",query_embedder)
    p.add_component("retriever",ChromaEmbeddingRetriever(document_store=store,top_k=TOP_K))
    p.add_component("reader",reader)
    p.connect("query_embedder.embedding","retriever.query_embedding")
    p.connect("retriever.documents","reader.documents")
    return p

def precision3(docs, expected):
    return sum(d.meta.get("source_file")==expected for d in docs[:TOP_K])/TOP_K

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--skip-reader",action="store_true",help="Retrieval-only smoke test; skips extractive Reader.")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    print("W7D1 — Haystack Pipeline Architecture")
    chunks,page_count=read_and_split()
    print(f"Converted {page_count} PDF page documents into {len(chunks)} chunks.")

    # Haystack components cannot be shared between pipelines.
    if args.skip_reader:
        bm25=None
        dense=None
    else:
        bm25_reader=make_reader()
        dense_reader=make_reader()
        bm25=build_bm25(chunks,bm25_reader)
        dense=build_dense(chunks,dense_reader)

    if args.skip_reader:
        store=InMemoryDocumentStore(); DocumentWriter(document_store=store).run(documents=chunks)
        bm_retriever=InMemoryBM25Retriever(document_store=store)
        if CHROMA.exists(): shutil.rmtree(CHROMA)
        CHROMA.mkdir(parents=True,exist_ok=True)
        cstore=ChromaDocumentStore(collection_name="w7d1_dense_documents",persist_path=str(CHROMA),distance_function="cosine")
        de=SentenceTransformersDocumentEmbedder(model=EMBED_MODEL); de.warm_up()
        DocumentWriter(document_store=cstore).run(documents=de.run(documents=chunks)["documents"])
        qe=SentenceTransformersTextEmbedder(model=EMBED_MODEL); qe.warm_up()
        dr=ChromaEmbeddingRetriever(document_store=cstore,top_k=TOP_K)

    rows=[]; bm_scores=[]; dense_scores=[]
    for i,(query,expected) in enumerate(QUESTIONS,1):
        if args.skip_reader:
            bdocs=bm_retriever.run(query=query,top_k=TOP_K)["documents"]
            emb=qe.run(text=query)["embedding"]
            ddocs=dr.run(query_embedding=emb,top_k=TOP_K)["documents"]
            ba=da="Reader skipped for retrieval-only smoke test."
        else:
            br=bm25.run({"retriever":{"query":query,"top_k":TOP_K},"reader":{"query":query}}, include_outputs_from={"retriever"})
            dd=dense.run({"query_embedder":{"text":query},"reader":{"query":query}}, include_outputs_from={"retriever"})
            bdocs=br["retriever"]["documents"]; ddocs=dd["retriever"]["documents"]
            ba=next((a.data for a in br["reader"]["answers"] if a.data),"No answer extracted.")
            da=next((a.data for a in dd["reader"]["answers"] if a.data),"No answer extracted.")
        bp=precision3(bdocs,expected); dp=precision3(ddocs,expected)
        bm_scores.append(bp); dense_scores.append(dp)
        print(f"\nQ{i}: {query}\nExpected: {expected}")
        for name,found,answer in [("BM25",bdocs,ba),("DENSE",ddocs,da)]:
            print(f"{name} top {TOP_K}:")
            for rank,doc in enumerate(found[:TOP_K],1):
                print(f"  {rank}. {doc.meta.get('source_file','unknown')} | score={doc.score}")
            print("Reader:",answer)
        rows.extend([
            {"question_id":i,"question":query,"method":"BM25","expected_source":expected,"retrieved_sources":" | ".join(d.meta.get("source_file","?") for d in bdocs[:TOP_K]),"precision_at_3":f"{bp:.4f}","reader_answer":ba},
            {"question_id":i,"question":query,"method":"Dense","expected_source":expected,"retrieved_sources":" | ".join(d.meta.get("source_file","?") for d in ddocs[:TOP_K]),"precision_at_3":f"{dp:.4f}","reader_answer":da}])
    with (OUT/"retrieval_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"\nMean Precision@3 — BM25: {sum(bm_scores)/len(bm_scores):.3f}")
    print(f"Mean Precision@3 — Dense: {sum(dense_scores)/len(dense_scores):.3f}")
    print(f"Saved: {OUT/'retrieval_comparison.csv'}")
    print("Manually inspect the filenames and answers; record false positives and misses.")

if __name__=="__main__": main()
