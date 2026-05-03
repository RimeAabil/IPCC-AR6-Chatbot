import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# ── Configuration ─────────────────────────────────────────────
LLM_MODEL = os.getenv("LLM_MODEL", "llama3")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text:latest")
VECTORDB_DIR = os.getenv("VECTORDB_DIR", "vectordb")
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "4"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


# ── Prompt ────────────────────────────────────────────────────
RAG_PROMPT_TEMPLATE = """
You are a climate science assistant with access to IPCC AR6 reports.

Use ONLY the context below to answer the question.
If the answer is not in the context, say:
"I don't have enough information in the provided IPCC documents."

Be concise and accurate.

Context:
{context}

Question:
{question}

Answer:
"""


# ── FastAPI setup ─────────────────────────────────────────────
app = FastAPI(
    title="IPCC RAG API",
    description="RAG over IPCC AR6 using Ollama + Chroma + LangChain",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Globals ───────────────────────────────────────────────────
vectordb = None
retriever = None
rag_chain = None
startup_error = None


# ── Load system ────────────────────────────────────────────────
def load_rag_chain():
    if not os.path.exists(VECTORDB_DIR):
        raise RuntimeError(f"Vector DB not found at '{VECTORDB_DIR}/'")

    # Embeddings
    embedding_fn = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )

    # Vector DB
    vectordb_local = Chroma(
        persist_directory=VECTORDB_DIR,
        embedding_function=embedding_fn,
    )

    retriever_local = vectordb_local.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )

    # LLM
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        base_url=OLLAMA_BASE_URL,
    )

    # Prompt
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # Format retrieved docs
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL RAG chain
    rag_chain_local = (
        {
            "context": lambda x: format_docs(
                retriever_local.invoke(x["question"])
            ),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return vectordb_local, retriever_local, rag_chain_local


# ── Initialization ─────────────────────────────────────────────
try:
    vectordb, retriever, rag_chain = load_rag_chain()
    print(f"[✓] RAG system loaded ({LLM_MODEL})")
except Exception as e:
    startup_error = str(e)
    print(f"[!] Startup error: {startup_error}")


# ── Request / Response models ─────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    k: Optional[int] = Field(None, ge=1, le=20)


class SourceDocument(BaseModel):
    source_file: Optional[str] = None
    page: Optional[int] = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    model: str
    chunks_retrieved: int


class SearchResponse(BaseModel):
    results: list[SourceDocument]
    query: str


# ── Health ─────────────────────────────────────────────────────
@app.get("/health")
def health():
    if startup_error:
        return {"status": "degraded", "error": startup_error}
    return {"status": "ok", "model": LLM_MODEL}


@app.get("/info")
def info():
    if vectordb is None:
        raise HTTPException(status_code=503, detail=startup_error)

    return {
        "vector_count": vectordb._collection.count(),
        "llm_model": LLM_MODEL,
        "embed_model": EMBED_MODEL,
        "retriever_k": RETRIEVER_K,
        "vectordb_dir": VECTORDB_DIR,
    }


# ── ASK endpoint (RAG) ────────────────────────────────────────
@app.post("/ask", response_model=QueryResponse)
def ask(req: QueryRequest):
    if rag_chain is None:
        raise HTTPException(status_code=503, detail=startup_error)

    # Run RAG chain
    answer = rag_chain.invoke({"question": req.question})

    # Retrieve sources
    docs = retriever.invoke(req.question)

    sources = []
    seen = set()

    for d in docs:
        meta = d.metadata
        key = (meta.get("source_file"), meta.get("page"), d.page_content[:80])

        if key in seen:
            continue
        seen.add(key)

        sources.append(
            SourceDocument(
                source_file=meta.get("source_file") or meta.get("source"),
                page=meta.get("page"),
                snippet=d.page_content[:300].strip(),
            )
        )

    return QueryResponse(
        answer=answer,
        sources=sources,
        model=LLM_MODEL,
        chunks_retrieved=len(docs),
    )


# ── SEARCH endpoint (retrieval only) ──────────────────────────
@app.post("/search", response_model=SearchResponse)
def search(req: QueryRequest):
    if retriever is None:
        raise HTTPException(status_code=503, detail=startup_error)

    k = req.k or RETRIEVER_K
    docs = vectordb.similarity_search(req.question, k=k)

    results = [
        SourceDocument(
            source_file=d.metadata.get("source_file") or d.metadata.get("source"),
            page=d.metadata.get("page"),
            snippet=d.page_content[:500].strip(),
        )
        for d in docs
    ]

    return SearchResponse(results=results, query=req.question)


# ── Run server ─────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)