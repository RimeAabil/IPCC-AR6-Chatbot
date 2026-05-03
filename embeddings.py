"""
embeddings.py — Embed chunks and persist to a Chroma vector store.

Usage:
    python embeddings.py
    python embeddings.py --model nomic-embed-text:latest --chunks_dir chunks --db_dir vectordb

Prerequisites:
    - Ollama running locally (ollama serve)
    - Embedding model pulled: ollama pull nomic-embed-text:latest
    - ingest.py has been run and chunks/ exists
"""

import os
import json
import argparse
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document


def load_chunks(chunks_dir: str) -> list[Document]:
    """Load all JSON chunk files and return a list of LangChain Documents."""
    documents = []
    files = [f for f in os.listdir(chunks_dir) if f.endswith(".json")]

    if not files:
        raise FileNotFoundError(
            f"No chunk JSON files found in '{chunks_dir}/'. "
            "Run ingest.py first."
        )

    for filename in sorted(files):
        filepath = os.path.join(chunks_dir, filename)
        print(f"  Loading chunks from: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            documents.append(
                Document(
                    page_content=item["page_content"],
                    metadata=item.get("metadata", {}),
                )
            )
        print(f"    → {len(items)} chunks loaded")

    return documents


def embed_and_store(
    chunks_dir: str = "chunks",
    persist_directory: str = "vectordb",
    model: str = "nomic-embed-text:latest",
    batch_size: int = 100,
) -> Chroma:
    """Embed documents and persist to Chroma."""
    print(f"\n[+] Loading chunks from '{chunks_dir}/'...")
    documents = load_chunks(chunks_dir)
    print(f"    Total chunks to embed: {len(documents)}")

    print(f"\n[+] Initialising Ollama embedder (model: {model})...")
    print("    Make sure 'ollama serve' is running and model is pulled.")
    embedder = OllamaEmbeddings(model=model)

    # Test embedder with a small sample
    print("    Testing embedder with a sample chunk...")
    _ = embedder.embed_query("test")
    print("    Embedder OK.")

    print(f"\n[+] Embedding {len(documents)} chunks and storing in Chroma...")
    print(f"    Persist directory: {persist_directory}")

    # Embed in batches to show progress
    vectordb = None
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        end = min(i + batch_size, len(documents))
        print(f"    Batch {i//batch_size + 1}: chunks {i+1}–{end} / {len(documents)}")

        if vectordb is None:
            vectordb = Chroma.from_documents(
                batch,
                embedding=embedder,
                persist_directory=persist_directory,
            )
        else:
            vectordb.add_documents(batch)

    if vectordb:
        # vectordb.persist()
        count = vectordb._collection.count()
        print(f"\n[✓] Done. {count} vectors stored in '{persist_directory}/'")
    else:
        print("[!] No documents were embedded.")

    return vectordb


def main():
    parser = argparse.ArgumentParser(description="Embed chunks into Chroma vector DB")
    parser.add_argument("--model", type=str, default="nomic-embed-text:latest",
                        help="Ollama embedding model name")
    parser.add_argument("--chunks_dir", type=str, default="chunks",
                        help="Directory with chunk JSON files")
    parser.add_argument("--db_dir", type=str, default="vectordb",
                        help="Chroma persist directory")
    parser.add_argument("--batch_size", type=int, default=100,
                        help="Embedding batch size")
    args = parser.parse_args()

    embed_and_store(
        chunks_dir=args.chunks_dir,
        persist_directory=args.db_dir,
        model=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
