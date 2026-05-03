import os
import glob
import json
import argparse

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_and_split(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Load a PDF and split it into overlapping chunks."""
    print(f"  Loading: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    print(f"  Pages loaded: {len(docs)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    split_docs = splitter.split_documents(docs)
    print(f"  Chunks created: {len(split_docs)}")
    return split_docs


def main():
    parser = argparse.ArgumentParser(description="Ingest IPCC PDFs into chunks")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Characters per chunk (default: 1000)")
    parser.add_argument("--chunk_overlap", type=int, default=200, help="Overlap between chunks (default: 200)")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory with PDFs (default: data/)")
    parser.add_argument("--out_dir", type=str, default="chunks", help="Output directory (default: chunks/)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    pdfs = glob.glob(os.path.join(args.data_dir, "*.pdf"))
    if not pdfs:
        print(f" No PDF files found in '{args.data_dir}/'.")
        print("    Download the IPCC PDFs first and place them in the data/ folder.")
        print("    See README.md for download links.")
        return

    total_chunks = 0
    for pdf_path in pdfs:
        print(f"\n[+] Processing: {pdf_path}")
        docs = load_and_split(pdf_path, args.chunk_size, args.chunk_overlap)

        out_data = [
            {
                "page_content": d.page_content,
                "metadata": {
                    **d.metadata,
                    "source_file": os.path.basename(pdf_path),
                },
            }
            for d in docs
        ]

        out_filename = os.path.basename(pdf_path) + ".json"
        out_path = os.path.join(args.out_dir, out_filename)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

        total_chunks += len(docs)
        print(f"  Saved {len(docs)} chunks → {out_path}")

    print(f"\n Done. Total chunks: {total_chunks}")


if __name__ == "__main__":
    main()
