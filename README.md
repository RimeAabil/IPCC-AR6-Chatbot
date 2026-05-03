# 🌍 IPCC AR6 Chatbot — Local RAG for Climate Science

A complete local Retrieval-Augmented Generation (RAG) application for asking natural-language questions about IPCC AR6 climate reports.

This project uses:
- **Ollama** for local LLM generation and embeddings
- **LangChain** for the retrieval pipeline
- **Chroma** for vector search
- **FastAPI** for the backend API
- **Streamlit** for the chat UI

---

## What this project does

It ingests IPCC AR6 PDF documents, converts them into searchable text chunks, stores those chunks in a vector database, and answers user questions by retrieving relevant passages and generating grounded responses.

The system is intentionally local and document-grounded: it answers questions using only the provided IPCC report content.

---

## Repository structure

```
rag-ollama-ipcc/
├── app.py                 # FastAPI backend for question-answering
├── embeddings.py          # Creates embeddings and saves the Chroma vector DB
├── ingest.py              # Extracts text from PDFs and chunks it
├── ui_streamlit.py        # Streamlit chat UI
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── data/                  # Store downloaded IPCC PDFs here
├── chunks/                # Generated text chunk JSON files
└── vectordb/              # Generated Chroma vector database
```

---

## Prerequisites

- Python 3.10+
- pip
- Ollama installed and running (`ollama serve`)
- ~8 GB free disk space for models and vector DB
- ~8 GB RAM recommended for 7B models

---

## Setup

### 1. Install Ollama

Linux / macOS:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Windows: download and install from [https://www.ollama.com](https://www.ollama.com).

Start the Ollama daemon:

```bash
ollama serve
```

Verify installation:

```bash
ollama --version
```

---

### 2. Download models

Pull the embedding model and one generation model:

```bash
ollama pull nomic-embed-text:latest
ollama pull llama3.1
# or for lower memory use:
ollama pull llama3.2
# optional alternative:
ollama pull mistral
```

Confirm availability:

```bash
ollama ls
```

---

### 3. Create a Python virtual environment

```bash
cd /home/rime/projects/rag-ollama-ipcc
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

---

### 4. Install Python dependencies

```bash
pip install -U pip
pip install -r requirements.txt
```

If `unstructured` fails:

```bash
pip install "unstructured[pdf]" --no-binary :all:
```

System dependencies may also be required:

Ubuntu/Debian:

```bash
sudo apt-get install -y poppler-utils tesseract-ocr libmagic1
```

macOS:

```bash
brew install poppler tesseract libmagic
```

---

### 5. Download IPCC PDFs

Create the `data/` folder and download the supported IPCC AR6 documents:

```bash
mkdir -p data
curl -L -o data/IPCC_AR6_WGI_SPM.pdf   "https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_SPM.pdf"
curl -L -o data/IPCC_AR6_SYR_SPM.pdf   "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf"
curl -L -o data/IPCC_AR6_SYR_FullVolume.pdf   "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_FullVolume.pdf"
```

Manual download is also fine; place the files into `data/`.

---

## Usage

### Step 1 — Ingest PDFs

```bash
python ingest.py
```

This reads the PDF files from `data/`, extracts text, and stores chunked JSON files in `chunks/`.

Optional chunk settings:

```bash
python ingest.py --chunk_size 1000 --chunk_overlap 200
```

---

### Step 2 — Build embeddings and vector DB

With `ollama serve` running:

```bash
python embeddings.py
```

This creates the Chroma vector database in `vectordb/`.

Optional arguments:

```bash
python embeddings.py --model nomic-embed-text:latest --db_dir vectordb
```

---

### Step 3 — Run the API backend

```bash
uvicorn app:app --reload --port 8000
```

Verify the backend:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/info
curl -X POST http://localhost:8000/ask   -H "Content-Type: application/json"   -d '{"question":"What are the main drivers of climate change?"}'
```

API docs are available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

### Step 4 — Run the Streamlit frontend

Keep the backend running, then:

```bash
streamlit run ui_streamlit.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## What you can ask

This system is designed for questions about IPCC AR6 content. Good topics include:

- climate drivers and policy language
- observed and projected impacts
- sea-level rise and temperature projections
- risk assessments and adaptation measures
- mitigation pathways and emissions trends

Examples:

- What are the main drivers of climate change?
- How much has global sea level risen according to AR6?
- What does the IPCC say about adaptation for coastal regions?
- What is the projected temperature increase under different emission scenarios?
- What does the synthesis report say about risks to food security?

If the answer is not in the provided documents, the app will respond that it does not have enough information.

---

## Architecture

- `ingest.py`: extracts text from PDFs and chunks it for retrieval.
- `embeddings.py`: converts chunks into vector embeddings and saves them in Chroma.
- `app.py`: loads the vector store, retrieves relevant chunks, and generates answers with Ollama.
- `ui_streamlit.py`: provides a simple chat interface.

---

## Configuration

Default settings are defined in `app.py` and can be overridden with environment variables:

- `LLM_MODEL` — generation model for Ollama
- `EMBED_MODEL` — embedding model for Ollama
- `VECTORDB_DIR` — vector database directory
- `RETRIEVER_K` — number of retrieved chunks per query
- `LLM_TEMPERATURE` — generation randomness
- `OLLAMA_BASE_URL` — Ollama API URL

Example:

```bash
export LLM_MODEL=llama3.2
export EMBED_MODEL=nomic-embed-text:latest
export VECTORDB_DIR=vectordb
export RETRIEVER_K=4
export LLM_TEMPERATURE=0.0
export OLLAMA_BASE_URL=http://localhost:11434
```

---

## Troubleshooting

- Ensure `ollama serve` is running before creating embeddings or running the backend.
- Ensure `data/` contains the PDF files before running `ingest.py`.
- Ensure `vectordb/` exists and contains the generated Chroma database before starting `app.py`.
- If the assistant gives incomplete answers, try increasing `RETRIEVER_K` or using a larger model.

---

## Notes

This project is built for local, document-grounded exploration of IPCC AR6 reports. It is not intended to answer questions outside the provided IPCC documents.

---

## License

Add an open source license here if desired.
