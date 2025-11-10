# Ask Your File — LangChain RAG (Local only)

A tiny Retrieval-Augmented Generation (RAG) app to ask questions about your PDFs or text files. 100% local: no API keys, runs offline. Uses LangChain LCEL, FAISS, Hugging Face embeddings, and a local text-generation model.

## Features
- Free and offline (no API keys)
- PDF/TXT ingestion → chunking → FAISS vector store
- Retrieval + prompt template + local LLM via LCEL (`prompt | llm | parser`)
- Simple CLI via Typer

## Quickstart

```bash
git clone git@github.com:WajahatSiddiqui/ask-my-files-local.git
cd ask-my-files-local
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# 1) Ingest a file (PDF or TXT). First run downloads ~90MB embedding model
python3 ingest.py --file document.pdf
# or
python3 ingest.py --file notes.txt

# 2) Ask questions (first run may download a local LLM)
python3 main.py ask "What is the main topic?"

# Optional: choose a different local model (needs more RAM/VRAM)
python3 main.py ask "Summarize the document" --model microsoft/phi-2
```

## Configuration
Set via environment variables or a `.env` file in the project root:

```bash
# .env
LOCAL_LLM_MODEL=microsoft/phi-2
LOCAL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
USE_GPU=true  # optional; auto-falls back to CPU if GPU unavailable
```

## How it works
- `ingest.py` loads your file, splits into chunks, embeds with `HuggingFaceEmbeddings`, and saves a FAISS index to `vectorstore/`.
- `main.py` loads the FAISS index, retrieves relevant chunks, formats a prompt, and runs a local text-generation model via `transformers`.
- Both scripts auto-detect device (GPU/CPU) and gracefully fall back to CPU.

## Project structure
```
.
├── ingest.py          # Build FAISS index from a PDF/TXT
├── main.py            # Ask questions using the local index + LLM
├── requirements.txt   # Runtime dependencies
├── .gitignore         # Ignores vectorstore, caches, and .env
└── README.md
```

## Development
- Code has been refactored to remove unused code and centralize device detection.
- Optional tooling for lint/format:
  - Ruff (lint/unused): `pip install ruff` then `ruff check .`
  - isort (imports): `pip install isort` then `isort .`

## Tips
- Vector store must exist before asking questions; re-run ingest if you change files.
- First run downloads models; subsequent runs use the local cache.
- If you see CUDA errors, remove `USE_GPU=true` (CPU is the default) or ensure your drivers and PyTorch CUDA build are installed.

## License
Choose a license (e.g., MIT) before publishing. Example:
- Add `LICENSE` file with MIT text
- Update the copyright holder

## Contributing
Issues and PRs welcome after you publish the repo.
