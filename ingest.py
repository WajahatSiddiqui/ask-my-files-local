# ingest.py
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
import argparse

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    # Fallback to deprecated imports if langchain-huggingface not available
    from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

def detect_device():
    """
    Decide whether to use 'cuda' or 'cpu' based on USE_GPU and availability.
    """
    import torch
    use_gpu = os.getenv("USE_GPU", "false").lower() == "true"
    if use_gpu and torch.cuda.is_available():
        try:
            _ = torch.zeros(1).cuda()
            return "cuda"
        except Exception:
            return "cpu"
    return "cpu"


def get_embeddings():
    """Return local embeddings (no API required)."""
    device = detect_device()
    model_name = os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    device_name = "GPU" if device == "cuda" else "CPU"
    print(f"  Using local embeddings: {model_name} (offline) on {device_name}")

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True}
    )

def build_index(file_path: str, out_dir: str = "vectorstore"):
    path = Path(file_path)
    out = Path(out_dir)

    if not path.exists():
        print(f"ERROR: File not found at '{path}'")
        sys.exit(1)

    ext = path.suffix.lower()
    if ext not in [".pdf", ".txt"]:
        print("ERROR: Unsupported file type. Supported: .pdf, .txt")
        sys.exit(1)

    print("Using provider: LOCAL (FREE - No API key needed)")
    print(f"Loading file: {path}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out.absolute()}")

    try:
        # 1) Load
        print("Loading documents...")
        if ext == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
        print(f"  Loaded {len(docs)} pages" if ext == ".pdf" else f"  Loaded {len(docs)} text document(s)")

        # 2) Split
        print("Splitting documents into chunks...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200, chunk_overlap=150, add_start_index=True
        )
        chunks = splitter.split_documents(docs)
        print(f"  Created {len(chunks)} chunks")

        # 3) Embed + store
        print("Embedding documents using local model (downloads ~90MB on first run)...")
        embeddings = get_embeddings()
        vs = FAISS.from_documents(chunks, embeddings)

        print(f"Saving vector store to {out_dir}...")
        vs.save_local(out_dir)

        # Verify files were created
        index_file = out / "index.faiss"
        pkl_file = out / "index.pkl"

        if not index_file.exists():
            print("ERROR: index.faiss file was not created!")
            sys.exit(1)
        if not pkl_file.exists():
            print("ERROR: index.pkl file was not created!")
            sys.exit(1)

        print(f"Successfully indexed {len(chunks)} chunks -> {out_dir}/")
        print("Created files:")
        print(f"  - {index_file} ({index_file.stat().st_size / 1024 / 1024:.2f} MB)")
        print(f"  - {pkl_file} ({pkl_file.stat().st_size / 1024 / 1024:.2f} MB)")

    except FileNotFoundError as e:
        print(f"ERROR: File not found - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":

    p = argparse.ArgumentParser(description="Build FAISS index from a PDF or text file")
    p.add_argument("--file", required=True, help="Path to the input file (.pdf or .txt)")
    p.add_argument("--out", default="vectorstore", help="Output directory")
    args = p.parse_args()
    build_index(args.file, args.out)
