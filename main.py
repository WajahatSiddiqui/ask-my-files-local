# main.py
import os
from pathlib import Path
from dotenv import load_dotenv
import typer
from typing import Optional

from langchain_community.vectorstores import FAISS
try:
    from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
except ImportError:
    # Fallback to deprecated imports if langchain-huggingface not available
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()
app = typer.Typer(help="Ask questions about your file (PDF or TXT) using LangChain (Local only)")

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
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True}
    )

def get_chat_model(model: Optional[str] = None, temperature: float = 0.1):
    """Return local Hugging Face text-generation pipeline wrapped for LangChain."""
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    import torch

    model_name = model or os.getenv("LOCAL_LLM_MODEL", "gpt2")
    device = detect_device()

    if device == "cuda":
        typer.echo(f"Loading local LLM: {model_name} on GPU (first run may download the model)...")
    else:
        typer.echo(f"Loading local LLM: {model_name} on CPU (first run may download the model)...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if device == "cpu":
            model_obj = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            ).to("cpu")
        else:
            try:
                model_obj = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            except Exception as gpu_error:
                typer.echo(f"Warning: GPU loading failed, using CPU instead: {gpu_error}", err=True)
                model_obj = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True
                ).to("cpu")
                device = "cpu"

        max_new_tokens = 150 if "gpt2" in model_name.lower() else 512
        pipe = pipeline(
            "text-generation",
            model=model_obj,
            tokenizer=tokenizer,
            device=0 if device == "cuda" else -1,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            return_full_text=False,
            pad_token_id=tokenizer.eos_token_id
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        return HuggingFacePipeline(pipeline=pipe)
    except Exception as e:
        typer.echo(f"ERROR: Failed to load local model: {e}", err=True)
        raise

def load_retriever(vs_dir: str = "vectorstore"):
    vs_path = Path(vs_dir)
    index_file = vs_path / "index.faiss"
    if not vs_path.exists() or not index_file.exists():
        typer.echo(
            f"\n❌ Error: Vector store not found at '{vs_dir}'\n\n"
            f"Create it first by running:\n"
            f"  python3 ingest.py --file <path-to-your-file.pdf|.txt>\n",
            err=True
        )
        raise typer.Exit(code=1)

    try:
        embeddings = get_embeddings()
        vs = FAISS.load_local(vs_dir, embeddings, allow_dangerous_deserialization=True)
        return vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    except Exception as e:
        typer.echo(
            f"\n❌ Error loading vector store from '{vs_dir}': {str(e)}\n\n"
            f"Please recreate the vector store by running:\n"
            f"  python3 ingest.py --file <path-to-your-file.pdf|.txt>\n",
            err=True
        )
        raise typer.Exit(code=1)

def get_prompt_template():
    template = """Answer the following question using ONLY the provided context.
If the answer isn't in the context, say "I don't know" or "The context doesn't contain this information."

Context:
{context}

Question: {question}

Answer:"""
    return PromptTemplate(template=template, input_variables=["context", "question"])

@app.command("ask")
def ask_command(
    question: str = typer.Argument(..., help="Your question"),
    model: Optional[str] = typer.Option(None, help="Local HF model (default: gpt2)"),
    temperature: float = typer.Option(0.1, help="Sampling temperature"),
    vs_dir: str = typer.Option("vectorstore", help="Vector store directory"),
):
    try:
        retriever = load_retriever(vs_dir)

        setup = RunnableParallel({
            "context_docs": retriever,
            "question": RunnablePassthrough()
        })

        def format_docs(docs, model_name=None):
            blocks = []
            total_length = 0
            max_chunks = 8

            if model_name:
                if "gpt2" in model_name.lower():
                    max_tokens = 1024
                    max_chunks = 2
                elif "phi" in model_name.lower():
                    max_tokens = 2048
                    max_chunks = 4
                elif "tinyllama" in model_name.lower():
                    max_tokens = 2048
                    max_chunks = 3
                else:
                    max_tokens = 1024
                    max_chunks = 2
            else:
                max_tokens = 1024

            chars_per_token = 4
            prompt_reserve = 800
            max_chars = (max_tokens * chars_per_token) - prompt_reserve

            for d in docs[:max_chunks]:
                meta = d.metadata or {}
                page = meta.get("page")
                prefix = f"[p.{page}] " if page is not None else ""
                content = f"{prefix}{d.page_content.strip()}"

                if max_chars and max_chars > 0:
                    chunk_len = len(content)
                    if total_length + chunk_len > max_chars:
                        remaining = int(max_chars - total_length)
                        if remaining > 100:
                            content = content[:remaining] + "... [truncated]"
                            blocks.append(content)
                        break

                blocks.append(content)
                total_length += len(content)

            if not blocks and docs:
                d = docs[0]
                meta = d.metadata or {}
                page = meta.get("page")
                prefix = f"[p.{page}] " if page is not None else ""
                content = f"{prefix}{d.page_content.strip()[:1000]}... [truncated]"
                blocks.append(content)

            return "\n\n".join(blocks)

        current_model = model or os.getenv("LOCAL_LLM_MODEL", "gpt2")
        chat_model = get_chat_model(model=current_model, temperature=temperature)
        prompt_template = get_prompt_template()

        def format_context_with_limit(data):
            docs = data["context_docs"]
            q = data["question"]
            formatted_context = format_docs(docs, model_name=current_model)
            return {"context": formatted_context, "question": q}

        chain = (
            setup
            | format_context_with_limit
            | prompt_template
            | chat_model
            | StrOutputParser()
        )

        answer = chain.invoke(question)
        typer.echo("\n" + answer + "\n")
    except Exception as e:
        typer.echo(f"\n❌ Error: {str(e)}\n", err=True)
        import traceback
        typer.echo(traceback.format_exc(), err=True)
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()
