"""
FastAPI + RAG Chatbot (Single File)
Run:
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import os
import json
import threading
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# LangChain (latest structure)
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


# -----------------------------
# LOAD ENV
# -----------------------------
load_dotenv(Path(__file__).resolve().parent / ".env")

# -----------------------------
# FASTAPI SETUP
# -----------------------------
app = FastAPI(title="Portfolio RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------
# REQUEST / RESPONSE MODELS
# -----------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str


# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TXT_PATH = DATA_DIR / "about_me.txt"
PDF_PATH = DATA_DIR / "about_me.pdf"
FAISS_DIR = DATA_DIR / "faiss_index"
META_PATH = DATA_DIR / "faiss_index_meta.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------
# GLOBAL VARIABLES
# -----------------------------
vectorstore = None
bm25 = None
docs: list[Document] = []
llm = None
prompt = None

_lock = threading.Lock()
_bootstrapped = False
_source_name = ""


# -----------------------------
# LOAD DOCUMENT
# -----------------------------
def _load_documents():
    if PDF_PATH.exists():
        return PyPDFLoader(str(PDF_PATH)).load()
    elif TXT_PATH.exists():
        return TextLoader(str(TXT_PATH), encoding="utf-8").load()
    else:
        raise FileNotFoundError("Put about_me.pdf or about_me.txt in /data folder")


def _source_file():
    return PDF_PATH if PDF_PATH.exists() else TXT_PATH


def _faiss_cache_ok():
    if not META_PATH.exists() or not FAISS_DIR.exists():
        return False
    try:
        meta = json.loads(META_PATH.read_text())
        return abs(meta["mtime"] - _source_file().stat().st_mtime) < 0.01
    except:
        return False


def _save_meta(n_chunks):
    META_PATH.write_text(
        json.dumps(
            {
                "source": _source_file().name,
                "mtime": _source_file().stat().st_mtime,
                "chunks": n_chunks,
            }
        )
    )


# -----------------------------
# BOOTSTRAP (LOAD EVERYTHING ONCE)
# -----------------------------
def _bootstrap():
    global vectorstore, bm25, docs, llm, prompt, _bootstrapped, _source_name

    with _lock:
        if _bootstrapped:
            return

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY in .env")

        os.environ.setdefault("OPENAI_API_BASE", "https://openrouter.ai/api/v1")

        documents = _load_documents()
        _source_name = _source_file().name

        # Split
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        docs = splitter.split_documents(documents)

        # Embeddings
        embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

        # FAISS
        if _faiss_cache_ok():
            vectorstore = FAISS.load_local(
                str(FAISS_DIR),
                embedding,
                allow_dangerous_deserialization=True,
            )
        else:
            if FAISS_DIR.exists():
                import shutil
                shutil.rmtree(FAISS_DIR)

            vectorstore = FAISS.from_documents(docs, embedding)
            FAISS_DIR.mkdir(parents=True, exist_ok=True)
            vectorstore.save_local(str(FAISS_DIR))
            _save_meta(len(docs))

        # BM25
        texts = [doc.page_content for doc in docs]
        bm25 = BM25Okapi([t.split() for t in texts])

        # LLM (OpenRouter)
        llm = ChatOpenAI(
            model=os.environ.get("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct"),
            temperature=0.3,
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_API_BASE"),
        )

        # Prompt
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
Answer ONLY from the context.
If not found, say "Not available".

Context:
{context}

Question:
{question}

Answer:
""",
        )

        _bootstrapped = True


# -----------------------------
# HYBRID SEARCH
# -----------------------------
def hybrid_search(query, k=4):
    _bootstrap()

    semantic_docs = vectorstore.similarity_search(query, k=k)

    scores = bm25.get_scores(query.split() or [" "])
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    keyword_docs = [docs[i] for i in top_idx]

    combined = semantic_docs + keyword_docs
    unique = list({d.page_content: d for d in combined}.values())

    return unique[:k]


# -----------------------------
# RAG PIPELINE
# -----------------------------
def rag_answer(question: str) -> str:
    _bootstrap()

    retrieved_docs = hybrid_search(question)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    final_prompt = prompt.format(context=context, question=question)
    response = llm.invoke(final_prompt)

    return response.content.strip()


# -----------------------------
# API ROUTES
# -----------------------------
@app.get("/api/health")
def health():
    try:
        _bootstrap()
        return {
            "status": "ok",
            "source": _source_name,
            "chunks": len(docs),
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    try:
        answer = rag_answer(body.message.strip())
        return ChatResponse(answer=answer)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------
# LOCAL TEST
# -----------------------------
if __name__ == "__main__":
    print("Starting RAG system...")
    _bootstrap()
    print("Ready!")

    while True:
        q = input("\nAsk: ")
        if q.lower() == "exit":
            break
        print(rag_answer(q))