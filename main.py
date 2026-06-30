import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from retreival import load_vector_store
from reranker import load_reranker, ask_with_rerank

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("rag-api")

_vectorstore = None
_reranker = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vectorstore, _reranker
    log.info("Loading vectorstore...")
    _vectorstore = load_vector_store()         
    log.info("Loading reranker...")
    _reranker = load_reranker()            
    log.info("Ready.")
    yield

app = FastAPI(title="RAG with Reranking", version="1.0", lifespan=lifespan)

class AskRequest(BaseModel):
    question: str

class Source(BaseModel):
    source: str
    chunk_index: int
    retrieval_score: float
    rerank_score: float

class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]

@app.get("/health")
def health():
    return {
        "status": "ok",
        "vectorstore_ready": _vectorstore is not None,
        "reranker_ready": _reranker is not None
    }

@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    if _vectorstore is None or _reranker is None:
        raise HTTPException(503, "Service not ready")

    log.info("question=%r", req.question)

    result = ask_with_rerank(req.question, reranker=_reranker)  # which function runs the pipeline?

    return AskResponse(
        question=result["question"],
        answer=result["answer"],
        sources=result["sources"]
    )