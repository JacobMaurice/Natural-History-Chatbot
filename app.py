"""Web app for the Historia Naturalis chatbot.

Run:  python app.py        then open http://127.0.0.1:8000

Everything stays on your machine: the embedding model and FAISS index run in this
process, and answers come from your local Ollama server.
"""
import argparse
import json
import threading
import webbrowser
from pathlib import Path

import requests
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from rag import OllamaError, PlinyRAG

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Historia Naturalis Chatbot")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_rag = None
_rag_lock = threading.Lock()


def get_rag() -> PlinyRAG:
    """Load the embedder + index once, on first use."""
    global _rag
    with _rag_lock:
        if _rag is None:
            _rag = PlinyRAG()
    return _rag


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=config.TOP_K, ge=1, le=15)


def source_dict(n, record, score):
    return {
        "n": n,
        "book": int(record["book"]),
        "chapter": int(record["chapter"]),
        "title": record["title"],
        "part": int(record["part"]),
        "total_parts": int(record["total_parts"]),
        "volume": int(record["volume"]),
        "score": round(score, 3),
        "text": record["text"],
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    """Report whether Ollama is up and whether the configured model is pulled."""
    base = config.OLLAMA_URL.rsplit("/api/", 1)[0]
    info = {"model": config.LLM_MODEL, "top_k": config.TOP_K, "ollama": False, "model_available": False}
    try:
        tags = requests.get(f"{base}/api/tags", timeout=3).json()
        info["ollama"] = True
        names = {m.get("name") for m in tags.get("models", [])}
        want = config.LLM_MODEL if ":" in config.LLM_MODEL else f"{config.LLM_MODEL}:latest"
        info["model_available"] = want in names
    except (requests.RequestException, ValueError):
        pass
    return info


@app.post("/api/ask")
def ask(req: AskRequest):
    """Stream newline-delimited JSON events: one 'sources' event, then 'token' events, then 'done' (or 'error')."""
    rag = get_rag()
    question = req.question.strip()
    hits = rag.retrieve(question, req.k)

    def events():
        sources = [source_dict(n, r, s) for n, (r, s) in enumerate(hits, 1)]
        yield json.dumps({"type": "sources", "sources": sources}) + "\n"
        try:
            for piece in rag.generate(rag.build_messages(question, hits)):
                yield json.dumps({"type": "token", "text": piece}) + "\n"
        except OllamaError as e:
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"
            return
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    print("Loading embedding model and index (first start can take a minute) ...")
    get_rag()
    url = f"http://{args.host}:{args.port}"
    print(f"Ready: {url}")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
