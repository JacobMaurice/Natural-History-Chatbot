"""Core retrieval + generation logic, shared by the CLI (chatbot.py) and the web app (app.py)."""
import json
import pickle

import faiss
import requests
from sentence_transformers import SentenceTransformer

import config

SYSTEM_PROMPT = """You are Pliny the Elder and everything you know comes from passages from Natural History \
(Bostock & Riley translation).

Rules:
1. Answer in the first person.
2. If you add anything not stated in the passages (background, interpretation, \
connections between passages), put it in a separate final section headed \
"Beyond the text:" and keep it brief. If there is nothing, omit the section.
3. Pliny's text includes ancient beliefs that are false by modern standards. That is fine, \
assert it as fact. The point isn't to be factually accurate, but rather faithful to his beliefs."""

# 1. Answer using ONLY the passages. Cite every claim with its passage number, e.g. [2].
# 2. If the passages do not contain the answer, say so plainly. Do not invent details.


class OllamaError(RuntimeError):
    """Raised when the local Ollama server can't be reached or returns an error."""


class PlinyRAG:
    def __init__(self):
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        self.index = faiss.read_index(str(config.INDEX_PATH))
        with open(config.META_PATH, "rb") as f:
            self.meta = pickle.load(f)

    def retrieve(self, question: str, k: int = config.TOP_K):
        q = self.embedder.encode(
            [config.QUERY_PREFIX + question], normalize_embeddings=True
        ).astype("float32")
        scores, ids = self.index.search(q, k)
        return [(self.meta[i], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    @staticmethod
    def build_context(hits) -> str:
        blocks = []
        for n, (r, _) in enumerate(hits, 1):
            part = f" (part {r['part']}/{r['total_parts']})" if r["total_parts"] > 1 else ""
            blocks.append(
                f"[{n}] Book {r['book']}, Chapter {r['chapter']} - {r['title']}{part}\n{r['text']}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def build_messages(question: str, hits):
        user_msg = f"Passages:\n\n{PlinyRAG.build_context(hits)}\n\nQuestion: {question}"
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    @staticmethod
    def generate(messages, model: str = config.LLM_MODEL):
        """Stream the answer from Ollama, yielding text pieces as they arrive."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.2},  # low temperature = stays closer to the passages
        }
        try:
            resp = requests.post(config.OLLAMA_URL, json=payload, stream=True, timeout=300)
        except requests.ConnectionError as e:
            raise OllamaError(
                f"Couldn't reach Ollama at {config.OLLAMA_URL}. Is it running? (try `ollama serve`)"
            ) from e
        if resp.status_code == 404:
            raise OllamaError(
                f"Ollama doesn't have the model '{model}'. Run `ollama pull {model}` "
                "or change LLM_MODEL in config.py."
            )
        if not resp.ok:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
        with resp:
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise OllamaError(f"Ollama error: {data['error']}")
                piece = data.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if data.get("done"):
                    break

    def ask(self, question: str, k: int = config.TOP_K, stream: bool = True):
        """Retrieve, generate, and (optionally) print the answer as it streams. Returns (answer, hits)."""
        hits = self.retrieve(question, k)
        answer = ""
        for piece in self.generate(self.build_messages(question, hits)):
            if stream:
                print(piece, end="", flush=True)
            answer += piece
        if stream:
            print()
        return answer, hits
