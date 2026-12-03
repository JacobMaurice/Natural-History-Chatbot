"""Ask questions about Pliny's Natural History in the terminal, answered by a local model via Ollama.

Run:  python chatbot.py                (interactive)
      python chatbot.py -q "Did Pliny think elephants were intelligent?"

For the browser version, run:  python app.py
"""
import argparse

import config
from rag import OllamaError, PlinyRAG


def print_sources(hits):
    print("\nSources retrieved:")
    for n, (r, score) in enumerate(hits, 1):
        print(f"  [{n}] Book {r['book']}, Ch. {r['chapter']} - {r['title']}  (similarity {score:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question")
    ap.add_argument("-k", type=int, default=config.TOP_K)
    args = ap.parse_args()

    rag = PlinyRAG()

    def answer(q):
        try:
            _, hits = rag.ask(q, args.k)
        except OllamaError as e:
            print(f"\n[error] {e}")
            return
        print_sources(hits)

    if args.question:
        answer(args.question)
        return

    print("Ask about Pliny's Natural History (empty line to quit).")
    while True:
        q = input("\n> ").strip()
        if not q:
            break
        answer(q)


if __name__ == "__main__":
    main()
