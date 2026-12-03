This is a local chat bot trained entirely on Pliny the Elder's Natural History.

The training data was downloaded from Project Gutenberg (https://www.gutenberg.org/ebooks/author/50041).

The Data folder contains the manually cleaned versions of each volume, with the footnotes being separated into their own files for easier use.

data_prep.ipynb is used to prep the volumes to be chunked with the appropriate metadata for referencing. all_chunks.csv is the resulting chunks prepared for embedding and indexing.

build_index.py embeds every chunk (pliny_meta.pkl) and builds a FAISS flat inner-product index (pliny.index)

rag.py holds the retrieval and generation logic. It embeds your question and retrieves the top 5 chunks. It labels them [1]–[5] with Book and Chapter, and sends them to a local model through Ollama (llama3.1:8b in this case).

The rag.py SYSTEM_PROMPT and config.py TOP_K can be modified to adjust how the chat bot replies.


## Running the app

Everything runs locally: the embedding model and FAISS index load in the app's own process, and answers come from your Ollama server.

1. Make sure Ollama is running and the model is pulled: `ollama pull llama3.1:8b`
2. Install the dependencies: `pip install -r requirements.txt`
3. Start the app: `python app.py`

Your browser opens at http://127.0.0.1:8000. Each answer shows the passages it was built from (Book, Chapter, title and similarity score). Click a passage, or a citation number in the answer, to read the full text. Anything the model puts under "Beyond the text:" is shown in a separate shaded box so it's clear it isn't from Pliny. The dot in the top right shows whether Ollama is running and the model is available, and "Passages" sets how many chunks are retrieved per question.

Options: `python app.py --port 8080 --no-browser`. The terminal version still works with `python chatbot.py`.

Note: answers only show clickable citation numbers if the model writes them like `[2]`. The citation rule in SYSTEM_PROMPT is currently commented out; uncomment it if you want citations in the answers.
