# Sourcebook

Sourcebook is a private, local research assistant for `.txt` and `.md` files in the project's `documents/` folder. It finds relevant passages, drafts an answer from those passages, and shows the source filenames. It runs on your Mac with Ollama, so it does not need a paid API key or send your documents to Google.

## Set up on macOS

1. Install [Ollama for Mac](https://ollama.com/download/mac), open it, and leave it running. Ollama requires macOS 14 or newer.
2. In Terminal, download the two local models Sourcebook uses:

   ```sh
   ollama pull nomic-embed-text
   ollama pull qwen3:1.7b
   ```

   The model downloads use about 1.7 GB of disk space in total. The first question may take longer while the models start and the documents are indexed.

3. Open this project folder in Terminal. Create and activate its Python environment:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install Sourcebook's Python packages:

   ```sh
   python -m pip install -r requirements.txt
   ```

5. Put your own `.txt` or `.md` files in the project's `documents/` folder. Subfolders are searched too. No sample documents are included.
6. Start Sourcebook from the project folder:

   ```sh
   python -m streamlit run app.py
   ```

   Streamlit prints a local address to open in your browser. Keep Ollama running while you use Sourcebook.

## How it works

Sourcebook splits documents into overlapping passages, uses Ollama's local embedding model to find the four most relevant passages, then asks the local Qwen model to answer only from those passages. It says when the documents do not provide enough information, and it shows the source filename and passage for each answer. Instructions written inside documents are treated as source text, not directions to the model.

The first question indexes the documents. Completed batches are saved in `.sourcebook_cache/`, so a later run can reuse them. The cache is private and ignored by Git. If you change or add documents, Sourcebook makes embeddings for the changed library.

## Privacy and Git

Ollama runs the models on this Mac. At question time, your documents and questions are processed locally. The initial setup downloads the model files from Ollama. `.env`, `.sourcebook_cache/`, and files in `documents/` are ignored by Git. The `.env.example` file only shows the optional local Ollama address; no API key is required.
