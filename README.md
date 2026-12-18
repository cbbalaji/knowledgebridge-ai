# KnowledgeBridge AI

**An operational knowledge assistant that turns years of support email threads into answerable, cited knowledge.**

Support teams lose context every time someone leaves: how an incident was handled, what an error code means,
which agency contact owns an application. KnowledgeBridge AI ingests historical emails, reconstructs service-request
threads, and answers natural-language questions with **source citations**, running fully locally with an open-weights LLM.

> All data in this repository is synthetic. No real operational data is used.

## Screenshots

**Home: knowledge base overview and capabilities**

![KnowledgeBridge AI home page](docs/images/home.png)

**Knowledge Assistant: grounded answer with retrieved sources and response metrics**

![KnowledgeBridge AI assistant answering "What does error E1001 mean?"](docs/images/assistant.png)

## How it works

```
Question
  → Query analysis        (extract SR ids, error codes, known applications/agencies)
  → Hybrid retrieval      exact SQL lookup first  ─┐
                          semantic search second  ─┴→ incidents, error refs, contacts, emails
  → Context assembly      every record tagged [S1], [S2], …
  → Local LLM             Qwen2.5 via Ollama, grounded system prompt
  → Guardrails            unknown identifiers answered without the LLM; citations validated
  → Answer + sources + performance metrics (Gradio UI)
```

**Why hybrid?** Pure vector search is unreliable for exact identifiers like `E1001` or `SR-26005`. Exact matches are
resolved in SQLite; semantic search handles free-text questions ("how did we fix the timeout?").

| Component | Technology |
|---|---|
| Structured store | SQLite |
| Vector store | ChromaDB (cosine) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM | Qwen2.5-3B-Instruct via Ollama (swappable provider) |
| UI | Gradio |

## Project structure

```
src/knowledgebridge/
  config.py              settings from env vars (KB_*)
  ingest/                email parsing, cleaning, entity extraction, SR thread rebuild, validation, index build
  storage/               SQLite store + ChromaDB vector store
  embeddings.py          embedding model + token-aware chunking
  documents.py           chunked documents with metadata
  retrieval/             query analysis, hybrid retriever, context builder
  llm/providers.py       Ollama (default) and Hugging Face Transformers providers
  prompts/               system prompt + user prompt template
  rag.py                 KnowledgeBridge service: retrieve → guard → generate
  guardrails.py          citation validation
  cli.py                 `kb build-index | ask | stats`
app/ui.py                Gradio app
tests/                   offline smoke tests (fake embedder + fake LLM)
data/                    put Synthetic_Outlook_Demo.zip here
```

## Run it locally

**Prerequisites:** Python 3.10–3.13, [Ollama](https://ollama.com), VS Code with the Python extension.

```bash
# 1. Environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                 # Windows: copy .env.example .env

# 2. Data: copy Synthetic_Outlook_Demo.zip into data/

# 3. Local LLM (one-time download, ~2 GB)
ollama pull qwen2.5:3b

# 4. Build the knowledge base (one-time, ~1 min; downloads the embedding model)
kb build-index

# 5. Start the app → http://127.0.0.1:7860
python -m app.ui
```

In VS Code, open the folder, select the `.venv` interpreter, and use the **Run and Debug** configs:
*Build index*, *Run Gradio app*, *Ask (retrieval only, no LLM)*.

The app builds the index automatically on first launch if you skip step 4.

**Slow on CPU?** Set `KB_LLM_MODEL=qwen2.5:1.5b` in `.env` and `ollama pull qwen2.5:1.5b`.
**Have an NVIDIA GPU and want the original notebook path?** `pip install -e ".[hf]"` and set `KB_LLM_PROVIDER=transformers`.

### Useful commands

```bash
kb stats                                         # record counts
kb ask "What does error E1001 mean?"             # one-off question in the terminal
kb ask --retrieval-only "connection timeout"     # inspect retrieval without the LLM
pytest                                           # offline smoke tests
```

## Example questions

- What does error E1001 mean?
- Who is the point of contact for Cedar County Agency?
- What happened in service request SR-26005?
- How did we previously handle a connection timeout issue and who should I contact?
- What does error E9999 mean? *(should report it doesn't exist, without calling the LLM)*

## Guardrails built in

- Answers only from retrieved context; the system prompt forbids invented codes, contacts or resolutions
- Retrieved content is wrapped as reference data; instructions inside it are ignored
- Unknown error codes / SR ids are answered deterministically **without** the LLM
- Every `[Sn]` citation is checked against the sources actually supplied

## Roadmap

- **v0.3 Evaluation:** retrieval metrics (Hit@k, MRR) on a harder test set, answer faithfulness, refusal and
  prompt-injection testing with promptfoo, results published in this README
- Docker Compose (app + Ollama) and CI
- Cloud deployment (Azure Container Apps / AWS) with a hosted LLM provider
- Conversation memory, authentication

## Limitations

Synthetic dataset (60 emails, 10 service requests); single-turn questions; no authentication; not production-hardened.
