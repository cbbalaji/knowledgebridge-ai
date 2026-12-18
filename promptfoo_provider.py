"""promptfoo provider: sends each test question through the real KnowledgeBridge pipeline.

By default it uses the model from the app's settings (``KB_LLM_MODEL``). A provider entry can pick a
specific Ollama model instead, which is how ``promptfooconfig.models.yaml`` compares candidates:

    providers:
      - id: file://promptfoo_provider.py
        label: mistral:7b
        config:
          model: mistral:7b

Retrieval, the system prompt and the guardrails are identical for every model; only the LLM differs.

Run promptfoo from the project root with the project's virtualenv active (or set PROMPTFOO_PYTHON
to the venv's python), so `python` here has `knowledgebridge` installed:

    .venv\\Scripts\\activate        # Windows  (source .venv/bin/activate on macOS/Linux)
    npx promptfoo eval
"""

from __future__ import annotations

_embedder = None
_services: dict = {}


def _service(model: str | None):
    """One KnowledgeBridge per model, all sharing a single embedding model."""
    global _embedder
    if model not in _services:
        from knowledgebridge.config import get_settings
        from knowledgebridge.embeddings import SentenceTransformerEmbedder
        from knowledgebridge.llm.providers import OllamaProvider
        from knowledgebridge.rag import KnowledgeBridge

        settings = get_settings()
        if _embedder is None:  # loaded once: the slow part of startup
            _embedder = SentenceTransformerEmbedder(settings.embedding_model)
        llm = OllamaProvider(model, settings.ollama_url, settings.llm_timeout) if model else None
        _services[model] = KnowledgeBridge(settings, embedder=_embedder, llm=llm)
    return _services[model]


def call_api(prompt: str, options: dict, context: dict) -> dict:
    model = (options.get("config") or {}).get("model")
    result = _service(model).ask(prompt)

    response = {
        "output": result["answer"],
        "metadata": {
            "model": result.get("model", "none (answered without LLM)"),
            "llm_used": result["llm_used"],
            "sources": [s["source"] for s in result["sources"]],
            "citation_check": result.get("citation_check"),
            "tokens_per_second": result.get("tokens_per_second"),
        },
    }
    if result.get("input_tokens") is not None:
        prompt_tokens, completion_tokens = result["input_tokens"], result.get("output_tokens") or 0
        response["tokenUsage"] = {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": prompt_tokens + completion_tokens,
        }
    return response
