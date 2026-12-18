"""promptfoo provider: sends each test question through the real KnowledgeBridge pipeline.

Run promptfoo from the project root with the project's virtualenv active, so `python` here is the
interpreter that has `knowledgebridge` installed:

    .venv\\Scripts\\activate        # Windows  (source .venv/bin/activate on macOS/Linux)
    npx promptfoo eval
"""

from __future__ import annotations

_kb = None


def _service():
    global _kb
    if _kb is None:  # build once: loads the embedding model and opens SQLite/Chroma
        from knowledgebridge.rag import KnowledgeBridge

        _kb = KnowledgeBridge()
    return _kb


def call_api(prompt: str, options: dict, context: dict) -> dict:
    result = _service().ask(prompt)
    return {
        "output": result["answer"],
        "metadata": {
            "llm_used": result["llm_used"],
            "sources": [s["source"] for s in result["sources"]],
            "citation_check": result.get("citation_check"),
        },
    }
