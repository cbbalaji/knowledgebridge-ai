"""The KnowledgeBridge service: retrieval + guarded generation (notebook cell 80).

Everything the notebook kept in globals (embedding model, DB path, collections,
LLM) is now owned by one object that is built once at startup.
"""

from __future__ import annotations

import time

from .config import Settings, get_settings
from .embeddings import Embedder, SentenceTransformerEmbedder
from .guardrails import validate_citations
from .llm import LLMProvider, create_llm
from .prompts import build_user_prompt, load_system_prompt
from .retrieval.context import build_context
from .retrieval.hybrid import HybridRetriever
from .storage.sqlite_store import SQLiteStore
from .storage.vector_store import VectorStore


class KnowledgeBridge:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        llm: LLMProvider | None = None,
    ):
        self.settings = settings or get_settings()
        self.embedder = embedder or SentenceTransformerEmbedder(self.settings.embedding_model)
        self.sql = SQLiteStore(self.settings.db_path)
        if not self.sql.exists():
            raise FileNotFoundError("Knowledge base not built. Run `kb build-index` first.")
        self.vectors = VectorStore(self.settings.vector_db_dir, self.embedder)
        self.retriever = HybridRetriever(self.sql, self.vectors, self.settings)
        self._llm = llm
        self.system_prompt = load_system_prompt(self.settings.system_prompt_path)

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:  # lazy: retrieval-only use (eval, tests) never needs the LLM
            self._llm = create_llm(self.settings)
        return self._llm

    def stats(self) -> dict[str, int]:
        return self.sql.stats()

    def ask(self, question: str, temperature: float | None = None, max_new_tokens: int | None = None) -> dict:
        start = time.time()
        question = (question or "").strip()
        temperature = self.settings.temperature if temperature is None else temperature
        max_new_tokens = max_new_tokens or self.settings.max_new_tokens

        def early(answer: str) -> dict:
            return {"question": question, "answer": answer, "sources": [],
                    "response_time": round(time.time() - start, 2), "llm_used": False}

        if not question:
            return early("Please enter a question.")

        t0 = time.time()
        knowledge = self.retriever.retrieve(question)
        retrieval_time = round(time.time() - t0, 2)
        context, sources = build_context(knowledge)

        # Guardrail: an explicitly named identifier that doesn't exist is answered without the LLM,
        # so the model can never "explain" a fake error code or SR.
        analysis = knowledge["query_analysis"]
        found_codes = set(knowledge["error_codes"].get("code", []))
        found_srs = set(knowledge["service_requests"].get("service_request_id", []))
        missing = sorted((set(analysis["error_codes"]) - found_codes) | (set(analysis["service_request_ids"]) - found_srs))
        if missing:
            return early(
                "The requested identifier(s) " + ", ".join(missing)
                + " could not be found in the retrieved knowledge."
            )

        if not context.strip():
            return early("I could not find sufficient information in the knowledge base to answer your question.")

        result = self.llm.generate(
            system_prompt=self.system_prompt,
            user_prompt=build_user_prompt(question, context),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

        response = {
            "question": question,
            "answer": result.answer,
            "sources": sources,
            "retrieval_time": retrieval_time,
            "generation_time": result.response_time,
            "response_time": round(time.time() - start, 2),
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "tokens_per_second": result.tokens_per_second,
            "llm_used": True,
            "model": getattr(self.llm, "name", "unknown"),
        }
        response["citation_check"] = validate_citations(response)["status"]
        return response
