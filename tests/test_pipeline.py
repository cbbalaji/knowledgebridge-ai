"""Smoke tests: the modular code reproduces the notebook's behaviour on a tiny dataset."""

from knowledgebridge.ingest.preprocess import clean_email_body
from knowledgebridge.guardrails import validate_citations


def test_clean_email_body_removes_disclaimer():
    assert clean_email_body("SYNTHETIC DEMO — fictional information only.\n\n\n\nHello   world") == "Hello world"


def test_index_build_summary(built):
    _, s = built
    assert s["emails"] == 5
    assert s["service_requests"] == 2
    assert s["validation_passed"]
    assert s["email_chunks"] >= 5 and s["thread_chunks"] >= 2


def test_exact_sr_lookup(kb):
    k = kb.retriever.retrieve("What happened in SR-26002?")
    assert k["service_requests"]["service_request_id"].tolist() == ["SR-26002"]
    assert "E1002" in k["error_codes"]["code"].tolist()


def test_error_code_lookup_pulls_contact(kb):
    k = kb.retriever.retrieve("What does error E1001 mean?")
    assert k["error_codes"]["code"].tolist() == ["E1001"]
    assert "Maya Chen" in k["organization_contacts"]["contact"].tolist()


def test_semantic_lookup(kb):
    k = kb.retriever.retrieve("endpoint did not respond timeout")
    assert k["service_requests"]["service_request_id"].iloc[0] == "SR-26001"


def test_unknown_code_skips_llm(kb):
    r = kb.ask("What does error E9999 mean?")
    assert r["llm_used"] is False
    assert "E9999" in r["answer"]
    assert kb.llm.calls == []


def test_ask_calls_llm_with_context_and_citations(kb):
    r = kb.ask("What does error E1001 mean?")
    assert r["llm_used"] is True
    assert r["sources"] and r["citation_check"] == "PASS"
    assert "<knowledge_context>" in kb.llm.calls[-1]


def test_citation_validator_flags_invented_source():
    res = validate_citations({"answer": "see [S9]", "sources": [{"source_id": "S1"}], "llm_used": True})
    assert res["status"] == "FAIL"


def test_gradio_app_builds(kb):
    from app.ui import build_app

    demo, _ = build_app(kb)
    assert demo is not None
