"""Offline test fixtures: a tiny synthetic mailbox, a hashing embedder and a fake LLM.

These let the pipeline be tested end-to-end without downloading models or running Ollama.
"""

from __future__ import annotations

import re
import textwrap
from email.message import EmailMessage

import numpy as np
import pytest

from knowledgebridge.config import get_settings
from knowledgebridge.ingest.pipeline import build_index
from knowledgebridge.llm import LLMResult

CONTACTS_CSV = """organization,application,issue_category,contact,email,role,verified_date
Northvale Partners,Organization Data Exchange,Technical incidents,Maya Chen,maya.chen@organization1.example,Technical contact,2026-10-01
Cedar Ridge Group,Data Gateway,Technical incidents,Jordan Reed,jordan.reed@organization2.example,Technical contact,2026-10-01
"""

ERRORS_CSV = """code,description,possible_cause,recommended_action,application
E1001,Connection timeout,Endpoint did not respond,Verify endpoint availability and retry,Organization Data Exchange
E1002,Invalid organization identifier,Organization mapping missing,Verify organization identifier against approved mapping,Data Gateway
"""

SR_THREADS = {
    "SR-26001": ("Organization Data Exchange", "Northvale Partners", "E1001",
                 ["Connection timeout: the service endpoint did not respond to requests.",
                  "Endpoint was restarted and the timeout resolved after retry."]),
    "SR-26002": ("Data Gateway", "Cedar Ridge Group", "E1002",
                 ["Invalid organization identifier: organization mapping missing for new records.",
                  "Mapping table updated and identifier validated."]),
}


def _write_email(path, msg_id, subject, body, day):
    m = EmailMessage()
    m["Message-ID"] = f"<{msg_id}@ops.example>"
    m["Subject"] = subject
    m["From"] = "Operations Support <support@ops.example>"
    m["To"] = "team@organization.example"
    m["Date"] = f"Thu, {day:02d} Sep 2026 16:00:00 +0000"
    m.set_content("SYNTHETIC DEMO — fictional information only.\n\n" + body)
    path.write_bytes(bytes(m))


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    sr_dir = root / "Service Requests"
    sr_dir.mkdir()
    n = 0
    for sr, (app, organization, code, bodies) in SR_THREADS.items():
        for i, body in enumerate(bodies):
            n += 1
            _write_email(sr_dir / f"{n:04d}.eml", f"m{n}", f"{sr} | {organization} | {app} {code}", body, i + 1)
    comms = root / "Organization Communications"
    comms.mkdir()
    _write_email(comms / "0100.eml", "m100", "Northvale Partners | Organization Data Exchange support coordination",
                 "Please confirm the maintenance notification process.", 10)
    ref = root / "Reference Documents"
    ref.mkdir()
    (ref / "organization_contacts.csv").write_text(CONTACTS_CSV)
    (ref / "error_codes.csv").write_text(ERRORS_CSV)
    return root


class HashingEmbedder:
    """Deterministic bag-of-words embedder — stands in for MiniLM in tests."""

    max_seq_length = 256
    dim = 512

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.inv: dict[int, str] = {}

    def _words(self, text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def tokenize(self, text):
        ids = []
        for w in self._words(text):
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
                self.inv[self.vocab[w]] = w
            ids.append(self.vocab[w])
        return ids

    def detokenize(self, tokens):
        return " ".join(self.inv[t] for t in tokens)

    def count_tokens(self, text):
        return len(self._words(text)) + 2

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in self._words(t):
                if w.isalnum():
                    out[i, hash(w) % self.dim] += 1
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


class FakeLLM:
    name = "fake-llm"

    def __init__(self):
        self.calls = []

    def generate(self, system_prompt, user_prompt, max_new_tokens=512, temperature=0.0):
        self.calls.append(user_prompt)
        return LLMResult(answer="E1001 is a connection timeout [S1].", response_time=0.01, input_tokens=10, output_tokens=8)


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="session")
def built(tmp_path_factory, raw_dir, embedder):
    settings = get_settings(base_dir=tmp_path_factory.mktemp("runtime"), min_similarity=0.1)
    summary = build_index(settings, embedder, raw_dir=raw_dir,
                          expectations={"emails": 5, "organization_contacts": 2, "error_codes": 2})
    return settings, summary


@pytest.fixture
def kb(built, embedder):
    from knowledgebridge.rag import KnowledgeBridge

    settings, _ = built
    return KnowledgeBridge(settings, embedder=embedder, llm=FakeLLM())
