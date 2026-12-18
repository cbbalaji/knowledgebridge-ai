"""Swappable LLM backends.

* ``OllamaProvider`` (default) — talks to a local Ollama server; runs on CPU or GPU.
* ``TransformersProvider`` — the original notebook path (Hugging Face, needs a GPU to be fast).

Adding a cloud provider later (Azure OpenAI, Bedrock) means one more class with ``generate``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import requests

from ..config import Settings


@dataclass
class LLMResult:
    answer: str
    response_time: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_per_second: float | None = None


class LLMProvider(Protocol):
    name: str

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> LLMResult: ...


class OllamaProvider:
    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: int = 300):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def health(self) -> bool:
        try:
            tags = requests.get(f"{self.base_url}/api/tags", timeout=5).json()
            return any(m.get("name", "").startswith(self.model) for m in tags.get("models", []))
        except requests.RequestException:
            return False

    def generate(self, system_prompt, user_prompt, max_new_tokens=512, temperature=0.0) -> LLMResult:
        start = time.time()
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {"temperature": temperature, "num_predict": max_new_tokens, "top_p": 0.9},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = time.time() - start
        out_tokens = data.get("eval_count")
        eval_secs = (data.get("eval_duration") or 0) / 1e9
        return LLMResult(
            answer=data["message"]["content"].strip(),
            response_time=round(elapsed, 2),
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=out_tokens,
            tokens_per_second=round(out_tokens / eval_secs, 2) if out_tokens and eval_secs else None,
        )


class TransformersProvider:
    """Original notebook implementation (cells 73–74). Install with ``pip install -e .[hf]``."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = f"transformers:{model_name}"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto")
        self.model.eval()

    def generate(self, system_prompt, user_prompt, max_new_tokens=512, temperature=0.0, top_p=0.9) -> LLMResult:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)

        cfg = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0, "pad_token_id": self.tokenizer.eos_token_id}
        if temperature > 0:
            cfg.update({"temperature": temperature, "top_p": top_p})

        start = time.time()
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, **cfg)
        generated = outputs[0, inputs["input_ids"].shape[1]:]
        elapsed = time.time() - start
        return LLMResult(
            answer=self.tokenizer.decode(generated, skip_special_tokens=True).strip(),
            response_time=round(elapsed, 2),
            input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=len(generated),
            tokens_per_second=round(len(generated) / max(elapsed, 0.001), 2),
        )


def create_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "ollama":
        return OllamaProvider(settings.llm_model, settings.ollama_url, settings.llm_timeout)
    if settings.llm_provider == "transformers":
        return TransformersProvider(settings.hf_llm_model)
    raise ValueError(f"Unknown KB_LLM_PROVIDER: {settings.llm_provider!r}")
