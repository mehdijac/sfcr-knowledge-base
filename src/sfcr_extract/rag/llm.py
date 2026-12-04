"""Pluggable LLM providers behind one tiny interface: `complete(system, user) -> str`.

- ollama     : local open-source models (default `mistral`), no API key.
- anthropic  : Claude through the official SDK, needs ANTHROPIC_API_KEY.
- manual     : a human (or an agent such as Claude Code) answers. The prompt
               is written to data/llm_queue/<id>.prompt.md and the provider
               waits for <id>.answer.md. Used to validate RAG blocks before
               any paid API is wired in.
- extractive : no LLM at all; stitches the retrieved facts/passages into a
               cited answer. Deterministic: used by tests and as a fallback.

Select with SFCR_LLM=<provider>[:<model>], e.g. `ollama:mistral`,
`anthropic:claude-opus-5-5`, `manual`.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
QUEUE_DIR = PROJECT_ROOT / "data" / "llm_queue"


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class PendingAnswer(Exception):
    """Raised by the manual provider in non-blocking mode: the answer isn't written yet."""

    def __init__(self, request_id: str, prompt_path: Path):
        super().__init__(f"waiting for {prompt_path.with_suffix('').with_suffix('.answer.md')}")
        self.request_id = request_id
        self.prompt_path = prompt_path


class OllamaProvider:
    def __init__(self, model: str = "mistral", url: str | None = None, num_ctx: int = 8192):
        self.model = model
        self.url = url or os.environ.get("OLLAMA_URL", "http://localhost:11434")
        self.num_ctx = num_ctx
        self.name = f"ollama:{model}"

    def complete(self, system: str, user: str) -> str:
        r = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0.1, "num_ctx": self.num_ctx},
            },
            timeout=600,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


class AnthropicProvider:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic  # optional dependency: `uv sync --extra anthropic`

        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str) -> str:
        # Server-side fallback: if the model declines, the API re-runs the
        # request on a fallback model inside the same call.
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Model declined to answer ({response.stop_details})")
        return "".join(b.text for b in response.content if b.type == "text")


class ManualProvider:
    """File-based human-in-the-loop provider."""

    name = "manual"

    def __init__(self, queue_dir: Path = QUEUE_DIR, timeout: float = 0.0, poll: float = 2.0):
        self.queue_dir = Path(queue_dir)
        self.timeout = timeout  # 0 = don't wait, raise PendingAnswer
        self.poll = poll

    def submit(self, system: str, user: str) -> tuple[str, Path]:
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        path = self.queue_dir / f"{rid}.prompt.md"
        path.write_text(f"<!-- system -->\n{system}\n\n<!-- user -->\n{user}\n")
        return rid, path

    def answer_path(self, rid: str) -> Path:
        return self.queue_dir / f"{rid}.answer.md"

    def read_answer(self, rid: str) -> str | None:
        p = self.answer_path(rid)
        return p.read_text().strip() if p.exists() else None

    def complete(self, system: str, user: str) -> str:
        rid, path = self.submit(system, user)
        logger.info("Prompt written to %s - write the answer to %s", path, self.answer_path(rid))
        deadline = time.monotonic() + self.timeout
        while True:
            if (answer := self.read_answer(rid)) is not None:
                return answer
            if time.monotonic() >= deadline:
                raise PendingAnswer(rid, path)
            time.sleep(self.poll)


class ExtractiveProvider:
    """No generation: returns the retrieved evidence itself, cited. Marked by the RAG layer."""

    name = "extractive"

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - handled in rag.answer
        raise NotImplementedError("ExtractiveProvider is handled directly by rag.answer")


def get_provider(spec: str | None = None, **kwargs) -> LLMProvider:
    spec = spec or os.environ.get("SFCR_LLM", "ollama:mistral")
    kind, _, model = spec.partition(":")
    if kind == "ollama":
        return OllamaProvider(model or "mistral")
    if kind == "anthropic":
        return AnthropicProvider(model or "claude-opus-5-5")
    if kind == "manual":
        return ManualProvider(**kwargs)
    if kind == "extractive":
        return ExtractiveProvider()
    raise ValueError(f"Unknown LLM provider {spec!r} (ollama | anthropic | manual | extractive)")
