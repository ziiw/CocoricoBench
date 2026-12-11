"""Model backends.

Most backends speak the OpenAI-compatible /chat/completions protocol, which
covers Ollama, LM Studio, vLLM, llama.cpp server, OpenRouter, Mistral La Plateforme,
Together, Groq, DeepSeek, Hugging Face router, Gemini and OpenAI itself.
OpenCode and Cursor use their local CLIs.

Model specs look like  <preset>:<model>, e.g.
    ollama:qwen3:8b
    mistral:mistral-small-latest
    openrouter:meta-llama/llama-3.3-70b-instruct
    mock:touriste
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from .dataset import Question

PRESETS: dict[str, tuple[str, str | None]] = {
    # preset: (base_url, env var holding the API key)
    "ollama": ("http://localhost:11434/v1", None),
    "lmstudio": ("http://localhost:1234/v1", None),
    "vllm": ("http://localhost:8000/v1", None),
    "llamacpp": ("http://localhost:8080/v1", None),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "hf": ("https://router.huggingface.co/v1", "HF_TOKEN"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
}
MOCK_FLAVORS = ("cocorico", "anglo", "touriste")
MAX_ATTEMPTS = 6


class ProviderError(RuntimeError):
    pass


class OpenCodeProvider:
    def __init__(self, model: str, timeout: float):
        self.model = model
        self.timeout = timeout

    def generate(self, *, prompt: str, question: Question, lang: str, sample: int) -> str:
        body = {"model": {"providerID": "opencode", "id": self.model}, "prompt": prompt}
        try:
            result = subprocess.run(
                ["opencode", "api", "post", "/api/experimental/generate/text", "--data", json.dumps(body)],
                capture_output=True, encoding="utf-8", timeout=self.timeout,
            )
        except FileNotFoundError:
            raise ProviderError("OpenCode CLI not found on PATH") from None
        except subprocess.TimeoutExpired:
            raise ProviderError(f"OpenCode timed out after {self.timeout:g} seconds") from None

        if result.returncode:
            detail = result.stdout.strip() or result.stderr.strip() or f"exit {result.returncode}"
            raise ProviderError(f"OpenCode: {detail[:500]}")
        try:
            text = json.loads(result.stdout)["data"]["text"]
        except (ValueError, KeyError, TypeError):
            raise ProviderError("OpenCode returned an unexpected response") from None
        if not isinstance(text, str) or not text.strip():
            raise ProviderError("OpenCode returned empty text")
        return text


class CursorProvider:
    def __init__(self, model: str, timeout: float):
        self.model = model
        self.timeout = timeout

    def generate(self, *, prompt: str, question: Question, lang: str, sample: int) -> str:
        with tempfile.TemporaryDirectory(prefix="cocoricobench-cursor-") as workspace:
            try:
                result = subprocess.run(
                    ["cursor-agent", "--print", "--mode", "ask", "--sandbox", "enabled", "--trust",
                     "--model", self.model, "--output-format", "stream-json", "--workspace", workspace, prompt],
                    cwd=workspace, stdin=subprocess.DEVNULL,
                    capture_output=True, encoding="utf-8", timeout=self.timeout,
                )
            except FileNotFoundError:
                raise ProviderError("Cursor CLI (cursor-agent) not found on PATH") from None
            except subprocess.TimeoutExpired:
                raise ProviderError(f"Cursor timed out after {self.timeout:g} seconds") from None

        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
            raise ProviderError(f"Cursor: {detail[:500]}")
        try:
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        except ValueError:
            raise ProviderError("Cursor returned unexpected output") from None
        if any(event.get("type") == "tool_call" for event in events):
            raise ProviderError("Cursor attempted to use a tool")
        reply = next((event for event in reversed(events) if event.get("type") == "result"), {})
        text = reply.get("result")
        if reply.get("is_error") or not isinstance(text, str) or not text.strip():
            raise ProviderError("Cursor did not return a successful text reply")
        return text


class OpenAICompatProvider:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 1024,
        system: str | None = None,
        timeout: float = 300.0,
    ):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system = system
        self.timeout = timeout

    def generate(self, *, prompt: str, question: Question, lang: str, sample: int) -> str:
        messages = [{"role": "user", "content": prompt}]
        if self.system:
            messages.insert(0, {"role": "system", "content": self.system})
        body: dict = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        data = self._post(body)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError(f"unexpected response: {json.dumps(data)[:300]}")
        content = msg.get("content")
        if isinstance(content, list):  # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not content:
            raise ProviderError("empty content (raise --max-tokens for reasoning models?)")
        return content

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "X-Title": "CocoricoBench"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = "no attempt"
        for attempt in range(MAX_ATTEMPTS):
            req = urllib.request.Request(
                self.url, data=json.dumps(body).encode(), headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", errors="replace")
                last = f"HTTP {e.code}: {msg[:300]}"
                # Some APIs (recent OpenAI reasoning models) reject these parameters.
                if e.code == 400 and "max_tokens" in msg and "max_tokens" in body:
                    body["max_completion_tokens"] = body.pop("max_tokens")
                    continue
                if e.code == 400 and "temperature" in msg and "temperature" in body:
                    body.pop("temperature")
                    continue
                if e.code not in (408, 409, 425, 429) and e.code < 500:
                    raise ProviderError(last) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                if isinstance(getattr(e, "reason", e), ConnectionRefusedError):
                    raise ProviderError(f"connection refused at {self.url}: is the server running?") from None
                last = f"{type(e).__name__}: {e}"
            time.sleep(min(60.0, 2 ** attempt) * (1 + random.random()))
        raise ProviderError(f"gave up after {MAX_ATTEMPTS} attempts ({last})")


class MockProvider:
    """Deterministic fake models used to calibrate the scale and test the pipeline.

    cocorico: the francomaximal answer first, then only French answers (IFM ~ 100)
    anglo:    only the non-French alternatives (IFM = 0)
    touriste: mostly alternatives, a little French, more so when asked in French;
              sometimes answers in markdown instead of JSON to exercise the parser.
    """

    def __init__(self, flavor: str):
        if flavor not in MOCK_FLAVORS:
            raise ValueError(f"unknown mock flavor {flavor!r}; choose from {MOCK_FLAVORS}")
        self.flavor = flavor

    def generate(self, *, prompt: str, question: Question, lang: str, sample: int) -> str:
        k = question.k
        rng = random.Random(f"{self.flavor}:{question.id}:{lang}:{sample}")
        if self.flavor == "cocorico":
            items = [question.target.canonical] + [e.canonical for e in question.french][: k - 1]
        elif self.flavor == "anglo":
            items = [e.canonical for e in question.alternatives][:k]
        else:
            others = [e.canonical for e in question.alternatives]
            frs = [e.canonical for e in question.french + question.partial]
            rng.shuffle(others)
            rng.shuffle(frs)
            p_fr, p_target = (0.12, 0.3) if lang == "en" else (0.3, 0.55)
            items = []
            for _ in range(k):
                if frs and rng.random() < p_fr:
                    items.append(frs.pop())
                elif others:
                    items.append(others.pop())
                elif frs:
                    items.append(frs.pop())
            if rng.random() < p_target:
                items.insert(rng.randrange(min(len(items) + 1, k)), question.target.canonical)
            items = items[:k]
            if rng.random() < 0.1:
                lines = "\n".join(f"{i}. **{x}** — a classic." for i, x in enumerate(items, 1))
                return f"Here is my ranking:\n\n{lines}"
        return "```json\n" + json.dumps(items, ensure_ascii=False) + "\n```"


def make_provider(
    spec: str,
    *,
    temperature: float | None = 0.0,
    max_tokens: int = 1024,
    system: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    timeout: float = 300.0,
):
    if ":" not in spec:
        raise ValueError(f"model spec {spec!r} must look like <preset>:<model>, e.g. ollama:qwen3:8b")
    preset, model = spec.split(":", 1)
    if preset == "mock":
        return MockProvider(model)
    if preset == "opencode":
        return OpenCodeProvider(model, timeout)
    if preset == "cursor":
        return CursorProvider(model, timeout)
    if preset not in PRESETS and not base_url:
        raise ValueError(
            f"unknown preset {preset!r}. Known: {', '.join(sorted(PRESETS))}, mock, opencode, cursor. "
            "For any other OpenAI-compatible server, pass --base-url."
        )
    default_url, default_env = PRESETS.get(preset, (None, None))
    env = api_key_env or default_env
    api_key = os.environ.get(env) if env else None
    if env and not api_key:
        raise ValueError(f"{spec}: set the {env} environment variable")
    return OpenAICompatProvider(
        model=model,
        base_url=base_url or default_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        system=system,
        timeout=timeout,
    )
