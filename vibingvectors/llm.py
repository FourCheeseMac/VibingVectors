"""The "G" in RAG: talk to any chat model over plain HTTP.

Almost every LLM server speaks one of two protocols:

  "openai"     POST {base_url}/chat/completions      the de-facto standard: Ollama, LM Studio,
                                                     llama.cpp, vLLM, OpenAI, OpenRouter, Groq, ...
  "anthropic"  POST {base_url}/messages              Claude (and servers that copy it)

Both take a list of messages and stream the reply back as Server-Sent Events
("data: {...}" lines). The differences are small and all live in this file:

                      openai (chat/completions)            anthropic (messages)
  system prompt       a {"role": "system"} message          a top-level "system" field
  auth header         Authorization: Bearer <key>           x-api-key: <key> + anthropic-version
  max_tokens          optional                              required
  a streamed token    choices[0].delta.content              content_block_delta → delta.text
  why it stopped      finish_reason ("stop", "length")      stop_reason ("end_turn", "max_tokens")

No SDKs: the point is to see that "calling an LLM" is one HTTP request.

Configuration, highest priority first:
  1. explicit settings (CLI flags, the UI's model settings panel)
  2. environment: VV_LLM_PROVIDER, VV_LLM_PROTOCOL, VV_LLM_BASE_URL, VV_LLM_MODEL, VV_LLM_API_KEY
  3. <db>/llm.json, written when you press "Use these settings" (never contains the API key)
  4. auto-detect: a local server answering on a known port (Ollama, LM Studio, llama.cpp),
     else ANTHROPIC_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY in the environment
  5. nothing found → offline (extractive) mode
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx

# A preset is just a starting point for the three things that matter: protocol, base URL, model.
PRESETS: dict[str, dict[str, Any]] = {
    "ollama":     {"label": "Ollama (local)", "protocol": "openai", "base_url": "http://127.0.0.1:11434/v1", "local": True},
    "lmstudio":   {"label": "LM Studio (local)", "protocol": "openai", "base_url": "http://127.0.0.1:1234/v1", "local": True},
    "llamacpp":   {"label": "llama.cpp server (local)", "protocol": "openai", "base_url": "http://127.0.0.1:8080/v1", "local": True},
    "vllm":       {"label": "vLLM (local)", "protocol": "openai", "base_url": "http://127.0.0.1:8001/v1", "local": True,
                   "note": "vLLM defaults to port 8000, which this app uses; start it with --port 8001"},
    "openai":     {"label": "OpenAI", "protocol": "openai", "base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "openrouter": {"label": "OpenRouter", "protocol": "openai", "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "anthropic":  {"label": "Anthropic (Claude)", "protocol": "anthropic", "base_url": "https://api.anthropic.com/v1",
                   "model": "claude-opus-5-5", "key_env": "ANTHROPIC_API_KEY"},
    "custom":     {"label": "Custom endpoint", "protocol": "openai", "base_url": ""},
}

ANTHROPIC_VERSION = "2023-06-01"
CONFIG_FILE = "llm.json"


@dataclass
class LLMConfig:
    provider: str = "custom"                 # which preset this came from (informational)
    protocol: str = "openai"                 # "openai" (chat/completions) | "anthropic" (messages)
    base_url: str = ""
    model: str = ""                          # empty = use the first model the server lists
    api_key: str = field(default="", repr=False)
    temperature: float | None = None         # None = let the server decide
    max_tokens: int | None = None            # None = server default (anthropic requires one: we send 2000)
    timeout: float = 180.0                   # local models on a laptop CPU can be slow
    source: str = ""                         # where this config came from, for the UI

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def public(self) -> dict[str, Any]:
        """Safe to show/save: the key is never included, only whether there is one."""
        d = asdict(self)
        d.pop("api_key")
        d["has_key"] = bool(self.api_key)
        d["label"] = PRESETS.get(self.provider, {}).get("label", self.provider)
        return d

    def describe(self) -> str:
        if not self.enabled:
            return "offline (extractive)"
        return f"{PRESETS.get(self.provider, {}).get('label', self.provider)} · {self.model or 'first available model'}"


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------------------- configuration

def from_preset(name: str, **overrides: Any) -> LLMConfig:
    p = PRESETS.get(name)
    if p is None:
        raise LLMError(f"unknown provider '{name}'. Choose from: {', '.join(PRESETS)}")
    cfg = LLMConfig(provider=name, protocol=p["protocol"], base_url=p["base_url"], model=p.get("model", ""))
    if p.get("key_env"):
        cfg.api_key = os.environ.get(p["key_env"], "")
    for k, v in overrides.items():
        if v not in (None, ""):
            setattr(cfg, k, v)
    cfg.base_url = cfg.base_url.rstrip("/")
    return cfg


def resolve(db_folder: Path | None = None, probe: bool = True, **explicit: Any) -> LLMConfig:
    """Work out which LLM to use (see the priority list in the module docstring).

    Explicit settings without a provider or base_url (say, just `--model qwen3`) are applied
    on top of whatever endpoint the other rules pick."""
    explicit = {k: v for k, v in explicit.items() if v not in (None, "")}
    cfg = _resolve_endpoint(db_folder, probe, dict(explicit))
    if cfg.enabled and not (explicit.get("provider") or explicit.get("base_url")):
        for k, v in explicit.items():
            setattr(cfg, k, v)
    return cfg


def _resolve_endpoint(db_folder: Path | None, probe: bool, explicit: dict[str, Any]) -> LLMConfig:
    env = {k: os.environ.get(f"VV_LLM_{k.upper()}") for k in ("provider", "protocol", "base_url", "model", "api_key")}
    env = {k: v for k, v in env.items() if v}
    if env.get("provider") == "offline" or explicit.get("provider") == "offline":
        return LLMConfig(source="offline (requested)")
    for source, settings in (("explicit settings", explicit), ("environment (VV_LLM_*)", env)):
        if settings.get("provider") or settings.get("base_url"):
            cfg = from_preset(settings.pop("provider", "custom"), **settings)
            cfg.source = source
            return cfg
    if db_folder and (db_folder / CONFIG_FILE).exists():
        saved = json.loads((db_folder / CONFIG_FILE).read_text(encoding="utf-8"))
        if saved.get("provider") == "offline":
            return LLMConfig(source=f"{db_folder / CONFIG_FILE} (offline)")
        provider = saved.pop("provider", "custom")
        saved = {k: v for k, v in saved.items() if k in LLMConfig.__dataclass_fields__ and k != "api_key"}
        cfg = from_preset(provider, **saved)
        cfg.api_key = cfg.api_key or os.environ.get("VV_LLM_API_KEY", "")
        cfg.source = str(db_folder / CONFIG_FILE)
        return cfg
    if probe:
        for found in detect_local():
            cfg = from_preset(found["provider"])
            cfg.source = f"auto-detected {found['label']} at {cfg.base_url}"
            return cfg
    for name in ("anthropic", "openai", "openrouter"):
        if os.environ.get(PRESETS[name]["key_env"]):
            cfg = from_preset(name)
            cfg.source = f"auto: ${PRESETS[name]['key_env']} is set"
            return cfg
    return LLMConfig(source="nothing configured or detected")


def save(cfg: LLMConfig, db_folder: Path) -> Path:
    path = db_folder / CONFIG_FILE
    data = {k: v for k, v in cfg.public().items() if k not in ("has_key", "label", "source")} if cfg.enabled \
        else {"provider": "offline"}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def detect_local(timeout: float = 0.4) -> list[dict[str, Any]]:
    """Knock on the usual local ports, all at once. (On Windows even a refused local connection
    can take a second or two, so the probes run in parallel with a short timeout. The presets use
    127.0.0.1 rather than "localhost" for the same reason: "localhost" tries IPv6 first.)"""
    from concurrent.futures import ThreadPoolExecutor

    def probe(item):
        name, p = item
        try:
            r = httpx.get(p["base_url"] + "/models", timeout=timeout)
            if r.status_code == 200:
                return {"provider": name, "label": p["label"], "base_url": p["base_url"],
                        "models": _model_ids(r.json())[:50]}
        except (httpx.HTTPError, ValueError):
            pass
        return None

    local = [(n, p) for n, p in PRESETS.items() if p.get("local")]
    with ThreadPoolExecutor(len(local)) as ex:
        return [f for f in ex.map(probe, local) if f]


# ---------------------------------------------------------------------------- HTTP

def _headers(cfg: LLMConfig) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if cfg.protocol == "anthropic":
        h["anthropic-version"] = ANTHROPIC_VERSION
        if cfg.api_key:
            h["x-api-key"] = cfg.api_key
    elif cfg.api_key:
        h["Authorization"] = f"Bearer {cfg.api_key}"
    return h


def _model_ids(payload: Any) -> list[str]:
    data = payload.get("data", payload.get("models", [])) if isinstance(payload, dict) else payload
    return [m.get("id") or m.get("name") for m in data if isinstance(m, dict) and (m.get("id") or m.get("name"))]


def list_models(cfg: LLMConfig) -> list[str]:
    """GET {base_url}/models: both protocols have it, and it is the cheapest "am I connected?" test."""
    if not cfg.enabled:
        raise LLMError("no endpoint configured")
    try:
        r = httpx.get(cfg.base_url + "/models", headers=_headers(cfg), timeout=10)
    except httpx.HTTPError as e:
        raise LLMError(f"can't reach {cfg.base_url}: {type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise LLMError(f"{cfg.base_url}/models → HTTP {r.status_code}: {r.text[:300]}")
    return _model_ids(r.json())


def build_request(cfg: LLMConfig, system: str, user: str, model: str) -> tuple[str, dict[str, Any]]:
    """The whole difference between the two protocols, as data."""
    if cfg.protocol == "anthropic":
        body: dict[str, Any] = {"model": model, "system": system, "max_tokens": cfg.max_tokens or 2000,
                                "messages": [{"role": "user", "content": user}], "stream": True}
        url = cfg.base_url + "/messages"
    else:
        body = {"model": model, "stream": True,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if cfg.max_tokens:
            body["max_tokens"] = cfg.max_tokens
        url = cfg.base_url + "/chat/completions"
    if cfg.temperature is not None:
        body["temperature"] = cfg.temperature
    return url, body


def _sse(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """Server-Sent Events: lines of 'data: <json>', blank lines between events, 'data: [DONE]' to finish."""
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


def chat(cfg: LLMConfig, system: str, user: str, on_token: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Send one system + user message, stream the reply, return the answer and what we learned on the way."""
    if not cfg.enabled:
        raise LLMError("no endpoint configured")
    model = cfg.model
    if not model:                                         # local servers: just use whatever is loaded
        models = list_models(cfg)
        if not models:
            raise LLMError(f"{cfg.base_url} lists no models (for Ollama: `ollama pull llama3.2`)")
        model = models[0]
    url, body = build_request(cfg, system, user, model)
    out: dict[str, Any] = {"model": model, "provider": cfg.provider, "protocol": cfg.protocol, "endpoint": url,
                           "stop_reason": None, "usage": None}
    parts: list[str] = []
    t0, ttft = time.perf_counter(), None

    def emit(text: str) -> None:
        nonlocal ttft
        if not text:
            return
        if ttft is None:
            ttft = (time.perf_counter() - t0) * 1000
        parts.append(text)
        if on_token:
            on_token(text)

    reasoning: list[str] = []
    try:
        with httpx.stream("POST", url, json=body, headers=_headers(cfg), timeout=cfg.timeout) as r:
            if r.status_code != 200:
                r.read()
                raise LLMError(f"POST {url} → HTTP {r.status_code}: {r.text[:500]}")
            for ev in _sse(r):
                if cfg.protocol == "anthropic":
                    t = ev.get("type")
                    if t == "message_start":
                        msg = ev.get("message", {})
                        out["model"] = msg.get("model", model)
                        out["usage"] = {"input_tokens": msg.get("usage", {}).get("input_tokens")}
                    elif t == "content_block_delta":
                        d = ev.get("delta", {})
                        if d.get("type") == "text_delta":
                            emit(d.get("text", ""))
                        elif d.get("type") == "thinking_delta":
                            reasoning.append(d.get("thinking", ""))
                    elif t == "message_delta":
                        out["stop_reason"] = ev.get("delta", {}).get("stop_reason") or out["stop_reason"]
                        if ev.get("usage", {}).get("output_tokens") is not None:
                            out["usage"] = {**(out["usage"] or {}), "output_tokens": ev["usage"]["output_tokens"]}
                    elif t == "error":
                        raise LLMError(f"stream error: {ev.get('error')}")
                else:
                    if ev.get("error"):
                        raise LLMError(f"stream error: {ev['error']}")
                    if ev.get("model"):
                        out["model"] = ev["model"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        # some servers stream a model's reasoning separately (DeepSeek, Qwen, gpt-oss...)
                        rc = d.get("reasoning_content") or d.get("reasoning")
                        if isinstance(rc, str):
                            reasoning.append(rc)
                        emit(d.get("content") or "")
                        if ch.get("finish_reason"):
                            out["stop_reason"] = ch["finish_reason"]
                    if ev.get("usage"):
                        u = ev["usage"]
                        out["usage"] = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}
    except httpx.HTTPError as e:
        raise LLMError(f"can't reach {url}: {type(e).__name__}: {e}") from e

    text = "".join(parts)
    # Local "thinking" models (DeepSeek-R1, Qwen3...) often put their reasoning inline in <think> tags.
    think = re.findall(r"<think>(.*?)</think>", text, flags=re.S)
    if think:
        reasoning.extend(think)
        text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
    out["answer"] = text.strip()
    out["thinking"] = "".join(reasoning).strip() or None
    out["ttft_ms"] = round(ttft, 1) if ttft is not None else None
    out["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if out["stop_reason"] in ("refusal", "content_filter"):
        out["answer"] = out["answer"] or "The model declined to answer this request."
    if not out["answer"]:
        raise LLMError(f"{model} returned an empty answer (stop reason: {out['stop_reason']})")
    return out
