"""Tests for the provider-neutral LLM client, against a fake server speaking both protocols."""

import json

import pytest

from vibingvectors import llm
from vibingvectors.llm import LLMConfig, LLMError, build_request, chat, list_models, resolve

from fake_llm import start

SYSTEM, USER = "Answer from sources.", "<sources>[1] brakes</sources>\n\nQuestion: soft brakes?"


@pytest.fixture
def server():
    log = []
    srv, url = start(log=log)
    yield url, log
    srv.shutdown()


@pytest.fixture
def keyed():
    srv, url = start(require_key="sk-test")
    yield url
    srv.shutdown()


def test_openai_protocol_streams_and_strips_thinking(server):
    url, log = server
    tokens = []
    r = chat(LLMConfig(provider="custom", protocol="openai", base_url=url, model="fake-small"), SYSTEM, USER,
             on_token=tokens.append)
    assert r["answer"] == "Yes. The first source describes this defect [1]."
    assert r["thinking"] == "Source 1 matches the question."           # <think> block moved out of the answer
    assert len(tokens) > 5 and r["stop_reason"] == "stop"
    assert r["usage"] == {"input_tokens": 321, "output_tokens": len(llm_words())}
    req = log[-1]
    assert req["path"] == "/v1/chat/completions"
    assert [m["role"] for m in req["body"]["messages"]] == ["system", "user"] and req["body"]["stream"] is True
    assert "max_tokens" not in req["body"] and "temperature" not in req["body"]   # server defaults unless set


def llm_words():
    from fake_llm import REPLY
    return REPLY.split(" ")


def test_anthropic_protocol(server):
    url, log = server
    r = chat(LLMConfig(provider="anthropic", protocol="anthropic", base_url=url, model="fake-large", api_key="k"),
             SYSTEM, USER)
    assert r["answer"].endswith("[1].") and r["stop_reason"] == "end_turn"
    assert r["usage"]["input_tokens"] == 321 and r["usage"]["output_tokens"] > 0
    req = log[-1]
    assert req["path"] == "/v1/messages"
    assert req["body"]["system"] == SYSTEM and req["body"]["messages"] == [{"role": "user", "content": USER}]
    assert req["body"]["max_tokens"] == 2000                             # required by this protocol
    assert req["headers"]["x-api-key"] == "k" and req["headers"]["anthropic-version"]


def test_first_model_is_used_when_none_given(server):
    url, log = server
    r = chat(LLMConfig(protocol="openai", base_url=url), SYSTEM, USER)
    assert r["model"] == "fake-small" and log[-1]["body"]["model"] == "fake-small"


def test_auth_and_errors(keyed):
    with pytest.raises(LLMError, match="401"):
        list_models(LLMConfig(protocol="openai", base_url=keyed))
    assert list_models(LLMConfig(protocol="openai", base_url=keyed, api_key="sk-test")) == ["fake-small", "fake-large"]
    with pytest.raises(LLMError, match="404"):
        chat(LLMConfig(protocol="openai", base_url=keyed, api_key="sk-test", model="missing-model"), SYSTEM, USER)
    with pytest.raises(LLMError, match="can't reach"):
        list_models(LLMConfig(protocol="openai", base_url="http://127.0.0.1:9/v1"))


def test_build_request_options():
    url, body = build_request(LLMConfig(protocol="openai", base_url="http://x/v1", temperature=0.2, max_tokens=99), "s", "u", "m")
    assert url == "http://x/v1/chat/completions" and body["temperature"] == 0.2 and body["max_tokens"] == 99


def test_resolve_priority(tmp_path, monkeypatch):
    for k in ("VV_LLM_PROVIDER", "VV_LLM_BASE_URL", "VV_LLM_MODEL", "VV_LLM_PROTOCOL", "VV_LLM_API_KEY",
              "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert not resolve(tmp_path, probe=False).enabled                     # nothing → offline
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    c = resolve(tmp_path, probe=False)
    assert c.provider == "anthropic" and c.api_key == "a" and c.model     # key in env → that provider
    llm.save(llm.from_preset("ollama", model="qwen3"), tmp_path)
    c = resolve(tmp_path, probe=False)
    assert c.provider == "ollama" and c.model == "qwen3"                  # saved settings beat auto-detection
    assert "api_key" not in json.loads((tmp_path / "llm.json").read_text())
    monkeypatch.setenv("VV_LLM_BASE_URL", "http://env:1/v1")
    assert resolve(tmp_path, probe=False).base_url == "http://env:1/v1"  # environment beats the file
    c = resolve(tmp_path, probe=False, provider="lmstudio", model="m")
    assert c.base_url == "http://127.0.0.1:1234/v1" and c.model == "m"    # explicit beats everything
    assert resolve(tmp_path, probe=False, model="only-model").model == "only-model"   # override on top
    assert not resolve(tmp_path, probe=False, provider="offline").enabled


def test_rag_falls_back_to_offline_when_model_fails(server):
    from vibingvectors.rag import RAGPipeline

    class FakeRetriever:
        def retrieve(self, q, **kw):
            hit = {"id": "1:problem", "document": "Recall 1.\nBrake fluid leaks.", "metadata": {"campno": "1", "chunk_type": "problem"}}
            return {"analysis": {}, "filter_label": "none", "filter": None, "relaxed": [], "query_vector_preview": [],
                    "hits_before_dedupe": 1, "hits": [hit], "trace": None, "timings": {}}

    url, _ = server
    p = RAGPipeline.__new__(RAGPipeline)
    p.retriever = FakeRetriever()
    p.llm = LLMConfig(protocol="openai", base_url=url, model="fake-small")
    assert p.ask("soft brakes?")["answer"].endswith("[1].")
    p.llm = LLMConfig(protocol="openai", base_url=url, model="missing-model")
    r = p.ask("soft brakes?")
    assert "offline" in r["model"] and "404" in r["error"]
    assert p.ask("soft brakes?", llm="offline")["model"].startswith("offline")
