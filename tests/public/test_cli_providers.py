import json
from pathlib import Path
import pytest
from types import SimpleNamespace

from cgs.cli import main
from cgs.providers import (GeminiClient, OpenAIClient, ReplayClient, VLLMClient,
                           UnresolvedCall, configuration_for, normalize_usage)


class FakeGemini(GeminiClient):
    def __init__(self, responses, **kwargs):
        super().__init__("test-model", api_key="synthetic-test-key", **kwargs)
        self.responses = iter(responses)
        self.sent = 0

    def _send(self, payload):
        self.sent += 1
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return {"text": value, "usage": normalize_usage("gemini",
                {"promptTokenCount": 10, "candidatesTokenCount": 2,
                 "totalTokenCount": 12})}


def test_recorded_json_retry_and_confirmed_replay(tmp_path, monkeypatch):
    monkeypatch.setattr("cgs.providers.time.sleep", lambda _: None)
    first = FakeGemini(["invalid", '{"ok":true}'], receipt_dir=tmp_path)
    assert first.generate("synthetic prompt") == {"ok": True}
    assert first.sent == 2
    assert sum(row["usage"]["input_tokens"] for row in first.calls) == 20
    second = FakeGemini([], receipt_dir=tmp_path)
    assert second.generate("synthetic prompt") == {"ok": True}
    assert second.sent == 0
    assert len(second.calls) == 2
    assert all(row["replayed"] for row in second.calls)


def test_ambiguous_transport_blocks_resubmission(tmp_path):
    first = FakeGemini([TimeoutError("synthetic")], receipt_dir=tmp_path)
    with pytest.raises(UnresolvedCall):
        first.generate("synthetic prompt")
    assert first.sent == 1
    assert first.calls[0]["usage"]["input_tokens"] is None
    second = FakeGemini(['{"ok":true}'], receipt_dir=tmp_path)
    with pytest.raises(UnresolvedCall, match="Unresolved request intent"):
        second.generate("synthetic prompt")
    assert second.sent == 0


def test_changed_request_cannot_reuse_receipt(tmp_path):
    FakeGemini(['{"ok":true}'], receipt_dir=tmp_path).generate("first")
    changed = FakeGemini([], receipt_dir=tmp_path)
    with pytest.raises(UnresolvedCall, match="Resume request changed"):
        changed.generate("second")
    assert changed.sent == 0


def test_replay_accepts_stage2_array_and_oss_repair():
    response = [{"start": 0, "title": "Garden", "phase": "topic"}]
    assert ReplayClient([response]).generate("synthetic") == response
    assert ReplayClient([{"text": '<think>x</think> {"ok":true,} tail'}],
                        parser="oss").generate("synthetic") == {"ok": True}


def test_provider_settings_without_credentials_or_sdk(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert configuration_for("openai", "gpt-5.6-terra")["temperature_policy"] == "omitted"
    terra = OpenAIClient("gpt-5.6-terra", sdk_client=object())
    assert terra._payload("prompt", .3) == {
        "model": "gpt-5.6-terra", "messages": [{"role": "user", "content": "prompt"}],
        "reasoning_effort": "none"}
    local = VLLMClient("test-model", sdk_client=object())
    payload = local._payload("prompt", .3)
    assert payload["max_tokens"] == 16384 and payload["top_p"] == .8
    assert payload["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}
    assert "top_p" not in local._payload("prompt", 0)


def test_usage_unknown_and_reasoning_identity():
    assert normalize_usage("openai", {})["output_tokens"] is None
    usage = normalize_usage("gemini", {
        "promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 15})
    assert usage["reasoning_tokens"] == 3 and usage["output_tokens"] == 5
    assert usage["usage_complete"]


def test_openai_visible_text_parts():
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: {"choices": [{"message": {"content": [
            {"type": "text", "text": '{"ok":'},
            {"type": "image", "text": "ignored"},
            {"type": "text", "text": "true}"},
        ]}}], "usage": {"prompt_tokens": 1, "completion_tokens": 2}})))
    client = OpenAIClient("gpt-5.6-terra", sdk_client=sdk)
    assert client.generate("synthetic") == {"ok": True}


def test_offline_cli_end_to_end_and_resume(tmp_path):
    root = Path(__file__).resolve().parents[2]
    document = str(root / "examples/transcript.json")
    responses = str(root / "examples/responses.json")
    segment = tmp_path / "segment.json"
    args = ["segment", "--input", document, "--responses", responses, "--output", str(segment)]
    assert main(args) == 0
    before = segment.read_bytes()
    assert main(args + ["--resume"]) == 0
    assert segment.read_bytes() == before
    results = tmp_path / "results.jsonl"
    args = ["experiment", "--input", document, "--responses", responses, "--output", str(results)]
    assert main(args) == 0
    assert main(args + ["--resume"]) == 0
    rescored = tmp_path / "rescored.jsonl"
    assert main(["evaluate", "--results", str(results), "--output", str(rescored)]) == 0
    summary = tmp_path / "summary.json"
    assert main(["aggregate", "--results", str(rescored), "--output", str(summary)]) == 0
    assert json.loads(summary.read_text())
    assert len(list((tmp_path / "results_checkpoints").glob("*.json"))) == 1
