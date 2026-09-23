"""Provider adapters with explicit decoding settings and durable call receipts.

No provider SDK, credentials, model or network is accessed at import time.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from urllib import error, request


class UnresolvedCall(BaseException):
    """A request may have been processed; reconcile its receipt before resuming."""


class ReplayExhausted(BaseException):
    """An offline replay has no response for the next requested call."""


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".call-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _reserve_intent(path, value):
    """Claim a request slot before dispatch, without replacing another owner."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise UnresolvedCall(
            f"Request slot is already claimed: {path}. Resume after its owner finishes."
        ) from exc
    # If writing fails, keep the intent: its dispatch state must be reconciled.
    with os.fdopen(fd, "w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _output_status(record):
    reason = str(record.get("finish_reason") or "").strip().lower()
    if reason in {"length", "max_tokens", "max_output_tokens"}:
        record["generation_error"] = f"Output truncated (finish_reason={reason})"


def _commercial_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        cleaned = text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        return json.loads(cleaned.strip())


# Exact usage-accounting and OSS JSON-decoding helpers follow.
def _extract_json(text: str) -> str:
    """Extract JSON from model output, stripping markdown fences and thinking blocks.

    Handles common issues with local model output:
      - <think>...</think> reasoning blocks (Qwen3.5)
      - <|think|>, <start_of_turn>, <end_of_turn>, <|channel|> tokens (Gemma 4)
      - Markdown code fences
      - Trailing commas
      - Extra text after valid JSON (uses incremental decoder)
      - Unterminated strings (truncate to last balanced bracket)
    """
    # Strip thinking-mode tokens used by local language models.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|think\|>.*?<\|/think\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|channel\|?>thought.*?<\|?channel\|?>", "", text, flags=re.DOTALL)
    # Strip Gemma 4 chat tokens that sometimes leak.
    text = re.sub(r"<start_of_turn>|<end_of_turn>|<\|im_start\|>|<\|im_end\|>", "", text)
    text = text.strip()

    # Strip markdown code fences
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    # Find the start of a JSON array or object
    first_bracket = len(text)
    for ch in ("[", "{"):
        idx = text.find(ch)
        if idx != -1 and idx < first_bracket:
            first_bracket = idx
    if first_bracket < len(text):
        text = text[first_bracket:]

    # Use incremental decoder to handle extra text after valid JSON
    decoder = json.JSONDecoder()
    try:
        obj, end_idx = decoder.raw_decode(text)
        return json.dumps(obj)
    except json.JSONDecodeError:
        pass

    # Repair trailing commas before closing brackets or braces.
    repaired = re.sub(r",\s*([\]}])", r"\1", text)
    if repaired != text:
        try:
            obj, _ = decoder.raw_decode(repaired)
            return json.dumps(obj)
        except json.JSONDecodeError:
            pass

    # Fallback: find matching brackets (handles truncated/unterminated strings by
    # walking back to the last balanced ] or }).
    for start_char, end_char in [("[", "]"), ("{", "}")]:
        start = text.find(start_char)
        if start != -1:
            # Walk backwards from rfind to find a closing bracket that yields valid JSON.
            for end in range(len(text) - 1, start, -1):
                if text[end] != end_char:
                    continue
                snippet = text[start : end + 1]
                try:
                    obj = json.loads(snippet)
                    return json.dumps(obj)
                except json.JSONDecodeError:
                    continue

    return text


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _pick(obj: dict, camel: str, snake: str) -> Any:
    return obj[camel] if camel in obj else obj.get(snake)


def normalize_usage(provider: str, usage: dict) -> dict:
    """Keep absent fields unknown; recover Gemini billable totals only by identity."""
    if provider == "openai":
        inp = _count(usage.get("prompt_tokens"))
        out = _count(usage.get("completion_tokens"))
        total = _count(usage.get("total_tokens"))
        cached = _count((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        reasoning = _count((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
        mismatch = all(v is not None for v in [inp, out, total]) and inp + out != total
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": total,
                "cached_input_tokens": cached, "reasoning_tokens": reasoning,
                "candidate_output_tokens": None, "tool_use_prompt_tokens": None,
                "usage_complete": inp is not None and out is not None and not mismatch,
                "integrity_mismatch": mismatch, "reasoning_recovered": False,
                "usage_raw": usage}
    inp = _count(_pick(usage, "promptTokenCount", "prompt_token_count"))
    candidates = _count(_pick(usage, "candidatesTokenCount", "candidates_token_count"))
    thoughts = _count(_pick(usage, "thoughtsTokenCount", "thoughts_token_count"))
    total = _count(_pick(usage, "totalTokenCount", "total_token_count"))
    cached = _count(_pick(usage, "cachedContentTokenCount", "cached_content_token_count"))
    tool = _count(_pick(usage, "toolUsePromptTokenCount", "tool_use_prompt_token_count"))
    # No tools were requested. An omitted tool-use count contributes zero to
    # this documented accounting identity but remains null in the raw receipt.
    tool_for_identity = tool or 0
    recovered = False
    if (inp is not None and total is not None and candidates is None and
            thoughts is None and total == inp + tool_for_identity):
        candidates = thoughts = 0
        recovered = True
    if thoughts is None and all(v is not None for v in [inp, candidates, total]):
        remainder = total - inp - candidates - tool_for_identity
        if remainder >= 0:
            thoughts = remainder
            recovered = True
    out = candidates + thoughts if candidates is not None and thoughts is not None else None
    if out is None and inp is not None and total is not None:
        remainder = total - inp - tool_for_identity
        if remainder >= 0:
            out = remainder
    mismatch = (all(v is not None for v in [inp, out, total]) and
                inp + out + tool_for_identity != total)
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": total,
            "cached_input_tokens": cached, "reasoning_tokens": thoughts,
            "candidate_output_tokens": candidates, "tool_use_prompt_tokens": tool,
            "usage_complete": inp is not None and out is not None and not mismatch,
            "integrity_mismatch": mismatch, "reasoning_recovered": recovered,
            "usage_raw": usage}


class RecordedClient:
    provider = "base"
    oss_json = False

    def __init__(self, model, *, receipt_dir=None):
        self.model = model
        self.receipt_dir = Path(receipt_dir) if receipt_dir else None
        self.calls = []
        self.parsed_stage1 = None
        self.schema_errors = []
        self.attempt_errors = []

    @property
    def configuration(self):
        return {"provider": self.provider, "model": self.model}

    def seed_calls(self, calls):
        if self.calls:
            raise ValueError("Cannot seed an already used client")
        self.calls = copy.deepcopy(calls)

    def _payload(self, prompt, temperature, response_schema=None):
        raise NotImplementedError

    def _send(self, payload):
        raise NotImplementedError

    def _invoke(self, payload, mode, prompt):
        sequence = len(self.calls)
        signature = _digest({"configuration": self.configuration,
                             "mode": mode, "request": payload})
        receipt = self.receipt_dir / f"call_{sequence:06d}.json" if self.receipt_dir else None
        intent = receipt.with_suffix(".intent.json") if receipt else None
        rec = None
        if receipt and receipt.exists():
            try:
                rec = json.loads(receipt.read_text())
            except (ValueError, OSError) as exc:
                raise UnresolvedCall(f"Unreadable stored receipt: {receipt}") from exc
            if rec.get("request_sha256") != signature:
                raise UnresolvedCall(f"Resume request changed at {receipt}; choose a new run directory.")
            rec["replayed"] = True
        elif intent and intent.exists():
            raise UnresolvedCall(f"Unresolved request intent: {intent}. Reconcile it before resuming.")
        if rec is None:
            rec = {"sequence": sequence, "provider": self.provider, "model": self.model,
                   "service_tier": "local" if self.provider in {"vllm", "replay"} else "standard",
                   "request_sha256": signature, "request": payload, "mode": mode,
                   "phase": "s1" if prompt.startswith("You will analyse a spoken document") else
                            "s2" if prompt.startswith("You are segmenting a spoken document.") else "other",
                   "started_unix": time.time(), "replayed": False}
            if intent:
                _reserve_intent(intent, rec)
            try:
                rec.update(self._send(payload))
            except (ReplayExhausted, UnresolvedCall):
                raise
            except Exception as exc:
                rec.update(error=type(exc).__name__, text="", usage=normalize_usage(
                    "gemini" if self.provider == "gemini" else "openai", {}))
                self.calls.append(rec)
                if intent:
                    _atomic(intent.with_suffix(".ambiguous.json"), rec)
                raise UnresolvedCall("Transport ended without a confirmed response; usage remains unknown. "
                                     "Inspect the call receipt before resuming.") from exc
            _output_status(rec)
            rec["completed_unix"] = time.time()
            if receipt:
                _atomic(receipt, rec)
        _output_status(rec)
        self.calls.append(copy.deepcopy(rec))
        if rec.get("error"):
            raise RuntimeError(f"Provider returned an error: {rec['error']}")
        return rec

    def _generate(self, prompt, temperature, response_schema, max_retries, text_mode):
        if max_retries < 1:
            raise ValueError("max_retries must be positive")
        payload = self._payload(prompt, temperature, response_schema)
        failure = None
        for attempt in range(max_retries):
            try:
                rec = self._invoke(payload, "text" if text_mode else "json", prompt)
                text = rec.get("text") or ""
                if not text.strip():
                    raise ValueError("Empty response from model")
                if text_mode:
                    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip() if self.oss_json else text
                parsed = json.loads(_extract_json(text)) if self.oss_json else _commercial_json(text)
                if prompt.startswith("You will analyse a spoken document") and isinstance(parsed, dict):
                    self.parsed_stage1 = copy.deepcopy(parsed)
                return parsed
            except Exception as exc:
                failure = exc
                self.attempt_errors.append({"sequence": len(self.calls) - 1,
                                            "attempt": attempt, "error": type(exc).__name__})
                if self.provider not in {"vllm", "replay"} and attempt + 1 < max_retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM call failed after {max_retries} attempts: {failure}") from failure

    def generate(self, prompt, temperature=.3, response_schema=None, max_retries=3, use_cache=False):
        return self._generate(prompt, temperature, response_schema, max_retries, False)

    def generate_text(self, prompt, temperature=.3, max_retries=3, use_cache=False):
        return self._generate(prompt, temperature, None, max_retries, True)


class GeminiClient(RecordedClient):
    provider = "gemini"

    def __init__(self, model, *, api_key=None, receipt_dir=None, timeout=900, opener=None):
        super().__init__(model, receipt_dir=receipt_dir)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key and opener is None:
            raise ValueError("Set GEMINI_API_KEY before using the Gemini provider")
        self.timeout = timeout
        self.opener = opener or request.urlopen

    @property
    def configuration(self):
        return {**super().configuration, "thinking": "MINIMAL", "temperature_policy": "explicit"}

    def _payload(self, prompt, temperature, response_schema=None):
        config = {"temperature": temperature, "thinkingConfig": {"thinkingLevel": "MINIMAL"}}
        if response_schema is not None:
            config.update(responseMimeType="application/json",
                          responseJsonSchema=response_schema.model_json_schema())
        return {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": config}

    def _send(self, payload):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        req = request.Request(url, data=json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":")).encode(), method="POST",
                              headers={"Content-Type": "application/json",
                                       "x-goog-api-key": self.api_key or ""})
        try:
            with self.opener(req, timeout=self.timeout) as response:
                status, wire = response.status, response.read()
        except error.HTTPError as exc:
            status, wire = exc.code, exc.read()
        try:
            raw = json.loads(wire)
        except (ValueError, UnicodeError):
            return {"text": "", "error": f"Unreadable HTTP response ({status})",
                    "usage": normalize_usage("gemini", {})}
        if not isinstance(raw, dict):
            return {"text": "", "error": f"Unexpected HTTP response ({status})",
                    "usage": normalize_usage("gemini", {})}
        candidate = (raw.get("candidates") or [{}])[0]
        text = "".join(p["text"] for p in (candidate.get("content") or {}).get("parts", [])
                       if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought"))
        return {"text": text, "raw_response": raw,
                "error": raw.get("error") or (f"HTTP {status}" if status != 200 else None),
                "finish_reason": candidate.get("finishReason"),
                "provider_response_id": raw.get("responseId"),
                "usage": normalize_usage("gemini", raw.get("usageMetadata") or {})}


class OpenAIClient(RecordedClient):
    provider = "openai"

    def __init__(self, model, *, api_key=None, base_url=None, receipt_dir=None,
                 timeout=900, sdk_client=None):
        super().__init__(model, receipt_dir=receipt_dir)
        self.base_url = base_url
        if sdk_client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError("Install cgs-segmentation[api] for this provider") from exc
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("Set OPENAI_API_KEY before using the OpenAI provider")
            sdk_client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)
        self.client = sdk_client

    @property
    def configuration(self):
        return {**super().configuration, "base_url": self.base_url,
                "temperature_policy": "omitted" if self.model.startswith("gpt-5.6-") or
                self.model in {"gpt-5-mini", "gpt-5-nano"} else "explicit",
                "reasoning_effort": "none" if self.model.startswith("gpt-5.6-") else None}

    def _payload(self, prompt, temperature, response_schema=None):
        messages = [{"role": "user", "content": prompt}]
        if response_schema is not None:
            messages.insert(0, {"role": "system", "content": "Respond with valid JSON matching this schema:\n"
                             + json.dumps(response_schema.model_json_schema(), indent=2)})
        payload = {"model": self.model, "messages": messages}
        if self.model.startswith("gpt-5.6-"):
            payload["reasoning_effort"] = "none"
        elif self.model not in {"gpt-5-mini", "gpt-5-nano"}:
            payload["temperature"] = temperature
        return payload

    def _send(self, payload):
        try:
            response = self.client.chat.completions.create(**payload)
            raw = response if isinstance(response, dict) else response.model_dump(mode="json")
        except Exception as exc:
            if not hasattr(exc, "status_code"):
                raise
            raw = {"error": getattr(exc, "body", None) or f"HTTP {exc.status_code}"}
        choice = (raw.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content
                              if isinstance(p, dict) and p.get("type") == "text"
                              and isinstance(p.get("text"), str))
        if not isinstance(content, str):
            content = ""
        return {"text": content,
                "raw_response": raw, "error": raw.get("error"), "finish_reason": choice.get("finish_reason"),
                "provider_response_id": raw.get("id"), "usage": normalize_usage("openai", raw.get("usage") or {})}


class VLLMClient(OpenAIClient):
    provider = "vllm"
    oss_json = True

    def __init__(self, model, *, base_url="http://127.0.0.1:8000/v1", receipt_dir=None,
                 max_tokens=16384, timeout=900, sdk_client=None):
        self.max_tokens = max_tokens
        super().__init__(model, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
                         base_url=base_url, receipt_dir=receipt_dir,
                         timeout=timeout, sdk_client=sdk_client)

    @property
    def configuration(self):
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url,
                "max_tokens": self.max_tokens, "thinking": False,
                "top_p": .8, "top_k": 20, "temperature_policy": "explicit"}

    def _payload(self, prompt, temperature, response_schema=None):
        if response_schema is not None:
            prompt += "\n\nRespond with valid JSON matching this schema:\n" + json.dumps(
                response_schema.model_json_schema(), indent=2)
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": temperature, "max_tokens": self.max_tokens,
                   "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        if temperature and temperature > 0:
            payload["top_p"] = .8
            payload["extra_body"]["top_k"] = 20
        return payload


class ReplayClient(RecordedClient):
    provider = "replay"

    def __init__(self, records, *, model="replay", parser="commercial"):
        super().__init__(model)
        self.records = copy.deepcopy(records)
        self.oss_json = parser == "oss"

    @property
    def configuration(self):
        return {**super().configuration, "parser": "oss" if self.oss_json else "commercial"}

    def _payload(self, prompt, temperature, response_schema=None):
        return {"prompt": prompt, "temperature": temperature}

    def _send(self, payload):
        position = len(self.calls)
        if position >= len(self.records):
            raise ReplayExhausted(f"No offline response for call {position}")
        item = self.records[position]
        if not isinstance(item, dict):
            return {"text": json.dumps(item), "usage": normalize_usage("openai", {})}
        if item.get("prompt_sha256") and hashlib.sha256(payload["prompt"].encode()).hexdigest() != item["prompt_sha256"]:
            raise ReplayExhausted(f"Offline request differs at call {position}")
        if "text" in item or "error" in item:
            return {**copy.deepcopy(item), "usage": item.get("usage") or normalize_usage("openai", {})}
        return {"text": json.dumps(item), "usage": normalize_usage("openai", {})}


def configuration_for(provider, model, *, base_url=None, max_tokens=16384):
    """Describe requests without importing an SDK or requiring credentials."""
    classes = {"gemini": GeminiClient, "openai": OpenAIClient, "vllm": VLLMClient}
    cls = classes[provider]
    descriptor = object.__new__(cls)
    descriptor.model = model
    descriptor.base_url = base_url or ("http://127.0.0.1:8000/v1" if provider == "vllm" else None)
    descriptor.max_tokens = max_tokens
    return descriptor.configuration
