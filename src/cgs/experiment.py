"""Portable experiments with finite failure recovery and durable row callbacks."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
import hashlib
from importlib.resources import files
import json

from cgs import pipeline
from cgs.metrics import evaluate_document

METHODS = ("cgs",)


def stable_hash(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()).hexdigest()



def method_source_hashes(method):
    """Portable hashes of the prediction/metric implementation and its prompts."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    paths = {"models.py", "metrics.py", "providers.py"}
    paths.update({"pipeline.py", "parsing.py", "recovery.py"})
    paths.update(f"prompts/{name}" for name in (
        "stage1.txt", "stage1_retry.txt", "stage2.txt", "emergency.txt",
    ))
    package = files("cgs")
    return {path: hashlib.sha256(package.joinpath(path).read_bytes()).hexdigest()
            for path in sorted(paths)}


def _validate_factory_declaration(model, configuration):
    if not isinstance(model, str) or not model or not isinstance(configuration, dict) or not configuration:
        raise ValueError("client_factory requires an explicit model and configuration")
    if configuration.get("model") != model or not configuration.get("provider"):
        raise ValueError("Factory configuration must declare the same model and its provider")


def _validate_factory_client(client, model, configuration):
    if getattr(client, "model", None) != model:
        raise ValueError("Factory client model differs from the declared model")
    actual = getattr(client, "configuration", None)
    if not isinstance(actual, dict) or not actual:
        raise ValueError("Factory clients must expose their provider configuration")
    declared = dict(configuration)
    if actual.get("provider") == "replay":
        # The CLI hashes its complete response map separately from each client.
        declared.pop("responses_sha256", None)
    if actual != declared:
        raise ValueError("Factory client configuration differs from the declared configuration")


def _index(records):
    indexed = {}
    for record in records or []:
        key = (record.get("dataset", "custom"), record.get("doc_id", record.get("id")))
        if key in indexed:
            raise ValueError(f"Duplicate saved document outcome: {key}")
        indexed[key] = record
    return indexed


def _tokens(calls, *, tracked=True):
    normalized = []
    for call in calls:
        usage = call.get("usage") or {}
        item = dict(call)
        item["input_tokens"] = call.get("input_tokens", call.get("prompt_tokens", usage.get("input_tokens")))
        item["output_tokens"] = call.get("output_tokens", call.get("completion_tokens", usage.get("output_tokens")))
        item["usage_complete"] = (
            call.get("usage_complete", usage.get("usage_complete", True))
            and item["input_tokens"] is not None and item["output_tokens"] is not None
        )
        normalized.append(item)
    complete = tracked and all(call["usage_complete"] for call in normalized)
    known_input = sum(call["input_tokens"] or 0 for call in normalized)
    known_output = sum(call["output_tokens"] or 0 for call in normalized)
    return {
        "calls": normalized, "n_calls": len(normalized),
        "input_tokens": known_input if complete else None,
        "output_tokens": known_output if complete else None,
        "known_input_tokens": known_input, "known_output_tokens": known_output,
        "usage_complete": complete,
        "unknown_usage_calls": sum(not call["usage_complete"] for call in normalized),
    }


def run_experiment(
    documents, *, method="cgs", client=None, client_factory=None, dataset=None, model=None,
    temperature=None, previous_records=None, retry_failed=False,
    max_pipeline_attempts=1, concurrency=1, configuration=None, on_record=None,
):
    """Evaluate a fixed roster; resume only matching inputs and configurations.

    client_factory(dataset, doc_id) provides independent per-document clients.
    Factory inference requires explicit model and configuration declarations;
    each created client's model and configuration must match before any calls.
    New model work is limited to concurrency in-flight documents. A fatal
    BaseException stops dispatch, drains/checkpoints already-running documents,
    and is then propagated. Generic recovery and terminal execution failures
    permit bounded pipeline retries; segmentation scores never control retries.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    if not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if not isinstance(max_pipeline_attempts, int) or max_pipeline_attempts < 1:
        raise ValueError("max_pipeline_attempts must be a positive integer")
    if client is not None and client_factory is not None:
        raise ValueError("Choose client or client_factory")
    if concurrency > 1 and client is not None:
        raise ValueError("Concurrent inference requires separate clients from client_factory")
    declared_model = model
    selected_temperature = 0.3 if temperature is None else temperature
    model = model or getattr(client, "model", None) or (configuration or {}).get("model")
    policy = dict(configuration if configuration is not None else getattr(client, "configuration", {}))
    base_config = {
        "schema_version": 1, "method": method, "model": model,
        "temperature": selected_temperature, "provider_configuration": policy,
        "method_source_sha256": method_source_hashes(method),
    }
    previous = _index(previous_records)
    tasks = []
    seen = set()
    for document in documents:
        corpus = dataset or document.metadata.get("dataset", "custom")
        key = (corpus, document.id)
        if key in seen:
            raise ValueError(f"Duplicate input identity: {key}")
        seen.add(key)
        if document.n_sentences == 0:
            raise ValueError(f"Empty sentence grid for experiment document {key}")
        if document.metadata.get("reference_missing"):
            raise ValueError(f"Missing reference boundaries for experiment document {key}; use segment for unlabeled input")
        identity = {
            "document_sha256": stable_hash(document.sentences),
            "input_sha256": stable_hash({"sentences": document.sentences, "duration_seconds": document.duration_seconds}),
            "reference_sha256": stable_hash(document.gt_boundaries),
        }
        config = dict(base_config)
        if client_factory is not None:
            _validate_factory_declaration(declared_model, configuration)
        config_hash = stable_hash(config)
        old = previous.get(key)
        if old is not None:
            for field, digest in {**identity, "config_sha256": config_hash}.items():
                if old.get(field) != digest:
                    raise ValueError(f"{key}: resume {field} differs")
        tasks.append((key, document, identity, config, config_hash, old))
    if set(previous) - seen:
        raise ValueError("Previous results contain documents outside the requested roster")
    output = {}

    def process(task):
        key, document, identity, config, config_hash, old = task
        if old is not None and (not retry_failed or not old.get("execution_failure")):
            return deepcopy(old)
        llm = client_factory(*key) if client_factory is not None else client
        if llm is None:
            raise ValueError(f"CGS requires an LLM client for {key}")
        if client_factory is not None:
            _validate_factory_client(llm, model, policy)
        call_start = len(getattr(llm, "calls", []))
        attempts = deepcopy(old.get("attempts", [])) if old else []
        if old and llm is not None and old.get("calls"):
            if hasattr(llm, "seed_calls"):
                llm.seed_calls(deepcopy(old["calls"]))
            elif hasattr(llm, "calls") and not llm.calls:
                llm.calls.extend(deepcopy(old["calls"]))
            else:
                raise ValueError("Retrying stored failures requires a fresh client supporting seed_calls")
        inferred = document.model_copy(
            deep=True, update={"gt_boundaries": [], "gt_titles": [], "metadata": {}}
        )
        attempt_limit = max_pipeline_attempts
        result = None
        for _ in range(attempt_limit):
            attempt_number = len(attempts)
            if llm is not None:
                llm.parsed_stage1 = None
            schema_start = len(getattr(llm, "schema_errors", []))
            first_call = len(getattr(llm, "calls", []))
            exception_text = None
            result = None
            try:
                result = pipeline.segment(inferred, llm, temperature=selected_temperature)
            except ImportError:
                raise
            except Exception as exception:
                exception_text = f"{type(exception).__name__}: {exception}"
            bounds = result.get_boundary_indices() if result is not None else [0]
            metadata = deepcopy(result.metadata) if result is not None else {}
            generic = bool(result is not None and result.fallback_used)
            generation_error = metadata.get("generation_error")
            window_errors = list(metadata.get("window_errors") or [])
            terminal = bool(exception_text or generic or window_errors or generation_error)
            attempt = {
                "pipeline_attempt": attempt_number,
                "predicted_boundaries": list(bounds),
                **evaluate_document(document.gt_boundaries, bounds, document.n_sentences),
                "execution_failure": terminal, "error": exception_text or generation_error,
                "generic_fallback": generic, "window_errors": window_errors,
                "schema_errors": deepcopy(getattr(llm, "schema_errors", [])[schema_start:]),
                "stage1_record": deepcopy(getattr(llm, "parsed_stage1", None)),
                "metadata": metadata,
                "blueprint": result.blueprint.model_dump(mode="json") if result is not None and result.blueprint is not None else None,
                "boundary_anchors": list(getattr(result.blueprint, "_boundary_anchors", [])) if result is not None and result.blueprint is not None else [],
                "first_call": first_call - call_start,
                "n_calls": len(getattr(llm, "calls", [])) - first_call,
            }
            attempts.append(attempt)
            if not terminal:
                break
        final = attempts[-1]
        blueprint = result.blueprint if result is not None else None
        calls = deepcopy(getattr(llm, "calls", [])[call_start:])
        if llm is None and old:
            calls = deepcopy(old.get("calls", []))
        usage = _tokens(calls, tracked=llm is None or hasattr(llm, "calls"))
        row = {
            "schema_version": 1, "dataset": key[0], "doc_id": key[1], "method": method,
            "model": model, "n_sentences": document.n_sentences,
            "gt_boundaries": list(document.gt_boundaries),
            "predicted_boundaries": final["predicted_boundaries"],
            **{name: final[name] for name in ("pk", "wd", "f1", "precision", "recall", "b")},
            "metadata": final["metadata"], "error": final["error"],
            "execution_failure": final["execution_failure"],
            "fallback_used": final["generic_fallback"], "generic_fallback": final["generic_fallback"],
            "routed": final["metadata"].get("mode") == "cues_only_stage2",
            "stage1_record": final["stage1_record"],
            "blueprint": blueprint.model_dump(mode="json") if blueprint is not None else None,
            "boundary_anchors": list(getattr(blueprint, "_boundary_anchors", [])) if blueprint is not None else [],
            "attempts": attempts, "recovery_attempts": len(attempts) - 1,
            "schema_errors": [message for attempt in attempts for message in attempt["schema_errors"]],
            "window_errors": [message for attempt in attempts for message in attempt["window_errors"]],
            "configuration": config, "config_sha256": config_hash, **identity, **usage,
            "usage_scope": "pipeline",
        }
        return row

    def publish(task, row):
        output[task[0]] = row
        if on_record is not None:
            on_record(row)

    if concurrency == 1:
        for task in tasks:
            publish(task, process(task))
    else:
        pending = iter(tasks)
        fatal = None
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            active = {}
            for _ in range(concurrency):
                task = next(pending, None)
                if task is not None:
                    active[pool.submit(process, task)] = task
            while active:
                ready, _ = wait(active, return_when=FIRST_COMPLETED)
                # Process the whole completed set before submitting replacements.
                # This ensures a simultaneous fatal response stops new dispatch.
                for future in ready:
                    task = active.pop(future)
                    try:
                        publish(task, future.result())
                    except BaseException as exception:
                        if fatal is None:
                            fatal = exception
                if fatal is None:
                    while len(active) < concurrency:
                        task = next(pending, None)
                        if task is None:
                            break
                        active[pool.submit(process, task)] = task
            if fatal is not None:
                raise fatal
    return [output[task[0]] for task in tasks]
