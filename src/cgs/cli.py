"""Command-line entry points for segmentation, experiments and offline analysis."""
from __future__ import annotations
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def _write(path, value, *, jsonl=False):
    text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in value) if jsonl else json.dumps(
        value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path is None:
        sys.stdout.write(text)
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _provider_options(parser):
    parser.add_argument("--provider", choices=["gemini", "openai", "vllm", "replay"])
    parser.add_argument("--model", help="Provider model ID or the local server's served model name.")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint; vLLM defaults to localhost:8000/v1.")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-output-tokens", type=int, default=16384, help="vLLM output cap (paper setting: 16384).")
    parser.add_argument("--responses", type=Path, help="Offline response JSON; a list for one document or a map from dataset/doc_id to lists.")
    parser.add_argument("--replay-parser", choices=["commercial", "oss"], default="commercial")
    parser.add_argument("--receipts", type=Path, help="Durable local call directory (includes prompts and responses).")
    parser.add_argument("--env-file", type=Path, help="Explicitly load API credentials from this local dotenv file.")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed results and confirmed call receipts.")


def parser():
    p = argparse.ArgumentParser(prog="cgs", description="Cue-Grounded Segmentation and reproducible evaluation.")
    from . import __version__
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("segment", help="Segment one numbered transcript supplied as JSON.")
    s.add_argument("--input", required=True, type=Path)
    s.add_argument("--output", type=Path)
    _provider_options(s)
    e = sub.add_parser("experiment", help="Run CGS on a dataset or a collection of transcripts.")
    data = e.add_mutually_exclusive_group(required=True)
    data.add_argument("--input", type=Path, help="Document JSON/JSONL; use this for prepared ASR documents too.")
    data.add_argument("--dataset", choices=["ytseg", "icsi", "meetingbank", "sim", "ami", "qmsum", "ytseg_asr", "ami_asr", "icsi_asr"])
    e.add_argument("--data-root", type=Path, default=Path("data"))
    e.add_argument("--split", default="test")
    e.add_argument("--output", type=Path, required=True, help="Per-document JSONL output.")
    e.add_argument("--concurrency", type=int, default=1)
    e.add_argument("--limit", type=int, help="Run only the first N documents (explicit subset).")
    e.add_argument("--max-pipeline-attempts", type=int, default=1, help="Bounded execution-failure recovery; no score-based retries.")
    e.add_argument("--retry-failed", action="store_true", help="With --resume, retry retained execution failures within the attempt limit.")
    _provider_options(e)
    v = sub.add_parser("evaluate", help="Recompute Pk, WindowDiff and boundary F1 without inference.")
    v.add_argument("--results", required=True, type=Path)
    v.add_argument("--documents", type=Path, help="Optional reference documents, validated against result identities.")
    v.add_argument("--output", type=Path)
    a = sub.add_parser("aggregate", help="Aggregate document records with equal corpus/backbone weighting.")
    a.add_argument("--results", required=True, nargs="+", type=Path)
    a.add_argument("--expected-datasets", nargs="+")
    a.add_argument("--prices", type=Path, help="Explicit per-model input/output USD-per-million rates and basis.")
    a.add_argument("--output", type=Path)
    return p


def _documents(args):
    from .datasets import load_dataset, load_documents
    docs = load_documents(args.input) if args.input else load_dataset(
        args.dataset, data_root=args.data_root, split=args.split)
    if getattr(args, "limit", None) is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        docs = docs[:args.limit]
    if not docs:
        raise ValueError("No input documents")
    return docs


def _factory(args, docs):
    from .providers import GeminiClient, OpenAIClient, VLLMClient, ReplayClient
    if args.env_file:
        try:
            from dotenv import load_dotenv
        except ImportError as exc:
            raise ValueError("Install cgs-segmentation[api] to use --env-file") from exc
        if not args.env_file.is_file():
            raise ValueError("--env-file does not exist")
        load_dotenv(args.env_file, override=False)
    provider = args.provider or ("replay" if args.responses else None)
    if provider is None:
        raise ValueError("Choose --provider and --model, or supply --responses for an offline replay")
    if provider == "replay":
        if not args.responses:
            raise ValueError("--provider replay requires --responses")
        data = json.loads(args.responses.read_text())
        if isinstance(data, list) and len(docs) != 1:
            raise ValueError("A flat response list can replay only one document; use a dataset/doc_id map")
        def make_replay(dataset, doc_id):
            rows = data if isinstance(data, list) else data.get(f"{dataset}/{doc_id}", data.get(doc_id))
            if rows is None or not isinstance(rows, list):
                raise ValueError(f"No offline responses for {dataset}/{doc_id}")
            return ReplayClient(rows, model=args.model or "replay", parser=args.replay_parser)
        return make_replay, {"provider": "replay", "model": args.model or "replay",
                             "parser": args.replay_parser, "responses_sha256": _hash(data)}, args.model or "replay"
    if not args.model:
        raise ValueError("--model is required for inference")
    if args.responses:
        raise ValueError("--responses is only used with the replay provider")
    if args.receipts:
        root = args.receipts
    elif args.output:
        root = args.output.parent / (args.output.stem + "_calls")
    else:
        root = Path("runs") / ("segment-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    if provider == "gemini":
        def construct(directory):
            return GeminiClient(args.model, receipt_dir=directory)
    elif provider == "openai":
        def construct(directory):
            return OpenAIClient(args.model, base_url=args.base_url, receipt_dir=directory)
    else:
        def construct(directory):
            return VLLMClient(args.model, base_url=args.base_url or "http://127.0.0.1:8000/v1",
                              max_tokens=args.max_output_tokens, receipt_dir=directory)
    from .providers import configuration_for
    config = configuration_for(provider, args.model, base_url=args.base_url,
                               max_tokens=args.max_output_tokens)
    def make_client(dataset, doc_id):
        return construct(root / _hash({"dataset": dataset, "doc_id": doc_id})[:24])
    return make_client, config, args.model


def _segment(args):
    from .datasets import load_documents
    from .experiment import method_source_hashes
    from .pipeline import segment
    docs = load_documents(args.input)
    if len(docs) != 1:
        raise ValueError("segment expects one document; use experiment for multiple documents")
    doc = docs[0]
    if args.output and args.output.exists() and not args.resume:
        raise ValueError("Output already exists; use --resume or a new output path")
    if args.resume and args.output is None and args.receipts is None:
        raise ValueError("--resume needs --output or --receipts to identify the previous run")
    factory, config, model = _factory(args, docs)
    temperature = args.temperature if args.temperature is not None else .3
    signature = _hash({"document": doc.model_dump(), "configuration": config, "temperature": temperature,
                       "method_sources": method_source_hashes("cgs")})
    if args.output and args.output.exists():
        previous = json.loads(args.output.read_text())
        if previous.get("run_sha256") != signature:
            raise ValueError("Existing output belongs to a different input/configuration")
        print(f"Reused completed segmentation: {args.output}", file=sys.stderr)
        return
    client = factory(doc.metadata.get("dataset", "custom"), doc.id)
    result = segment(doc, client, temperature=temperature)
    row = {**result.model_dump(), "model": model, "method": "cgs",
           "configuration": config, "run_sha256": signature,
           "stage1_record": client.parsed_stage1, "calls": client.calls}
    _write(args.output, row)


def _experiment(args):
    from .datasets import load_records
    from .experiment import run_experiment
    if args.concurrency < 1 or args.concurrency > 64:
        raise ValueError("--concurrency must be between 1 and 64")
    if args.max_pipeline_attempts < 1:
        raise ValueError("--max-pipeline-attempts must be positive")
    if args.retry_failed and not args.resume:
        raise ValueError("--retry-failed requires --resume")
    if args.output.exists() and not args.resume:
        raise ValueError("Output already exists; use --resume or a new output path")
    docs = _documents(args)
    previous = load_records(args.output) if args.output.exists() else []
    journal = args.output.parent / (args.output.stem + "_checkpoints")
    if journal.exists() and not args.resume and any(journal.glob("*.json")):
        raise ValueError("Partial checkpoints exist; use --resume or a new output path")
    if args.resume and journal.exists():
        merged = {(row["dataset"], row["doc_id"]): row for row in previous}
        for checkpoint_file in sorted(journal.glob("*.json")):
            row = json.loads(checkpoint_file.read_text())
            merged[(row["dataset"], row["doc_id"])] = row
        previous = list(merged.values())
    factory, config, model = _factory(args, docs)
    checkpoints = {(row["dataset"], row["doc_id"]): row for row in previous}
    def checkpoint(row):
        checkpoints[(row["dataset"], row["doc_id"])] = row
        _write(journal / (_hash({"dataset": row["dataset"], "doc_id": row["doc_id"]})[:24] + ".json"), row)
    rows = run_experiment(docs, client_factory=factory,
                          dataset=args.dataset, model=model, temperature=args.temperature,
                          previous_records=previous,
                          retry_failed=args.retry_failed, max_pipeline_attempts=args.max_pipeline_attempts,
                          concurrency=args.concurrency, configuration=config, on_record=checkpoint)
    _write(args.output, rows, jsonl=True)
    print(f"Wrote {len(rows)} document records to {args.output}", file=sys.stderr)


@contextmanager
def _run_ownership(args):
    from .locking import exclusive_file_lock

    paths = set()
    output = getattr(args, "output", None)
    if output:
        # Protect the written name and its target; atomic replacement can replace
        # a symlink itself. Sidecar paths must follow the writer's original name.
        resolved_output = output.resolve()
        paths.add(output.with_name(output.name + ".lock").resolve())
        paths.add(resolved_output.with_name(resolved_output.name + ".lock"))
        if args.command == "experiment":
            paths.add((output.parent / (output.stem + "_checkpoints") / ".run.lock").resolve())
    receipts = getattr(args, "receipts", None)
    provider = getattr(args, "provider", None)
    if receipts:
        paths.add(receipts.resolve() / ".run.lock")
    elif output and args.command in {"segment", "experiment"} and provider != "replay" and not getattr(args, "responses", None):
        paths.add((output.parent / (output.stem + "_calls") / ".run.lock").resolve())
    with ExitStack() as stack:
        for path in sorted(paths):
            stack.enter_context(exclusive_file_lock(path))
        yield


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    from .providers import UnresolvedCall, ReplayExhausted
    try:
        with _run_ownership(args):
            if args.command == "segment":
                _segment(args)
            elif args.command == "experiment":
                _experiment(args)
            elif args.command == "evaluate":
                from .datasets import load_records, load_documents
                from .evaluation import evaluate_records
                docs = load_documents(args.documents) if args.documents else None
                _write(args.output, evaluate_records(load_records(args.results), documents=docs), jsonl=True)
            else:
                from .datasets import load_records
                from .aggregate import aggregate_records
                rows = [r for path in args.results for r in load_records(path)]
                prices = json.loads(args.prices.read_text()) if args.prices else None
                _write(args.output, aggregate_records(rows, expected_datasets=args.expected_datasets, prices=prices))
            return 0
    except (UnresolvedCall, ReplayExhausted) as exc:
        print(f"cgs: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, ImportError) as exc:
        print(f"cgs: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
