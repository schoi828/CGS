"""Explicit-path corpus loaders and portable JSON/JSONL input."""
from __future__ import annotations

import json
from pathlib import Path

from cgs.models import Document

DATASETS = ("ytseg", "icsi", "meetingbank", "sim", "ami", "qmsum")
ASR_DATASETS = ("ytseg_asr", "ami_asr", "icsi_asr")


def load_records(path):
    """Read a JSON array/object, {'documents': ...}, or newline-delimited JSON."""
    path = Path(path)
    text = path.read_text()
    if not text.strip():
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for field in ("documents", "records", "per_doc", "results", "docs"):
            if isinstance(payload.get(field), list):
                return payload[field]
        return [payload]
    raise ValueError(f"Expected JSON records in {path}")


def load_documents(path):
    """Load indexed sentences without tokenizing or filtering the supplied grid."""
    documents = []
    for record in load_records(path):
        item = dict(record)
        if "id" not in item:
            item["id"] = item.pop("doc_id")
        if not isinstance(item.get("sentences"), list) or not all(
            isinstance(sentence, str) for sentence in item["sentences"]
        ):
            raise ValueError("Each document must provide a list of sentence strings")
        if not item["sentences"]:
            raise ValueError(f"{item['id']}: sentence grid must contain at least one sentence")
        item["metadata"] = dict(item.get("metadata") or {})
        if "dataset" in item:
            item["metadata"]["dataset"] = item["dataset"]
        if "gt_boundaries" not in item:
            item["metadata"]["reference_missing"] = True
        documents.append(Document.model_validate(item))
    return documents


def load_dataset(name, *, data_root="data", split="test"):
    name = name.lower()
    if name in ("ytseg", "ytseg_asr"):
        from .ytseg import load_ytseg
        documents = load_ytseg(split, data_root=data_root, asr=name.endswith("_asr"))
    elif name in ("icsi", "meetingbank", "sim"):
        from .tcr import load_tcr
        documents = load_tcr(name, data_root=data_root)
    elif name == "ami":
        from .ami import load_ami
        documents = load_ami(split, data_root=data_root)
    elif name in ("qmsum", "qmsum_parliament"):
        from .qmsum import load_qmsum_parliament
        documents = load_qmsum_parliament(split, data_root=data_root)
        name = "qmsum"
    elif name in ("ami_asr", "icsi_asr"):
        from cgs.asr import load_asr_dataset
        documents = load_asr_dataset(
            Path(data_root) / "processed" / "asr_robustness" / f"{name}.json",
            expected_name=name,
        )
    else:
        raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS + ASR_DATASETS}")
    for document in documents:
        document.metadata["dataset"] = name
    return documents


def get_eval_ids(name, *, data_root="data"):
    """The evaluation roster comes only from the loader used for inference."""
    documents = load_dataset(name, data_root=data_root, split="test")
    identities = frozenset(document.id for document in documents)
    if len(identities) != len(documents):
        raise ValueError(f"Duplicate evaluation identifiers in {name}")
    return identities
