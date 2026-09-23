"""Exact paper metrics applied to retained document outcomes."""
from __future__ import annotations

from cgs.metrics import evaluate_document


def evaluate_records(records, documents=None):
    """Rescore all rows without selecting or excluding failed predictions.

    Optional documents must have unique identifiers. Their supplied sentence
    grids and references are checked against any references stored in each row.
    """
    indexed = None
    if documents is not None:
        indexed = {}
        for document in documents:
            key = (document.metadata.get("dataset", "custom"), document.id)
            if document.n_sentences == 0:
                raise ValueError(f"{key}: sentence grid must contain at least one sentence")
            if key in indexed:
                raise ValueError(f"Duplicate document identity: {key}")
            indexed[key] = document
    evaluated = []
    identities = set()
    for source in records:
        row = dict(source)
        key = (row.get("dataset", "custom"), row.get("doc_id", row.get("id")))
        identity = (row.get("method", row.get("arm", "unknown")), row.get("model"), *key)
        if identity in identities:
            raise ValueError(f"Duplicate outcome: {identity}; choose a run explicitly")
        identities.add(identity)
        if indexed is not None:
            if key not in indexed:
                raise ValueError(f"Prediction has no matching document: {key}")
            document = indexed[key]
            if document.metadata.get("reference_missing"):
                raise ValueError(f"No reference boundaries supplied for {key}")
            if "gt_boundaries" in row and row["gt_boundaries"] != document.gt_boundaries:
                raise ValueError(f"Reference grid differs for {key}")
            if "n_sentences" in row and row["n_sentences"] != document.n_sentences:
                raise ValueError(f"Sentence grid differs for {key}")
            row.update(gt_boundaries=document.gt_boundaries, n_sentences=document.n_sentences)
        for required in ("gt_boundaries", "n_sentences", "predicted_boundaries"):
            if required not in row:
                raise ValueError(f"{key}: missing {required}")
        if row["n_sentences"] < 1:
            raise ValueError(f"{key}: sentence grid must contain at least one sentence")
        row.update(evaluate_document(row["gt_boundaries"], row["predicted_boundaries"], row["n_sentences"]))
        evaluated.append(row)
    return evaluated
