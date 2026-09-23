"""Equal-corpus performance and paired-usage summaries."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from statistics import mean

from cgs.evaluation import evaluate_records

METRICS = ("pk", "wd", "f1", "precision", "recall", "b")


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and isfinite(value)


def _complete_mean(values):
    return mean(values) if values and all(value is not None for value in values) else None


def aggregate_records(records, expected_datasets=None, prices=None):
    """Average documents within corpora, then corpora and backbones equally.

    Token means use rows with both input and output usage available. Coverage
    is reported for each corpus. Cost is null for incomplete usage, and is
    computed only when explicit input/output prices per million are supplied.
    Prices are caller-provided common-rate equivalents, not invoice totals.
    """
    records = evaluate_records(records)
    if not records:
        raise ValueError("No outcomes to aggregate")
    prices = prices or {}
    for model, price in prices.items():
        for name in ("input_per_million", "output_per_million"):
            if not _number(price.get(name)) or price[name] < 0:
                raise ValueError(f"{model}: {name} must be a finite nonnegative number")
        if not price.get("basis"):
            raise ValueError(f"{model}: label the price basis (for example standard_list)")
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        key = (row.get("method", row.get("arm", "unknown")), row.get("model"),
               row.get("usage_scope", "pipeline"))
        groups[key][row.get("dataset", "custom")].append(row)
    by_model = []
    for (method, model, usage_scope), corpora in sorted(groups.items(), key=lambda pair: str(pair[0])):
        if expected_datasets is not None and set(corpora) != set(expected_datasets):
            raise ValueError(f"{method}/{model}: corpus scope differs from expected_datasets")
        per_corpus = {}
        for corpus, rows in sorted(corpora.items()):
            known = [row for row in rows if row.get("usage_complete", True)
                     and _number(row.get("input_tokens")) and _number(row.get("output_tokens"))]
            summary = {
                "n_documents": len(rows),
                "execution_failures": sum(bool(row.get("execution_failure")) for row in rows),
                **{metric: mean(row[metric] for row in rows) for metric in METRICS},
                "usage_n_documents": len(known),
                "usage_complete": len(known) == len(rows),
                "input_tokens": mean(row["input_tokens"] for row in known) if known else None,
                "output_tokens": mean(row["output_tokens"] for row in known) if known else None,
                "api_cost_per_document": None,
            }
            summary["total_tokens"] = (
                summary["input_tokens"] + summary["output_tokens"] if known else None
            )
            if model in prices and summary["usage_complete"]:
                price = prices[model]
                summary["api_cost_per_document"] = (
                    summary["input_tokens"] * price["input_per_million"]
                    + summary["output_tokens"] * price["output_per_million"]
                ) / 1_000_000
            per_corpus[corpus] = summary
        columns = (*METRICS, "input_tokens", "output_tokens", "total_tokens", "api_cost_per_document")
        macro = {name: _complete_mean([cell[name] for cell in per_corpus.values()]) for name in columns}
        by_model.append({
            "method": method, "model": model, "usage_scope": usage_scope,
            "datasets": sorted(corpora), "per_corpus": per_corpus, "macro": macro,
            "n_documents": sum(cell["n_documents"] for cell in per_corpus.values()),
            "usage_complete": all(cell["usage_complete"] for cell in per_corpus.values()),
            "price_basis": prices.get(model),
        })
    methods = defaultdict(list)
    for cell in by_model:
        methods[(cell["method"], cell["usage_scope"])].append(cell)
    by_method = []
    for (method, usage_scope), cells in sorted(methods.items()):
        scopes = {tuple(cell["datasets"]) for cell in cells}
        if len(scopes) != 1:
            raise ValueError(f"{method}: cannot average backbones over different corpus sets")
        priced = [cell for cell in cells if cell["model"] in prices]
        macro = {
            name: _complete_mean([cell["macro"][name] for cell in cells])
            for name in (*METRICS, "input_tokens", "output_tokens", "total_tokens")
        }
        macro["api_cost_per_document"] = _complete_mean(
            [cell["macro"]["api_cost_per_document"] for cell in priced]
        )
        by_method.append({
            "method": method, "usage_scope": usage_scope,
            "models": [cell["model"] for cell in cells],
            "cost_models": [cell["model"] for cell in priced],
            "datasets": cells[0]["datasets"], "macro": macro,
            "usage_complete": all(cell["usage_complete"] for cell in cells),
        })
    return {
        "schema_version": 1,
        "weighting": "document mean within corpus; equal corpus mean; equal backbone mean",
        "usage_population": "same rows for input/output; complete-usage coverage reported per corpus",
        "cost_definition": "explicit input/output rate equivalent; no inferred cache adjustments",
        "by_model": by_model, "by_method": by_method, "prices": prices,
    }
