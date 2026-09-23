# Cue-Grounded Segmentation (CGS)

Implementation of **Zero-Shot Cue-Grounded Topic Segmentation of Spoken Documents**.

CGS divides a spoken transcript into topical sections. It first extracts
quoted topic-opening phrases and their sentence indices. When those cues
are sufficient, their indices become topic boundaries. Otherwise, a second
call segments the transcript using the document structure inferred in the
first stage. Both stages use the same language model through separate calls.

This repository contains the CGS method, prompts, dataset loaders, ASR
preparation and evaluation tools.

## Install

Use Python 3.10 or newer in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[api]"
cgs --help
```

The base package requires NumPy and Pydantic. API clients are optional;
install `.[asr]` for audio transcription. Local model servers and weights
are installed separately.

## Try it offline

The included transcript and responses are synthetic examples. This command
needs no API key and makes no network requests:

```bash
cgs segment --input examples/transcript.json \
  --responses examples/responses.json --output runs/example.json
```

The output includes `"predicted_boundaries": [0, 3]`: the first section
starts at sentence 0 and the next at sentence 3. Indices start at zero.

## Segment a transcript

Save a document ID and a list of sentences in `your_transcript.json`:

```json
{
  "id": "example",
  "sentences": [
    "Let us discuss the garden plan.",
    "The first bed needs more soil.",
    "Now let us talk about the workshop."
  ]
}
```

Split the transcript into sentences before passing it to CGS. Ground-truth
boundaries are not needed for segmentation.

Set `GEMINI_API_KEY` for Gemini or `OPENAI_API_KEY` for OpenAI. A local
vLLM server may use `VLLM_API_KEY` if authentication is enabled. You can also
load these variables from a file with `--env-file`.

For Gemini:

```bash
cgs segment --input your_transcript.json \
  --provider gemini --model gemini-3.1-flash-lite \
  --output runs/prediction.json
```

The providers are `gemini`, `openai` and `vllm`. For a local model, use
`--provider vllm --base-url http://127.0.0.1:8000/v1 --model SERVED_MODEL_NAME`.
The server must already be running. The default requested temperature is
0.3; provider-specific settings are documented in
[inference settings](docs/EXPERIMENTS.md#inference-settings-and-outputs).

## Evaluate CGS

```bash
cgs experiment --input your_documents.jsonl \
  --provider gemini --model gemini-3.1-flash-lite \
  --concurrency 20 --output runs/cgs.jsonl
cgs evaluate --results runs/cgs.jsonl --output runs/rescored.jsonl
cgs aggregate --results runs/rescored.jsonl --output runs/summary.json
```

Use `--dataset` instead of `--input` to load a supported corpus. See
[data and evaluation instructions](docs/EXPERIMENTS.md) for input formats,
dataset preparation, metrics and ASR evaluation.

Results are saved per document. To continue an interrupted run, use the
same output path with `--resume`.

## Prompts and implementation

- [Stage 1 prompt](src/cgs/prompts/stage1.txt)
- [Stage 2 prompt](src/cgs/prompts/stage2.txt)
- [Stage 1 schema](src/cgs/prompts/stage1.schema.json)
- [Stage 2 schema](src/cgs/prompts/stage2.schema.json)
- [CGS pipeline](src/cgs/pipeline.py)

Stage 1 requests structural phases, boundary signals and duration estimates
only when semantic fallback is needed. The prompts and schemas describe the
requested outputs; the pipeline parses model responses into topic boundaries.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Tests use synthetic inputs and mocked providers. They require no paid API
calls, GPU models or benchmark downloads.

## License

Code is provided under the [MIT license](LICENSE). Dataset contents, model
weights and generated results are not included. Obtain datasets and models
from their original distributors under their respective terms; see
[dependency and data notices](THIRD_PARTY_NOTICES.md).
