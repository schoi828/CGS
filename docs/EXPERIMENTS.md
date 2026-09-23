# Data and evaluation

CGS accepts prepared sentence sequences and provides loaders for six spoken
transcript corpora. Download datasets under their own terms or supply your
own JSON/JSONL records. No benchmark data or results are distributed here.

## Input and dataset preparation

Portable JSON or JSONL records use:

~~~json
{"dataset":"example","doc_id":"demo","sentences":["First topic.","Next topic."],"gt_boundaries":[0,1],"duration_seconds":null}
~~~

A JSON array or an object containing a "documents" array is also accepted.
Each document must contain at least one sentence. Sentence strings are not
split, merged, or filtered. An empty ground-truth
boundary list is meaningful and is retained. Omitting ground truth is suitable
for segmentation, but the experiment command requires ground-truth boundaries.
Each record must have an `id` or `doc_id`.

Named loaders use this layout below --data-root (default: data):

~~~text
data/
  raw/
    ytseg/test.json
    ami/<meeting>.json
    tcr/data/ICSI.json
    tcr/data/MeetingBank_rnd30.json
    tcr/data/SIM_syn100.json
    tcr/data/QMSum_Parliament.json
  processed/asr_robustness/
    ami_asr.json
    icsi_asr.json
~~~

- YTSeg: [retkowski/ytseg](https://huggingface.co/datasets/retkowski/ytseg),
  text configuration. Save the requested split as a JSON array of the
  upstream records. Reference inputs use text_ref/target_binary_ref; the
  released Whisper-Large condition uses text_wl/target_binary_wl.
- ICSI, MeetingBank, SIM and QMSum Parliament:
  [Microsoft Topic Conversation](https://github.com/microsoft/topic_conversation).
  Keep its data directory and original filenames. The loaders apply corpus-specific
  filtering and retain speaker prefixes. QMSum uses parliamentary meetings;
  its Ending_no_topic content remains a tail without a new topic boundary.
- AMI: obtain the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) and
  topic JSON conversion using
  [ami-and-icsi-corpora](https://github.com/guokan-shang/ami-and-icsi-corpora).
  The loader excludes opening/closing topics and uses the first five
  alphabetically ordered meetings as development documents.

With the dataset versions used in the evaluation, the test loaders contain
1,448 YTSeg, 75 ICSI, 28 MeetingBank, 100 SIM, 129 AMI and 20 QMSum documents.
Check the source version and document counts when preparing your data.

## Inference settings and outputs

The default requested temperature is 0.3. The Terra profile omits temperature
and sets reasoning effort to `none`. Local inference disables thinking and
uses a 16,384-token output cap, with top-p 0.8 and top-k 20 at positive
temperatures. Set `--max-output-tokens` to change the local output cap.

The JSON schemas describe the requested outputs. They are not passed to
providers to constrain generation. The parser accepts supported wrappers,
numeric conversions and defaults; see [parsing.py](../src/cgs/parsing.py).
Stage 1 retries with schema feedback if its record cannot be parsed. If it
still fails, the pipeline uses emergency windowed segmentation. Empty or
failed Stage-2 output produces a single full-document segment.

`predicted_boundaries` lists zero-based sentence indices starting new topics.
For `cgs experiment`, `routed` reports whether semantic Stage 2 was used.
For `cgs segment`, `metadata.mode` is `cues_only` for the direct route and
`cues_only_stage2` for semantic Stage 2. The separate `fallback_used` field
reports emergency recovery after Stage-1 failure, not semantic Stage 2.

## Run and resume

```bash
cgs experiment --dataset ytseg --data-root data \
  --provider gemini --model gemini-3.1-flash-lite \
  --concurrency 20 --output runs/ytseg.jsonl
```

Use `--input your_documents.jsonl` instead of `--dataset` for custom or
prepared ASR documents. `cgs segment` accepts a single document without
ground-truth annotations. `cgs experiment` runs CGS on a document collection
and evaluates predictions against the supplied ground truth.

Each document is checkpointed when it finishes. `--resume` reuses completed
matching outcomes and saved call receipts. Input, prompt and configuration
hashes must agree before any previous result is reused. Requests with
unresolved dispatch intents are blocked from automatic repetition.

The default pipeline attempt limit is one. `--max-pipeline-attempts` controls
bounded recovery from execution failures; `--resume --retry-failed` explicitly
retries retained failures. Every call stays in the usage record. The runner
retries execution failures only; segmentation scores do not trigger retries.
Failed documents remain in evaluation, and missing usage is recorded as unknown.
Ground-truth boundaries, titles and unrelated metadata are removed before
prediction. Evaluation runs after inference.

For Python callers:

```python
from cgs.datasets import load_documents
from cgs.experiment import run_experiment
from cgs.providers import GeminiClient, configuration_for

model = "gemini-3.1-flash-lite"
documents = load_documents("your_documents.jsonl")
rows = run_experiment(
    documents,
    model=model,
    configuration=configuration_for("gemini", model),
    client_factory=lambda corpus, doc_id: GeminiClient(model),
    concurrency=20,
)
```

Factory-based calls require explicit model and provider settings. The runner
checks each new client's settings before inference and rejects a resume whose
recorded configuration differs. `configuration_for` obtains these settings
without creating a client or sending a request.


Use the CLI for durable on-disk receipts and checkpoints, or supply a
`receipt_dir` per client and an `on_record` callback in your own runner.

## Output ownership and failures

CLI runs exclusively own their output and receipt paths. A second active run
using the same paths is rejected before inference. The `.lock` files may remain
after a run ends; operating-system ownership is released automatically.

Malformed Stage-2 output and output-limit truncation are recorded as generation
failures independently of logging settings. A fallback boundary prediction is
retained for evaluation. Explicitly enabled pipeline retries can revisit these
failures. A valid empty boundary array denotes a single full-document segment.

## Metrics and balanced summaries

Pk and WindowDiff use half the document's mean ground-truth segment length,
floored and bounded below by one. Boundary F1 uses a two-sentence tolerance
and one-to-one greedy matching. Metrics are rounded per document. Position zero denotes the document start.

~~~python
from cgs.evaluation import evaluate_records
from cgs.aggregate import aggregate_records

rescored = evaluate_records(rows)
summary = aggregate_records(
    rescored,
    expected_datasets=["ytseg", "icsi", "meetingbank", "sim", "ami", "qmsum"],
    prices={
        "your-commercial-model": {
            "input_per_million": 1.0,
            "output_per_million": 5.0,
            "basis": "example_common_list_rates",
        }
    },
)
~~~

Prices above are illustrative, not current provider prices. No model price
is hardcoded. Summaries average documents within each corpus, corpora equally,
then backbones equally. Input and output token means use the same paired
complete-usage rows, with coverage shown. Missing usage is not assigned zero.
Costs require complete usage and explicitly supplied rate definitions; the
mean cost lists exactly which priced backbones it includes. These are
input/output price equivalents, not reconstructed invoice charges.

Repeated outcomes with the same method/model/corpus/document identity are
rejected. Select a run explicitly. A backbone mean is rejected when its corpus
scope differs from the other backbones in the same method.

## ASR preparation

The ASR experiment uses the ordinary CGS execution path on different
sentence grids. Select ytseg_asr for the released Whisper-Large YTSeg inputs,
or ami_asr/icsi_asr after preparing their processed JSON.

For AMI and ICSI, the preparation API is:

~~~python
import json
from pathlib import Path
from cgs.asr import transcribe_audio, build_asr_dataset

# Run once per meeting audio. Reuse a faster_whisper.WhisperModel instance
# via model= when transcribing many files.
transcript = transcribe_audio(
    "meeting.wav",
    model_path="/path/to/pinned/faster-whisper-large-v3",
    device="cuda",
    device_index=0,
)
Path("data/raw/audio/asr/ami/meeting.asr.json").write_text(json.dumps(transcript))

condition = build_asr_dataset("ami", data_root="data")
Path("data/processed/asr_robustness/ami_asr.json").write_text(json.dumps(condition))
~~~

Use actual canonical meeting filenames and create the output directories first.
ICSI audio/transcript identifiers omit the w_topics_ prefix. The evaluated
faster-whisper version is 1.2.1, with the
Systran/faster-whisper-large-v3 revision
edaa852ec7e145841d8ffdb056a99866b5f0a478. Passing an explicit local snapshot
keeps this model version fixed. The convenient large-v3 default alone does not
pin a downloaded model revision.

Transcription uses English, beam size 5, word timestamps, VAD, float16 and
condition_on_previous_text=False. Native chunks overlapping the annotated
document span are kept in output order, including empty-text chunks. Speaker
prefixes are not added. The first reference starts at chunk zero; subsequent
reference times map to the first chunk start at or after that time. Collapsed
and out-of-span reference boundaries are counted explicitly. An ASR file with no chunks in the document span is retained in the
preparation output's `waiting` list with its document ID and failure reason.
It is not treated as a successful transcription or assigned segmentation
scores. No partial processed dataset is accepted as a complete evaluation set.

Neither audio nor transcript downloads are performed by importing the package.
Data and audio remain subject to their upstream terms, separate from the
project's software license.
