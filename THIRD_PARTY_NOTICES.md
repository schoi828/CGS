# Dependencies and data

Original project code is covered by the accompanying MIT license.
Installed dependencies retain their own licenses. No third-party method
implementation or prompt is bundled in this distribution.

Dataset loaders and ASR utilities operate on data supplied by the user.
This repository includes only synthetic examples, with no benchmark
transcripts, ground-truth annotations, audio, model weights, provider
responses or experimental results. Dataset sources are listed in
[data and evaluation instructions](docs/EXPERIMENTS.md).

NumPy, Pydantic, the OpenAI SDK, python-dotenv and faster-whisper are
separately installed dependencies; their code and model weights are not
vendored here. Their respective licenses and upstream terms still apply.
