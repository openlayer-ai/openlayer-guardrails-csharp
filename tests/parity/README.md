# ONNX parity tests

`tests/Openlayer.Guardrails.Onnx.Tests` replays the corpus in `onnx_reference.py` through the C#
guardrails and compares the result with the original Python guardrails on PyTorch:

| Check | Bar |
|---|---|
| Token ids (toxic-bert, ToxiGuardrailPT single and pair, DeBERTa-v3, bert-base-NER windows) | identical |
| NER offsets and entity spans / labels | identical |
| Probabilities, logits, NER scores, metadata numbers | within 1e-4 |
| Guardrail action, reason, error message, block strategy, metadata keys | identical |

## Without models (CI)

The WordPiece `tokenizer.json` files are committed under `fixtures/tokenizers/`, so the tokenizer
tests always run. Tests that need a model skip.

```sh
dotnet test tests/Openlayer.Guardrails.Onnx.Tests
```

## With models

```sh
python -m venv .venv && . .venv/bin/activate
pip install torch "transformers==4.46.3" "optimum[onnxruntime]" onnx sentencepiece protobuf
pip install -e ../openlayer-guardrails          # the Python reference

python tools/export/export_onnx.py ~/models     # ~2 GB: toxic-bert, toxiguardrail-pt, deberta-injection, bert-base-ner
OPENLAYER_GUARDRAILS_MODELS_DIR=~/models dotnet test tests/Openlayer.Guardrails.Onnx.Tests --logger "console;verbosity=detailed"
```

The detailed logger prints the largest difference per model.

## Regenerating the reference

```sh
python tests/parity/onnx_reference.py           # writes fixtures/onnx_reference.json
```

`Llama-Prompt-Guard-2-86M` is gated. By default the reference uses
`protectai/deberta-v3-base-prompt-injection-v2`, which has the same DeBERTa-v3 architecture,
SentencePiece tokenizer and binary head. To check the real model, accept its license on
HuggingFace, then:

```sh
HF_TOKEN=... python tools/export/export_onnx.py ~/models prompt-guard
HF_TOKEN=... PROMPT_GUARD_MODEL=meta-llama/Llama-Prompt-Guard-2-86M python tests/parity/onnx_reference.py
```

and point the prompt-injection tests at `~/models/prompt-guard` (rename the directory to
`deberta-injection`, or adjust `ModelParityTests`).
