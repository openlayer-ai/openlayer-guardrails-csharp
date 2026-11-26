"""Export the HuggingFace models used by Openlayer.Guardrails.Onnx to ONNX.

Each model lands in ``<out>/<name>/`` with ``model.onnx``, ``config.json`` and
the tokenizer files (``tokenizer.json``, ``vocab.txt`` or ``spm.model``,
``tokenizer_config.json``, ``special_tokens_map.json``). Point the C#
guardrails at that directory, or set ``OPENLAYER_GUARDRAILS_MODELS_DIR=<out>``.

Usage (in a venv with ``requirements-onnx.txt`` installed):

    python tools/export/export_onnx.py <out>                 # every ungated model
    python tools/export/export_onnx.py <out> prompt-guard    # needs HF_TOKEN + accepted license

Each model is downloaded at the commit pinned in ``model_revisions.json``, so an
export always gives the weights the parity tests were run against. To move to
a newer upstream commit, update the SHA there and regenerate the parity
reference.

The download goes through ``huggingface_hub``, so the standard Hugging Face
environment variables apply: ``HF_ENDPOINT`` (a mirror, for example a Hugging
Face remote repository in Artifactory or Nexus), ``HF_TOKEN`` (Hub token or
mirror key), ``HF_HUB_CACHE`` and ``HF_HUB_OFFLINE``.

Model names and sources:

=====================  ==============================================  =========================
name                   HuggingFace model                               used by
=====================  ==============================================  =========================
toxic-bert             unitary/toxic-bert                              ToxicityEnGuardrail
toxiguardrail-pt       nicholasKluge/ToxiGuardrailPT                   ToxicityPtGuardrail
prompt-guard           meta-llama/Llama-Prompt-Guard-2-86M (gated)     PromptInjectionGuardrail
deberta-injection      protectai/deberta-v3-base-prompt-injection-v2   PromptInjectionGuardrail
bert-base-ner          dslim/bert-base-NER                             BertNerModel
=====================  ==============================================  =========================
"""

from __future__ import annotations

import json
import os
import shutil
import sys

MODELS = {
    "toxic-bert": ("unitary/toxic-bert", "text-classification"),
    "toxiguardrail-pt": ("nicholasKluge/ToxiGuardrailPT", "text-classification"),
    "prompt-guard": ("meta-llama/Llama-Prompt-Guard-2-86M", "text-classification"),
    "deberta-injection": ("protectai/deberta-v3-base-prompt-injection-v2", "text-classification"),
    "bert-base-ner": ("dslim/bert-base-NER", "token-classification"),
}

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_revisions.json"), encoding="utf-8") as _fh:
    #: HuggingFace model id -> pinned commit SHA. Shared with tests/parity/onnx_reference.py.
    REVISIONS: dict[str, str] = json.load(_fh)

UNGATED = ["toxic-bert", "toxiguardrail-pt", "deberta-injection", "bert-base-ner"]


def export(name: str, out_root: str) -> None:
    from optimum.exporters.onnx import main_export
    from transformers import AutoTokenizer

    model_id, task = MODELS[name]
    revision = REVISIONS[model_id]
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    # opset 17, fp32, dynamic batch/sequence axes. No graph optimisation, so the
    # ONNX graph computes exactly what the PyTorch model does.
    main_export(
        model_id, output=out, task=task, opset=17, revision=revision, token=token, do_validation=True
    )
    # Save the slow tokenizer files too (vocab.txt / spm.model), which the
    # pure-managed C# tokenizers read.
    try:
        AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=False, token=token).save_pretrained(out)
    except Exception as exc:  # pragma: no cover - only some models ship a slow tokenizer
        print(f"{name}: no slow tokenizer ({exc})")
    AutoTokenizer.from_pretrained(model_id, revision=revision, token=token).save_pretrained(out)
    for stray in ("added_tokens.json",):
        path = os.path.join(out, stray)
        if os.path.exists(path) and os.path.getsize(path) <= 2:
            os.remove(path)
    print(f"exported {model_id}@{revision[:12]} -> {out}")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out_root = sys.argv[1]
    names = sys.argv[2:] or UNGATED
    for name in names:
        if name not in MODELS:
            sys.exit(f"unknown model {name!r}; choose from {', '.join(MODELS)}")
        export(name, out_root)
    shutil.rmtree(os.path.join(out_root, ".cache"), ignore_errors=True)


if __name__ == "__main__":
    main()
