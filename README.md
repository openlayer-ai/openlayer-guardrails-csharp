# Openlayer Guardrails for .NET

Guardrails for LLM applications in C#: detect, block, redact or pseudonymize PII and telecom CPNI,
and block toxic content and prompt injection. This is the .NET port of the Python
[`openlayer-guardrails`](https://pypi.org/project/openlayer-guardrails/) library and is kept in
parity with it by a test suite that runs the Python implementation as the reference.

| Package | Contents | Native dependencies |
|---|---|---|
| `Openlayer.Guardrails` | `PiiGuardrail`, `CpniGuardrail`, a port of the Presidio analyzer and anonymizer, Brazilian / telecom / CPNI recognizers, keyed pseudonymization | none |
| `Openlayer.Guardrails.Onnx` | `ToxicityEnGuardrail`, `ToxicityPtGuardrail`, `PromptInjectionGuardrail`, `BertNerModel` (PERSON / LOCATION / ORGANIZATION) | ONNX Runtime |

Both target `net8.0` and `netstandard2.0`.

## Install

```sh
dotnet add package Openlayer.Guardrails
dotnet add package Openlayer.Guardrails.Onnx   # only for the model-based guardrails
```

## PII

```csharp
using Openlayer.Guardrails;
using Openlayer.Guardrails.Pii;

var guard = new PiiGuardrail(new PresidioGuardrailOptions
{
    BlockEntities = new HashSet<string> { "CREDIT_CARD", "US_SSN" },
    RedactEntities = new HashSet<string> { "EMAIL_ADDRESS", "PHONE_NUMBER" },
});

var result = guard.CheckInput(new Dictionary<string, object?>
{
    ["message"] = "My email is john@example.com",
});

switch (result.Action)
{
    case GuardrailAction.Block:
        Console.WriteLine($"Blocked: {result.Reason}");
        break;
    case GuardrailAction.Modify:
        // The same shape as the input, with strings redacted:
        // { "message": "My email is [EMAIL-REDACTED]" }
        var redacted = (IDictionary<object, object?>)result.ModifiedData!;
        Console.WriteLine(redacted["message"]);
        break;
}
```

`CheckInput` takes a function's arguments and `CheckOutput(output, inputs)` its return value. Both
walk nested dictionaries and lists, and a `Modify` result rebuilds the same structure with the
strings redacted. `result.Metadata` carries the same keys as the Python guardrail
(`detected_entities`, `blocked_entities`, `redacted_entities`, `confidence_threshold`, ...).

The defaults are the Python defaults: `CREDIT_CARD`, `CRYPTO`, `IBAN_CODE`, `IP_ADDRESS`,
`US_SSN`, `US_BANK_NUMBER`, `US_DRIVER_LICENSE` and `US_PASSPORT` block; `PHONE_NUMBER`,
`EMAIL_ADDRESS`, `DATE_TIME`, `MEDICAL_LICENSE` and `URL` are redacted; the confidence threshold is
0.7. Every Presidio English recognizer is available, plus `BR_CPF`, `BR_CNPJ`, `BR_CEP`,
`BR_PHONE_NUMBER`, the `TELECOM_*` identifiers and the `CPNI_*` entities.

## CPNI (47 U.S.C. 222)

`CpniGuardrail` never blocks by default, pseudonymizes when it has a key (so per-subscriber joins
survive de-identification), and reports the statutory category of what it found:

```csharp
var cpni = new CpniGuardrail(new PresidioGuardrailOptions
{
    PseudonymKey = Environment.GetEnvironmentVariable("CPNI_PSEUDONYM_KEY"),
});

var result = cpni.CheckInput(new Dictionary<string, object?> { ["msg"] = "handset IMEI 352099001761481 blocked" });
// ModifiedData["msg"]          == "handset IMEI <IMEI:...16 hex...> blocked"
// Metadata["cpni_categories"]  == ["technical_configuration"]
```

`Pseudonym.Token(value, key, prefix)` produces the same token outside a guardrail, for joining
against internal tables. Tokens are identical to the Python library's for the same key.

## Names, places and organizations

Presidio finds `PERSON`, `LOCATION` and `ORGANIZATION` with a spaCy NER model. In .NET, plug in a
named-entity model; `Openlayer.Guardrails.Onnx` ships `BertNerModel` for
[`dslim/bert-base-NER`](https://huggingface.co/dslim/bert-base-NER) (MIT):

```csharp
using Openlayer.Guardrails.Nlp;
using Openlayer.Guardrails.Onnx;

var nlp = new NlpEngine(new NlpEngineOptions
{
    NerModel = new BertNerModel(new BertNerModelOptions { ModelDirectory = "models/bert-base-ner" }),
});
var guard = new PiiGuardrail(new PresidioGuardrailOptions
{
    NlpEngine = nlp,
    RedactEntities = new HashSet<string> { "PERSON", "LOCATION", "EMAIL_ADDRESS" },
});
```

Without a NER model, `DATE_TIME` is still detected (Presidio's date patterns, plus
Microsoft.Recognizers.Text for phrases such as "next Monday at 3pm").

## Toxicity and prompt injection

```csharp
using Openlayer.Guardrails.Onnx;

var toxicity = new ToxicityEnGuardrail(new ToxicityEnGuardrailOptions { ModelDirectory = "models/toxic-bert" });
var result = toxicity.CheckInput(new Dictionary<string, object?> { ["message"] = "You are terrible" });
// result.Metadata["label_scores"], result.Metadata["triggered_categories"], ...
```

| Guardrail | Model | Export name |
|---|---|---|
| `ToxicityEnGuardrail` | `unitary/toxic-bert` | `toxic-bert` |
| `ToxicityPtGuardrail` | `nicholasKluge/ToxiGuardrailPT` | `toxiguardrail-pt` |
| `PromptInjectionGuardrail` | `meta-llama/Llama-Prompt-Guard-2-86M` (gated: accept the license and set `HF_TOKEN`) | `prompt-guard` |
| `BertNerModel` | `dslim/bert-base-NER` | `bert-base-ner` |

Export the models to ONNX once with the script in this repository (Python 3.12, about 2 GB), then
point each guardrail at its directory, or set `OPENLAYER_GUARDRAILS_MODELS_DIR` to the parent
directory:

```sh
git clone https://github.com/openlayer-ai/openlayer-guardrails-csharp.git
cd openlayer-guardrails-csharp
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r tools/export/requirements-onnx.txt
python tools/export/export_onnx.py ./models               # every ungated model
HF_TOKEN=... python tools/export/export_onnx.py ./models prompt-guard
```

The export downloads each model at the commit pinned in `tools/export/model_revisions.json`. These
are the weights the parity tests run against.

The .NET guardrails never download anything: they read only the exported directories. The
download happens in the export step, through `huggingface_hub`, so set the standard Hugging Face
variables there if the Hub is not reachable (for example, a Hugging Face remote repository in
Artifactory or Nexus):

```sh
export HF_ENDPOINT=https://artifactory.example.com/api/huggingfaceml/hf-remote
export HF_TOKEN=<your-mirror-key>
python tools/export/export_onnx.py ./models
```

| Variable | Purpose |
|---|---|
| `HF_ENDPOINT` | Base URL of the Hub or of your mirror |
| `HF_TOKEN` | Token for the Hub (and gated models), or the key of your mirror |
| `HF_HUB_CACHE` | Where downloaded files are cached |
| `HF_HUB_OFFLINE=1` | Use only the cache; never call the network |

For air-gapped deployments, run the export on a machine with access and copy the output directory
to the target.

Thresholds, categories, chunking of long texts (`MaxLength = null`), sentence-pair scoring of
outputs (Portuguese) and all metadata keys match the Python guardrails.

## Parity with the Python library

The parity suite runs the Python reference (pinned in `tools/export/requirements.txt`) and the C#
port on the same inputs:

| Check | Result |
|---|---|
| spaCy tokenizer port: tokens and offsets, 290 texts | identical |
| Recognizers, context scoring, de-duplication, telecom conflict rules, anonymization and guardrail decisions, given the same NLP artifacts (290 texts x 10 configurations) | identical |
| End to end with the .NET NLP pipeline | identical except NER entity types (`DATE_TIME`, `PERSON`, `LOCATION`, `ORGANIZATION`, `NRP`) |
| Toxicity, prompt injection, BERT NER on ONNX vs. PyTorch | identical token ids and spans; scores within 1e-5 |

What is different, and why:

- **Named entities.** spaCy's statistical NER cannot run on .NET, so NER entity types depend on the
  model you plug in. On the parity corpus, spaCy `en_core_web_lg` and `dslim/bert-base-NER` agree on
  7 `PERSON` and 7 `LOCATION` spans; most of the rest are spaCy errors (Portuguese phrases tagged as
  people) or BERT finding real names spaCy misses. Both tag acronyms such as `SSN` or `IBAN` as
  `ORGANIZATION`, so redacting `ORGANIZATION` is noisy with either.
- **`DATE_TIME`.** spaCy labels many long digit runs (card numbers, IMSIs, account numbers) as
  dates, which makes the Python guardrail redact them as `[REDACTED]`. The .NET pipeline does not.
- **Lemmas.** spaCy's lemmatizer needs part-of-speech tags. The .NET port uses spaCy's lemma table
  with a noun rule and agrees on 98.6% of content words; on the corpus this changes no result.
- **Thread safety.** A .NET guardrail instance is thread-safe; the Python one is not.
- **Tracing.** The Python guardrails plug into `@trace(guardrails=[...])`. The .NET SDK has no
  tracing yet, so call `CheckInput` / `CheckOutput` yourself.

## Maintaining parity

- Patterns, scores, context words, tokenizer rules, stop words, lemma tables and the public suffix
  list are exported from the Python packages by `tools/export/export_resources.py`, never copied by
  hand. Only algorithms are ported.
- `parity.yml` regenerates the exports and `tests/parity/fixtures` from the pinned reference and
  fails if they differ from what is committed. Weekly, it also runs against the newest
  `openlayer-guardrails`, Presidio and spaCy: a failure there means upstream changed.
- To follow a new Python release: bump `tools/export/requirements.txt`, run the two scripts below,
  port any code change until `dotnet test` passes, and commit the regenerated files.

```sh
pip install -r tools/export/requirements.txt
python tools/export/export_resources.py src/Openlayer.Guardrails/Resources
python tests/parity/reference.py
dotnet test
```

See [`tests/parity/README.md`](https://github.com/openlayer-ai/openlayer-guardrails-csharp/blob/main/tests/parity/README.md)
for the ONNX model parity tests.

## Releasing

Releases are manual and trunk-based. Run the **Release** workflow on `main` (Actions → Release →
Run workflow, or `gh workflow run release.yml --ref main`). semantic-release reads the
[conventional commits](https://www.conventionalcommits.org/) since the last `v*` tag, tags the
next version (`fix` → patch, `feat` → minor, breaking change → major), creates the GitHub
release, and pushes both packages to nuget.org. Only admins and write collaborators can run it.

- `dry_run: true` prints the next version and the release notes without releasing.
- `tag: vX.Y.Z` re-publishes an existing release whose nuget.org upload failed.

## Contributing

Issues and pull requests are welcome. Use [conventional commit](https://www.conventionalcommits.org/)
titles for pull requests: the title becomes the squash commit, and the release version comes from it.
Before you open a pull request, run:

```sh
dotnet format --verify-no-changes
dotnet build -warnaserror
dotnet test
```

A change to the PII logic must keep the parity tests green. If the change is on purpose, explain in
the pull request why the .NET result differs from the Python library.

To report a security vulnerability, see [SECURITY.md](https://github.com/openlayer-ai/openlayer-guardrails-csharp/blob/main/SECURITY.md).

## License

Apache-2.0. The exported data comes from Presidio (MIT), spaCy and spacy-lookups-data (MIT), and
the Public Suffix List (MPL-2.0).
