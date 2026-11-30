# Changelog

Release notes for 0.1.0 and later versions are on the
[GitHub releases page](https://github.com/openlayer-ai/openlayer-guardrails-csharp/releases).

## 0.1.0 (2026-11-26)


### Features

* **export:** pin model revisions and document mirror downloads ([#2](https://github.com/openlayer-ai/openlayer-guardrails-csharp/issues/2)) ([41e6f38](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/41e6f3854d2380a8cceb12d76f2d4f7f6855b396))
* **nlp:** align NER spans to spaCy tokens like Presidio's HuggingFaceTokenPipe ([d25c951](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/d25c951a6c8ae30884a070fc5499a0e0820ff148))
* **onnx:** add Openlayer.Guardrails.Onnx with toxicity, prompt-injection and BERT NER ([ff082b3](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/ff082b38521c29afa7f27c43b5c1350397bcc358))
* **onnx:** NER aggregation strategies, default max like Presidio ([09f344e](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/09f344ed444c3519b06ffd9106862a8836477531))
* port the Presidio analyzer, PII and CPNI guardrails with exact parity tests ([e070d3d](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/e070d3d54cc2d42d5282baa1d48aa9d27b854674))


### Bug Fixes

* **parity:** export the PSL snapshot from the pinned tldextract ([#3](https://github.com/openlayer-ai/openlayer-guardrails-csharp/issues/3)) ([2b59dd8](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/2b59dd8fdd55332687b1cdde364c2adc9c3a5639))


### Documentation

* README, QuickStart example, package readmes ([7b470f8](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/7b470f8f5de636e36962b310f038373e4995d2e4))


### Chores

* scaffold Openlayer.Guardrails (core types, exported Presidio/spaCy resources) ([c583c53](https://github.com/openlayer-ai/openlayer-guardrails-csharp/commit/c583c53bb32f3b70c4a3345bd3d11351ce257d1f))
