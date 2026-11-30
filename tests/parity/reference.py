"""Run the Python reference (openlayer-guardrails + Presidio + spaCy) and write the parity fixture.

The fixture records, for every corpus text:

* spaCy's NLP artifacts -- tokens with offsets, lemmas, keywords, and NER entities already
  mapped to Presidio entity types. The C# parity tests feed these into the C# engine, so the
  *logic* port (recognizers, context enhancement, de-duplication, telecom conflict resolution,
  anonymization, guardrail policy) is compared exactly, independent of the NLP models.
* for every guardrail configuration in configs.json: the analyzer results after the confidence
  filter, and the check_input outcome (action, modified text, entity lists, reason).

Offsets are written in UTF-16 code units, the unit C# strings use.

Usage (in a venv with tools/export/requirements.txt installed):

    python tests/parity/reference.py                      # write tests/parity/fixtures/presidio_reference.json
    python tests/parity/reference.py --harvest ../openlayer-guardrails/tests  # maintainers: the Python repo is private
                                                          # refresh python_test_strings.txt first
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata as md
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def u16(text: str, index: int) -> int:
    """Convert a code-point offset into a UTF-16 offset."""
    return len(text[:index].encode("utf-16-le")) // 2


def read_lines(path: str) -> list:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            out.append(line.replace("\\n", "\n").replace("\\t", "\t"))
    return out


def harvest(tests_dir: str) -> None:
    """Collect string literals from the Python test-suite that look like test inputs."""
    found = []
    for name in sorted(os.listdir(tests_dir)):
        if not name.endswith(".py"):
            continue
        tree = ast.parse(open(os.path.join(tests_dir, name), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                if 12 <= len(s) <= 400 and " " in s and any(c.isdigit() for c in s) and "\n" not in s and not s.startswith("TELECOM_"):
                    found.append(s)
    unique = sorted(set(found))
    with open(os.path.join(HERE, "python_test_strings.txt"), "w", encoding="utf-8") as fh:
        fh.write("# Harvested from openlayer-guardrails/tests by reference.py --harvest. Do not edit.\n")
        for s in unique:
            fh.write(s.replace("\t", "\\t") + "\n")
    print(f"harvested {len(unique)} strings")


def corpus() -> list:
    from openlayer_guardrails import load_cpni_dataset

    texts = read_lines(os.path.join(HERE, "pii_corpus.txt"))
    texts += [case.text for case in load_cpni_dataset()]
    harvested = os.path.join(HERE, "python_test_strings.txt")
    if os.path.exists(harvested):
        texts += read_lines(harvested)
    seen, out = set(), []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def build_guardrail(cfg: dict):
    from openlayer_guardrails import CPNIGuardrail, PIIGuardrail

    kwargs = {}
    opts = cfg.get("options", {})
    for key in ("block_entities", "redact_entities", "pseudonymize_entities"):
        if key in opts:
            kwargs[key] = set(opts[key])
    for key in ("pseudonym_key", "checksum_mode", "confidence_threshold", "context_suffix_count"):
        if key in opts:
            kwargs[key] = opts[key]
    cls = PIIGuardrail if cfg["kind"] == "pii" else CPNIGuardrail
    return cls(**kwargs)


def normalize_reason(reason):
    if not reason or ": " not in reason:
        return reason
    head, tail = reason.split(": ", 1)
    if head in ("Detected high-risk PII entities", "Redacted PII entities"):
        return head + ": " + ", ".join(sorted(tail.split(", ")))
    return reason


def pin_public_suffix_list() -> None:
    """Make Presidio's email/URL validation use the PSL snapshot in the pinned tldextract wheel.

    By default tldextract downloads the live list, so the reference would drift with
    publicsuffix.org. export_resources.py exports the same snapshot for the C# port.
    """
    import tldextract.tldextract as tx

    tx.TLD_EXTRACTOR = tx.TLDExtract(suffix_list_urls=(), cache_dir=None)


def main() -> None:
    pin_public_suffix_list()
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", help="path to openlayer-guardrails/tests")
    parser.add_argument("--out", default=os.path.join(HERE, "fixtures", "presidio_reference.json"))
    args = parser.parse_args()
    if args.harvest:
        harvest(args.harvest)

    configs = json.load(open(os.path.join(HERE, "configs.json"), encoding="utf-8"))
    texts = corpus()

    guardrails = {cfg["id"]: build_guardrail(cfg) for cfg in configs}
    any_guard = next(iter(guardrails.values()))
    nlp_engine = any_guard.analyzer.nlp_engine

    text_records = []
    for text in texts:
        art = nlp_engine.process_text(text, "en")
        text_records.append(
            {
                "text": text,
                "tokens": [[t.text, u16(text, t.idx)] for t in art.tokens],
                "lemmas": list(art.lemmas),
                "keywords": list(art.keywords),
                "entities": [
                    [e.label_, u16(text, e.start_char), u16(text, e.end_char), float(s)]
                    for e, s in zip(art.entities, art.scores)
                ],
            }
        )

    results = {}
    for cfg in configs:
        g = guardrails[cfg["id"]]
        rows = []
        for text in texts:
            analyzed = sorted(
                [[r.entity_type, u16(text, r.start), u16(text, r.end), float(r.score)] for r in g.analyze_text(text)],
                key=lambda r: (r[1], r[2], r[0]),
            )
            res = g.check_input({"text": text})
            md_ = res.metadata or {}
            rows.append(
                {
                    "analyze": analyzed,
                    "action": res.action.value,
                    "modified": res.modified_data["text"] if res.modified_data is not None else None,
                    "detected": sorted(md_.get("detected_entities", [])),
                    "blocked": sorted(md_.get("blocked_entities", [])),
                    "redacted": sorted(md_.get("redacted_entities", [])),
                    "reason": normalize_reason(res.reason),
                    "cpni_categories": md_.get("cpni_categories"),
                }
            )
        results[cfg["id"]] = rows

    spacy_model = getattr(any_guard, "spacy_model", None)
    payload = {
        "versions": {
            "openlayer-guardrails": md.version("openlayer-guardrails"),
            "presidio-analyzer": md.version("presidio-analyzer"),
            "presidio-anonymizer": md.version("presidio-anonymizer"),
            "spacy": md.version("spacy"),
            "spacy_model": spacy_model,
            "phonenumbers": md.version("phonenumbers"),
            "tldextract": md.version("tldextract"),
            "python": "%d.%d" % sys.version_info[:2],
        },
        "texts": text_records,
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"wrote {args.out}: {len(texts)} texts x {len(configs)} configs")


if __name__ == "__main__":
    main()
