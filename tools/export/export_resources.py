"""Export the data the C# port needs from the Python reference implementation.

Everything that is *data* in Presidio / spaCy / tldextract -- regexes, scores,
context words, tokenizer rules, stop words, lemma tables, the public suffix
list -- is exported from the installed Python packages rather than copied by
hand. That keeps the C# port exact, and makes "follow a Presidio upgrade" a
matter of re-running this script and the parity suite.

Only *code* (checksums, validators, the analyzer/anonymizer algorithms) is
ported by hand, and the parity suite pins it to the Python behaviour.

Usage (from the repo root, in a venv with the reference installed -- see
tools/export/requirements.txt):

    python tools/export/export_resources.py src/Openlayer.Guardrails/Resources
"""

from __future__ import annotations

import gzip
import importlib.metadata as md
import json
import os
import re
import sys

import spacy
from spacy.attrs import ORTH


# --------------------------------------------------------------------------
# Python regex -> .NET regex
# --------------------------------------------------------------------------
#
# .NET regexes work on UTF-16 code units and have no \UXXXXXXXX escape, so a
# character class holding astral code points is rewritten as an alternation:
# the BMP part stays a class, and each astral range becomes surrogate-pair
# alternatives. Everything else Python-specific that occurs in the exported
# patterns is handled here too, and the C# test suite compiles every pattern.

def _surrogates(cp: int):
    cp -= 0x10000
    return 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF)


def _astral_range(lo: int, hi: int) -> list:
    out = []
    while lo <= hi:
        hs, ls = _surrogates(lo)
        block_end = min(hi, ((lo - 0x10000) | 0x3FF) + 0x10000)
        _, le = _surrogates(block_end)
        out.append(f"\\u{hs:04X}[\\u{ls:04X}-\\u{le:04X}]" if le != ls else f"\\u{hs:04X}\\u{ls:04X}")
        lo = block_end + 1
    return out


def _parse_class_item(body: str, i: int):
    """Return (code point or None for a class escape, raw text, next index)."""
    c = body[i]
    if c != "\\":
        return ord(c), c, i + 1
    n = body[i + 1]
    if n == "U":
        return int(body[i + 2 : i + 10], 16), body[i : i + 10], i + 10
    if n == "u":
        return int(body[i + 2 : i + 6], 16), body[i : i + 6], i + 6
    if n == "x":
        return int(body[i + 2 : i + 4], 16), body[i : i + 4], i + 4
    return None, body[i : i + 2], i + 2


def _convert_class(body: str) -> str:
    negated = body.startswith("^")
    if negated:
        body = body[1:]
    bmp, astral, i = [], [], 0
    while i < len(body):
        cp, raw, j = _parse_class_item(body, i)
        if cp is not None and j < len(body) - 1 and body[j] == "-":
            cp2, raw2, k = _parse_class_item(body, j + 1)
            if cp2 is not None:
                if cp2 <= 0xFFFF:
                    bmp.append(raw + "-" + raw2)
                elif cp > 0xFFFF:
                    astral.append((cp, cp2))
                else:
                    bmp.append(raw + "-\\uFFFF")
                    astral.append((0x10000, cp2))
                i = k
                continue
        if cp is not None and cp > 0xFFFF:
            astral.append((cp, cp))
        else:
            bmp.append(raw)
        i = j
    if not astral:
        return "[" + ("^" if negated else "") + body + "]"
    if negated:
        raise ValueError("negated character class with astral code points is not supported")
    alternatives = ["[" + "".join(bmp) + "]"] if bmp else []
    for lo, hi in astral:
        alternatives.extend(_astral_range(lo, hi))
    return "(?:" + "|".join(alternatives) + ")"


def to_dotnet(regex):
    if regex is None:
        return None
    out, i = [], 0
    while i < len(regex):
        c = regex[i]
        if c == "\\":
            n = regex[i + 1]
            if n == "U":
                hs, ls = _surrogates(int(regex[i + 2 : i + 10], 16))
                out.append(f"\\u{hs:04X}\\u{ls:04X}")
                i += 10
            elif n == "Z":
                out.append("\\z")
                i += 2
            else:
                out.append(regex[i : i + 2])
                i += 2
        elif c == "[":
            j = i + 1
            if j < len(regex) and regex[j] == "^":
                j += 1
            if j < len(regex) and regex[j] == "]":
                j += 1
            while regex[j] != "]":
                j += 2 if regex[j] == "\\" else 1
            out.append(_convert_class(regex[i + 1 : j]))
            i = j + 1
        elif regex.startswith("(?u)", i):
            i += 4
        else:
            out.append(c)
            i += 1
    return "".join(out)


def dump(out_dir: str, name: str, payload, compress: bool = False) -> None:
    path = os.path.join(out_dir, name + (".gz" if compress else ""))
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=None if compress else 1)
    if compress:
        # mtime=0 keeps the file byte-identical across runs.
        with open(path, "wb") as fh:
            fh.write(gzip.compress(data.encode("utf-8"), mtime=0))
    else:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(data + "\n")
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


def export_recognizers():
    from presidio_analyzer import AnalyzerEngine, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import IbanRecognizer, PhoneRecognizer
    from presidio_analyzer.predefined_recognizers.generic import iban_patterns

    engine = NlpEngineProvider(
        nlp_configuration={"nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}
    ).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])

    recognizers = []
    for r in analyzer.registry.recognizers:
        entry = {
            "class": type(r).__name__,
            "name": r.name,
            # Presidio builds the NER recognizer's list from a set; sort it so exports are stable.
            "entities": sorted(r.supported_entities) if type(r).__name__ == "SpacyRecognizer" else list(r.supported_entities),
            "context": list(r.context or []),
        }
        if isinstance(r, PatternRecognizer):
            entry["patterns"] = [{"name": p.name, "regex": to_dotnet(p.regex), "score": p.score} for p in r.patterns]
            entry["global_regex_flags"] = int(r.global_regex_flags or 0)
            entry["replacement_pairs"] = getattr(r, "replacement_pairs", None)
        if isinstance(r, PhoneRecognizer):
            entry["score"] = r.SCORE
            entry["supported_regions"] = list(r.supported_regions)
            entry["leniency"] = r.leniency
        recognizers.append(entry)

    return {
        "presidio_analyzer_version": md.version("presidio-analyzer"),
        "flags": {"IGNORECASE": int(re.IGNORECASE), "MULTILINE": int(re.MULTILINE), "DOTALL": int(re.DOTALL)},
        "recognizers": recognizers,
        "iban_regex_per_country": {k: to_dotnet(v) for k, v in iban_patterns.regex_per_country.items()},
        "iban_bos": iban_patterns.BOS,
        "iban_eos": iban_patterns.EOS,
    }


def export_spacy(model_name: str):
    nlp = spacy.load(model_name)
    tok = nlp.tokenizer

    def pattern(fn):
        return to_dotnet(fn.__self__.pattern) if fn is not None else None

    rules = {}
    for key, substrings in (tok.rules or {}).items():
        rules[key] = [s.get("ORTH", s.get(ORTH)) for s in substrings]

    return {
        "spacy_version": spacy.__version__,
        "model": f"{model_name}-{nlp.meta['version']}",
        "prefix": pattern(tok.prefix_search),
        "suffix": pattern(tok.suffix_search),
        "infix": pattern(tok.infix_finditer),
        "token_match": pattern(tok.token_match),
        "url_match": pattern(tok.url_match),
        "faster_heuristics": bool(getattr(tok, "faster_heuristics", True)),
        "rules": rules,
        "stop_words": sorted(nlp.Defaults.stop_words),
    }


def export_lemmas():
    import spacy_lookups_data

    base = os.path.join(os.path.dirname(spacy_lookups_data.__file__), "data")
    with gzip.open(os.path.join(base, "en_lemma_lookup.json.gz"), "rt", encoding="utf-8") as fh:
        lookup = json.load(fh)
    with gzip.open(os.path.join(base, "en_lemma_index.json.gz"), "rt", encoding="utf-8") as fh:
        index = json.load(fh)
    # The noun index lets the C# lemmatizer keep a noun that the lookup table would turn into
    # a non-noun ("number" -> "numb"). Measured against en_core_web_lg's POS-aware lemmas on the
    # parity corpus this raises agreement from 97.3% to 98.6%; see EnglishLexicon.Lemmatize.
    return {
        "spacy_lookups_data_version": md.version("spacy-lookups-data"),
        "lookup": lookup,
        "noun_index": sorted(index["noun"]),
    }


def export_public_suffixes():
    import tldextract

    # The default extractor downloads the live list (and caches it), so the export would change
    # whenever publicsuffix.org does. Use the snapshot that ships in the pinned tldextract wheel.
    extractor = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)._get_tld_extractor()
    return {
        "tldextract_version": md.version("tldextract"),
        "public": sorted(extractor.tlds_excl_private),
    }


def main(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    dump(out_dir, "presidio_recognizers.json", export_recognizers())
    # The tokenizer rules are identical across en_core_web_{sm,md,lg}; sm is the
    # smallest download.
    dump(out_dir, "spacy_en_tokenizer.json", export_spacy("en_core_web_sm"), compress=True)
    dump(out_dir, "en_lemma_lookup.json", export_lemmas(), compress=True)
    dump(out_dir, "public_suffixes.json", export_public_suffixes(), compress=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "src/Openlayer.Guardrails/Resources")
