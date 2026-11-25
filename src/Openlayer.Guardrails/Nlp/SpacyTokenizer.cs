using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using Openlayer.Guardrails.Analysis;

namespace Openlayer.Guardrails.Nlp
{
    /// <summary>A token with its character offset, as spaCy's <c>Token.text</c> / <c>Token.idx</c>.</summary>
    public sealed class Token
    {
        public Token(string text, int idx, bool spacy)
        {
            Text = text;
            Idx = idx;
            Spacy = spacy;
        }

        public string Text { get; }

        /// <summary>Offset of the token in the text (UTF-16 code units).</summary>
        public int Idx { get; internal set; }

        /// <summary>Whether a single space follows the token.</summary>
        public bool Spacy { get; internal set; }

        public override string ToString() => Text;
    }

    /// <summary>
    /// A port of spaCy's English tokenizer (<c>spacy/tokenizer.pyx</c>). The rules — prefix,
    /// suffix and infix regexes, the URL matcher and ~1,300 special cases — are exported from
    /// <c>en_core_web_sm</c> by <c>tools/export/export_resources.py</c>, so the token boundaries
    /// match spaCy's. Presidio's context enhancement counts tokens, so the boundaries matter.
    /// </summary>
    public sealed class SpacyTokenizer
    {
        private readonly Regex? _prefix;
        private readonly Regex? _suffix;
        private readonly Regex? _infix;
        private readonly Regex? _tokenMatch;
        private readonly Regex? _urlMatch;
        private readonly Dictionary<string, string[]> _specials;
        // First token of each special-matcher pattern -> (pattern tokens, rule key).
        private readonly Dictionary<string, List<string[]>> _specialPatterns = new Dictionary<string, List<string[]>>(StringComparer.Ordinal);

        private static readonly Lazy<SpacyTokenizer> EnglishInstance = new Lazy<SpacyTokenizer>(LoadEnglish);

        /// <summary>The tokenizer of spaCy's English pipelines.</summary>
        public static SpacyTokenizer English => EnglishInstance.Value;

        internal SpacyTokenizer(string? prefix, string? suffix, string? infix, string? tokenMatch, string? urlMatch, bool fasterHeuristics, Dictionary<string, string[]> rules)
        {
            _prefix = prefix == null ? null : new Regex(prefix, RegexOptions.CultureInvariant);
            _suffix = suffix == null ? null : new Regex(suffix, RegexOptions.CultureInvariant);
            _infix = infix == null ? null : new Regex(infix, RegexOptions.CultureInvariant);
            _tokenMatch = tokenMatch == null ? null : new Regex(tokenMatch, RegexOptions.CultureInvariant);
            _urlMatch = urlMatch == null ? null : new Regex(urlMatch, RegexOptions.CultureInvariant);
            _specials = rules;

            // Tokenizer.add_special_case, called in sorted order by _load_special_cases.
            foreach (var key in rules.Keys.OrderBy(k => k, StringComparer.Ordinal))
            {
                if (!fasterHeuristics || FindPrefix(key) != 0 || FindInfix(key).Count > 0 || FindSuffix(key) != 0 || key.Contains(" "))
                {
                    var pattern = TokenizeAffixes(key, withSpecialCases: false).Select(t => t.Text).ToArray();
                    if (pattern.Length == 0)
                    {
                        continue;
                    }
                    if (!_specialPatterns.TryGetValue(pattern[0], out var list))
                    {
                        _specialPatterns[pattern[0]] = list = new List<string[]>();
                    }
                    list.Add(pattern);
                }
            }
        }

        private static SpacyTokenizer LoadEnglish()
        {
            using var doc = ResourceLoader.LoadJson("spacy_en_tokenizer.json.gz");
            var root = doc.RootElement;
            string? Str(string name) => root.GetProperty(name).ValueKind == JsonValueKind.Null ? null : root.GetProperty(name).GetString();
            var rules = new Dictionary<string, string[]>(StringComparer.Ordinal);
            foreach (var rule in root.GetProperty("rules").EnumerateObject())
            {
                rules[rule.Name] = rule.Value.EnumerateArray().Select(e => e.GetString()!).ToArray();
            }
            return new SpacyTokenizer(
                Str("prefix"), Str("suffix"), Str("infix"), Str("token_match"), Str("url_match"),
                root.GetProperty("faster_heuristics").GetBoolean(), rules);
        }

        /// <summary>Tokenize <paramref name="text"/> exactly as <c>nlp.tokenizer(text)</c> does.</summary>
        public List<Token> Tokenize(string text)
        {
            var tokens = TokenizeAffixes(text, withSpecialCases: true);
            ApplySpecialCases(text, tokens);
            return tokens;
        }

        /// <summary>Python's <c>str.isspace()</c>, which is wider than <see cref="char.IsWhiteSpace(char)"/>.</summary>
        internal static bool IsPythonSpace(char c) =>
            (c >= (char)0x09 && c <= (char)0x0D) || (c >= (char)0x1C && c <= (char)0x20) || c == (char)0x85 || c == (char)0xA0
            || c == (char)0x1680 || (c >= (char)0x2000 && c <= (char)0x200A) || c == (char)0x2028 || c == (char)0x2029
            || c == (char)0x202F || c == (char)0x205F || c == (char)0x3000;

        private List<Token> TokenizeAffixes(string text, bool withSpecialCases)
        {
            var words = new List<(string Text, bool Spacy)>();
            if (text.Length == 0)
            {
                return new List<Token>();
            }

            var start = 0;
            var i = 0;
            var inWs = IsPythonSpace(text[0]);
            foreach (var uc in text)
            {
                if (IsPythonSpace(uc) != inWs)
                {
                    if (start < i)
                    {
                        TokenizeSpan(text.Substring(start, i - start), words, withSpecialCases);
                    }
                    if (uc == ' ')
                    {
                        words[words.Count - 1] = (words[words.Count - 1].Text, true);
                        start = i + 1;
                    }
                    else
                    {
                        start = i;
                    }
                    inWs = !inWs;
                }
                i++;
            }

            if (start < i)
            {
                TokenizeSpan(text.Substring(start), words, withSpecialCases);
                words[words.Count - 1] = (words[words.Count - 1].Text, text[text.Length - 1] == ' ' && !inWs);
            }

            var tokens = new List<Token>(words.Count);
            var idx = 0;
            foreach (var (word, spacy) in words)
            {
                tokens.Add(new Token(word, idx, spacy));
                idx += word.Length + (spacy ? 1 : 0);
            }
            return tokens;
        }

        private void TokenizeSpan(string span, List<(string, bool)> words, bool withSpecialCases)
        {
            if (withSpecialCases && _specials.TryGetValue(span, out var special))
            {
                words.AddRange(special.Select(s => (s, false)));
                return;
            }

            var prefixes = new List<string>();
            var suffixes = new List<string>();
            var rest = SplitAffixes(span, prefixes, suffixes, withSpecialCases);
            AttachTokens(rest, prefixes, suffixes, words, withSpecialCases);
        }

        private string SplitAffixes(string s, List<string> prefixes, List<string> suffixes, bool withSpecialCases)
        {
            var lastSize = 0;
            while (s.Length > 0 && s.Length != lastSize)
            {
                if (_tokenMatch != null && _tokenMatch.IsMatch(s) && _tokenMatch.Match(s).Index == 0)
                {
                    break;
                }
                if (withSpecialCases && _specials.ContainsKey(s))
                {
                    break;
                }

                lastSize = s.Length;
                var preLen = FindPrefix(s);
                string? prefix = null, minusPre = null;
                if (preLen != 0)
                {
                    prefix = s.Substring(0, preLen);
                    minusPre = s.Substring(preLen);
                    if (minusPre.Length > 0 && withSpecialCases && _specials.ContainsKey(minusPre))
                    {
                        s = minusPre;
                        prefixes.Add(prefix);
                        break;
                    }
                }

                var sufLen = FindSuffix(s.Substring(preLen));
                string? suffix = null, minusSuf = null;
                if (sufLen != 0)
                {
                    suffix = s.Substring(s.Length - sufLen);
                    minusSuf = s.Substring(0, s.Length - sufLen);
                    if (minusSuf.Length > 0 && withSpecialCases && _specials.ContainsKey(minusSuf))
                    {
                        s = minusSuf;
                        suffixes.Add(suffix);
                        break;
                    }
                }

                if (preLen != 0 && sufLen != 0 && preLen + sufLen <= s.Length)
                {
                    s = s.Substring(preLen, s.Length - preLen - sufLen);
                    prefixes.Add(prefix!);
                    suffixes.Add(suffix!);
                }
                else if (preLen != 0)
                {
                    s = minusPre!;
                    prefixes.Add(prefix!);
                }
                else if (sufLen != 0)
                {
                    s = minusSuf!;
                    suffixes.Add(suffix!);
                }
            }
            return s;
        }

        private void AttachTokens(string s, List<string> prefixes, List<string> suffixes, List<(string, bool)> words, bool withSpecialCases)
        {
            words.AddRange(prefixes.Select(p => (p, false)));
            if (s.Length > 0)
            {
                if (withSpecialCases && _specials.TryGetValue(s, out var special))
                {
                    words.AddRange(special.Select(t => (t, false)));
                }
                else if (MatchesAtStart(_tokenMatch, s) || MatchesAtStart(_urlMatch, s))
                {
                    words.Add((s, false));
                }
                else
                {
                    var matches = FindInfix(s);
                    if (matches.Count == 0)
                    {
                        words.Add((s, false));
                    }
                    else
                    {
                        var start = 0;
                        const int startBeforeInfixes = 0;
                        foreach (var m in matches)
                        {
                            var infixStart = m.Index;
                            var infixEnd = m.Index + m.Length;
                            if (infixStart == startBeforeInfixes)
                            {
                                continue;
                            }
                            if (infixStart != start)
                            {
                                words.Add((s.Substring(start, infixStart - start), false));
                            }
                            if (infixStart != infixEnd)
                            {
                                words.Add((s.Substring(infixStart, infixEnd - infixStart), false));
                            }
                            start = infixEnd;
                        }
                        if (start < s.Length)
                        {
                            words.Add((s.Substring(start), false));
                        }
                    }
                }
            }

            for (var i = suffixes.Count - 1; i >= 0; i--)
            {
                words.Add((suffixes[i], false));
            }
        }

        private static bool MatchesAtStart(Regex? regex, string s)
        {
            if (regex == null)
            {
                return false;
            }
            var m = regex.Match(s);
            return m.Success && m.Index == 0;
        }

        private int FindPrefix(string s)
        {
            if (_prefix == null)
            {
                return 0;
            }
            var m = _prefix.Match(s);
            return m.Success ? m.Length : 0;
        }

        private int FindSuffix(string s)
        {
            if (_suffix == null)
            {
                return 0;
            }
            var m = _suffix.Match(s);
            return m.Success ? m.Length : 0;
        }

        private List<Match> FindInfix(string s) =>
            _infix == null ? new List<Match>() : _infix.Matches(s).Cast<Match>().ToList();

        /// <summary>
        /// <c>Tokenizer._apply_special_cases</c>: a phrase matcher finds special cases that span
        /// several affix-split tokens and replaces them with the rule's tokens.
        /// </summary>
        private void ApplySpecialCases(string text, List<Token> tokens)
        {
            if (_specialPatterns.Count == 0 || tokens.Count == 0)
            {
                return;
            }

            var matches = new List<(int Start, int End)>();
            for (var i = 0; i < tokens.Count; i++)
            {
                if (!_specialPatterns.TryGetValue(tokens[i].Text, out var candidates))
                {
                    continue;
                }
                foreach (var pattern in candidates)
                {
                    if (i + pattern.Length > tokens.Count)
                    {
                        continue;
                    }
                    var ok = true;
                    for (var j = 1; j < pattern.Length && ok; j++)
                    {
                        ok = tokens[i + j].Text == pattern[j];
                    }
                    if (ok && !matches.Contains((i, i + pattern.Length)))
                    {
                        matches.Add((i, i + pattern.Length));
                    }
                }
            }
            if (matches.Count == 0)
            {
                return;
            }

            // _filter_special_spans: longest first (ties: earliest start), skip spans whose first
            // or last token is already claimed.
            var ordered = matches
                .OrderByDescending(m => m.End - m.Start)
                .ThenBy(m => m.Start)
                .ToList();
            var seen = new HashSet<int>();
            var filtered = new List<(int Start, int End)>();
            foreach (var span in ordered)
            {
                if (!seen.Contains(span.Start) && !seen.Contains(span.End - 1))
                {
                    filtered.Add(span);
                }
                for (var t = span.Start; t < span.End; t++)
                {
                    seen.Add(t);
                }
            }

            foreach (var span in filtered.OrderByDescending(s => s.Start))
            {
                var first = tokens[span.Start];
                var last = tokens[span.End - 1];
                var spanText = text.Substring(first.Idx, last.Idx + last.Text.Length - first.Idx);
                if (!_specials.TryGetValue(spanText, out var rule))
                {
                    continue;
                }

                var replacement = new List<Token>();
                var offset = 0;
                foreach (var orth in rule)
                {
                    replacement.Add(new Token(orth, first.Idx + offset, false));
                    offset += orth.Length;
                }
                replacement[replacement.Count - 1].Spacy = last.Spacy;
                tokens.RemoveRange(span.Start, span.End - span.Start);
                tokens.InsertRange(span.Start, replacement);
            }
        }
    }
}
