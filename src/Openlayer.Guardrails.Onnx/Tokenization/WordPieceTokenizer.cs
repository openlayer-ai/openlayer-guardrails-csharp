using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;

namespace Openlayer.Guardrails.Onnx.Tokenization
{
    /// <summary>
    /// A BERT WordPiece tokenizer that reproduces the HuggingFace fast tokenizer
    /// (<c>BertNormalizer</c> + <c>BertPreTokenizer</c> + <c>WordPiece</c>) token for token,
    /// including the offset mapping back into the original string.
    /// </summary>
    /// <remarks>
    /// Configuration is read from <c>tokenizer.json</c>, which is what the Python pipelines use.
    /// Literal special-token strings in the input (for example the text "[SEP]") are tokenized as
    /// ordinary text; the HF tokenizer would match them as added tokens.
    /// </remarks>
    internal sealed class WordPieceTokenizer : ISequenceTokenizer
    {
        private readonly Dictionary<string, int> _vocab;
        private readonly Dictionary<int, string> _idToToken;
        private readonly string _unkToken;
        private readonly int _unkId;
        private readonly string _prefix;
        private readonly int _maxInputCharsPerWord;
        private readonly bool _cleanText;
        private readonly bool _handleChineseChars;
        private readonly bool _stripAccents;
        private readonly bool _lowercase;

        private WordPieceTokenizer(
            Dictionary<string, int> vocab,
            string unkToken,
            string prefix,
            int maxInputCharsPerWord,
            bool cleanText,
            bool handleChineseChars,
            bool stripAccents,
            bool lowercase,
            string clsToken,
            string sepToken)
        {
            _vocab = vocab;
            _idToToken = new Dictionary<int, string>(vocab.Count);
            foreach (var entry in vocab)
            {
                _idToToken[entry.Value] = entry.Key;
            }
            _unkToken = unkToken;
            _unkId = vocab[unkToken];
            _prefix = prefix;
            _maxInputCharsPerWord = maxInputCharsPerWord;
            _cleanText = cleanText;
            _handleChineseChars = handleChineseChars;
            _stripAccents = stripAccents;
            _lowercase = lowercase;
            ClsId = vocab[clsToken];
            SepId = vocab[sepToken];
        }

        public int ClsId { get; }

        public int SepId { get; }

        public int UnkId => _unkId;

        /// <summary>The vocabulary string of <paramref name="id"/> (<c>convert_ids_to_tokens</c>).</summary>
        public string IdToToken(int id) => _idToToken.TryGetValue(id, out var token) ? token : _unkToken;

        /// <summary>Load from a HuggingFace <c>tokenizer.json</c> whose model is <c>WordPiece</c>.</summary>
        public static WordPieceTokenizer FromTokenizerJson(string path)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var root = doc.RootElement;
            var model = root.GetProperty("model");
            if (model.GetProperty("type").GetString() != "WordPiece")
            {
                throw new NotSupportedException($"{path}: expected a WordPiece model, got {model.GetProperty("type").GetString()}");
            }

            var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var entry in model.GetProperty("vocab").EnumerateObject())
            {
                vocab[entry.Name] = entry.Value.GetInt32();
            }

            bool cleanText = true, handleChinese = true, lowercase = false;
            bool? strip = null;
            if (root.TryGetProperty("normalizer", out var normalizer) && normalizer.ValueKind == JsonValueKind.Object)
            {
                if (normalizer.GetProperty("type").GetString() != "BertNormalizer")
                {
                    throw new NotSupportedException($"{path}: expected a BertNormalizer");
                }
                cleanText = normalizer.GetProperty("clean_text").GetBoolean();
                handleChinese = normalizer.GetProperty("handle_chinese_chars").GetBoolean();
                lowercase = normalizer.GetProperty("lowercase").GetBoolean();
                var s = normalizer.GetProperty("strip_accents");
                strip = s.ValueKind == JsonValueKind.Null ? (bool?)null : s.GetBoolean();
            }

            string cls = "[CLS]", sep = "[SEP]";
            if (root.TryGetProperty("post_processor", out var post) && post.ValueKind == JsonValueKind.Object
                && post.TryGetProperty("special_tokens", out var specials))
            {
                foreach (var special in specials.EnumerateObject())
                {
                    if (special.Name.IndexOf("CLS", StringComparison.OrdinalIgnoreCase) >= 0)
                    {
                        cls = special.Name;
                    }
                    else if (special.Name.IndexOf("SEP", StringComparison.OrdinalIgnoreCase) >= 0)
                    {
                        sep = special.Name;
                    }
                }
            }

            return new WordPieceTokenizer(
                vocab,
                model.GetProperty("unk_token").GetString()!,
                model.TryGetProperty("continuing_subword_prefix", out var p) ? p.GetString()! : "##",
                model.TryGetProperty("max_input_chars_per_word", out var m) ? m.GetInt32() : 100,
                cleanText,
                handleChinese,
                // BertNormalizer: strip_accents defaults to the value of lowercase.
                strip ?? lowercase,
                lowercase,
                cls,
                sep);
        }

        public IReadOnlyList<TokenSpan> Tokenize(string text)
        {
            var (normalized, origStart, origEnd) = Normalize(text);
            var tokens = new List<TokenSpan>();
            var i = 0;
            while (i < normalized.Length)
            {
                var cpLength = char.IsHighSurrogate(normalized[i]) && i + 1 < normalized.Length ? 2 : 1;
                if (normalized[i] == ' ' || char.IsWhiteSpace(normalized, i))
                {
                    i += cpLength;
                    continue;
                }

                if (IsBertPunctuation(normalized, i))
                {
                    AddWord(normalized, i, i + cpLength, origStart, origEnd, tokens);
                    i += cpLength;
                    continue;
                }

                var start = i;
                while (i < normalized.Length)
                {
                    var len = char.IsHighSurrogate(normalized[i]) && i + 1 < normalized.Length ? 2 : 1;
                    if (char.IsWhiteSpace(normalized, i) || IsBertPunctuation(normalized, i))
                    {
                        break;
                    }
                    i += len;
                }
                AddWord(normalized, start, i, origStart, origEnd, tokens);
            }
            return tokens;
        }

        private void AddWord(string normalized, int start, int end, int[] origStart, int[] origEnd, List<TokenSpan> tokens)
        {
            var word = normalized.Substring(start, end - start);
            var boundaries = CodePointBoundaries(word);
            var charCount = boundaries.Count - 1;
            if (charCount > _maxInputCharsPerWord)
            {
                tokens.Add(new TokenSpan(_unkId, origStart[start], origEnd[end - 1]));
                return;
            }

            var pieces = new List<TokenSpan>();
            var b = 0;
            while (b < charCount)
            {
                var e = charCount;
                var found = -1;
                while (b < e)
                {
                    var piece = word.Substring(boundaries[b], boundaries[e] - boundaries[b]);
                    if (b > 0)
                    {
                        piece = _prefix + piece;
                    }
                    if (_vocab.TryGetValue(piece, out var id))
                    {
                        found = id;
                        break;
                    }
                    e--;
                }

                if (found < 0)
                {
                    tokens.Add(new TokenSpan(_unkId, origStart[start], origEnd[end - 1]));
                    return;
                }

                pieces.Add(new TokenSpan(found, origStart[start + boundaries[b]], origEnd[start + boundaries[e] - 1]));
                b = e;
            }
            tokens.AddRange(pieces);
        }

        private static List<int> CodePointBoundaries(string s)
        {
            var result = new List<int> { 0 };
            var i = 0;
            while (i < s.Length)
            {
                i += char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]) ? 2 : 1;
                result.Add(i);
            }
            return result;
        }

        /// <summary>BertNormalizer, tracking the original span of every output UTF-16 unit.</summary>
        private (string Text, int[] OrigStart, int[] OrigEnd) Normalize(string text)
        {
            var sb = new StringBuilder(text.Length);
            var starts = new List<int>(text.Length);
            var ends = new List<int>(text.Length);

            void Emit(string s, int from, int to)
            {
                foreach (var ch in s)
                {
                    sb.Append(ch);
                    starts.Add(from);
                    ends.Add(to);
                }
            }

            var i = 0;
            while (i < text.Length)
            {
                var isPair = char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]);
                var len = isPair ? 2 : 1;
                var cp = isPair ? char.ConvertToUtf32(text[i], text[i + 1]) : text[i];
                var unit = text.Substring(i, len);

                if (_cleanText)
                {
                    if (cp == 0 || cp == 0xFFFD || IsControl(text, i, cp))
                    {
                        i += len;
                        continue;
                    }
                    if (IsWhitespace(text, i, cp))
                    {
                        unit = " ";
                    }
                }

                if (_handleChineseChars && IsChineseChar(cp))
                {
                    unit = " " + unit + " ";
                }

                if (_stripAccents)
                {
                    var decomposed = unit.Normalize(NormalizationForm.FormD);
                    var kept = new StringBuilder(decomposed.Length);
                    for (var k = 0; k < decomposed.Length; k++)
                    {
                        if (CharUnicodeInfo.GetUnicodeCategory(decomposed, k) != UnicodeCategory.NonSpacingMark)
                        {
                            kept.Append(decomposed[k]);
                        }
                    }
                    unit = kept.ToString();
                }

                if (_lowercase)
                {
                    unit = unit.ToLowerInvariant();
                }

                Emit(unit, i, i + len);
                i += len;
            }

            return (sb.ToString(), starts.ToArray(), ends.ToArray());
        }

        /// <summary>HF <c>is_control</c>: Unicode "other" categories, except tab, newline and carriage return.</summary>
        private static bool IsControl(string s, int index, int cp)
        {
            if (cp == '\t' || cp == '\n' || cp == '\r')
            {
                return false;
            }
            var category = CharUnicodeInfo.GetUnicodeCategory(s, index);
            return category == UnicodeCategory.Control
                || category == UnicodeCategory.Format
                || category == UnicodeCategory.PrivateUse
                || category == UnicodeCategory.OtherNotAssigned
                || category == UnicodeCategory.Surrogate;
        }

        private static bool IsWhitespace(string s, int index, int cp) =>
            cp == '\t' || cp == '\n' || cp == '\r' || (cp <= 0xFFFF && char.IsWhiteSpace(s, index));

        private static bool IsBertPunctuation(string s, int index)
        {
            var c = s[index];
            if (c < 128)
            {
                return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
            }
            switch (CharUnicodeInfo.GetUnicodeCategory(s, index))
            {
                case UnicodeCategory.ConnectorPunctuation:
                case UnicodeCategory.DashPunctuation:
                case UnicodeCategory.OpenPunctuation:
                case UnicodeCategory.ClosePunctuation:
                case UnicodeCategory.InitialQuotePunctuation:
                case UnicodeCategory.FinalQuotePunctuation:
                case UnicodeCategory.OtherPunctuation:
                    return true;
                default:
                    return false;
            }
        }

        private static bool IsChineseChar(int cp) =>
            (cp >= 0x4E00 && cp <= 0x9FFF)
            || (cp >= 0x3400 && cp <= 0x4DBF)
            || (cp >= 0x20000 && cp <= 0x2A6DF)
            || (cp >= 0x2A700 && cp <= 0x2B73F)
            || (cp >= 0x2B740 && cp <= 0x2B81F)
            || (cp >= 0x2B920 && cp <= 0x2CEAF)
            || (cp >= 0xF900 && cp <= 0xFAFF)
            || (cp >= 0x2F800 && cp <= 0x2FA1F);
    }
}
