using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Microsoft.Recognizers.Text;
using Microsoft.Recognizers.Text.DateTime;

namespace Openlayer.Guardrails.Nlp
{
    /// <summary>A named entity after mapping to a Presidio entity type.</summary>
    public sealed class NlpEntity
    {
        public NlpEntity(string entityType, int start, int end, double score, string source)
        {
            EntityType = entityType;
            Start = start;
            End = end;
            Score = score;
            Source = source;
        }

        public string EntityType { get; }

        public int Start { get; }

        public int End { get; }

        public double Score { get; }

        /// <summary>Which model found the entity, for example <c>datetime</c> or the NER model's type name.</summary>
        public string Source { get; }
    }

    /// <summary>
    /// Everything the analyzer needs from the NLP pipeline. Mirrors
    /// <c>presidio_analyzer.nlp_engine.NlpArtifacts</c>: tokens and their offsets, lemmas, the
    /// keyword list that context enhancement searches, and named entities.
    /// </summary>
    public sealed class NlpArtifacts
    {
        public NlpArtifacts(IReadOnlyList<Token> tokens, IReadOnlyList<string> lemmas, IReadOnlyList<NlpEntity> entities)
        {
            Tokens = tokens;
            TokenIndices = tokens.Select(t => t.Idx).ToList();
            Lemmas = lemmas;
            Entities = entities;
            Keywords = BuildKeywords(lemmas);
        }

        public IReadOnlyList<Token> Tokens { get; }

        public IReadOnlyList<int> TokenIndices { get; }

        public IReadOnlyList<string> Lemmas { get; }

        /// <summary>Lower-cased lemmas that are not stop words, punctuation, <c>-PRON-</c> or <c>be</c>.</summary>
        public IReadOnlyList<string> Keywords { get; }

        public IReadOnlyList<NlpEntity> Entities { get; }

        /// <summary><c>NlpArtifacts.set_keywords</c>.</summary>
        private static List<string> BuildKeywords(IReadOnlyList<string> lemmas)
        {
            var keywords = new List<string>();
            foreach (var k in lemmas)
            {
                if (EnglishLexicon.IsStopWord(k) || EnglishLexicon.IsPunct(k) || k == "-PRON-" || k == "be")
                {
                    continue;
                }
                keywords.AddRange(k.ToLowerInvariant().Split(':'));
            }
            return keywords;
        }
    }

    /// <summary>Produces <see cref="NlpArtifacts"/> for a text.</summary>
    public interface INlpEngine
    {
        NlpArtifacts Process(string text);

        /// <summary>The Presidio entity types this engine's NER can produce.</summary>
        IReadOnlyCollection<string> SupportedEntities { get; }
    }

    /// <summary>Options for <see cref="NlpEngine"/>.</summary>
    public sealed class NlpEngineOptions
    {
        /// <summary>
        /// Named-entity model for <c>PERSON</c>, <c>LOCATION</c>, <c>ORGANIZATION</c> and so on. The
        /// <c>Openlayer.Guardrails.Onnx</c> package provides <c>BertNerModel</c>. Without one,
        /// those entity types are not detected.
        /// </summary>
        public INerModel? NerModel { get; set; }

        /// <summary>
        /// Detect <c>DATE_TIME</c> entities ("yesterday", "next Monday at 3pm") with
        /// Microsoft.Recognizers.Text, standing in for spaCy's <c>DATE</c>/<c>TIME</c> labels.
        /// Default <c>true</c>.
        /// </summary>
        public bool DetectDateTime { get; set; } = true;

        /// <summary>Score reported for NER results. Presidio reports 0.85 for every spaCy entity.</summary>
        public double NerScore { get; set; } = 0.85;
    }

    /// <summary>
    /// The English NLP pipeline: spaCy's tokenizer (ported), a lemma lookup table, spaCy's stop
    /// words, and pluggable NER. Stands in for Presidio's <c>SpacyNlpEngine</c>.
    /// </summary>
    public sealed class NlpEngine : INlpEngine
    {
        /// <summary>Presidio's <c>MODEL_TO_PRESIDIO_ENTITY_MAPPING</c>.</summary>
        public static readonly IReadOnlyDictionary<string, string> ModelToPresidioEntityMapping = new Dictionary<string, string>
        {
            ["PER"] = "PERSON",
            ["PERSON"] = "PERSON",
            ["LOC"] = "LOCATION",
            ["LOCATION"] = "LOCATION",
            ["GPE"] = "LOCATION",
            ["ORG"] = "ORGANIZATION",
            ["DATE"] = "DATE_TIME",
            ["TIME"] = "DATE_TIME",
            ["NORP"] = "NRP",
            ["AGE"] = "AGE",
            ["ID"] = "ID",
            ["EMAIL"] = "EMAIL",
            ["PATIENT"] = "PERSON",
            ["STAFF"] = "PERSON",
            ["HOSP"] = "ORGANIZATION",
            ["PATORG"] = "ORGANIZATION",
            ["PHONE"] = "PHONE_NUMBER",
            ["HCW"] = "PERSON",
            ["HOSPITAL"] = "ORGANIZATION",
        };

        private readonly NlpEngineOptions _options;
        private readonly Lazy<IModel?> _dateTime;

        public NlpEngine(NlpEngineOptions? options = null)
        {
            _options = options ?? new NlpEngineOptions();
            _dateTime = new Lazy<IModel?>(() => _options.DetectDateTime
                ? new DateTimeRecognizer(Culture.English, DateTimeOptions.None).GetDateTimeModel()
                : null);
        }

        public IReadOnlyCollection<string> SupportedEntities => ModelToPresidioEntityMapping.Values.Distinct().ToList();

        public NlpArtifacts Process(string text)
        {
            var tokens = SpacyTokenizer.English.Tokenize(text);
            var lemmas = tokens.Select(t => EnglishLexicon.Lemmatize(t.Text)).ToList();

            var entities = new List<NlpEntity>();
            if (_dateTime.Value != null)
            {
                foreach (var r in _dateTime.Value.Parse(text))
                {
                    // ModelResult.End is inclusive.
                    if (IsStandaloneDate(text, r.Start, r.End + 1))
                    {
                        entities.Add(new NlpEntity("DATE_TIME", r.Start, r.End + 1, _options.NerScore, "datetime"));
                    }
                }
            }

            if (_options.NerModel != null)
            {
                // Presidio's HuggingFaceTokenPipe: align each prediction to whole spaCy tokens
                // (doc.char_span(..., alignment_mode="expand")) and skip one that starts before
                // the previous prediction ended.
                var previousEnd = 0;
                foreach (var e in _options.NerModel.Recognize(text))
                {
                    var span = CharSpanExpand(tokens, e.Start, e.End);
                    if (span == null || span.Value.Start < previousEnd)
                    {
                        continue;
                    }
                    previousEnd = e.End;
                    if (ModelToPresidioEntityMapping.TryGetValue(e.Label, out var mapped))
                    {
                        entities.Add(new NlpEntity(mapped, span.Value.Start, span.Value.End, _options.NerScore, _options.NerModel.GetType().Name));
                    }
                }
            }

            return new NlpArtifacts(tokens, lemmas, entities);
        }

        /// <summary>spaCy's <c>Doc.char_span(start, end, alignment_mode="expand")</c>.</summary>
        internal static (int Start, int End)? CharSpanExpand(IReadOnlyList<Token> tokens, int start, int end)
        {
            int ByChar(int c)
            {
                for (var i = 0; i < tokens.Count; i++)
                {
                    if (tokens[i].Idx <= c && c < tokens[i].Idx + tokens[i].Text.Length + (tokens[i].Spacy ? 1 : 0))
                    {
                        return i;
                    }
                }
                return -1;
            }

            var first = -1;
            var last = -1;
            for (var i = 0; i < tokens.Count; i++)
            {
                if (tokens[i].Idx == start) first = i;
                if (tokens[i].Idx + tokens[i].Text.Length == end) last = i;
            }
            if (first < 0) first = ByChar(start);
            if (last < 0) last = ByChar(end - 1);
            if (first < 0 || last < 0 || last < first)
            {
                return null;
            }
            return (tokens[first].Idx, tokens[last].Idx + tokens[last].Text.Length);
        }

        /// <summary>
        /// Drop date/time hits that are fragments of something else. Microsoft.Recognizers.Text
        /// reads <c>1/24</c> in <c>10.0.0.1/24</c>, <c>2001</c> in an IPv6 address and the middle
        /// group of a dashed IMEI as dates, and bare numbers such as <c>123456</c> or <c>12</c> as
        /// dates or times. A span glued to an identifier, or made only of digits (other than a
        /// four-digit year), is not reported.
        /// </summary>
        internal static bool IsStandaloneDate(string text, int start, int end)
        {
            static bool Glue(char c) => char.IsLetterOrDigit(c) || c == '.' || c == ':' || c == '/' || c == '-' || c == '#' || c == '_' || c == '@';
            if (start > 0 && Glue(text[start - 1]))
            {
                return false;
            }
            if (end < text.Length && Glue(text[end]) && !(text[end] == '.' && (end + 1 == text.Length || !char.IsLetterOrDigit(text[end + 1]))))
            {
                return false;
            }
            var span = text.Substring(start, end - start);
            return !span.All(char.IsDigit) || span.Length == 4;
        }
    }

    /// <summary>English lexical attributes: spaCy's stop words, <c>is_punct</c> and a lemma table.</summary>
    public static class EnglishLexicon
    {
        private static readonly Lazy<HashSet<string>> StopWords = new Lazy<HashSet<string>>(() =>
        {
            using var doc = ResourceLoader.LoadJson("spacy_en_tokenizer.json.gz");
            return new HashSet<string>(doc.RootElement.GetProperty("stop_words").EnumerateArray().Select(e => e.GetString()!), StringComparer.Ordinal);
        });

        private static readonly Lazy<(Dictionary<string, string> Lookup, HashSet<string> Nouns)> Lemmas = new Lazy<(Dictionary<string, string>, HashSet<string>)>(() =>
        {
            using var doc = ResourceLoader.LoadJson("en_lemma_lookup.json.gz");
            var table = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var p in doc.RootElement.GetProperty("lookup").EnumerateObject())
            {
                table[p.Name] = p.Value.GetString()!;
            }
            var nouns = new HashSet<string>(doc.RootElement.GetProperty("noun_index").EnumerateArray().Select(e => e.GetString()!), StringComparer.Ordinal);
            return (table, nouns);
        });

        /// <summary>spaCy's <c>is_stop</c>: the lower-cased word is in <c>STOP_WORDS</c>.</summary>
        public static bool IsStopWord(string word) => StopWords.Value.Contains(word.ToLowerInvariant());

        /// <summary>spaCy's <c>is_punct</c>: every character is in a Unicode <c>P*</c> category (true for "").</summary>
        public static bool IsPunct(string word)
        {
            for (var i = 0; i < word.Length; i++)
            {
                var category = CharUnicodeInfo.GetUnicodeCategory(word, i);
                if (char.IsHighSurrogate(word[i]))
                {
                    i++;
                }
                switch (category)
                {
                    case UnicodeCategory.ConnectorPunctuation:
                    case UnicodeCategory.DashPunctuation:
                    case UnicodeCategory.OpenPunctuation:
                    case UnicodeCategory.ClosePunctuation:
                    case UnicodeCategory.InitialQuotePunctuation:
                    case UnicodeCategory.FinalQuotePunctuation:
                    case UnicodeCategory.OtherPunctuation:
                        continue;
                    default:
                        return false;
                }
            }
            return true;
        }

        /// <summary>
        /// A lookup lemmatizer over spaCy's <c>en_lemma_lookup</c> table. spaCy's trained pipelines
        /// use a POS-aware rule lemmatizer; without POS tags, a noun that the table would turn
        /// into a non-noun keeps its form ("number", not "numb"). On the parity corpus this
        /// agrees with <c>en_core_web_lg</c> on 98.6% of content words.
        /// </summary>
        public static string Lemmatize(string word)
        {
            var (lookup, nouns) = Lemmas.Value;
            var lower = word.ToLowerInvariant();
            if (!lookup.TryGetValue(word, out var lemma) && !lookup.TryGetValue(lower, out lemma))
            {
                return word;
            }
            return nouns.Contains(lower) && lemma.ToLowerInvariant() != lower && !nouns.Contains(lemma.ToLowerInvariant()) ? word : lemma;
        }
    }
}
