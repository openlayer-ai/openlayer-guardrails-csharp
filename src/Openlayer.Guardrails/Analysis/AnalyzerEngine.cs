using System;
using System.Collections.Generic;
using System.Linq;
using Openlayer.Guardrails.Nlp;

namespace Openlayer.Guardrails.Analysis
{
    /// <summary>
    /// Raises a result's score when one of its recognizer's context words appears near it.
    /// A port of Presidio's <c>LemmaContextAwareEnhancer</c>.
    /// </summary>
    public sealed class LemmaContextAwareEnhancer
    {
        public LemmaContextAwareEnhancer(
            double contextSimilarityFactor = 0.35,
            double minScoreWithContextSimilarity = 0.4,
            int contextPrefixCount = 5,
            int contextSuffixCount = 0,
            bool wholeWordMatching = false)
        {
            ContextSimilarityFactor = contextSimilarityFactor;
            MinScoreWithContextSimilarity = minScoreWithContextSimilarity;
            ContextPrefixCount = contextPrefixCount;
            ContextSuffixCount = contextSuffixCount;
            WholeWordMatching = wholeWordMatching;
        }

        public double ContextSimilarityFactor { get; }

        public double MinScoreWithContextSimilarity { get; }

        public int ContextPrefixCount { get; }

        public int ContextSuffixCount { get; }

        /// <summary>Presidio's <c>context_matching_mode="whole_word"</c>; the default is substring.</summary>
        public bool WholeWordMatching { get; }

        public List<RecognizerResult> Enhance(string text, IEnumerable<RecognizerResult> rawResults, NlpArtifacts? nlpArtifacts, IReadOnlyList<EntityRecognizer> recognizers, IReadOnlyList<string>? context)
        {
            var results = rawResults.Select(r => r.Copy()).ToList();
            var byId = recognizers.ToDictionary(r => r.Id);
            var extraContext = context?.Select(w => w.ToLowerInvariant()).ToList() ?? new List<string>();
            if (nlpArtifacts == null)
            {
                return results;
            }

            foreach (var result in results)
            {
                if (result.RecognizerId == null || !byId.TryGetValue(result.RecognizerId, out var recognizer))
                {
                    continue;
                }
                if (recognizer.Context.Count == 0)
                {
                    continue;
                }

                var word = text.Substring(result.Start, result.End - result.Start);
                var surrounding = ExtractSurroundingWords(nlpArtifacts, word, result.Start);
                surrounding.AddRange(extraContext);
                if (FindSupportiveWord(surrounding, recognizer.Context) != string.Empty)
                {
                    result.Score += ContextSimilarityFactor;
                    result.Score = Math.Max(result.Score, MinScoreWithContextSimilarity);
                    result.Score = Math.Min(result.Score, EntityRecognizer.MaxScore);
                }
            }
            return results;
        }

        private string FindSupportiveWord(List<string> contextList, IReadOnlyList<string> recognizerContext)
        {
            foreach (var predefined in recognizerContext)
            {
                var p = predefined.ToLowerInvariant();
                var found = WholeWordMatching
                    ? contextList.Any(k => p == k.ToLowerInvariant())
                    : contextList.Any(k => k.ToLowerInvariant().Contains(p));
                if (found)
                {
                    return predefined;
                }
            }
            return string.Empty;
        }

        private List<string> ExtractSurroundingWords(NlpArtifacts artifacts, string word, int start)
        {
            if (artifacts.Tokens.Count == 0)
            {
                return new List<string> { string.Empty };
            }

            var tokenIndex = FindIndexOfMatchToken(word, start, artifacts.Tokens, artifacts.TokenIndices);
            var keywords = new HashSet<string>(artifacts.Keywords, StringComparer.Ordinal);
            var words = new List<string>();
            words.AddRange(AddNWords(tokenIndex, ContextPrefixCount, artifacts.Lemmas, keywords, backward: true));
            words.AddRange(AddNWords(tokenIndex, ContextSuffixCount, artifacts.Lemmas, keywords, backward: false));
            return words.Distinct().ToList();
        }

        private static int FindIndexOfMatchToken(string word, int start, IReadOnlyList<Token> tokens, IReadOnlyList<int> indices)
        {
            for (var i = 0; i < tokens.Count; i++)
            {
                if (indices[i] == start || start < indices[i] + tokens[i].Text.Length)
                {
                    return i;
                }
            }
            throw new InvalidOperationException($"Did not find word '{word}' in the list of tokens although it is expected to be found");
        }

        private static List<string> AddNWords(int index, int nWords, IReadOnlyList<string> lemmas, HashSet<string> keywords, bool backward)
        {
            var i = index;
            var words = new List<string>();
            var remaining = nWords + 1;
            while (i >= 0 && i < lemmas.Count && remaining > 0)
            {
                var lower = lemmas[i].ToLowerInvariant();
                if (keywords.Contains(lower))
                {
                    words.Add(lower);
                    remaining--;
                }
                i = backward ? i - 1 : i + 1;
            }
            return words;
        }
    }

    /// <summary>
    /// Turns the NLP engine's named entities into results. A port of Presidio's
    /// <c>SpacyRecognizer</c>.
    /// </summary>
    public sealed class NlpEntityRecognizer : EntityRecognizer
    {
        public static readonly IReadOnlyList<string> DefaultEntities = new[] { "DATE_TIME", "NRP", "LOCATION", "PERSON", "ORGANIZATION" };

        public NlpEntityRecognizer(IReadOnlyList<string>? supportedEntities = null)
            : base(supportedEntities ?? DefaultEntities, "SpacyRecognizer")
        {
        }

        public override List<RecognizerResult> Analyze(string text, IReadOnlyCollection<string> entities, NlpArtifacts? nlpArtifacts)
        {
            var results = new List<RecognizerResult>();
            if (nlpArtifacts == null)
            {
                return results;
            }
            foreach (var e in nlpArtifacts.Entities)
            {
                if (!entities.Contains(e.EntityType) || !SupportedEntities.Contains(e.EntityType))
                {
                    continue;
                }
                results.Add(NewResult(e.EntityType, e.Start, e.End, e.Score));
            }
            return results;
        }
    }

    /// <summary>
    /// Runs recognizers over a text. A port of Presidio's <c>AnalyzerEngine.analyze</c>:
    /// NLP, recognizers, context enhancement, low-score removal, then duplicate removal.
    /// </summary>
    public sealed class AnalyzerEngine
    {
        public AnalyzerEngine(INlpEngine nlpEngine, IEnumerable<EntityRecognizer> recognizers, LemmaContextAwareEnhancer? contextEnhancer = null, double defaultScoreThreshold = 0)
        {
            NlpEngine = nlpEngine;
            Recognizers = recognizers.ToList();
            ContextEnhancer = contextEnhancer ?? new LemmaContextAwareEnhancer();
            DefaultScoreThreshold = defaultScoreThreshold;
        }

        public INlpEngine NlpEngine { get; }

        /// <summary>The registry, in registration order.</summary>
        public List<EntityRecognizer> Recognizers { get; }

        public LemmaContextAwareEnhancer ContextEnhancer { get; }

        public double DefaultScoreThreshold { get; }

        public List<RecognizerResult> Analyze(string text, IReadOnlyCollection<string>? entities = null, IReadOnlyList<string>? context = null, NlpArtifacts? nlpArtifacts = null)
        {
            var recognizers = entities == null
                ? Recognizers.ToList()
                : Recognizers.Where(r => r.SupportedEntities.Any(entities.Contains)).ToList();
            var requested = entities ?? Recognizers.SelectMany(r => r.SupportedEntities).Distinct().ToList();

            nlpArtifacts ??= NlpEngine.Process(text);

            var raw = new List<RecognizerResult>();
            foreach (var recognizer in recognizers)
            {
                var current = recognizer.Analyze(text, requested, nlpArtifacts);
                foreach (var r in current)
                {
                    r.RecognizerId ??= recognizer.Id;
                    r.RecognizerName ??= recognizer.Name;
                }
                raw.AddRange(current);
            }

            // AnalyzerEngine._enhance_using_context groups results by recognizer first.
            var grouped = recognizers.SelectMany(rec => raw.Where(r => r.RecognizerId == rec.Id)).ToList();
            var enhanced = ContextEnhancer.Enhance(text, grouped, nlpArtifacts, recognizers, context);
            var kept = enhanced.Where(r => r.Score >= DefaultScoreThreshold).ToList();
            return EntityRecognizer.RemoveDuplicates(kept);
        }
    }
}
