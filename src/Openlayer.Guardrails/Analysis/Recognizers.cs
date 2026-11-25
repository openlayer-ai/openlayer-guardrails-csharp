using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using Openlayer.Guardrails.Nlp;

namespace Openlayer.Guardrails.Analysis
{
    /// <summary>One detection. Mirrors <c>presidio_analyzer.RecognizerResult</c>.</summary>
    public sealed class RecognizerResult
    {
        public RecognizerResult(string entityType, int start, int end, double score, string? recognizerId = null, string? recognizerName = null)
        {
            EntityType = entityType;
            Start = start;
            End = end;
            Score = score;
            RecognizerId = recognizerId;
            RecognizerName = recognizerName;
        }

        public string EntityType { get; }

        /// <summary>Start offset in the analyzed text, in UTF-16 code units.</summary>
        public int Start { get; internal set; }

        /// <summary>End offset, exclusive.</summary>
        public int End { get; internal set; }

        public double Score { get; internal set; }

        internal string? RecognizerId { get; set; }

        /// <summary>Name of the recognizer that produced the result.</summary>
        public string? RecognizerName { get; internal set; }

        internal RecognizerResult Copy() => new RecognizerResult(EntityType, Start, End, Score, RecognizerId, RecognizerName);

        public bool ContainedIn(RecognizerResult other) => Start >= other.Start && End <= other.End;

        public bool Contains(RecognizerResult other) => Start <= other.Start && End >= other.End;

        public bool EqualIndices(RecognizerResult other) => Start == other.Start && End == other.End;

        public int Intersects(RecognizerResult other)
        {
            if (End < other.Start || other.End < Start)
            {
                return 0;
            }
            return Math.Min(End, other.End) - Math.Max(Start, other.Start);
        }

        /// <summary>Python equality: same span, type and score.</summary>
        internal bool SameAs(RecognizerResult other) =>
            EqualIndices(other) && EntityType == other.EntityType && Score.Equals(other.Score);

        public override string ToString() => $"type: {EntityType}, start: {Start}, end: {End}, score: {Score}";
    }

    /// <summary>A named regex with a base score. Mirrors <c>presidio_analyzer.Pattern</c>.</summary>
    public sealed class Pattern
    {
        public Pattern(string name, string regex, double score)
        {
            if (score < 0 || score > 1)
            {
                throw new ArgumentOutOfRangeException(nameof(score), $"Invalid score: {score}. Score should be between 0 and 1");
            }
            Name = name;
            Regex = regex;
            Score = score;
        }

        public string Name { get; }

        public string Regex { get; }

        public double Score { get; }
    }

    /// <summary>Base class of all recognizers. Mirrors <c>presidio_analyzer.EntityRecognizer</c>.</summary>
    public abstract class EntityRecognizer
    {
        public const double MinScore = 0;
        public const double MaxScore = 1.0;

        private static long _nextId;

        protected EntityRecognizer(IReadOnlyList<string> supportedEntities, string? name = null, IReadOnlyList<string>? context = null)
        {
            SupportedEntities = supportedEntities;
            Name = name ?? GetType().Name;
            Context = context ?? Array.Empty<string>();
            Id = $"{Name}_{Interlocked.Increment(ref _nextId)}";
        }

        public IReadOnlyList<string> SupportedEntities { get; }

        public string Name { get; }

        public string Id { get; }

        /// <summary>Words that raise a result's score when they appear near it.</summary>
        public IReadOnlyList<string> Context { get; protected set; }

        public abstract List<RecognizerResult> Analyze(string text, IReadOnlyCollection<string> entities, NlpArtifacts? nlpArtifacts);

        /// <summary>
        /// Presidio's <c>remove_duplicates</c>: per entity type, drop results that are contained in
        /// a result with an equal or higher score, and drop zero scores.
        /// </summary>
        public static List<RecognizerResult> RemoveDuplicates(IEnumerable<RecognizerResult> results)
        {
            // list(set(results)): Python dedupes on (start, end, score, entity_type).
            var unique = new List<RecognizerResult>();
            foreach (var r in results)
            {
                if (!unique.Any(u => u.SameAs(r)))
                {
                    unique.Add(r);
                }
            }

            var sorted = unique
                .OrderBy(r => r.EntityType, StringComparer.Ordinal)
                .ThenBy(r => r.Start)
                .ThenBy(r => -(r.End - r.Start))
                .ThenBy(r => -r.Score)
                .ToList();

            var filtered = new List<RecognizerResult>();
            foreach (var group in GroupConsecutive(sorted))
            {
                var active = new List<RecognizerResult>();
                foreach (var result in group)
                {
                    if (result.Score == 0)
                    {
                        continue;
                    }

                    active = active.Where(f => f.End >= result.Start).ToList();
                    var keep = true;
                    foreach (var f in active)
                    {
                        if (result.ContainedIn(f) && result.Score <= f.Score)
                        {
                            keep = false;
                            break;
                        }
                    }

                    if (keep)
                    {
                        filtered.Add(result);
                        active.Add(result);
                    }
                }
            }

            return filtered
                .OrderBy(r => -r.Score)
                .ThenBy(r => r.Start)
                .ThenBy(r => -(r.End - r.Start))
                .ToList();
        }

        private static IEnumerable<List<RecognizerResult>> GroupConsecutive(List<RecognizerResult> sorted)
        {
            var current = new List<RecognizerResult>();
            foreach (var r in sorted)
            {
                if (current.Count > 0 && current[0].EntityType != r.EntityType)
                {
                    yield return current;
                    current = new List<RecognizerResult>();
                }
                current.Add(r);
            }
            if (current.Count > 0)
            {
                yield return current;
            }
        }

        public static string SanitizeValue(string text, IEnumerable<(string Search, string Replacement)> pairs)
        {
            foreach (var (search, replacement) in pairs)
            {
                text = text.Replace(search, replacement);
            }
            return text;
        }

        internal RecognizerResult NewResult(string entityType, int start, int end, double score) =>
            new RecognizerResult(entityType, start, end, score, Id, Name);
    }

    /// <summary>
    /// A regex-based recognizer. Mirrors <c>presidio_analyzer.PatternRecognizer</c>, including the
    /// validate/invalidate hooks: <see cref="ValidateResult"/> returning <c>true</c> forces the
    /// score to 1.0, <c>false</c> drops the match, <c>null</c> keeps the pattern score.
    /// </summary>
    public class PatternRecognizer : EntityRecognizer
    {
        /// <summary>Presidio's <c>re.DOTALL | re.MULTILINE | re.IGNORECASE</c>.</summary>
        public const PythonRegexFlags DefaultFlags = PythonRegexFlags.DotAll | PythonRegexFlags.Multiline | PythonRegexFlags.IgnoreCase;

        private readonly List<(Pattern Pattern, Regex Regex)> _compiled;

        public PatternRecognizer(
            string supportedEntity,
            IEnumerable<Pattern> patterns,
            string? name = null,
            IReadOnlyList<string>? context = null,
            PythonRegexFlags flags = DefaultFlags)
            : base(new[] { supportedEntity }, name, context)
        {
            Patterns = patterns.ToList();
            if (Patterns.Count == 0)
            {
                throw new ArgumentException("Pattern recognizer should be initialized with patterns", nameof(patterns));
            }
            Flags = flags;
            _compiled = Patterns.Select(p => (p, PythonRegex.Compile(p.Regex, flags))).ToList();
        }

        public IReadOnlyList<Pattern> Patterns { get; }

        public PythonRegexFlags Flags { get; }

        public virtual bool? ValidateResult(string patternText) => null;

        public virtual bool? InvalidateResult(string patternText) => null;

        public override List<RecognizerResult> Analyze(string text, IReadOnlyCollection<string> entities, NlpArtifacts? nlpArtifacts)
        {
            var results = new List<RecognizerResult>();
            foreach (var (pattern, regex) in _compiled)
            {
                foreach (Match match in regex.Matches(text))
                {
                    if (match.Length == 0)
                    {
                        continue;
                    }

                    var current = match.Value;
                    var score = pattern.Score;
                    var validation = ValidateResult(current);
                    if (validation.HasValue)
                    {
                        score = validation.Value ? MaxScore : MinScore;
                    }

                    var invalidation = InvalidateResult(current);
                    if (invalidation == true)
                    {
                        score = MinScore;
                    }

                    if (score > MinScore)
                    {
                        results.Add(NewResult(SupportedEntities[0], match.Index, match.Index + match.Length, score));
                    }
                }
            }
            return RemoveDuplicates(results);
        }
    }
}
