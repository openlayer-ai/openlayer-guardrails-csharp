using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Openlayer.Guardrails.Analysis;

namespace Openlayer.Guardrails.Anonymization
{
    /// <summary>Replaces one detected span. Mirrors a Presidio anonymizer <c>Operator</c>.</summary>
    public interface IAnonymizerOperator
    {
        string Operate(string text, string entityType);
    }

    /// <summary>Presidio's <c>replace</c> operator: a constant label, or <c>&lt;ENTITY_TYPE&gt;</c> when no label is set.</summary>
    public sealed class ReplaceOperator : IAnonymizerOperator
    {
        public ReplaceOperator(string? newValue = null)
        {
            NewValue = newValue;
        }

        public string? NewValue { get; }

        public string Operate(string text, string entityType) => string.IsNullOrEmpty(NewValue) ? $"<{entityType}>" : NewValue!;
    }

    /// <summary>
    /// A stable keyed pseudonym: the same identifier always yields the same token under the same
    /// key, so joins survive de-identification. A port of <c>openlayer_guardrails.pseudonymize</c>.
    /// </summary>
    public sealed class HmacPseudonymOperator : IAnonymizerOperator
    {
        /// <summary>Hex characters kept from the digest (64 bits).</summary>
        public const int DefaultTokenLength = 16;

        private readonly byte[] _key;

        public HmacPseudonymOperator(string key, string prefix = "ID", int length = DefaultTokenLength)
        {
            if (string.IsNullOrEmpty(key))
            {
                throw new ArgumentException(
                    "hmac_pseudonym requires a 'key'. Supply a secret via pseudonymKey and rotate it per retention window.", nameof(key));
            }
            if (length < 8 || length > 64)
            {
                throw new ArgumentOutOfRangeException(nameof(length), "pseudonym token length must be between 8 and 64 hex characters");
            }
            _key = Encoding.UTF8.GetBytes(key);
            Prefix = prefix;
            Length = length;
        }

        public string Prefix { get; }

        public int Length { get; }

        public string Operate(string text, string entityType) => Pseudonym.Token(text, _key, Prefix, Length);
    }

    /// <summary>Helpers shared with callers that join on pseudonyms outside a guardrail.</summary>
    public static class Pseudonym
    {
        /// <summary>Lower-case alphanumerics only, so formatting variants of one identifier hash the same.</summary>
        public static string NormalizeIdentifier(string text) =>
            new string(text.ToLowerInvariant().Where(char.IsLetterOrDigit).ToArray());

        /// <summary>The stable pseudonym for <paramref name="value"/> under <paramref name="key"/>: <c>&lt;PREFIX:hex&gt;</c>.</summary>
        public static string Token(string value, string key, string prefix = "ID", int length = HmacPseudonymOperator.DefaultTokenLength)
        {
            if (string.IsNullOrEmpty(key))
            {
                throw new ArgumentException("a non-empty key is required to derive a pseudonym", nameof(key));
            }
            return Token(value, Encoding.UTF8.GetBytes(key), prefix, length);
        }

        internal static string Token(string value, byte[] key, string prefix, int length)
        {
            using var hmac = new HMACSHA256(key);
            var digest = hmac.ComputeHash(Encoding.UTF8.GetBytes(NormalizeIdentifier(value)));
            var hex = new StringBuilder(digest.Length * 2);
            foreach (var b in digest)
            {
                hex.Append(b.ToString("x2"));
            }
            return $"<{prefix}:{hex.ToString().Substring(0, Math.Min(length, hex.Length))}>";
        }
    }

    /// <summary>
    /// Replaces detected spans in a text. A port of Presidio's <c>AnonymizerEngine.anonymize</c>
    /// with its defaults: <c>MERGE_SIMILAR_OR_CONTAINED</c> conflict resolution and merging of
    /// same-type entities separated only by spaces.
    /// </summary>
    public sealed class AnonymizerEngine
    {
        private static readonly Regex OnlySpaces = new Regex("^( )+$", RegexOptions.CultureInvariant);

        public string Anonymize(string text, IEnumerable<RecognizerResult> analyzerResults, IReadOnlyDictionary<string, IAnonymizerOperator> operators)
        {
            var results = analyzerResults.Select(r => new RecognizerResult(r.EntityType, r.Start, r.End, r.Score)).ToList();
            results = results.OrderBy(r => r.Start).ThenBy(r => r.End).ToList();
            results = RemoveContainedResults(MergeSameEntityTypeIntersections(results));
            results = MergeEntitiesWithSpacesBetween(text, results);

            var defaultOperator = operators.TryGetValue("DEFAULT", out var d) ? d : new ReplaceOperator();
            var output = text;
            var lastReplacementIndex = text.Length;
            foreach (var entity in results.OrderByDescending(r => r.Start).ThenByDescending(r => r.End))
            {
                var original = text.Substring(entity.Start, entity.End - entity.Start);
                var op = operators.TryGetValue(entity.EntityType, out var o) ? o : defaultOperator;
                var changed = op.Operate(original, entity.EntityType);
                var endOfText = Math.Min(entity.End, lastReplacementIndex);
                lastReplacementIndex = entity.Start;
                output = output.Substring(0, entity.Start) + changed + output.Substring(endOfText);
            }
            return output;
        }

        private static List<RecognizerResult> MergeSameEntityTypeIntersections(List<RecognizerResult> results)
        {
            var byType = new Dictionary<string, List<(int Position, RecognizerResult Result)>>();
            var typeOrder = new List<string>();
            for (var p = 0; p < results.Count; p++)
            {
                if (!byType.TryGetValue(results[p].EntityType, out var list))
                {
                    byType[results[p].EntityType] = list = new List<(int, RecognizerResult)>();
                    typeOrder.Add(results[p].EntityType);
                }
                list.Add((p, results[p]));
            }

            var kept = new List<(int Position, RecognizerResult Result)>();
            foreach (var type in typeOrder)
            {
                var positioned = byType[type].OrderBy(x => x.Result.Start).ThenBy(x => x.Result.End).ToList();
                var (position, current) = positioned[0];
                foreach (var (nextPosition, result) in positioned.Skip(1))
                {
                    if (current.Intersects(result) == 0)
                    {
                        kept.Add((position, current));
                        (position, current) = (nextPosition, result);
                        continue;
                    }
                    current.Start = Math.Min(current.Start, result.Start);
                    current.End = Math.Max(current.End, result.End);
                    current.Score = Math.Max(current.Score, result.Score);
                    position = Math.Max(position, nextPosition);
                }
                kept.Add((position, current));
            }
            return kept.OrderBy(x => x.Position).Select(x => x.Result).ToList();
        }

        private static List<RecognizerResult> RemoveContainedResults(List<RecognizerResult> results)
        {
            var order = Enumerable.Range(0, results.Count).OrderBy(i => results[i].Start).ThenBy(i => -results[i].End).ToList();
            var dropped = new HashSet<int>();
            int? largestEndSeen = null;
            var groupStart = 0;
            while (groupStart < order.Count)
            {
                var first = results[order[groupStart]];
                var groupEnd = groupStart;
                while (groupEnd < order.Count && results[order[groupEnd]].EqualIndices(first))
                {
                    groupEnd++;
                }
                var group = order.GetRange(groupStart, groupEnd - groupStart);
                if (largestEndSeen != null && largestEndSeen >= first.End)
                {
                    dropped.UnionWith(group);
                }
                else
                {
                    var survivor = group.OrderByDescending(i => results[i].Score).ThenByDescending(i => i).First();
                    dropped.UnionWith(group.Where(i => i != survivor));
                }
                if (largestEndSeen == null || first.End > largestEndSeen)
                {
                    largestEndSeen = first.End;
                }
                groupStart = groupEnd;
            }
            return results.Where((r, i) => !dropped.Contains(i)).ToList();
        }

        private static List<RecognizerResult> MergeEntitiesWithSpacesBetween(string text, List<RecognizerResult> results)
        {
            var merged = new List<RecognizerResult>();
            RecognizerResult? prev = null;
            foreach (var result in results)
            {
                if (prev != null && prev.EntityType == result.EntityType && result.Start > prev.End
                    && OnlySpaces.IsMatch(text.Substring(prev.End, result.Start - prev.End)))
                {
                    merged.Remove(prev);
                    result.Start = prev.Start;
                }
                merged.Add(result);
                prev = result;
            }
            return merged;
        }
    }
}
