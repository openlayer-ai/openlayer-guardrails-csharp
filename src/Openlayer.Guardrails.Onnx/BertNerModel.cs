using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Openlayer.Guardrails.Nlp;
using Openlayer.Guardrails.Onnx.Tokenization;

namespace Openlayer.Guardrails.Onnx
{
    /// <summary>
    /// How token predictions become entities. Same semantics as the HuggingFace
    /// <c>token-classification</c> pipeline's <c>aggregation_strategy</c>.
    /// </summary>
    public enum NerAggregationStrategy
    {
        /// <summary>Group adjacent tokens of one type; a word can be split across entities.</summary>
        Simple,
        /// <summary>Each word takes the label of its first token.</summary>
        First,
        /// <summary>Each word takes the label with the highest average probability over its tokens.</summary>
        Average,
        /// <summary>Each word takes the label of its most confident token (Presidio's default).</summary>
        Max,
    }

    /// <summary>Options for <see cref="BertNerModel"/>.</summary>
    public sealed class BertNerModelOptions : OnnxModelOptions
    {
        /// <summary>
        /// Tokens shared by consecutive 512-token windows when a text is longer than the model's
        /// window. 14 is Presidio's <c>NerModelConfiguration.stride</c> default.
        /// </summary>
        public int Stride { get; set; } = 14;

        /// <summary>
        /// Default <see cref="NerAggregationStrategy.Max"/>, Presidio's
        /// <c>NerModelConfiguration.aggregation_strategy</c> default. <c>Simple</c> returns subword
        /// fragments ("O" from "O'Neill", "SS" from "SSN").
        /// </summary>
        public NerAggregationStrategy AggregationStrategy { get; set; } = NerAggregationStrategy.Max;
    }

    /// <summary>
    /// Named-entity recognition with a BERT token classifier (default <c>dslim/bert-base-NER</c>,
    /// MIT): the C# counterpart of spaCy's NER for <c>PERSON</c>, <c>LOCATION</c> and
    /// <c>ORGANIZATION</c>. Reproduces the HuggingFace <c>token-classification</c> pipeline with
    /// <c>aggregation_strategy</c> and <c>stride</c>, and returns the model's labels as-is
    /// (<c>PER</c>, <c>LOC</c>, <c>ORG</c>, <c>MISC</c>). Offsets are the tokenizer's; no
    /// alignment to any other tokenization is done here.
    /// </summary>
    public sealed class BertNerModel : INerModel, IDisposable
    {
        public const string DefaultModelId = "dslim/bert-base-NER";

        /// <summary>Sub-directory of <c>OPENLAYER_GUARDRAILS_MODELS_DIR</c> used by default.</summary>
        public const string DefaultModelName = "bert-base-ner";

        private const int ModelMaxLength = 512;

        private readonly BertNerModelOptions _options;
        private readonly Lazy<OnnxModel> _model;

        public BertNerModel(BertNerModelOptions? options = null)
        {
            _options = options ?? new BertNerModelOptions();
            var directory = _options.ResolveDirectory(DefaultModelName);
            _model = new Lazy<OnnxModel>(() => OnnxModel.Load(directory, _options.SessionOptions), LazyThreadSafetyMode.ExecutionAndPublication);
        }

        public string ModelId => _options.ModelId ?? DefaultModelId;

        public NerAggregationStrategy AggregationStrategy => _options.AggregationStrategy;

        public IReadOnlyList<NerEntity> Recognize(string text)
        {
            var model = _model.Value;
            var windows = SequenceEncoder.EncodeWindows(model.Tokenizer, text, ModelMaxLength, _options.Stride);
            var entities = new List<Entity>();
            foreach (var window in windows)
            {
                var tokens = PreEntities(model, window, text);
                var labelled = _options.AggregationStrategy == NerAggregationStrategy.Simple
                    ? tokens.Select(t => TokenEntity(model, t)).ToList()
                    : AggregateWords(model, tokens, _options.AggregationStrategy);
                entities.AddRange(GroupEntities(labelled).Where(e => e.Label != "O"));
            }

            if (windows.Count > 1)
            {
                entities = AggregateOverlapping(entities);
            }
            return entities.Select(e => new NerEntity(e.Label, e.Start, e.End, e.Score)).ToList();
        }

        /// <summary>The pipeline's <c>gather_pre_entities</c>: per-token probabilities, offsets and the subword flag.</summary>
        private static List<PreEntity> PreEntities(OnnxModel model, EncodedSequence window, string text)
        {
            var (logits, width) = model.Run(window.Ids);
            var wordPiece = model.Tokenizer as WordPieceTokenizer;
            var result = new List<PreEntity>();
            for (var t = 0; t < window.Ids.Length; t++)
            {
                if (window.SpecialMask[t])
                {
                    continue;
                }

                // Softmax in float32, like the numpy code in the pipeline.
                var offset = t * width;
                var max = float.NegativeInfinity;
                for (var k = 0; k < width; k++)
                {
                    max = Math.Max(max, logits[offset + k]);
                }
                var probs = new float[width];
                var sum = 0f;
                for (var k = 0; k < width; k++)
                {
                    probs[k] = (float)Math.Exp(logits[offset + k] - max);
                    sum += probs[k];
                }
                for (var k = 0; k < width; k++)
                {
                    probs[k] /= sum;
                }

                var (start, end) = window.Offsets[t];
                var id = (int)window.Ids[t];
                bool isSubword;
                if (wordPiece != null && id == wordPiece.UnkId)
                {
                    isSubword = false;
                }
                else if (wordPiece != null)
                {
                    // A word-aware (continuing_subword_prefix) tokenizer: "##ill" is longer than "ill".
                    isSubword = CodePoints(wordPiece.IdToToken(id)) != CodePoints(text.Substring(start, end - start));
                }
                else
                {
                    // The pipeline's fallback heuristic for tokenizers without word boundaries.
                    isSubword = start > 0 && text.IndexOf(' ', start - 1, Math.Min(2, text.Length - (start - 1))) < 0;
                }
                result.Add(new PreEntity(probs, start, end, isSubword));
            }
            return result;
        }

        private static Entity TokenEntity(OnnxModel model, PreEntity token)
        {
            var best = ArgMax(token.Probs);
            return new Entity(Label(model, best), token.Start, token.End, token.Probs[best]);
        }

        /// <summary>The pipeline's <c>aggregate_words</c>: one label per word, from its tokens.</summary>
        private static List<Entity> AggregateWords(OnnxModel model, List<PreEntity> tokens, NerAggregationStrategy strategy)
        {
            var words = new List<Entity>();
            List<PreEntity>? group = null;
            foreach (var token in tokens)
            {
                if (group == null)
                {
                    group = new List<PreEntity> { token };
                }
                else if (token.IsSubword)
                {
                    group.Add(token);
                }
                else
                {
                    words.Add(AggregateWord(model, group, strategy));
                    group = new List<PreEntity> { token };
                }
            }
            if (group != null)
            {
                words.Add(AggregateWord(model, group, strategy));
            }
            return words;
        }

        private static Entity AggregateWord(OnnxModel model, List<PreEntity> tokens, NerAggregationStrategy strategy)
        {
            float[] scores;
            switch (strategy)
            {
                case NerAggregationStrategy.First:
                    scores = tokens[0].Probs;
                    break;
                case NerAggregationStrategy.Max:
                    // max(..., key=scores.max()): the first token with the highest peak wins ties.
                    var best = tokens[0];
                    foreach (var token in tokens.Skip(1))
                    {
                        if (token.Probs.Max() > best.Probs.Max())
                        {
                            best = token;
                        }
                    }
                    scores = best.Probs;
                    break;
                case NerAggregationStrategy.Average:
                    var width = tokens[0].Probs.Length;
                    scores = new float[width];
                    for (var k = 0; k < width; k++)
                    {
                        var sum = 0f;
                        foreach (var token in tokens)
                        {
                            sum += token.Probs[k];
                        }
                        scores[k] = sum / tokens.Count;
                    }
                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(strategy));
            }

            var index = ArgMax(scores);
            return new Entity(Label(model, index), tokens[0].Start, tokens[tokens.Count - 1].End, scores[index]);
        }

        /// <summary>The pipeline's <c>group_entities</c>: merge adjacent tokens of one tag unless a token starts with B-.</summary>
        private static List<Entity> GroupEntities(List<Entity> tokens)
        {
            var groups = new List<Entity>();
            var pending = new List<Entity>();
            foreach (var token in tokens)
            {
                if (pending.Count == 0)
                {
                    pending.Add(token);
                    continue;
                }

                var (bi, tag) = GetTag(token.Label);
                var (_, lastTag) = GetTag(pending[pending.Count - 1].Label);
                if (tag == lastTag && bi != "B")
                {
                    pending.Add(token);
                }
                else
                {
                    groups.Add(GroupSubEntities(pending));
                    pending = new List<Entity> { token };
                }
            }
            if (pending.Count > 0)
            {
                groups.Add(GroupSubEntities(pending));
            }
            return groups;
        }

        private static Entity GroupSubEntities(List<Entity> entities)
        {
            var label = entities[0].Label;
            var dash = label.IndexOf('-');
            var tag = dash >= 0 ? label.Substring(dash + 1) : label;
            var score = entities.Average(e => e.Score);
            return new Entity(tag, entities[0].Start, entities[entities.Count - 1].End, score);
        }

        private static (string Bi, string Tag) GetTag(string label)
        {
            if (label.StartsWith("B-", StringComparison.Ordinal))
            {
                return ("B", label.Substring(2));
            }
            if (label.StartsWith("I-", StringComparison.Ordinal))
            {
                return ("I", label.Substring(2));
            }
            return ("I", label);
        }

        /// <summary>The pipeline's <c>aggregate_overlapping_entities</c>, used when a text spans several windows.</summary>
        private static List<Entity> AggregateOverlapping(List<Entity> entities)
        {
            if (entities.Count == 0)
            {
                return entities;
            }

            // Python's sorted() is stable; OrderBy is too.
            var sorted = entities.OrderBy(e => e.Start).ToList();
            var aggregated = new List<Entity>();
            var previous = sorted[0];
            foreach (var entity in sorted)
            {
                if (previous.Start <= entity.Start && entity.Start < previous.End)
                {
                    var currentLength = entity.End - entity.Start;
                    var previousLength = previous.End - previous.Start;
                    if (currentLength > previousLength || (currentLength == previousLength && entity.Score > previous.Score))
                    {
                        previous = entity;
                    }
                }
                else
                {
                    aggregated.Add(previous);
                    previous = entity;
                }
            }
            aggregated.Add(previous);
            return aggregated;
        }

        /// <summary>numpy argmax: the first index of the maximum.</summary>
        private static int ArgMax(float[] values)
        {
            var best = 0;
            for (var k = 1; k < values.Length; k++)
            {
                if (values[k] > values[best])
                {
                    best = k;
                }
            }
            return best;
        }

        private static string Label(OnnxModel model, int index) =>
            model.Id2Label.TryGetValue(index, out var name) ? name : "LABEL_" + index;

        private static int CodePoints(string s)
        {
            var count = 0;
            for (var i = 0; i < s.Length; i++)
            {
                if (!(char.IsLowSurrogate(s[i]) && i > 0 && char.IsHighSurrogate(s[i - 1])))
                {
                    count++;
                }
            }
            return count;
        }

        public void Dispose()
        {
            if (_model.IsValueCreated)
            {
                _model.Value.Dispose();
            }
        }

        private sealed class PreEntity
        {
            public PreEntity(float[] probs, int start, int end, bool isSubword)
            {
                Probs = probs;
                Start = start;
                End = end;
                IsSubword = isSubword;
            }

            public float[] Probs { get; }

            public int Start { get; }

            public int End { get; }

            public bool IsSubword { get; }
        }

        private readonly struct Entity
        {
            public Entity(string label, int start, int end, double score)
            {
                Label = label;
                Start = start;
                End = end;
                Score = score;
            }

            public string Label { get; }

            public int Start { get; }

            public int End { get; }

            public double Score { get; }
        }
    }
}
