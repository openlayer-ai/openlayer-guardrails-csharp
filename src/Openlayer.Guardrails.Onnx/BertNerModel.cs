using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Openlayer.Guardrails.Nlp;
using Openlayer.Guardrails.Onnx.Tokenization;

namespace Openlayer.Guardrails.Onnx
{
    /// <summary>Options for <see cref="BertNerModel"/>.</summary>
    public sealed class BertNerModelOptions : OnnxModelOptions
    {
        /// <summary>
        /// Tokens shared by consecutive 512-token windows when a text is longer than the model's
        /// window. 14 is Presidio's <c>NerModelConfiguration.stride</c> default.
        /// </summary>
        public int Stride { get; set; } = 14;
    }

    /// <summary>
    /// Named-entity recognition with a BERT token classifier (default <c>dslim/bert-base-NER</c>,
    /// MIT): the C# counterpart of spaCy's NER for <c>PERSON</c>, <c>LOCATION</c> and
    /// <c>ORGANIZATION</c>. Reproduces the HuggingFace <c>token-classification</c> pipeline with
    /// <c>aggregation_strategy="simple"</c> and <c>stride</c>, and returns the model's labels as-is
    /// (<c>PER</c>, <c>LOC</c>, <c>ORG</c>, <c>MISC</c>).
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

        public IReadOnlyList<NerEntity> Recognize(string text)
        {
            var model = _model.Value;
            var windows = SequenceEncoder.EncodeWindows(model.Tokenizer, text, ModelMaxLength, _options.Stride);
            var entities = new List<Entity>();
            foreach (var window in windows)
            {
                entities.AddRange(RecognizeWindow(model, window));
            }

            if (windows.Count > 1)
            {
                entities = AggregateOverlapping(entities);
            }
            return entities.Select(e => new NerEntity(e.Label, e.Start, e.End, e.Score)).ToList();
        }

        private static IEnumerable<Entity> RecognizeWindow(OnnxModel model, EncodedSequence window)
        {
            var (logits, width) = model.Run(window.Ids);
            var tokens = new List<Entity>();
            for (var t = 0; t < window.Ids.Length; t++)
            {
                if (window.SpecialMask[t])
                {
                    continue;
                }

                // Softmax in float32 (numpy), then argmax.
                var offset = t * width;
                var max = float.NegativeInfinity;
                for (var k = 0; k < width; k++)
                {
                    max = Math.Max(max, logits[offset + k]);
                }
                var exp = new float[width];
                var sum = 0f;
                for (var k = 0; k < width; k++)
                {
                    exp[k] = (float)Math.Exp(logits[offset + k] - max);
                    sum += exp[k];
                }
                var best = 0;
                for (var k = 1; k < width; k++)
                {
                    if (exp[k] > exp[best])
                    {
                        best = k;
                    }
                }

                var label = model.Id2Label.TryGetValue(best, out var name) ? name : "LABEL_" + best;
                tokens.Add(new Entity(label, window.Offsets[t].Start, window.Offsets[t].End, exp[best] / sum));
            }

            foreach (var group in GroupEntities(tokens))
            {
                if (group.Label != "O")
                {
                    yield return group;
                }
            }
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

        public void Dispose()
        {
            if (_model.IsValueCreated)
            {
                _model.Value.Dispose();
            }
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
