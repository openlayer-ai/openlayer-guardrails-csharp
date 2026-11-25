using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Openlayer.Guardrails.Onnx.Tokenization;

namespace Openlayer.Guardrails.Onnx
{
    /// <summary>Options for <see cref="ToxicityEnGuardrail"/>. Defaults match the Python guardrail.</summary>
    public sealed class ToxicityEnGuardrailOptions : OnnxModelOptions
    {
        public string Name { get; set; } = "Toxicity Guardrail (EN)";

        public bool Enabled { get; set; } = true;

        /// <summary>Probability at or above which a monitored category blocks.</summary>
        public double Threshold { get; set; } = 0.5;

        /// <summary>Categories to monitor. <c>null</c> (or empty) monitors all six.</summary>
        public ISet<string>? Categories { get; set; }

        /// <summary>
        /// Non-null (the default, 512): truncate every text to the model's 512-token window. Null:
        /// chunking mode, scoring overlapping 512-token windows. As in Python, the value itself only
        /// switches the mode; truncation always happens at the model limit.
        /// </summary>
        public int? MaxLength { get; set; } = 512;

        /// <summary>Tokens shared by consecutive chunks in chunking mode.</summary>
        public int ChunkOverlap { get; set; } = 50;

        public BlockStrategy BlockStrategy { get; set; } = BlockStrategy.ReturnErrorMessage;

        public string BlockMessage { get; set; } = "Request blocked due to toxic content";
    }

    /// <summary>
    /// English toxicity guardrail on <c>unitary/toxic-bert</c>: six independent sigmoid scores
    /// (<c>toxic</c>, <c>severe_toxic</c>, <c>obscene</c>, <c>threat</c>, <c>insult</c>,
    /// <c>identity_hate</c>). A text blocks when any monitored category reaches the threshold.
    /// C# port of <c>openlayer_guardrails.ToxicityENGuardrail</c>.
    /// </summary>
    public sealed class ToxicityEnGuardrail : Guardrail, IDisposable
    {
        public const string DefaultModelId = "unitary/toxic-bert";

        /// <summary>Sub-directory of <c>OPENLAYER_GUARDRAILS_MODELS_DIR</c> used by default.</summary>
        public const string DefaultModelName = "toxic-bert";

        /// <summary>Labels in the order the model outputs them.</summary>
        public static readonly IReadOnlyList<string> LabelNames = new[]
        {
            "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate",
        };

        internal const int ModelMaxLength = 512;
        private const int SpecialTokensCount = 2;

        private readonly ToxicityEnGuardrailOptions _options;
        private readonly Lazy<OnnxModel> _model;

        public ToxicityEnGuardrail(ToxicityEnGuardrailOptions? options = null)
            : base((options ??= new ToxicityEnGuardrailOptions()).Name, options.Enabled)
        {
            _options = options;
            Categories = options.Categories != null && options.Categories.Count > 0
                ? new HashSet<string>(options.Categories)
                : new HashSet<string>(LabelNames);
            if (ModelMaxLength - SpecialTokensCount - options.ChunkOverlap <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(options), "ChunkOverlap must be smaller than 510 tokens.");
            }
            var directory = options.ResolveDirectory(DefaultModelName);
            _model = new Lazy<OnnxModel>(() => OnnxModel.Load(directory, options.SessionOptions), LazyThreadSafetyMode.ExecutionAndPublication);
        }

        public string ModelId => _options.ModelId ?? DefaultModelId;

        public double Threshold => _options.Threshold;

        public IReadOnlyCollection<string> Categories { get; }

        public override GuardrailResult CheckInput(IReadOnlyDictionary<string, object?> inputs) => Check(inputs, "input");

        public override GuardrailResult CheckOutput(object? output, IReadOnlyDictionary<string, object?> inputs) => Check(output, "output");

        public override IDictionary<string, object?> GetMetadata()
        {
            var metadata = base.GetMetadata();
            metadata["model_id"] = ModelId;
            metadata["threshold"] = Threshold;
            metadata["categories"] = Categories.OrderBy(c => c, StringComparer.Ordinal).ToList();
            metadata["max_length"] = _options.MaxLength;
            metadata["chunking_enabled"] = _options.MaxLength == null;
            metadata["onnxruntime_available"] = true;
            return metadata;
        }

        /// <summary>Per-label probabilities of each scored window of <paramref name="text"/>.</summary>
        internal List<double[]> ScoreSingleText(string text)
        {
            var model = _model.Value;
            if (_options.MaxLength != null)
            {
                return new List<double[]> { Infer(model, text) };
            }

            var full = SequenceEncoder.Encode(model.Tokenizer, text, null, null).Ids;
            if (full.Length <= ModelMaxLength)
            {
                return new List<double[]> { Infer(model, text) };
            }

            var raw = full.Skip(1).Take(full.Length - 2).ToList();
            var capacity = ModelMaxLength - SpecialTokensCount;
            var stride = capacity - _options.ChunkOverlap;
            var results = new List<double[]>();
            for (var start = 0; start < raw.Count; start += stride)
            {
                var chunk = raw.Skip(start).Take(capacity).ToList();
                if (chunk.Count < 10)
                {
                    break;
                }
                results.Add(Sigmoid(model.Run(SequenceEncoder.WrapChunk(model.Tokenizer, chunk)).Logits));
            }
            return results.Count > 0 ? results : new List<double[]> { Infer(model, text) };
        }

        internal static double[] Infer(OnnxModel model, string text) =>
            Sigmoid(model.Run(SequenceEncoder.Encode(model.Tokenizer, text, null, ModelMaxLength).Ids).Logits);

        private GuardrailResult Check(object? data, string dataType)
        {
            if (!Enabled)
            {
                return AllowResult("disabled");
            }

            var texts = TextExtractor.Extract(data);
            if (texts.Count == 0)
            {
                return AllowResult("no_text_content");
            }

            var aggregated = new double[LabelNames.Count];
            foreach (var text in texts)
            {
                foreach (var chunk in ScoreSingleText(text))
                {
                    for (var i = 0; i < aggregated.Length; i++)
                    {
                        if (chunk[i] > aggregated[i])
                        {
                            aggregated[i] = chunk[i];
                        }
                    }
                }
            }
            return BuildResult(aggregated, dataType);
        }

        private GuardrailResult BuildResult(double[] scores, string dataType)
        {
            var labelScores = new Dictionary<string, object?>();
            var triggered = new Dictionary<string, object?>();
            for (var i = 0; i < LabelNames.Count; i++)
            {
                labelScores[LabelNames[i]] = scores[i];
                if (Categories.Contains(LabelNames[i]) && scores[i] >= Threshold)
                {
                    triggered[LabelNames[i]] = scores[i];
                }
            }

            var metadata = new Dictionary<string, object?>
            {
                ["guardrail"] = Name,
                ["model_id"] = ModelId,
                ["label_scores"] = labelScores,
                ["threshold"] = Threshold,
                ["data_type"] = dataType,
            };

            if (triggered.Count > 0)
            {
                metadata["action"] = "blocked";
                metadata["triggered_categories"] = triggered;
                var detail = string.Join(", ", triggered.Select(kv => $"{kv.Key}={PyFormat.Fixed3((double)kv.Value!)}"));
                return new GuardrailResult(
                    GuardrailAction.Block,
                    metadata: metadata,
                    reason: $"Detected toxic content: {detail} (threshold: {PyFormat.Float(Threshold)})",
                    blockStrategy: _options.BlockStrategy,
                    errorMessage: _options.BlockMessage);
            }

            metadata["action"] = "allow";
            return new GuardrailResult(GuardrailAction.Allow, metadata: metadata);
        }

        /// <summary><c>torch.sigmoid</c> in float32, widened to double like <c>.tolist()</c>.</summary>
        private static double[] Sigmoid(float[] logits)
        {
            var result = new double[logits.Length];
            for (var i = 0; i < logits.Length; i++)
            {
                result[i] = (float)(1.0 / (1.0 + Math.Exp(-logits[i])));
            }
            return result;
        }

        public void Dispose()
        {
            if (_model.IsValueCreated)
            {
                _model.Value.Dispose();
            }
        }
    }
}
