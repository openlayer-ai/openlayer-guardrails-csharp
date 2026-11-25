using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Openlayer.Guardrails.Onnx.Tokenization;

namespace Openlayer.Guardrails.Onnx
{
    /// <summary>Options for <see cref="ToxicityPtGuardrail"/>. Defaults match the Python guardrail.</summary>
    public sealed class ToxicityPtGuardrailOptions : OnnxModelOptions
    {
        public string Name { get; set; } = "Toxicity Guardrail (PT-BR)";

        public bool Enabled { get; set; } = true;

        /// <summary>Scores below this block. Positive scores mean safe, negative mean toxic.</summary>
        public double Threshold { get; set; } = 0.0;

        /// <summary>Non-null (default 512): truncate to the 512-token window. Null: chunking mode.</summary>
        public int? MaxLength { get; set; } = 512;

        /// <summary>Tokens shared by consecutive chunks in chunking mode.</summary>
        public int ChunkOverlap { get; set; } = 50;

        public BlockStrategy BlockStrategy { get; set; } = BlockStrategy.ReturnErrorMessage;

        public string BlockMessage { get; set; } = "Requisição bloqueada devido a conteúdo tóxico";
    }

    /// <summary>
    /// Brazilian Portuguese toxicity guardrail on <c>nicholasKluge/ToxiGuardrailPT</c>, a reward
    /// model that outputs one scalar (positive = safe, negative = toxic). Outputs are scored as a
    /// sentence pair with the joined input texts as the first segment.
    /// C# port of <c>openlayer_guardrails.ToxicityPTGuardrail</c>.
    /// </summary>
    public sealed class ToxicityPtGuardrail : Guardrail, IDisposable
    {
        public const string DefaultModelId = "nicholasKluge/ToxiGuardrailPT";

        /// <summary>Sub-directory of <c>OPENLAYER_GUARDRAILS_MODELS_DIR</c> used by default.</summary>
        public const string DefaultModelName = "toxiguardrail-pt";

        internal const int ModelMaxLength = 512;
        private const int SpecialTokensCount = 2;

        private readonly ToxicityPtGuardrailOptions _options;
        private readonly Lazy<OnnxModel> _model;

        public ToxicityPtGuardrail(ToxicityPtGuardrailOptions? options = null)
            : base((options ??= new ToxicityPtGuardrailOptions()).Name, options.Enabled)
        {
            _options = options;
            if (ModelMaxLength - SpecialTokensCount - options.ChunkOverlap <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(options), "ChunkOverlap must be smaller than 510 tokens.");
            }
            var directory = options.ResolveDirectory(DefaultModelName);
            _model = new Lazy<OnnxModel>(() => OnnxModel.Load(directory, options.SessionOptions), LazyThreadSafetyMode.ExecutionAndPublication);
        }

        public string ModelId => _options.ModelId ?? DefaultModelId;

        public double Threshold => _options.Threshold;

        public override GuardrailResult CheckInput(IReadOnlyDictionary<string, object?> inputs)
        {
            if (!Enabled)
            {
                return AllowResult("disabled");
            }

            var texts = TextExtractor.Extract(inputs);
            if (texts.Count == 0)
            {
                return AllowResult("no_text_content");
            }
            return BuildResult(ScoreTexts(texts, null), "input");
        }

        public override GuardrailResult CheckOutput(object? output, IReadOnlyDictionary<string, object?> inputs)
        {
            if (!Enabled)
            {
                return AllowResult("disabled");
            }

            var outputTexts = TextExtractor.Extract(output);
            if (outputTexts.Count == 0)
            {
                return AllowResult("no_text_content");
            }

            var inputTexts = TextExtractor.Extract(inputs);
            var promptContext = inputTexts.Count > 0 ? string.Join(" ", inputTexts) : null;
            return BuildResult(ScoreTexts(outputTexts, promptContext), "output");
        }

        public override IDictionary<string, object?> GetMetadata()
        {
            var metadata = base.GetMetadata();
            metadata["model_id"] = ModelId;
            metadata["threshold"] = Threshold;
            metadata["max_length"] = _options.MaxLength;
            metadata["chunking_enabled"] = _options.MaxLength == null;
            metadata["onnxruntime_available"] = true;
            return metadata;
        }

        private double ScoreTexts(IEnumerable<string> texts, string? promptContext)
        {
            var scores = new List<double>();
            foreach (var text in texts)
            {
                scores.AddRange(ScoreSingleText(text, promptContext));
            }
            return scores.Min();
        }

        /// <summary>The score of each scored window of <paramref name="text"/>.</summary>
        internal List<double> ScoreSingleText(string text, string? promptContext)
        {
            var model = _model.Value;
            if (_options.MaxLength != null)
            {
                return new List<double> { Infer(model, text, promptContext) };
            }

            // Python passes (prompt_context, text) when there is a context; an empty context is falsy.
            var hasContext = !string.IsNullOrEmpty(promptContext);
            var full = hasContext
                ? SequenceEncoder.Encode(model.Tokenizer, promptContext!, text, null).Ids
                : SequenceEncoder.Encode(model.Tokenizer, text, null, null).Ids;
            if (full.Length <= ModelMaxLength)
            {
                return new List<double> { Infer(model, text, promptContext) };
            }

            // Only the outer [CLS] ... [SEP] are stripped; a pair's middle [SEP] stays in the
            // stream and lands inside whichever chunk covers it, exactly as in Python.
            var raw = full.Skip(1).Take(full.Length - 2).ToList();
            var capacity = ModelMaxLength - SpecialTokensCount;
            var stride = capacity - _options.ChunkOverlap;
            var scores = new List<double>();
            for (var start = 0; start < raw.Count; start += stride)
            {
                var chunk = raw.Skip(start).Take(capacity).ToList();
                if (chunk.Count < 10)
                {
                    break;
                }
                scores.Add(model.Run(SequenceEncoder.WrapChunk(model.Tokenizer, chunk)).Logits[0]);
            }
            return scores.Count > 0 ? scores : new List<double> { Infer(model, text, promptContext) };
        }

        internal static double Infer(OnnxModel model, string text, string? promptContext)
        {
            var encoded = string.IsNullOrEmpty(promptContext)
                ? SequenceEncoder.Encode(model.Tokenizer, text, null, ModelMaxLength)
                : SequenceEncoder.Encode(model.Tokenizer, promptContext!, text, ModelMaxLength);
            return model.Run(encoded.Ids).Logits[0];
        }

        private GuardrailResult BuildResult(double score, string dataType)
        {
            var metadata = new Dictionary<string, object?>
            {
                ["guardrail"] = Name,
                ["model_id"] = ModelId,
                ["score"] = score,
                ["threshold"] = Threshold,
                ["data_type"] = dataType,
            };

            if (score < Threshold)
            {
                metadata["action"] = "blocked";
                return new GuardrailResult(
                    GuardrailAction.Block,
                    metadata: metadata,
                    reason: $"Detected toxic content (score: {PyFormat.Fixed3(score)}, threshold: {PyFormat.Float(Threshold)})",
                    blockStrategy: _options.BlockStrategy,
                    errorMessage: _options.BlockMessage);
            }

            metadata["action"] = "allow";
            return new GuardrailResult(GuardrailAction.Allow, metadata: metadata);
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
