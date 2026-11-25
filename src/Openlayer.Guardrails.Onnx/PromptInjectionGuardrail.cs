using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Openlayer.Guardrails.Onnx.Tokenization;

namespace Openlayer.Guardrails.Onnx
{
    /// <summary>Options for <see cref="PromptInjectionGuardrail"/>. Defaults match the Python guardrail.</summary>
    public sealed class PromptInjectionGuardrailOptions : OnnxModelOptions
    {
        public string Name { get; set; } = "Prompt Injection Guardrail";

        public bool Enabled { get; set; } = true;

        /// <summary>Malicious-class probability at or above which the input blocks.</summary>
        public double ConfidenceThreshold { get; set; } = 0.5;

        /// <summary>
        /// Label of the malicious class in <c>config.json</c>'s <c>id2label</c>. Null (the default)
        /// uses class index 1, like the Python guardrail does for Llama Prompt Guard 2.
        /// </summary>
        public string? MaliciousLabel { get; set; }

        public BlockStrategy BlockStrategy { get; set; } = BlockStrategy.ReturnErrorMessage;

        public string BlockMessage { get; set; } = "Request blocked due to prompt injection attempt";
    }

    /// <summary>
    /// Prompt-injection guardrail on Meta's <c>Llama-Prompt-Guard-2-86M</c> (any DeBERTa-v2/v3
    /// binary sequence classifier works). Only inputs are checked.
    /// C# port of <c>openlayer_guardrails.PromptInjectionGuardrail</c>.
    /// </summary>
    public sealed class PromptInjectionGuardrail : Guardrail, IDisposable
    {
        public const string DefaultModelId = "meta-llama/Llama-Prompt-Guard-2-86M";

        /// <summary>Sub-directory of <c>OPENLAYER_GUARDRAILS_MODELS_DIR</c> used by default.</summary>
        public const string DefaultModelName = "prompt-guard";

        internal const int ModelMaxLength = 512;

        private readonly PromptInjectionGuardrailOptions _options;
        private readonly Lazy<OnnxModel> _model;

        public PromptInjectionGuardrail(PromptInjectionGuardrailOptions? options = null)
            : base((options ??= new PromptInjectionGuardrailOptions()).Name, options.Enabled)
        {
            _options = options;
            var directory = options.ResolveDirectory(DefaultModelName);
            _model = new Lazy<OnnxModel>(() => OnnxModel.Load(directory, options.SessionOptions), LazyThreadSafetyMode.ExecutionAndPublication);
        }

        public string ModelId => _options.ModelId ?? DefaultModelId;

        public double ConfidenceThreshold => _options.ConfidenceThreshold;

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

            var maxScore = 0.0;
            foreach (var text in texts)
            {
                maxScore = Math.Max(maxScore, Classify(text)[MaliciousIndex()]);
            }

            var metadata = new Dictionary<string, object?>
            {
                ["guardrail"] = Name,
                ["model_id"] = ModelId,
                ["score"] = maxScore,
                ["confidence_threshold"] = ConfidenceThreshold,
                ["data_type"] = "input",
            };

            if (maxScore >= ConfidenceThreshold)
            {
                metadata["action"] = "blocked";
                return new GuardrailResult(
                    GuardrailAction.Block,
                    metadata: metadata,
                    reason: $"Detected prompt injection attempt (score: {PyFormat.Fixed3(maxScore)})",
                    blockStrategy: _options.BlockStrategy,
                    errorMessage: _options.BlockMessage);
            }

            metadata["action"] = "allow";
            return new GuardrailResult(GuardrailAction.Allow, metadata: metadata);
        }

        /// <summary>Prompt injection is an input-side concern; outputs are always allowed.</summary>
        public override GuardrailResult CheckOutput(object? output, IReadOnlyDictionary<string, object?> inputs) =>
            AllowResult("output_not_checked");

        public override IDictionary<string, object?> GetMetadata()
        {
            var metadata = base.GetMetadata();
            metadata["model_id"] = ModelId;
            metadata["confidence_threshold"] = ConfidenceThreshold;
            metadata["onnxruntime_available"] = true;
            return metadata;
        }

        /// <summary>
        /// The text-classification pipeline: truncate to 512 tokens, softmax over the logits in
        /// float32. Returns one probability per class.
        /// </summary>
        internal double[] Classify(string text)
        {
            var model = _model.Value;
            var logits = model.Run(SequenceEncoder.Encode(model.Tokenizer, text, null, ModelMaxLength).Ids).Logits;
            var max = logits.Max();
            var exp = logits.Select(l => (float)Math.Exp(l - max)).ToArray();
            var sum = 0f;
            foreach (var e in exp)
            {
                sum += e;
            }
            return exp.Select(e => (double)(e / sum)).ToArray();
        }

        private int MaliciousIndex()
        {
            if (_options.MaliciousLabel == null)
            {
                return 1;
            }

            foreach (var entry in _model.Value.Id2Label)
            {
                if (entry.Value == _options.MaliciousLabel)
                {
                    return entry.Key;
                }
            }
            throw new InvalidOperationException(
                $"Label '{_options.MaliciousLabel}' is not in the model's id2label ({string.Join(", ", _model.Value.Id2Label.Values)}).");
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
