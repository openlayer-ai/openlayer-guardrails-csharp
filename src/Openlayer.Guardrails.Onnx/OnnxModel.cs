using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Openlayer.Guardrails.Onnx.Tokenization;

namespace Openlayer.Guardrails.Onnx
{
    /// <summary>Where to find an exported model and how to run it.</summary>
    public class OnnxModelOptions
    {
        /// <summary>
        /// The environment variable that holds the root of the exported models. Each model lives in
        /// a sub-directory named after it, for example <c>$OPENLAYER_GUARDRAILS_MODELS_DIR/toxic-bert</c>.
        /// </summary>
        public const string ModelsDirEnvironmentVariable = "OPENLAYER_GUARDRAILS_MODELS_DIR";

        /// <summary>
        /// Directory with <c>model.onnx</c>, <c>config.json</c> and the tokenizer files, as written
        /// by <c>tools/export/export_onnx.py</c>. Defaults to
        /// <c>$OPENLAYER_GUARDRAILS_MODELS_DIR/&lt;default name&gt;</c>.
        /// </summary>
        public string? ModelDirectory { get; set; }

        /// <summary>
        /// The HuggingFace id the model was exported from. Reported as <c>model_id</c> in the result
        /// metadata, exactly like the Python guardrails.
        /// </summary>
        public string? ModelId { get; set; }

        /// <summary>Optional ONNX Runtime session options (threads, execution providers).</summary>
        public SessionOptions? SessionOptions { get; set; }

        internal string ResolveDirectory(string defaultName)
        {
            var directory = ModelDirectory;
            if (string.IsNullOrEmpty(directory))
            {
                var root = Environment.GetEnvironmentVariable(ModelsDirEnvironmentVariable);
                if (string.IsNullOrEmpty(root))
                {
                    throw new InvalidOperationException(
                        $"No model directory for '{defaultName}'. Set ModelDirectory, or set {ModelsDirEnvironmentVariable} to the "
                        + "folder written by `python tools/export/export_onnx.py <folder>`.");
                }
                directory = Path.Combine(root, defaultName);
            }

            if (!File.Exists(Path.Combine(directory!, "model.onnx")))
            {
                throw new FileNotFoundException(
                    $"{Path.Combine(directory!, "model.onnx")} does not exist. Export the model with "
                    + "`python tools/export/export_onnx.py <folder>`.");
            }
            return directory!;
        }
    }

    /// <summary>A loaded ONNX model plus its tokenizer and label map. Thread-safe.</summary>
    internal sealed class OnnxModel : IDisposable
    {
        private readonly InferenceSession _session;
        private readonly bool _wantsTokenTypes;

        private OnnxModel(InferenceSession session, ISequenceTokenizer tokenizer, IReadOnlyDictionary<int, string> id2Label)
        {
            _session = session;
            Tokenizer = tokenizer;
            Id2Label = id2Label;
            _wantsTokenTypes = session.InputMetadata.ContainsKey("token_type_ids");
        }

        public ISequenceTokenizer Tokenizer { get; }

        public IReadOnlyDictionary<int, string> Id2Label { get; }

        public static OnnxModel Load(string directory, SessionOptions? options)
        {
            var tokenizer = LoadTokenizer(directory);
            var session = options == null
                ? new InferenceSession(Path.Combine(directory, "model.onnx"))
                : new InferenceSession(Path.Combine(directory, "model.onnx"), options);
            return new OnnxModel(session, tokenizer, ReadLabels(directory));
        }

        /// <summary>
        /// Run one sequence (batch of 1) and return the logits flattened, plus the size of the last
        /// axis. Token type ids are always zeros: the Python toxicity guardrails pass
        /// <c>return_token_type_ids=False</c>, and the other pipelines only encode single sequences.
        /// </summary>
        public (float[] Logits, int Width) Run(long[] ids)
        {
            var shape = new[] { 1, ids.Length };
            var mask = new long[ids.Length];
            for (var i = 0; i < mask.Length; i++)
            {
                mask[i] = 1;
            }

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(ids, shape)),
                NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(mask, shape)),
            };
            if (_wantsTokenTypes)
            {
                inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", new DenseTensor<long>(new long[ids.Length], shape)));
            }

            using var results = _session.Run(inputs);
            var tensor = results.First().AsTensor<float>();
            var width = tensor.Dimensions[tensor.Dimensions.Length - 1];
            return (tensor.ToArray(), width);
        }

        public void Dispose() => _session.Dispose();

        private static ISequenceTokenizer LoadTokenizer(string directory)
        {
            var json = Path.Combine(directory, "tokenizer.json");
            if (File.Exists(json))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(json));
                var type = doc.RootElement.GetProperty("model").GetProperty("type").GetString();
                if (type == "WordPiece")
                {
                    return WordPieceTokenizer.FromTokenizerJson(json);
                }
                if (type == "Unigram")
                {
                    return SentencePieceSequenceTokenizer.FromDirectory(directory);
                }
                throw new NotSupportedException($"{json}: tokenizer model '{type}' is not supported (WordPiece and Unigram are).");
            }

            if (File.Exists(Path.Combine(directory, "spm.model")))
            {
                return SentencePieceSequenceTokenizer.FromDirectory(directory);
            }
            throw new FileNotFoundException($"No tokenizer.json or spm.model in {directory}.");
        }

        private static IReadOnlyDictionary<int, string> ReadLabels(string directory)
        {
            var labels = new Dictionary<int, string>();
            var path = Path.Combine(directory, "config.json");
            if (!File.Exists(path))
            {
                return labels;
            }

            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            if (doc.RootElement.TryGetProperty("id2label", out var id2Label))
            {
                foreach (var entry in id2Label.EnumerateObject())
                {
                    labels[int.Parse(entry.Name, CultureInfo.InvariantCulture)] = entry.Value.GetString()!;
                }
            }
            return labels;
        }
    }

    /// <summary>Formatting helpers that reproduce Python's <c>str(float)</c> and <c>f"{x:.3f}"</c>.</summary>
    internal static class PyFormat
    {
        /// <summary>Python <c>repr(float)</c>: shortest round-trip, with ".0" on integral values.</summary>
        public static string Float(double value)
        {
            if (double.IsNaN(value))
            {
                return "nan";
            }
            if (double.IsInfinity(value))
            {
                return value > 0 ? "inf" : "-inf";
            }
            var text = value.ToString("R", CultureInfo.InvariantCulture);
            if (text.IndexOf('E') < 0 && Math.Abs(value) >= 1e16)
            {
                // .NET writes 1e16 positionally; Python switches to exponent notation.
                var negative = text.StartsWith("-", StringComparison.Ordinal);
                var digits = (negative ? text.Substring(1) : text).Split('.')[0];
                var significant = digits.TrimEnd('0');
                var mantissa = significant.Length > 1 ? significant[0] + "." + significant.Substring(1) : significant;
                return (negative ? "-" : "") + mantissa + "e+" + (digits.Length - 1).ToString("00", CultureInfo.InvariantCulture);
            }
            if (text.IndexOf('E') >= 0)
            {
                // Python switches to exponent notation at 1e16 / 1e-5 with a two-digit exponent.
                var mantissaExponent = text.Split('E');
                var exponent = int.Parse(mantissaExponent[1], CultureInfo.InvariantCulture);
                if (exponent >= -4 && exponent < 16)
                {
                    text = ((decimal)value).ToString(CultureInfo.InvariantCulture);
                }
                else
                {
                    var mantissa = mantissaExponent[0];
                    text = mantissa + "e" + (exponent < 0 ? "-" : "+") + Math.Abs(exponent).ToString("00", CultureInfo.InvariantCulture);
                    return text;
                }
            }
            return text.IndexOf('.') >= 0 || text.IndexOf('e') >= 0 ? text : text + ".0";
        }

        /// <summary>Python <c>f"{value:.3f}"</c>.</summary>
        public static string Fixed3(double value) => value.ToString("F3", CultureInfo.InvariantCulture);
    }
}
