using System.Globalization;
using System.Text.Json;
using Xunit.Abstractions;

namespace Openlayer.Guardrails.Onnx.Tests;

/// <summary>
/// ONNX Runtime versus PyTorch on the corpus in tests/parity/onnx_reference.py. Skips unless
/// OPENLAYER_GUARDRAILS_MODELS_DIR points at the folder written by tools/export/export_onnx.py.
/// </summary>
public class ModelParityTests
{
    private readonly ITestOutputHelper _output;

    public ModelParityTests(ITestOutputHelper output) => _output = output;

    [SkippableFact]
    public void ToxicBert_probabilities_match_pytorch()
    {
        var directory = Fixtures.RequireModel("toxic-bert");
        using var truncating = new ToxicityEnGuardrail(new ToxicityEnGuardrailOptions { ModelDirectory = directory });
        using var chunking = new ToxicityEnGuardrail(new ToxicityEnGuardrailOptions { ModelDirectory = directory, MaxLength = null });
        var delta = new MaxDelta();
        foreach (var c in Fixtures.Reference.GetProperty("toxicity_en").GetProperty("cases").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString()!;
            var truncated = truncating.ScoreSingleText(text).Single();
            var expected = Fixtures.Doubles(c.GetProperty("probs_truncated"));
            for (var i = 0; i < expected.Length; i++)
            {
                Fixtures.AssertClose(expected[i], truncated[i], $"{Short(text)} label {i}", delta);
            }

            var chunks = chunking.ScoreSingleText(text);
            var expectedChunks = c.GetProperty("probs_chunked").EnumerateArray().Select(Fixtures.Doubles).ToList();
            Assert.Equal(expectedChunks.Count, chunks.Count);
            for (var k = 0; k < chunks.Count; k++)
            {
                for (var i = 0; i < expectedChunks[k].Length; i++)
                {
                    Fixtures.AssertClose(expectedChunks[k][i], chunks[k][i], $"{Short(text)} chunk {k} label {i}", delta);
                }
            }
        }
        Report("toxic-bert", delta);
    }

    [SkippableFact]
    public void ToxiGuardrailPt_scores_match_pytorch()
    {
        var directory = Fixtures.RequireModel("toxiguardrail-pt");
        using var truncating = new ToxicityPtGuardrail(new ToxicityPtGuardrailOptions { ModelDirectory = directory });
        using var chunking = new ToxicityPtGuardrail(new ToxicityPtGuardrailOptions { ModelDirectory = directory, MaxLength = null });
        var delta = new MaxDelta();
        var pt = Fixtures.Reference.GetProperty("toxicity_pt");
        var cases = pt.GetProperty("singles").EnumerateArray().Select(c => (Prompt: (string?)null, Case: c))
            .Concat(pt.GetProperty("pairs").EnumerateArray().Select(c => (Prompt: c.GetProperty("prompt").GetString(), Case: c)));
        foreach (var (prompt, c) in cases)
        {
            var text = c.GetProperty("text").GetString()!;
            Fixtures.AssertClose(c.GetProperty("score_truncated").GetDouble(), truncating.ScoreSingleText(text, prompt).Single(), Short(text), delta);

            var expected = Fixtures.Doubles(c.GetProperty("scores_chunked"));
            var actual = chunking.ScoreSingleText(text, prompt);
            Assert.Equal(expected.Length, actual.Count);
            for (var k = 0; k < expected.Length; k++)
            {
                Fixtures.AssertClose(expected[k], actual[k], $"{Short(text)} chunk {k}", delta);
            }
        }
        Report("toxiguardrail-pt", delta);
    }

    [SkippableFact]
    public void PromptInjection_probabilities_match_pytorch()
    {
        var directory = Fixtures.RequireModel("deberta-injection");
        var reference = Fixtures.Reference.GetProperty("prompt_injection");
        using var guard = new PromptInjectionGuardrail(new PromptInjectionGuardrailOptions { ModelDirectory = directory });
        var labels = new[] { "SAFE", "INJECTION" };
        var delta = new MaxDelta();
        foreach (var c in reference.GetProperty("cases").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString()!;
            var probs = guard.Classify(text);
            for (var i = 0; i < labels.Length; i++)
            {
                Fixtures.AssertClose(c.GetProperty("scores").GetProperty(labels[i]).GetDouble(), probs[i], $"{Short(text)} {labels[i]}", delta);
            }
        }
        Report("deberta-injection (stand-in for prompt-guard)", delta);
    }

    [SkippableTheory]
    [InlineData("simple", NerAggregationStrategy.Simple)]
    [InlineData("first", NerAggregationStrategy.First)]
    [InlineData("average", NerAggregationStrategy.Average)]
    [InlineData("max", NerAggregationStrategy.Max)]
    public void BertNer_entities_match_the_huggingface_pipeline(string strategyName, NerAggregationStrategy strategy)
    {
        var directory = Fixtures.RequireModel("bert-base-ner");
        var reference = Fixtures.Reference.GetProperty("ner");
        using var ner = new BertNerModel(new BertNerModelOptions
        {
            ModelDirectory = directory,
            Stride = reference.GetProperty("stride").GetInt32(),
            AggregationStrategy = strategy,
        });
        var delta = new MaxDelta();
        var count = 0;
        foreach (var c in reference.GetProperty("cases").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString()!;
            var expected = c.GetProperty("entities").GetProperty(strategyName).EnumerateArray().ToList();
            var actual = ner.Recognize(text);
            Assert.Equal(
                expected.Select(e => (e.GetProperty("label").GetString(), e.GetProperty("start").GetInt32(), e.GetProperty("end").GetInt32())),
                actual.Select(e => ((string?)e.Label, e.Start, e.End)));
            for (var i = 0; i < expected.Count; i++)
            {
                Fixtures.AssertClose(expected[i].GetProperty("score").GetDouble(), actual[i].Score, $"{Short(text)} entity {i}", delta);
            }
            count += actual.Count;
        }
        _output.WriteLine($"bert-base-ner ({strategyName}): {count} entities identical");
        Report($"bert-base-ner ({strategyName})", delta);
    }

    [SkippableFact]
    public void Guardrail_results_match_python()
    {
        var root = Environment.GetEnvironmentVariable(OnnxModelOptions.ModelsDirEnvironmentVariable);
        Fixtures.RequireModel("toxic-bert");
        Fixtures.RequireModel("toxiguardrail-pt");
        Fixtures.RequireModel("deberta-injection");
        var promptGuardModel = Fixtures.Reference.GetProperty("prompt_guard_model").GetString()!;
        var delta = new MaxDelta();
        var guards = new Dictionary<string, Guardrail>();
        try
        {
            var index = 0;
            foreach (var c in Fixtures.Reference.GetProperty("guardrails").EnumerateArray())
            {
                var kind = c.GetProperty("guardrail").GetString()!;
                var options = c.GetProperty("options");
                var key = kind + options.GetRawText();
                if (!guards.TryGetValue(key, out var guard))
                {
                    guard = Create(kind, options, root!, promptGuardModel);
                    guards[key] = guard;
                }

                var inputs = (Dictionary<string, object?>)Fixtures.ToClr(c.GetProperty("inputs"))!;
                var payload = Fixtures.ToClr(c.GetProperty("payload"));
                var result = c.GetProperty("method").GetString() == "check_input"
                    ? guard.CheckInput((Dictionary<string, object?>)payload!)
                    : guard.CheckOutput(payload, inputs);

                var what = $"case {index} ({kind}.{c.GetProperty("method").GetString()})";
                Assert.True(c.GetProperty("action").GetString() == result.Action.ToString().ToLowerInvariant(), $"{what}: action");
                Assert.True(StringOrNull(c.GetProperty("reason")) == result.Reason, $"{what}: reason '{result.Reason}'");
                Assert.True(StringOrNull(c.GetProperty("error_message")) == result.ErrorMessage, $"{what}: error_message");
                Assert.True(StringOrNull(c.GetProperty("block_strategy")) == SnakeCase(result.BlockStrategy), $"{what}: block_strategy");
                AssertSameMetadata(c.GetProperty("metadata"), result.Metadata, what, delta);
                index++;
            }
            _output.WriteLine($"{index} guardrail cases identical");
        }
        finally
        {
            foreach (var guard in guards.Values)
            {
                (guard as IDisposable)?.Dispose();
            }
        }
        Report("guardrail metadata", delta);
    }

    private static Guardrail Create(string kind, JsonElement options, string root, string promptGuardModel)
    {
        double? D(string name) => options.TryGetProperty(name, out var v) ? v.GetDouble() : null;
        bool enabled = !options.TryGetProperty("enabled", out var e) || e.GetBoolean();
        bool chunking = options.TryGetProperty("max_length", out var m) && m.ValueKind == JsonValueKind.Null;
        switch (kind)
        {
            case "toxicity_en":
                return new ToxicityEnGuardrail(new ToxicityEnGuardrailOptions
                {
                    ModelDirectory = Path.Combine(root, "toxic-bert"),
                    Enabled = enabled,
                    Threshold = D("threshold") ?? 0.5,
                    MaxLength = chunking ? null : 512,
                    Categories = options.TryGetProperty("categories", out var cats)
                        ? cats.EnumerateArray().Select(x => x.GetString()!).ToHashSet()
                        : null,
                });
            case "toxicity_pt":
                return new ToxicityPtGuardrail(new ToxicityPtGuardrailOptions
                {
                    ModelDirectory = Path.Combine(root, "toxiguardrail-pt"),
                    Enabled = enabled,
                    Threshold = D("threshold") ?? 0.0,
                    MaxLength = chunking ? null : 512,
                });
            case "prompt_injection":
                return new PromptInjectionGuardrail(new PromptInjectionGuardrailOptions
                {
                    ModelDirectory = Path.Combine(root, "deberta-injection"),
                    ModelId = promptGuardModel,
                    Enabled = enabled,
                    ConfidenceThreshold = D("confidence_threshold") ?? 0.5,
                });
            default:
                throw new ArgumentException(kind);
        }
    }

    private static void AssertSameMetadata(JsonElement expected, IDictionary<string, object?> actual, string what, MaxDelta delta)
    {
        Assert.Equal(
            expected.EnumerateObject().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal),
            actual.Keys.OrderBy(n => n, StringComparer.Ordinal));
        foreach (var property in expected.EnumerateObject())
        {
            AssertSameValue(property.Value, actual[property.Name], $"{what} metadata.{property.Name}", delta);
        }
    }

    private static void AssertSameValue(JsonElement expected, object? actual, string what, MaxDelta delta)
    {
        switch (expected.ValueKind)
        {
            case JsonValueKind.Number:
                Fixtures.AssertClose(expected.GetDouble(), Convert.ToDouble(actual, CultureInfo.InvariantCulture), what, delta);
                break;
            case JsonValueKind.String:
                Assert.True(expected.GetString() == (string?)actual, $"{what}: expected '{expected.GetString()}', got '{actual}'");
                break;
            case JsonValueKind.Object:
                var dictionary = Assert.IsAssignableFrom<IDictionary<string, object?>>(actual);
                Assert.Equal(expected.EnumerateObject().Select(p => p.Name), dictionary.Keys);
                foreach (var property in expected.EnumerateObject())
                {
                    AssertSameValue(property.Value, dictionary[property.Name], $"{what}.{property.Name}", delta);
                }
                break;
            default:
                Assert.Equal(expected.GetRawText(), System.Text.Json.JsonSerializer.Serialize(actual));
                break;
        }
    }

    private static string? StringOrNull(JsonElement element) => element.ValueKind == JsonValueKind.Null ? null : element.GetString();

    private static string? SnakeCase(BlockStrategy? strategy) => strategy switch
    {
        null => null,
        BlockStrategy.RaiseException => "raise_exception",
        BlockStrategy.ReturnEmpty => "return_empty",
        BlockStrategy.ReturnErrorMessage => "return_error_message",
        BlockStrategy.SkipFunction => "skip_function",
        _ => throw new ArgumentOutOfRangeException(nameof(strategy)),
    };

    private static string Short(string text) => text.Length <= 40 ? text : text.Substring(0, 40) + "…";

    private void Report(string model, MaxDelta delta) =>
        _output.WriteLine($"{model}: {delta.Count} values compared, max |Δ| = {delta.Value:E3}");
}
