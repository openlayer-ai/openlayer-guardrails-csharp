using System.Text.Json;
using Openlayer.Guardrails.Onnx;

namespace Openlayer.Guardrails.Onnx.Tests;

/// <summary>
/// Locates the parity fixtures (committed) and the exported models (not committed).
/// Model-backed tests skip when <c>OPENLAYER_GUARDRAILS_MODELS_DIR</c> is not set or does not
/// hold the model they need; see tests/parity/README.md.
/// </summary>
internal static class Fixtures
{
    public const double Tolerance = 1e-4;

    private static readonly Lazy<JsonElement> ReferenceJson = new(() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(ParityDirectory, "fixtures", "onnx_reference.json"))).RootElement);

    public static JsonElement Reference => ReferenceJson.Value;

    public static string ParityDirectory
    {
        get
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir != null)
            {
                var candidate = Path.Combine(dir.FullName, "tests", "parity");
                if (Directory.Exists(Path.Combine(candidate, "fixtures")))
                {
                    return candidate;
                }
                dir = dir.Parent;
            }
            throw new DirectoryNotFoundException("tests/parity/fixtures not found above " + AppContext.BaseDirectory);
        }
    }

    public static string TokenizerJson(string model) =>
        Path.Combine(ParityDirectory, "fixtures", "tokenizers", model, "tokenizer.json");

    /// <summary>The exported model directory, or a skip when it is absent.</summary>
    public static string RequireModel(string name)
    {
        var root = Environment.GetEnvironmentVariable(OnnxModelOptions.ModelsDirEnvironmentVariable);
        Skip.If(string.IsNullOrEmpty(root), $"{OnnxModelOptions.ModelsDirEnvironmentVariable} is not set");
        var directory = Path.Combine(root!, name);
        Skip.IfNot(File.Exists(Path.Combine(directory, "model.onnx")), $"{directory}/model.onnx is missing");
        return directory;
    }

    public static long[] Ids(JsonElement array) => array.EnumerateArray().Select(e => e.GetInt64()).ToArray();

    public static double[] Doubles(JsonElement array) => array.EnumerateArray().Select(e => e.GetDouble()).ToArray();

    /// <summary>JSON value to the shapes a C# caller passes a guardrail: dictionaries, lists, strings, longs, bools.</summary>
    public static object? ToClr(JsonElement element) => element.ValueKind switch
    {
        JsonValueKind.Object => element.EnumerateObject().ToDictionary(p => p.Name, p => ToClr(p.Value)),
        JsonValueKind.Array => element.EnumerateArray().Select(ToClr).ToList(),
        JsonValueKind.String => element.GetString(),
        JsonValueKind.Number => element.TryGetInt64(out var l) ? l : element.GetDouble(),
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        _ => null,
    };

    public static void AssertClose(double expected, double actual, string what, MaxDelta delta)
    {
        var d = Math.Abs(expected - actual);
        delta.Observe(d);
        Assert.True(d <= Tolerance, $"{what}: expected {expected}, got {actual} (|Δ|={d})");
    }
}

/// <summary>Tracks the largest absolute difference seen, so tests can report it.</summary>
internal sealed class MaxDelta
{
    public double Value { get; private set; }

    public int Count { get; private set; }

    public void Observe(double delta)
    {
        Count++;
        Value = Math.Max(Value, delta);
    }
}
