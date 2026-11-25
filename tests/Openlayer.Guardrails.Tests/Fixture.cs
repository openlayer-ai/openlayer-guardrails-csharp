using System.Text.Json;
using Openlayer.Guardrails.Analysis;
using Openlayer.Guardrails.Nlp;
using Openlayer.Guardrails.Pii;

namespace Openlayer.Guardrails.Tests;

/// <summary>The Python reference output written by tests/parity/reference.py.</summary>
public sealed class Fixture
{
    private static readonly Lazy<Fixture> Instance = new(() => new Fixture());

    public static Fixture Load() => Instance.Value;

    private Fixture()
    {
        var dir = Path.Combine(AppContext.BaseDirectory, "fixtures");
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "presidio_reference.json")));
        var root = doc.RootElement;
        Versions = root.GetProperty("versions").EnumerateObject().ToDictionary(p => p.Name, p => p.Value.ToString());
        foreach (var t in root.GetProperty("texts").EnumerateArray())
        {
            Texts.Add(new TextRecord(
                t.GetProperty("text").GetString()!,
                t.GetProperty("tokens").EnumerateArray().Select(x => (x[0].GetString()!, x[1].GetInt32())).ToList(),
                t.GetProperty("lemmas").EnumerateArray().Select(x => x.GetString()!).ToList(),
                t.GetProperty("keywords").EnumerateArray().Select(x => x.GetString()!).ToList(),
                t.GetProperty("entities").EnumerateArray().Select(x => (x[0].GetString()!, x[1].GetInt32(), x[2].GetInt32(), x[3].GetDouble())).ToList()));
        }
        foreach (var cfg in root.GetProperty("results").EnumerateObject())
        {
            Results[cfg.Name] = cfg.Value.EnumerateArray().Select(r => new Outcome(
                r.GetProperty("analyze").EnumerateArray().Select(x => (x[0].GetString()!, x[1].GetInt32(), x[2].GetInt32(), x[3].GetDouble())).ToList(),
                r.GetProperty("action").GetString()!,
                r.GetProperty("modified").ValueKind == JsonValueKind.Null ? null : r.GetProperty("modified").GetString(),
                r.GetProperty("detected").EnumerateArray().Select(x => x.GetString()!).ToList(),
                r.GetProperty("blocked").EnumerateArray().Select(x => x.GetString()!).ToList(),
                r.GetProperty("redacted").EnumerateArray().Select(x => x.GetString()!).ToList(),
                r.GetProperty("reason").ValueKind == JsonValueKind.Null ? null : r.GetProperty("reason").GetString(),
                r.GetProperty("cpni_categories").ValueKind == JsonValueKind.Array
                    ? r.GetProperty("cpni_categories").EnumerateArray().Select(x => x.GetString()!).ToList()
                    : null)).ToList();
        }

        using var cfgDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "configs.json")));
        foreach (var cfg in cfgDoc.RootElement.EnumerateArray())
        {
            Configs.Add(cfg.Clone());
        }
    }

    public Dictionary<string, string> Versions { get; }

    public List<TextRecord> Texts { get; } = new();

    public Dictionary<string, List<Outcome>> Results { get; } = new();

    public List<JsonElement> Configs { get; } = new();

    /// <summary>Build the C# guardrail for a configs.json entry.</summary>
    public static PresidioGuardrail Build(JsonElement cfg, INlpEngine? nlp)
    {
        var options = new PresidioGuardrailOptions { NlpEngine = nlp };
        if (cfg.TryGetProperty("options", out var o))
        {
            HashSet<string>? Set(string name) => o.TryGetProperty(name, out var v) ? v.EnumerateArray().Select(x => x.GetString()!).ToHashSet() : null;
            options.BlockEntities = Set("block_entities");
            options.RedactEntities = Set("redact_entities");
            options.PseudonymizeEntities = Set("pseudonymize_entities");
            if (o.TryGetProperty("pseudonym_key", out var key)) options.PseudonymKey = key.GetString();
            if (o.TryGetProperty("checksum_mode", out var mode)) options.ChecksumMode = mode.GetString() == "off" ? ChecksumMode.Off : ChecksumMode.Filter;
            if (o.TryGetProperty("confidence_threshold", out var th)) options.ConfidenceThreshold = th.GetDouble();
            if (o.TryGetProperty("context_suffix_count", out var cs)) options.ContextSuffixCount = cs.GetInt32();
        }
        return cfg.GetProperty("kind").GetString() == "pii" ? new PiiGuardrail(options) : new CpniGuardrail(options);
    }

    /// <summary>Normalize a C# outcome to the fixture's shape.</summary>
    public static Outcome Run(PresidioGuardrail g, string text)
    {
        var analyzed = g.AnalyzeText(text)
            .Select(r => (r.EntityType, r.Start, r.End, r.Score))
            .OrderBy(r => r.Start).ThenBy(r => r.End).ThenBy(r => r.EntityType, StringComparer.Ordinal)
            .ToList();
        var res = g.CheckInput(new Dictionary<string, object?> { ["text"] = text });
        var md = res.Metadata;
        List<string> L(string key) => md.TryGetValue(key, out var v) && v is IEnumerable<string> e ? e.ToList() : new List<string>();
        string? modified = null;
        if (res.ModifiedData is IDictionary<object, object?> dict)
        {
            modified = (string?)dict["text"];
        }
        return new Outcome(
            analyzed,
            res.Action.ToString().ToLowerInvariant(),
            modified,
            L("detected_entities"),
            L("blocked_entities"),
            L("redacted_entities"),
            res.Reason,
            md.ContainsKey("cpni_categories") ? L("cpni_categories") : null);
    }
}

public sealed record TextRecord(
    string Text,
    List<(string Text, int Idx)> Tokens,
    List<string> Lemmas,
    List<string> Keywords,
    List<(string Label, int Start, int End, double Score)> Entities);

public sealed record Outcome(
    List<(string Type, int Start, int End, double Score)> Analyze,
    string Action,
    string? Modified,
    List<string> Detected,
    List<string> Blocked,
    List<string> Redacted,
    string? Reason,
    List<string>? CpniCategories)
{
    /// <summary>Differences against <paramref name="expected"/>, empty when equal.</summary>
    public List<string> Diff(Outcome expected)
    {
        var d = new List<string>();
        static string Fmt(List<(string, int, int, double)> rs) => string.Join(" ", rs.Select(r => $"{r.Item1}[{r.Item2}:{r.Item3}]={r.Item4:R}"));
        if (Fmt(Analyze) != Fmt(expected.Analyze)) d.Add($"analyze: got {Fmt(Analyze)} | want {Fmt(expected.Analyze)}");
        if (Action != expected.Action) d.Add($"action: got {Action} want {expected.Action}");
        if (Modified != expected.Modified) d.Add($"modified: got <{Modified}> want <{expected.Modified}>");
        if (!Detected.SequenceEqual(expected.Detected)) d.Add($"detected: got {string.Join(",", Detected)} want {string.Join(",", expected.Detected)}");
        if (!Blocked.SequenceEqual(expected.Blocked)) d.Add("blocked differs");
        if (!Redacted.SequenceEqual(expected.Redacted)) d.Add("redacted differs");
        if (Reason != expected.Reason) d.Add($"reason: got <{Reason}> want <{expected.Reason}>");
        if ((CpniCategories == null) != (expected.CpniCategories == null) || (CpniCategories != null && !CpniCategories.SequenceEqual(expected.CpniCategories!)))
            d.Add("cpni_categories differ");
        return d;
    }
}

/// <summary>An NLP engine that replays spaCy's artifacts from the fixture.</summary>
public sealed class FixtureNlpEngine : INlpEngine
{
    private readonly Dictionary<string, TextRecord> _byText;

    public FixtureNlpEngine(Fixture fixture)
    {
        _byText = fixture.Texts.ToDictionary(t => t.Text);
    }

    public IReadOnlyCollection<string> SupportedEntities => NlpEngine.ModelToPresidioEntityMapping.Values.Distinct().ToList();

    public NlpArtifacts Process(string text)
    {
        var r = _byText[text];
        var tokens = new List<Token>();
        for (var i = 0; i < r.Tokens.Count; i++)
        {
            tokens.Add(new Token(r.Tokens[i].Text, r.Tokens[i].Idx, false));
        }
        return new NlpArtifacts(tokens, r.Lemmas, r.Entities.Select(e => new NlpEntity(e.Label, e.Start, e.End, e.Score, "spacy")).ToList());
    }
}
