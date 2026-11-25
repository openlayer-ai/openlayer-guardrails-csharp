using System.Text;
using Openlayer.Guardrails.Nlp;
using Xunit.Abstractions;

namespace Openlayer.Guardrails.Tests;

/// <summary>
/// Compares the C# port with the Python reference (tests/parity/reference.py). Regenerate the
/// fixture after any change to the corpus, the configs or the pinned Python versions.
/// </summary>
public class ParityTests
{
    private readonly ITestOutputHelper _output;

    public ParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    public static IEnumerable<object[]> ConfigIds() => Fixture.Load().Configs.Select(c => new object[] { c.GetProperty("id").GetString()! });

    [Fact]
    public void Tokenizer_matches_spaCy_exactly()
    {
        var fixture = Fixture.Load();
        var failures = new StringBuilder();
        var count = 0;
        foreach (var record in fixture.Texts)
        {
            var got = SpacyTokenizer.English.Tokenize(record.Text).Select(t => (t.Text, t.Idx)).ToList();
            if (!got.SequenceEqual(record.Tokens))
            {
                count++;
                failures.AppendLine($"{Escape(record.Text)}\n  got  {string.Join(" | ", got.Select(t => $"{t.Text}@{t.Idx}"))}\n  want {string.Join(" | ", record.Tokens.Select(t => $"{t.Text}@{t.Idx}"))}");
            }
        }
        Assert.True(count == 0, $"{count}/{fixture.Texts.Count} texts tokenize differently:\n{failures}");
    }

    [Fact]
    public void Keywords_match_spaCy_given_the_same_lemmas()
    {
        var fixture = Fixture.Load();
        foreach (var record in fixture.Texts)
        {
            var artifacts = new NlpArtifacts(new List<Token>(), record.Lemmas, new List<NlpEntity>());
            Assert.Equal(record.Keywords, artifacts.Keywords);
        }
    }

    /// <summary>
    /// The logic port is exact: given spaCy's tokens, lemmas and entities, every recognizer,
    /// context score, conflict rule, redaction and policy decision matches Python.
    /// </summary>
    [Theory]
    [MemberData(nameof(ConfigIds))]
    public void Guardrail_matches_Python_given_the_same_NLP_artifacts(string configId)
    {
        var fixture = Fixture.Load();
        var cfg = fixture.Configs.Single(c => c.GetProperty("id").GetString() == configId);
        var guardrail = Fixture.Build(cfg, new FixtureNlpEngine(fixture));
        var expected = fixture.Results[configId];
        var failures = new StringBuilder();
        var count = 0;
        for (var i = 0; i < fixture.Texts.Count; i++)
        {
            var diff = Fixture.Run(guardrail, fixture.Texts[i].Text).Diff(expected[i]);
            if (diff.Count > 0)
            {
                count++;
                if (count <= 25)
                {
                    failures.AppendLine($"{Escape(fixture.Texts[i].Text)}\n  " + string.Join("\n  ", diff));
                }
            }
        }
        Assert.True(count == 0, $"{configId}: {count}/{fixture.Texts.Count} texts differ:\n{failures}");
    }

    /// <summary>
    /// End to end with the C# NLP pipeline (no NER model). spaCy's NER is replaced, so results
    /// may differ only in NER entity types; every other entity must match Python exactly.
    /// The agreement rates are written to the test output.
    /// </summary>
    [Theory]
    [MemberData(nameof(ConfigIds))]
    public void Guardrail_matches_Python_end_to_end_except_NER_entities(string configId)
    {
        var ner = new HashSet<string> { "DATE_TIME", "PERSON", "LOCATION", "ORGANIZATION", "NRP" };
        var fixture = Fixture.Load();
        var cfg = fixture.Configs.Single(c => c.GetProperty("id").GetString() == configId);
        var guardrail = Fixture.Build(cfg, new NlpEngine());
        var expected = fixture.Results[configId];
        var actionAgree = 0;
        var fullAgree = 0;
        var report = new StringBuilder();
        var failures = new StringBuilder();
        for (var i = 0; i < fixture.Texts.Count; i++)
        {
            var got = Fixture.Run(guardrail, fixture.Texts[i].Text);
            var diff = got.Diff(expected[i]);
            if (got.Action == expected[i].Action) actionAgree++;
            if (diff.Count == 0)
            {
                fullAgree++;
                continue;
            }

            var line = $"{Escape(fixture.Texts[i].Text)}\n  " + string.Join("\n  ", diff);
            report.AppendLine(line);
            var gotSet = got.Analyze.Select(r => r.ToString()).ToHashSet();
            var wantSet = expected[i].Analyze.Select(r => r.ToString()).ToHashSet();
            gotSet.SymmetricExceptWith(wantSet);
            var nerOnly = gotSet.Count > 0 && gotSet.All(r => ner.Contains(r.TrimStart('(').Split(',')[0]));
            if (!nerOnly)
            {
                failures.AppendLine(line);
            }
        }
        var n = fixture.Texts.Count;
        _output.WriteLine($"{configId}: action agreement {actionAgree}/{n} ({100.0 * actionAgree / n:F1}%), exact agreement {fullAgree}/{n} ({100.0 * fullAgree / n:F1}%)");
        _output.WriteLine(report.ToString());
        Assert.True(failures.Length == 0, $"{configId}: differences outside NER entity types:\n{failures}");
    }

    private static string Escape(string s) => s.Replace("\n", "\\n").Replace("\t", "\\t");
}
