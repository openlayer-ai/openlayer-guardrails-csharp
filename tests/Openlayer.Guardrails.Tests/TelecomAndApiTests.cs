using Openlayer.Guardrails.Analysis;
using Openlayer.Guardrails.Anonymization;
using Openlayer.Guardrails.Pii;

namespace Openlayer.Guardrails.Tests;

/// <summary>Ports of openlayer-guardrails/tests/test_telecom_recognizers.py, run on the C# NLP pipeline.</summary>
public class TelecomRecognizerTests
{
    private static readonly HashSet<string> TelecomRedact = Telecom.Entities.Concat(new[] { "PHONE_NUMBER", "EMAIL_ADDRESS" }).ToHashSet();

    private static readonly Lazy<PiiGuardrail> TelecomGuard = new(() => new PiiGuardrail(new PresidioGuardrailOptions { RedactEntities = TelecomRedact }));

    private static Dictionary<string, double> Detected(string text) =>
        TelecomGuard.Value.AnalyzeText(text).GroupBy(r => r.EntityType).ToDictionary(g => g.Key, g => g.Max(r => r.Score));

    public static IEnumerable<object[]> Cases() => CpniDataset.Load().Select(c => new object[] { c.Id });

    [Theory]
    [MemberData(nameof(Cases))]
    public void Dataset_case_behaves_as_labelled(string id)
    {
        var c = CpniDataset.Load().Single(x => x.Id == id);
        var found = Detected(c.Text);
        if (c.Entity != null)
        {
            Assert.True(c.ExpectDetected == found.ContainsKey(c.Entity), $"{c.Id}: {c.Entity} expected={c.ExpectDetected} in '{c.Text}'; got {string.Join(",", found.Keys)}. {c.Rationale}");
        }
        foreach (var absent in c.ExpectAbsent)
        {
            Assert.False(found.ContainsKey(absent), $"{c.Id}: {absent} must be absent from '{c.Text}'. {c.Rationale}");
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Detected_span_covers_the_identifier(string id)
    {
        var c = CpniDataset.Load().Single(x => x.Id == id);
        if (!c.ExpectDetected || c.ExpectedValue == null)
        {
            return;
        }
        var (start, end) = c.Span!.Value;
        var hits = TelecomGuard.Value.AnalyzeText(c.Text).Where(r => r.EntityType == c.Entity).ToList();
        Assert.NotEmpty(hits);
        Assert.Contains(hits, r => r.Start <= start && r.End >= end);
    }

    private const string BadLuhnImei = "handset IMEI 352099001761482 not registering";

    [Fact]
    public void Filter_mode_drops_bad_checksum() =>
        Assert.DoesNotContain("TELECOM_IMEI", Detected(BadLuhnImei).Keys);

    [Fact]
    public void Off_mode_keeps_bad_checksum()
    {
        var guard = new PiiGuardrail(new PresidioGuardrailOptions { RedactEntities = Telecom.Entities.ToHashSet(), ChecksumMode = ChecksumMode.Off });
        Assert.Contains(guard.AnalyzeText(BadLuhnImei), r => r.EntityType == "TELECOM_IMEI");
    }

    [Fact]
    public void Telecom_entities_are_opt_in()
    {
        Assert.Empty(PiiGuardrail.DefaultBlockEntities.Concat(PiiGuardrail.DefaultRedactEntities).Intersect(Telecom.Entities));
        var stock = new PiiGuardrail();
        Assert.DoesNotContain(stock.AnalyzeText("handset IMEI 352099001761481 not registering"), r => Telecom.Entities.Contains(r.EntityType));
    }

    [Fact]
    public void Context_carries_a_bare_digit_run_over_the_threshold()
    {
        var analyzer = TelecomGuard.Value.Analyzer;
        var with = analyzer.Analyze("handset IMEI 352099001761481 not registering", new[] { "TELECOM_IMEI" });
        var without = analyzer.Analyze("Order number 352099001761481 shipped yesterday", new[] { "TELECOM_IMEI" });
        Assert.True(with.Single(r => r.EntityType == "TELECOM_IMEI").Score >= 0.7);
        Assert.True(without.Single(r => r.EntityType == "TELECOM_IMEI").Score < 0.7);
    }

    [Fact]
    public void Imei_and_imsi_disambiguate_by_context()
    {
        Assert.Contains("TELECOM_IMEI", Detected("handset IMEI 352099001761481 blocked").Keys);
        Assert.Contains("TELECOM_IMSI", Detected("subscriber IMSI 724051234567890 roaming").Keys);
    }

    [Fact]
    public void Account_number_stub_requires_patterns_and_works_when_configured()
    {
        Assert.Throws<ArgumentException>(() => new TelecomAccountNumberRecognizer(Array.Empty<Pattern>()));
        var guard = new PiiGuardrail(new PresidioGuardrailOptions
        {
            RedactEntities = new HashSet<string> { "TELECOM_ACCOUNT_NUMBER" },
            ExtraRecognizers = new List<EntityRecognizer> { new TelecomAccountNumberRecognizer(new[] { new Pattern("acct", @"\bACC-\d{9}\b", 0.4) }) },
        });
        Assert.Contains(guard.AnalyzeText("billing account ACC-123456789 is past due"), r => r.EntityType == "TELECOM_ACCOUNT_NUMBER");
        Assert.DoesNotContain(TelecomGuard.Value.AnalyzeText("account ACC-123456789 past due"), r => r.EntityType == "TELECOM_ACCOUNT_NUMBER");
    }
}

public class ApiTests
{
    [Fact]
    public void Pseudonym_tokens_match_the_python_docstring()
    {
        // pseudonymize.py: "IMSI 724051234567890 and again 724-05-1234567890" both -> one token.
        var a = Pseudonym.Token("724051234567890", "k", "IMSI");
        var b = Pseudonym.Token("724-05-1234567890", "k", "IMSI");
        Assert.Equal(a, b);
        Assert.Matches("^<IMSI:[0-9a-f]{16}>$", a);
        Assert.Throws<ArgumentException>(() => Pseudonym.Token("x", ""));
    }

    [Fact]
    public void Pii_guardrail_blocks_and_redacts_like_the_readme()
    {
        var guard = new PiiGuardrail(new PresidioGuardrailOptions
        {
            BlockEntities = new HashSet<string> { "CREDIT_CARD", "US_SSN" },
            RedactEntities = new HashSet<string> { "EMAIL_ADDRESS", "PHONE_NUMBER" },
        });

        var blocked = guard.CheckInput(new Dictionary<string, object?> { ["message"] = "My email is john@example.com and SSN is 219-09-9999" });
        Assert.Equal(GuardrailAction.Block, blocked.Action);
        Assert.Equal(BlockStrategy.ReturnErrorMessage, blocked.BlockStrategy);

        // Presidio invalidates the well-known sample SSN 123-45-6789, so it is not detected (same as Python).
        var sample = guard.CheckInput(new Dictionary<string, object?> { ["message"] = "SSN is 123-45-6789" });
        Assert.Equal(GuardrailAction.Allow, sample.Action);

        var modified = guard.CheckInput(new Dictionary<string, object?> { ["message"] = "My email is john@example.com", ["n"] = 3 });
        Assert.Equal(GuardrailAction.Modify, modified.Action);
        var data = Assert.IsAssignableFrom<IDictionary<object, object?>>(modified.ModifiedData);
        Assert.Equal("My email is [EMAIL-REDACTED]", data["message"]);
        Assert.Equal(3, data["n"]);
    }

    [Fact]
    public void Nested_inputs_are_walked_and_rebuilt()
    {
        var guard = new PiiGuardrail();
        var input = new Dictionary<string, object?>
        {
            ["messages"] = new List<object?> { new Dictionary<string, object?> { ["content"] = "mail me at a.b@example.org" }, "hi" },
        };
        var result = guard.CheckInput(input);
        Assert.Equal(GuardrailAction.Modify, result.Action);
        var messages = (List<object?>)((IDictionary<object, object?>)result.ModifiedData!)["messages"]!;
        Assert.Equal("mail me at [EMAIL-REDACTED]", ((IDictionary<object, object?>)messages[0]!)["content"]);
        Assert.Equal("hi", messages[1]);
    }

    [Fact]
    public void Disabled_and_empty_inputs_allow()
    {
        var guard = new PiiGuardrail(new PresidioGuardrailOptions { Enabled = false });
        Assert.Equal("disabled", guard.CheckInput(new Dictionary<string, object?> { ["x"] = "123-45-6789" }).Metadata["reason"]);
        Assert.Equal("no_text_content", new PiiGuardrail().CheckOutput(42, new Dictionary<string, object?>()).Metadata["reason"]);
    }

    [Fact]
    public void Cpni_guardrail_pseudonymizes_with_a_key_and_reports_categories()
    {
        var guard = new CpniGuardrail(new PresidioGuardrailOptions { PseudonymKey = "secret" });
        var result = guard.CheckInput(new Dictionary<string, object?> { ["msg"] = "handset IMEI 352099001761481 blocked" });
        Assert.Equal(GuardrailAction.Modify, result.Action);
        var text = (string)((IDictionary<object, object?>)result.ModifiedData!)["msg"]!;
        Assert.Equal($"handset IMEI {Pseudonym.Token("352099001761481", "secret", "IMEI")} blocked", text);
        Assert.Equal(new[] { "technical_configuration" }, (IEnumerable<string>)result.Metadata["cpni_categories"]!);
        Assert.Equal(true, result.Metadata["pseudonymized"]);
    }

    [Fact]
    public void Pseudonymize_without_key_is_rejected() =>
        Assert.Throws<ArgumentException>(() => new PiiGuardrail(new PresidioGuardrailOptions { PseudonymizeEntities = new HashSet<string> { "EMAIL_ADDRESS" } }));

    [Fact]
    public void Guardrail_is_thread_safe()
    {
        var guard = new PiiGuardrail();
        var texts = new[] { "email a@example.com", "card 4111 1111 1111 1111", "nothing here", "call 212-555-0198 now" };
        var expected = texts.Select(t => guard.CheckInput(new Dictionary<string, object?> { ["t"] = t }).Action).ToArray();
        Parallel.For(0, 200, i =>
        {
            var t = texts[i % texts.Length];
            Assert.Equal(expected[i % texts.Length], guard.CheckInput(new Dictionary<string, object?> { ["t"] = t }).Action);
        });
    }
}
