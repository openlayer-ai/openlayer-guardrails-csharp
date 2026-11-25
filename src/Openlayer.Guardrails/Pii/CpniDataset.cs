using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace Openlayer.Guardrails.Pii
{
    /// <summary>One labelled example from the bundled CPNI / telecom dataset.</summary>
    public sealed class CpniCase
    {
        public string Id { get; internal set; } = "";

        public string Text { get; internal set; } = "";

        /// <summary>Entity under test; <c>null</c> for boundary cases.</summary>
        public string? Entity { get; internal set; }

        /// <summary>The substring the case is about; occurs exactly once in <see cref="Text"/>.</summary>
        public string? ExpectedValue { get; internal set; }

        public bool ExpectDetected { get; internal set; }

        /// <summary>Entity types that must not appear anywhere in the results.</summary>
        public IReadOnlyList<string> ExpectAbsent { get; internal set; } = Array.Empty<string>();

        public string Category { get; internal set; } = "";

        public string Language { get; internal set; } = "en";

        public string Rationale { get; internal set; } = "";

        /// <summary>Offsets of <see cref="ExpectedValue"/> in <see cref="Text"/>.</summary>
        public (int Start, int End)? Span
        {
            get
            {
                if (ExpectedValue == null)
                {
                    return null;
                }
                var start = Text.IndexOf(ExpectedValue, StringComparison.Ordinal);
                return (start, start + ExpectedValue.Length);
            }
        }
    }

    /// <summary>
    /// The labelled corpus shipped with the Python package (<c>openlayer_guardrails/data/cpni_dataset.jsonl</c>).
    /// Every identifier is synthetic but structurally valid.
    /// </summary>
    public static class CpniDataset
    {
        public static List<CpniCase> Load(string? entity = null, string? category = null, string? language = null)
        {
            var cases = new List<CpniCase>();
            var lineNumber = 0;
            foreach (var raw in ResourceLoader.ReadText("cpni_dataset.jsonl").Split('\n'))
            {
                lineNumber++;
                var line = raw.Trim();
                if (line.Length == 0)
                {
                    continue;
                }
                using var doc = JsonDocument.Parse(line);
                var r = doc.RootElement;
                string? Opt(string name) => r.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
                var text = r.GetProperty("text").GetString()!;
                var value = Opt("expected_value");
                if (value != null)
                {
                    var occurrences = CountOccurrences(text, value);
                    if (occurrences != 1)
                    {
                        throw new FormatException(
                            $"cpni_dataset.jsonl:{lineNumber}: expected_value '{value}' occurs {occurrences} times in text; it must occur exactly once so the span is unambiguous");
                    }
                }
                cases.Add(new CpniCase
                {
                    Id = r.GetProperty("id").GetString()!,
                    Text = text,
                    Entity = Opt("entity"),
                    ExpectedValue = value,
                    ExpectDetected = r.GetProperty("expect_detected").GetBoolean(),
                    ExpectAbsent = r.TryGetProperty("expect_absent", out var absent) && absent.ValueKind == JsonValueKind.Array
                        ? absent.EnumerateArray().Select(e => e.GetString()!).ToList()
                        : new List<string>(),
                    Category = Opt("category") ?? "",
                    Language = Opt("language") ?? "en",
                    Rationale = Opt("rationale") ?? "",
                });
            }
            return cases
                .Where(c => entity == null || c.Entity == entity)
                .Where(c => category == null || c.Category == category)
                .Where(c => language == null || c.Language == language)
                .ToList();
        }

        private static int CountOccurrences(string text, string value)
        {
            var count = 0;
            var i = 0;
            while ((i = text.IndexOf(value, i, StringComparison.Ordinal)) >= 0)
            {
                count++;
                i += value.Length;
            }
            return count;
        }
    }
}
