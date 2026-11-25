using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Openlayer.Guardrails.Nlp;
using PhoneNumbers;

namespace Openlayer.Guardrails.Analysis
{
    /// <summary>
    /// The recognizers Presidio's default English registry loads, built from the patterns, scores
    /// and context words exported from the installed Presidio
    /// (<c>Resources/presidio_recognizers.json</c>). Validators are ported by hand.
    /// </summary>
    public static class PredefinedRecognizers
    {
        private static readonly Lazy<RecognizerSpecs> Specs = new Lazy<RecognizerSpecs>(RecognizerSpecs.Load);

        /// <summary>The Presidio version the patterns were exported from.</summary>
        public static string PresidioVersion => Specs.Value.PresidioVersion;

        /// <summary>
        /// A new instance of every recognizer in Presidio's default English registry, in registry
        /// order, followed by the NER recognizer.
        /// </summary>
        public static List<EntityRecognizer> CreateDefault()
        {
            var list = new List<EntityRecognizer>();
            foreach (var spec in Specs.Value.Recognizers)
            {
                var r = Create(spec);
                if (r != null)
                {
                    list.Add(r);
                }
            }
            return list;
        }

        private static EntityRecognizer? Create(RecognizerSpec s)
        {
            switch (s.ClassName)
            {
                case "CreditCardRecognizer": return new CreditCardRecognizer(s);
                case "UsSsnRecognizer": return new UsSsnRecognizer(s);
                case "NhsRecognizer": return new NhsRecognizer(s);
                case "CryptoRecognizer": return new CryptoRecognizer(s);
                case "EmailRecognizer": return new EmailRecognizer(s);
                case "IbanRecognizer": return new IbanRecognizer(s, Specs.Value.IbanRegexPerCountry);
                case "IpRecognizer": return new IpRecognizer(s);
                case "MedicalLicenseRecognizer": return new MedicalLicenseRecognizer(s);
                case "MacAddressRecognizer": return new MacAddressRecognizer(s);
                case "UuidRecognizer": return new UuidRecognizer(s);
                case "PhoneRecognizer": return new PhoneRecognizer(s);
                case "SpacyRecognizer": return new NlpEntityRecognizer();
                default:
                    // UsBank, UsLicense, UsItin, UsPassport, Date, Url: patterns only.
                    return new PatternRecognizer(s.Entities[0], s.Patterns, s.Name, s.Context, s.Flags);
            }
        }

        internal static (string, string)[] DefaultReplacementPairs => new[] { ("-", ""), (" ", "") };

        internal static int Digit(char c) => (int)char.GetNumericValue(c);
    }

    internal sealed class RecognizerSpec
    {
        public string ClassName = "";
        public string Name = "";
        public List<string> Entities = new List<string>();
        public List<string> Context = new List<string>();
        public List<Pattern> Patterns = new List<Pattern>();
        public PythonRegexFlags Flags = PatternRecognizer.DefaultFlags;
        public (string, string)[]? ReplacementPairs;
        public double Score;
        public List<string> SupportedRegions = new List<string>();
        public int Leniency = 1;
    }

    internal sealed class RecognizerSpecs
    {
        public string PresidioVersion = "";
        public List<RecognizerSpec> Recognizers = new List<RecognizerSpec>();
        public Dictionary<string, string> IbanRegexPerCountry = new Dictionary<string, string>();

        public static RecognizerSpecs Load()
        {
            using var doc = ResourceLoader.LoadJson("presidio_recognizers.json");
            var root = doc.RootElement;
            var specs = new RecognizerSpecs { PresidioVersion = root.GetProperty("presidio_analyzer_version").GetString()! };
            foreach (var r in root.GetProperty("recognizers").EnumerateArray())
            {
                var s = new RecognizerSpec
                {
                    ClassName = r.GetProperty("class").GetString()!,
                    Name = r.GetProperty("name").GetString()!,
                    Entities = r.GetProperty("entities").EnumerateArray().Select(e => e.GetString()!).ToList(),
                    Context = r.GetProperty("context").EnumerateArray().Select(e => e.GetString()!).ToList(),
                };
                if (r.TryGetProperty("patterns", out var patterns))
                {
                    s.Patterns = patterns.EnumerateArray()
                        .Select(p => new Pattern(p.GetProperty("name").GetString()!, p.GetProperty("regex").GetString()!, p.GetProperty("score").GetDouble()))
                        .ToList();
                    s.Flags = (PythonRegexFlags)r.GetProperty("global_regex_flags").GetInt32();
                    if (r.TryGetProperty("replacement_pairs", out var pairs) && pairs.ValueKind == JsonValueKind.Array)
                    {
                        s.ReplacementPairs = pairs.EnumerateArray().Select(p => (p[0].GetString()!, p[1].GetString()!)).ToArray();
                    }
                }
                if (r.TryGetProperty("score", out var score))
                {
                    s.Score = score.GetDouble();
                    s.SupportedRegions = r.GetProperty("supported_regions").EnumerateArray().Select(e => e.GetString()!).ToList();
                    s.Leniency = r.GetProperty("leniency").GetInt32();
                }
                specs.Recognizers.Add(s);
            }
            foreach (var p in root.GetProperty("iban_regex_per_country").EnumerateObject())
            {
                specs.IbanRegexPerCountry[p.Name] = p.Value.GetString()!;
            }
            return specs;
        }
    }

    /// <summary>Base for exported pattern recognizers with a hand-ported validator.</summary>
    public abstract class SpecPatternRecognizer : PatternRecognizer
    {
        internal SpecPatternRecognizer(RecognizerSpec s)
            : base(s.Entities[0], s.Patterns, s.Name, s.Context, s.Flags)
        {
            ReplacementPairs = s.ReplacementPairs ?? PredefinedRecognizers.DefaultReplacementPairs;
        }

        protected (string, string)[] ReplacementPairs { get; }
    }

    public sealed class CreditCardRecognizer : SpecPatternRecognizer
    {
        internal CreditCardRecognizer(RecognizerSpec s) : base(s) { }

        public override bool? ValidateResult(string patternText)
        {
            var digits = SanitizeValue(patternText, ReplacementPairs).Select(PredefinedRecognizers.Digit).ToList();
            var checksum = 0;
            for (var i = digits.Count - 1; i >= 0; i -= 2)
            {
                checksum += digits[i];
            }
            for (var i = digits.Count - 2; i >= 0; i -= 2)
            {
                var doubled = digits[i] * 2;
                checksum += doubled / 10 + doubled % 10;
            }
            return checksum % 10 == 0;
        }
    }

    public sealed class UsSsnRecognizer : SpecPatternRecognizer
    {
        internal UsSsnRecognizer(RecognizerSpec s) : base(s) { }

        public override bool? InvalidateResult(string patternText)
        {
            if (patternText.Where(c => c == '.' || c == '-' || c == ' ').Distinct().Count() > 1)
            {
                return true;
            }
            var only = new string(patternText.Where(char.IsDigit).ToArray());
            if (only.All(c => c == only[0]))
            {
                return true;
            }
            if (Slice(only, 3, 5) == "00" || Slice(only, 5, only.Length) == "0000")
            {
                return true;
            }
            var first3 = Slice(only, 0, 3);
            if (first3 == "000" || first3 == "666")
            {
                return true;
            }
            return only == "123456789" || only == "987654320" || only == "078051120";
        }

        private static string Slice(string s, int start, int end)
        {
            start = Math.Min(start, s.Length);
            end = Math.Min(end, s.Length);
            return end > start ? s.Substring(start, end - start) : string.Empty;
        }
    }

    public sealed class NhsRecognizer : SpecPatternRecognizer
    {
        internal NhsRecognizer(RecognizerSpec s) : base(s) { }

        public override bool? ValidateResult(string patternText)
        {
            var text = SanitizeValue(patternText, ReplacementPairs);
            var total = 0;
            for (var i = 0; i < text.Length && i < 11; i++)
            {
                total += PredefinedRecognizers.Digit(text[i]) * (10 - i);
            }
            return total % 11 == 0;
        }
    }

    public sealed class MedicalLicenseRecognizer : SpecPatternRecognizer
    {
        internal MedicalLicenseRecognizer(RecognizerSpec s) : base(s) { }

        public override bool? ValidateResult(string patternText)
        {
            var sanitized = SanitizeValue(patternText, ReplacementPairs);
            var digits = sanitized.Substring(Math.Min(2, sanitized.Length)).Select(PredefinedRecognizers.Digit).ToList();
            var checksum = digits[digits.Count - 1];
            digits.RemoveAt(digits.Count - 1);
            var even = 0;
            for (var i = digits.Count - 1; i >= 0; i -= 2)
            {
                even += digits[i];
            }
            var odd = 0;
            for (var i = digits.Count - 2; i >= 0; i -= 2)
            {
                odd += digits[i];
            }
            var value = -checksum + 2 * even + odd;
            return ((value % 10) + 10) % 10 == 0;
        }
    }

    public sealed class CryptoRecognizer : SpecPatternRecognizer
    {
        private const string Charset = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
        private const string Base58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

        internal CryptoRecognizer(RecognizerSpec s) : base(s) { }

        public override bool? ValidateResult(string patternText)
        {
            if (patternText.StartsWith("1", StringComparison.Ordinal) || patternText.StartsWith("3", StringComparison.Ordinal))
            {
                var bytes = DecodeBase58(patternText);
                if (bytes == null || bytes.Length < 4)
                {
                    return false;
                }
                using var sha = SHA256.Create();
                var hash = sha.ComputeHash(sha.ComputeHash(bytes, 0, bytes.Length - 4));
                return bytes.Skip(bytes.Length - 4).SequenceEqual(hash.Take(4));
            }
            if (patternText.StartsWith("bc1", StringComparison.Ordinal))
            {
                return Bech32Valid(patternText);
            }
            return false;
        }

        private static byte[]? DecodeBase58(string text)
        {
            var origLen = text.Length;
            var stripped = text.TrimStart('1');
            var n = BigInteger.Zero;
            foreach (var c in stripped)
            {
                var index = Base58.IndexOf(c);
                if (index < 0)
                {
                    return null;
                }
                n = n * 58 + index;
            }
            var bitLength = n.IsZero ? 0 : (int)Math.Floor(BigInteger.Log(n, 2)) + 1;
            // Guard Log rounding at powers of two.
            while (bitLength > 0 && BigInteger.Pow(2, bitLength - 1) > n) bitLength--;
            while (BigInteger.Pow(2, bitLength) <= n) bitLength++;
            var length = origLen - stripped.Length + (bitLength + 7) / 8;
            var magnitude = Enumerable.Reverse(n.ToByteArray()).SkipWhile(b => b == 0).ToArray();
            if (magnitude.Length > length)
            {
                return null;
            }
            var result = new byte[length];
            Array.Copy(magnitude, 0, result, length - magnitude.Length, magnitude.Length);
            return result;
        }

        private static bool Bech32Valid(string bech)
        {
            if (bech.Any(x => x < 33 || x > 126) || (bech.ToLowerInvariant() != bech && bech.ToUpperInvariant() != bech))
            {
                return false;
            }
            bech = bech.ToLowerInvariant();
            var pos = bech.LastIndexOf('1');
            if (pos < 1 || pos + 7 > bech.Length || bech.Length > 90)
            {
                return false;
            }
            if (!bech.Substring(pos + 1).All(x => Charset.IndexOf(x) >= 0))
            {
                return false;
            }
            var hrp = bech.Substring(0, pos);
            var values = hrp.Select(x => (int)x >> 5).Concat(new[] { 0 }).Concat(hrp.Select(x => (int)x & 31))
                .Concat(bech.Substring(pos + 1).Select(x => Charset.IndexOf(x)));
            var generator = new[] { 996825010, 642813549, 513874426, 1027748829, 705979059 };
            long chk = 1;
            foreach (var value in values)
            {
                var top = chk >> 25;
                chk = ((chk & 33554431) << 5) ^ value;
                for (var i = 0; i < 5; i++)
                {
                    chk ^= ((top >> i) & 1) != 0 ? generator[i] : 0;
                }
            }
            return chk == 1 || chk == 734539939;
        }
    }

    public sealed class EmailRecognizer : SpecPatternRecognizer
    {
        internal EmailRecognizer(RecognizerSpec s) : base(s) { }

        /// <summary><c>tldextract.extract(text).fqdn != ''</c>, forcing a score of 1.0 when true.</summary>
        public override bool? ValidateResult(string patternText) => PublicSuffixList.HasFqdn(patternText);
    }

    public sealed class IpRecognizer : SpecPatternRecognizer
    {
        internal IpRecognizer(RecognizerSpec s) : base(s) { }

        /// <summary>Invalid when Python's <c>ipaddress.ip_interface</c> rejects it.</summary>
        public override bool? InvalidateResult(string patternText) => PythonIpAddress.IsValidInterface(patternText) ? (bool?)null : true;
    }

    public sealed class MacAddressRecognizer : SpecPatternRecognizer
    {
        private static readonly Regex Hex12 = new Regex("^[0-9A-Fa-f]{12}$", RegexOptions.CultureInvariant);

        internal MacAddressRecognizer(RecognizerSpec s) : base(s) { }

        public override bool? InvalidateResult(string patternText)
        {
            var cleaned = new string(patternText.Where(c => c != ':' && c != '-' && c != '.').ToArray());
            if (!Hex12.IsMatch(cleaned) || cleaned.EndsWith("\n", StringComparison.Ordinal))
            {
                return true;
            }
            var upper = cleaned.ToUpperInvariant();
            return upper == "FFFFFFFFFFFF" || upper == "000000000000";
        }
    }

    public sealed class UuidRecognizer : SpecPatternRecognizer
    {
        internal UuidRecognizer(RecognizerSpec s) : base(s) { }

        public override bool? InvalidateResult(string patternText)
        {
            if (patternText.ToLowerInvariant() == "00000000-0000-0000-0000-000000000000")
            {
                return true;
            }
            var groups = patternText.Split('-');
            if (groups.Length != 5 || groups.Any(g => g.Length == 0))
            {
                return true;
            }
            if ("12345678".IndexOf(char.ToLowerInvariant(groups[2][0])) < 0)
            {
                return true;
            }
            return "89ab".IndexOf(char.ToLowerInvariant(groups[3][0])) < 0;
        }
    }

    /// <summary>
    /// IBAN with checksum and per-country format validation. Ports Presidio's custom
    /// <c>IbanRecognizer.analyze</c>, which tries the longest group match first.
    /// </summary>
    public sealed class IbanRecognizer : SpecPatternRecognizer
    {
        private readonly Dictionary<string, Regex> _countryFormats;

        internal IbanRecognizer(RecognizerSpec s, Dictionary<string, string> regexPerCountry) : base(s)
        {
            _countryFormats = regexPerCountry.ToDictionary(
                p => p.Key,
                p => PythonRegex.Compile(p.Value, PythonRegexFlags.DotAll | PythonRegexFlags.Multiline));
        }

        public override List<RecognizerResult> Analyze(string text, IReadOnlyCollection<string> entities, NlpArtifacts? nlpArtifacts)
        {
            var results = new List<RecognizerResult>();
            foreach (var pattern in Patterns)
            {
                var regex = PythonRegex.Compile(pattern.Regex, Flags);
                foreach (Match match in regex.Matches(text))
                {
                    for (var g = match.Groups.Count - 1; g >= 1; g--)
                    {
                        var start = match.Index;
                        var group = match.Groups[g];
                        var groupEnd = group.Success ? group.Index + group.Length : -1;
                        var end = groupEnd > 0 ? groupEnd : match.Index + match.Length;
                        if (end <= start)
                        {
                            continue;
                        }
                        var current = text.Substring(start, end - start);
                        var score = pattern.Score;
                        var validation = ValidateResult(current);
                        if (validation.HasValue)
                        {
                            score = validation.Value ? MaxScore : MinScore;
                        }
                        if (score > MinScore)
                        {
                            results.Add(NewResult(SupportedEntities[0], start, end, score));
                            break;
                        }
                    }
                }
            }
            return results;
        }

        public override bool? ValidateResult(string patternText)
        {
            var iban = SanitizeValue(patternText, ReplacementPairs);
            if (iban.Length < 4)
            {
                return false;
            }
            var checkDigits = GenerateCheckDigits(iban);
            if (checkDigits == null || checkDigits != iban.Substring(2, 2))
            {
                return false;
            }
            if (IsValidFormat(iban))
            {
                return true;
            }
            return IsValidFormat(iban.ToUpperInvariant()) ? (bool?)null : false;
        }

        private static string? GenerateCheckDigits(string iban)
        {
            var transformed = (iban.Substring(0, 2) + "00" + iban.Substring(4)).ToUpperInvariant();
            var rearranged = transformed.Substring(4) + transformed.Substring(0, 4);
            var number = new StringBuilder();
            foreach (var c in rearranged)
            {
                if (c >= '0' && c <= '9')
                {
                    number.Append(c);
                }
                else if (c >= 'A' && c <= 'Z')
                {
                    number.Append((c - 'A' + 10).ToString(CultureInfo.InvariantCulture));
                }
                else
                {
                    return null;
                }
            }
            var value = BigInteger.Parse(number.ToString(), CultureInfo.InvariantCulture);
            return (98 - (int)(value % 97)).ToString("00", CultureInfo.InvariantCulture);
        }

        private bool IsValidFormat(string iban)
        {
            if (iban.Length < 2 || !_countryFormats.TryGetValue(iban.Substring(0, 2), out var regex))
            {
                return false;
            }
            var m = regex.Match(iban);
            return m.Success && m.Index == 0;
        }
    }

    /// <summary>
    /// Phone numbers via libphonenumber, region by region. Ports Presidio's <c>PhoneRecognizer</c>.
    /// </summary>
    public sealed class PhoneRecognizer : EntityRecognizer
    {
        private readonly double _score;
        private readonly IReadOnlyList<string> _regions;
        private readonly PhoneNumberUtil.Leniency _leniency;

        internal PhoneRecognizer(RecognizerSpec s)
            : base(s.Entities, s.Name, s.Context)
        {
            _score = s.Score;
            _regions = s.SupportedRegions;
            _leniency = (PhoneNumberUtil.Leniency)s.Leniency;
        }

        public override List<RecognizerResult> Analyze(string text, IReadOnlyCollection<string> entities, NlpArtifacts? nlpArtifacts)
        {
            var util = PhoneNumberUtil.GetInstance();
            var results = new List<RecognizerResult>();
            foreach (var region in _regions)
            {
                // phonenumbers.PhoneNumberMatcher's default max_tries is 65535.
                foreach (var match in util.FindNumbers(text, region, _leniency, 65535))
                {
                    results.Add(NewResult(SupportedEntities[0], match.Start, match.Start + match.Length, _score));
                }
            }
            return RemoveDuplicates(results);
        }
    }
}
