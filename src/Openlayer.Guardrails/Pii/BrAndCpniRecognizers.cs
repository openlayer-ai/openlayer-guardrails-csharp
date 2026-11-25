using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using Openlayer.Guardrails.Analysis;
using Openlayer.Guardrails.Nlp;

namespace Openlayer.Guardrails.Pii
{
    /// <summary>A recognizer built on plain regexes with its own scoring, like the Python <c>EntityRecognizer</c> subclasses.</summary>
    public abstract class RegexEntityRecognizer : EntityRecognizer
    {
        protected RegexEntityRecognizer(string entity, string name, params Regex[] patterns)
            : base(new[] { entity }, name)
        {
            Patterns = patterns;
        }

        protected IReadOnlyList<Regex> Patterns { get; }

        protected static Regex Re(string pattern, RegexOptions extra = RegexOptions.None) =>
            new Regex(pattern, RegexOptions.CultureInvariant | extra, PythonRegex.Timeout);

        /// <summary>Score for a match, or <c>null</c> to skip it.</summary>
        protected abstract double? Score(string text, string candidate);

        /// <summary>Called once per text; return <c>false</c> to emit nothing.</summary>
        protected virtual bool Applies(string text) => true;

        public override List<RecognizerResult> Analyze(string text, IReadOnlyCollection<string> entities, NlpArtifacts? nlpArtifacts)
        {
            var results = new List<RecognizerResult>();
            if (!entities.Contains(SupportedEntities[0]) || !Applies(text))
            {
                return results;
            }
            foreach (var pattern in Patterns)
            {
                foreach (Match m in pattern.Matches(text))
                {
                    var score = Score(text, m.Value);
                    if (score.HasValue)
                    {
                        results.Add(NewResult(SupportedEntities[0], m.Index, m.Index + m.Length, score.Value));
                    }
                }
            }
            return results;
        }

        protected static bool HasAny(string text, IEnumerable<string> context)
        {
            var lower = text.ToLowerInvariant();
            return context.Any(c => lower.Contains(c));
        }
    }

    /// <summary>Brazilian CPF, checksum-validated.</summary>
    public sealed class BrazilianCpfRecognizer : RegexEntityRecognizer
    {
        public BrazilianCpfRecognizer()
            : base("BR_CPF", "Brazilian CPF Recognizer", Re(@"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"), Re(@"\b\d{11}\b"))
        {
        }

        protected override double? Score(string text, string candidate)
        {
            var clean = new string(candidate.Where(char.IsDigit).ToArray());
            if (clean.Length != 11 || !IsValid(clean))
            {
                return null;
            }
            return candidate.Contains(".") && candidate.Contains("-") ? 0.9 : 0.8;
        }

        internal static bool IsValid(string cpf)
        {
            if (cpf.All(c => c == cpf[0]))
            {
                return false;
            }
            var d = cpf.Select(c => (int)char.GetNumericValue(c)).ToArray();
            var sum1 = 0;
            for (var i = 0; i < 9; i++) sum1 += d[i] * (10 - i);
            var r1 = sum1 % 11;
            if (d[9] != (r1 < 2 ? 0 : 11 - r1)) return false;
            var sum2 = 0;
            for (var i = 0; i < 10; i++) sum2 += d[i] * (11 - i);
            var r2 = sum2 % 11;
            return d[10] == (r2 < 2 ? 0 : 11 - r2);
        }
    }

    /// <summary>Brazilian CNPJ, checksum-validated.</summary>
    public sealed class BrazilianCnpjRecognizer : RegexEntityRecognizer
    {
        public BrazilianCnpjRecognizer()
            : base("BR_CNPJ", "Brazilian CNPJ Recognizer", Re(@"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"), Re(@"\b\d{14}\b"))
        {
        }

        protected override double? Score(string text, string candidate)
        {
            var clean = new string(candidate.Where(char.IsDigit).ToArray());
            if (clean.Length != 14 || !IsValid(clean))
            {
                return null;
            }
            return candidate.Contains(".") && candidate.Contains("/") && candidate.Contains("-") ? 0.9 : 0.8;
        }

        internal static bool IsValid(string cnpj)
        {
            if (cnpj.All(c => c == cnpj[0]))
            {
                return false;
            }
            var d = cnpj.Select(c => (int)char.GetNumericValue(c)).ToArray();
            int[] w1 = { 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2 };
            int[] w2 = { 6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2 };
            var sum1 = 0;
            for (var i = 0; i < 12; i++) sum1 += d[i] * w1[i];
            var r1 = sum1 % 11;
            if (d[12] != (r1 < 2 ? 0 : 11 - r1)) return false;
            var sum2 = 0;
            for (var i = 0; i < 13; i++) sum2 += d[i] * w2[i];
            var r2 = sum2 % 11;
            return d[13] == (r2 < 2 ? 0 : 11 - r2);
        }
    }

    /// <summary>Brazilian CEP postal code (formatted only); confidence depends on context words.</summary>
    public sealed class BrazilianCepRecognizer : RegexEntityRecognizer
    {
        private static readonly string[] CepContext = { "cep", "endereço", "endereco", "postal", "código postal", "codigo postal" };

        public BrazilianCepRecognizer()
            : base("BR_CEP", "Brazilian CEP Recognizer", Re(@"\b\d{5}-\d{3}\b"))
        {
        }

        protected override double? Score(string text, string candidate) => HasAny(text, CepContext) ? 0.85 : 0.4;
    }

    /// <summary>Brazilian mobile phone numbers.</summary>
    public sealed class BrazilianPhoneRecognizer : RegexEntityRecognizer
    {
        public BrazilianPhoneRecognizer()
            : base(
                "BR_PHONE_NUMBER",
                "Brazilian Phone Recognizer",
                Re(@"\+55\s?\(?[1-9][0-9]\)?\s?9\d{4}-?\d{4}\b"),
                Re(@"\(?[1-9][0-9]\)?\s?9\d{4}-?\d{4}\b"))
        {
        }

        protected override double? Score(string text, string candidate) => candidate.StartsWith("+55", System.StringComparison.Ordinal) ? 0.9 : 0.75;
    }

    /// <summary>The Brazilian entity types and recognizers.</summary>
    public static class Brazil
    {
        public static readonly IReadOnlyCollection<string> Entities = new[] { "BR_CPF", "BR_CNPJ", "BR_CEP", "BR_PHONE_NUMBER" };

        internal static IEnumerable<EntityRecognizer> CreateRecognizers()
        {
            yield return new BrazilianCpfRecognizer();
            yield return new BrazilianCnpjRecognizer();
            yield return new BrazilianCepRecognizer();
            yield return new BrazilianPhoneRecognizer();
        }
    }

    /// <summary>CPNI account / PIN identifiers (labelled 6-12 digit numbers).</summary>
    public sealed class CpniAccountRecognizer : RegexEntityRecognizer
    {
        public CpniAccountRecognizer()
            : base("CPNI_ACCOUNT", "CPNI Account Recognizer", Re(@"\b(?:acct|account)[\s#:.-]{0,4}(?:no\.?|number)?[\s#:.-]{0,4}\d{6,12}\b", RegexOptions.IgnoreCase))
        {
        }

        protected override double? Score(string text, string candidate) => HasAny(text, Cpni.Context) ? 0.9 : 0.7;
    }

    /// <summary>Phone numbers in a call-detail / billing / usage context: CPNI under 47 CFR 64.2003.</summary>
    public sealed class CpniCallDetailRecognizer : RegexEntityRecognizer
    {
        public CpniCallDetailRecognizer()
            : base(
                "CPNI_CALL_DETAIL",
                "CPNI Call Detail Recognizer",
                Re(@"\+1[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
                Re(@"\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}\b"),
                Re(@"\b\d{3}[.-]\d{3}[.-]\d{4}\b"))
        {
        }

        protected override bool Applies(string text) => HasAny(text, Cpni.Context);

        protected override double? Score(string text, string candidate) => 0.85;
    }

    /// <summary>CPNI entity types, context words, statutory categories and labels.</summary>
    public static class Cpni
    {
        public static readonly IReadOnlyCollection<string> Entities = new[] { "CPNI_ACCOUNT", "CPNI_CALL_DETAIL" };

        public static readonly IReadOnlyList<string> Context = new[]
        {
            "cpni", "call detail", "cdr", "call record", "calling pattern", "minutes used", "data usage",
            "usage detail", "billing detail", "account number", "account pin", "passcode", "calling plan",
        };

        /// <summary>47 U.S.C. 222(h)(1) categories by entity type.</summary>
        public static readonly IReadOnlyDictionary<string, string> Categories = new Dictionary<string, string>
        {
            ["TELECOM_IMEI"] = "technical_configuration",
            ["TELECOM_IMSI"] = "technical_configuration",
            ["TELECOM_ICCID"] = "technical_configuration",
            ["TELECOM_EID"] = "technical_configuration",
            ["TELECOM_CELL_ID"] = "location",
            ["TELECOM_ACCOUNT_NUMBER"] = "billing_and_account",
            ["CPNI_ACCOUNT"] = "billing_and_account",
            ["CPNI_CALL_DETAIL"] = "call_detail",
        };

        public static readonly IReadOnlyDictionary<string, string> RedactionLabels = new Dictionary<string, string>
        {
            ["CPNI_ACCOUNT"] = "[CPNI-ACCOUNT-REDACTED]",
            ["CPNI_CALL_DETAIL"] = "[CPNI-CALL-DETAIL-REDACTED]",
        };

        internal static IEnumerable<EntityRecognizer> CreateRecognizers()
        {
            yield return new CpniAccountRecognizer();
            yield return new CpniCallDetailRecognizer();
        }
    }
}
