using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Openlayer.Guardrails.Analysis;

namespace Openlayer.Guardrails.Pii
{
    /// <summary>How telecom checksums are applied. Mirrors the Python <c>checksum_mode</c>.</summary>
    public enum ChecksumMode
    {
        /// <summary>Drop candidates that fail their checksum; context words still drive the score.</summary>
        Filter,
        /// <summary>Do not validate checksums.</summary>
        Off,
    }

    /// <summary>Checksums and structural validators for telecom identifiers.</summary>
    public static class TelecomChecks
    {
        /// <summary>ITU-T E.212 mobile country code zones, inclusive. See the Python <c>MCC_RANGES</c>.</summary>
        public static readonly IReadOnlyList<(int Low, int High)> MccRanges = new[]
        {
            (202, 299), (302, 399), (401, 499), (502, 599), (602, 699), (702, 799), (901, 902),
        };

        public static string DigitsOnly(string text) => new string(text.Where(char.IsDigit).ToArray());

        public static bool LuhnOk(string digits)
        {
            if (digits.Length == 0 || !digits.All(char.IsDigit))
            {
                return false;
            }
            var total = 0;
            var parity = digits.Length % 2;
            for (var i = 0; i < digits.Length; i++)
            {
                var value = (int)char.GetNumericValue(digits[i]);
                if (i % 2 == parity)
                {
                    value *= 2;
                    if (value > 9)
                    {
                        value -= 9;
                    }
                }
                total += value;
            }
            return total % 10 == 0;
        }

        /// <summary>GSMA SGP.02: the 32-digit EID read as a decimal is congruent to 1 mod 97.</summary>
        public static bool Mod97Ok(string digits) =>
            digits.Length > 0 && digits.All(c => c >= '0' && c <= '9') && BigInteger.Parse(digits) % 97 == 1;

        public static bool MccOk(string digits, IReadOnlyList<(int Low, int High)>? ranges = null)
        {
            if (digits.Length < 3 || !digits.Substring(0, 3).All(char.IsDigit))
            {
                return false;
            }
            var mcc = int.Parse(new string(digits.Take(3).Select(c => (char)('0' + (int)char.GetNumericValue(c))).ToArray()));
            return (ranges ?? MccRanges).Any(r => r.Low <= mcc && mcc <= r.High);
        }
    }

    /// <summary>
    /// Base for the telecom recognizers. Like the Python <c>_TelecomRecognizer</c>, validation
    /// never returns <c>true</c>: a passing checksum keeps the pattern score so context words
    /// still decide the final score.
    /// </summary>
    public abstract class TelecomRecognizer : PatternRecognizer
    {
        protected TelecomRecognizer(string entity, IEnumerable<Pattern> patterns, IReadOnlyList<string> context, ChecksumMode checksumMode, string name)
            : base(entity, patterns, name, context)
        {
            ChecksumMode = checksumMode;
        }

        public ChecksumMode ChecksumMode { get; }

        /// <summary>Return <c>false</c> to drop a candidate, or <c>null</c> to keep its pattern score.</summary>
        protected virtual bool? ValidateDigits(string digits) => null;

        public sealed override bool? ValidateResult(string patternText) =>
            ChecksumMode == ChecksumMode.Off ? null : ValidateDigits(TelecomChecks.DigitsOnly(patternText));

        internal static readonly string[] ImeiContext =
        {
            "imei", "imeisv", "handset", "device", "equipment", "terminal", "serial",
            "unlock", "unlocked", "blacklist", "blacklisted", "blocked", "stolen",
            "aparelho", "aparelhos", "celular", "celulares", "dispositivo",
            "dispositivos", "equipamento", "equipamentos", "desbloqueio", "bloqueado",
            "bloqueio", "roubado", "furtado",
        };

        internal static readonly string[] ImsiContext =
        {
            "imsi", "subscriber", "subscription", "sim", "hlr", "hss", "roaming",
            "msin", "mcc", "mnc", "attach", "network",
            "assinante", "assinantes", "chip", "chips", "operadora", "operadoras",
            "rede", "linha", "linhas",
        };

        internal static readonly string[] IccidContext =
        {
            "iccid", "sim", "simcard", "chip", "card", "activation", "activate",
            "provisioning", "provisioned", "swap",
            "chips", "cartao", "cartão", "ativacao", "ativação", "ativar",
            "habilitacao", "habilitação", "operadora", "linha",
        };

        internal static readonly string[] EidContext =
        {
            "eid", "esim", "euicc", "embedded", "profile", "download", "provisioning",
            "activation",
            "perfil", "ativacao", "ativação", "virtual",
        };

        internal static readonly string[] CellIdContext =
        {
            "cell", "cgi", "ecgi", "ncgi", "lac", "enodeb", "gnodeb", "tower", "site",
            "sector", "antenna", "handover", "coverage",
            "celula", "célula", "torre", "antena", "erb", "estacao", "estação",
            "setor", "cobertura", "radiobase",
        };

        internal static readonly string[] AccountContext =
        {
            "account", "billing", "invoice", "customer", "subscriber", "ban",
            "statement", "balance",
            "conta", "contas", "fatura", "faturamento", "cliente", "clientes",
            "contrato", "assinatura", "cobranca", "cobrança",
        };
    }

    /// <summary>IMEI (15 digits, Luhn) and IMEISV (16 digits, no checksum).</summary>
    public sealed class TelecomImeiRecognizer : TelecomRecognizer
    {
        public const string Entity = "TELECOM_IMEI";

        public static IReadOnlyList<Pattern> DefaultPatterns => new[]
        {
            new Pattern("imei_separated", @"\b\d{2}[- ]\d{6}[- ]\d{6}[- ]\d\b", 0.6),
            new Pattern("imei_bare", @"\b\d{15}\b", 0.4),
            new Pattern("imeisv_bare", @"\b\d{16}\b", 0.4),
        };

        public TelecomImeiRecognizer(ChecksumMode checksumMode = ChecksumMode.Filter, IEnumerable<Pattern>? patterns = null, IReadOnlyList<string>? context = null)
            : base(Entity, patterns ?? DefaultPatterns, context ?? ImeiContext, checksumMode, nameof(TelecomImeiRecognizer).Replace("Imei", "IMEI"))
        {
        }

        protected override bool? ValidateDigits(string digits)
        {
            if (digits.Length == 15)
            {
                return TelecomChecks.LuhnOk(digits) ? (bool?)null : false;
            }
            return digits.Length == 16 ? (bool?)null : false;
        }
    }

    /// <summary>IMSI (14-15 digits: MCC + MNC + MSIN). No checksum; the MCC must be in an assigned zone.</summary>
    public sealed class TelecomImsiRecognizer : TelecomRecognizer
    {
        public const string Entity = "TELECOM_IMSI";

        private readonly IReadOnlyList<(int Low, int High)> _mccRanges;

        public static IReadOnlyList<Pattern> DefaultPatterns => new[]
        {
            new Pattern("imsi_separated", @"\b\d{3}-\d{2,3}-\d{9,10}\b", 0.4),
            new Pattern("imsi_bare", @"\b\d{14,15}\b", 0.4),
        };

        public TelecomImsiRecognizer(ChecksumMode checksumMode = ChecksumMode.Filter, IReadOnlyList<(int Low, int High)>? mccRanges = null, IEnumerable<Pattern>? patterns = null, IReadOnlyList<string>? context = null)
            : base(Entity, patterns ?? DefaultPatterns, context ?? ImsiContext, checksumMode, "TelecomIMSIRecognizer")
        {
            _mccRanges = mccRanges != null && mccRanges.Count > 0 ? mccRanges : TelecomChecks.MccRanges;
        }

        protected override bool? ValidateDigits(string digits)
        {
            if (digits.Length != 14 && digits.Length != 15)
            {
                return false;
            }
            return TelecomChecks.MccOk(digits, _mccRanges) ? (bool?)null : false;
        }
    }

    /// <summary>ICCID (ITU-T E.118): prefix 89, 19-20 digits, Luhn.</summary>
    public sealed class TelecomIccidRecognizer : TelecomRecognizer
    {
        public const string Entity = "TELECOM_ICCID";

        public static IReadOnlyList<Pattern> DefaultPatterns => new[] { new Pattern("iccid", @"\b89(?:[ -]?\d){17,18}\b", 0.4) };

        public TelecomIccidRecognizer(ChecksumMode checksumMode = ChecksumMode.Filter, IEnumerable<Pattern>? patterns = null, IReadOnlyList<string>? context = null)
            : base(Entity, patterns ?? DefaultPatterns, context ?? IccidContext, checksumMode, "TelecomICCIDRecognizer")
        {
        }

        protected override bool? ValidateDigits(string digits)
        {
            if (digits.Length != 19 && digits.Length != 20)
            {
                return false;
            }
            return TelecomChecks.LuhnOk(digits) ? (bool?)null : false;
        }
    }

    /// <summary>eSIM EID (GSMA SGP.02): 32 digits beginning 89, mod-97.</summary>
    public sealed class TelecomEidRecognizer : TelecomRecognizer
    {
        public const string Entity = "TELECOM_EID";

        public static IReadOnlyList<Pattern> DefaultPatterns => new[] { new Pattern("eid", @"\b89(?:[ -]?\d){30}\b", 0.5) };

        public TelecomEidRecognizer(ChecksumMode checksumMode = ChecksumMode.Filter, IEnumerable<Pattern>? patterns = null, IReadOnlyList<string>? context = null)
            : base(Entity, patterns ?? DefaultPatterns, context ?? EidContext, checksumMode, "TelecomEIDRecognizer")
        {
        }

        protected override bool? ValidateDigits(string digits)
        {
            if (digits.Length != 32)
            {
                return false;
            }
            return TelecomChecks.Mod97Ok(digits) ? (bool?)null : false;
        }
    }

    /// <summary>Cell site identifiers: CGI, ECGI, NCGI and labelled LAC/CID pairs. A per-deployment stub.</summary>
    public sealed class TelecomCellIdRecognizer : TelecomRecognizer
    {
        public const string Entity = "TELECOM_CELL_ID";

        public static IReadOnlyList<Pattern> DefaultPatterns => new[]
        {
            new Pattern("lac_cid_labelled", @"\b[Ll][Aa][Cc][\s:=]*\d{1,5}[\s,;/]+[Cc](?:[Ii]|[Ii][Dd])[\s:=]*\d{1,10}\b", 0.6),
            new Pattern("cgi", @"\b\d{3}-\d{2,3}-\d{1,5}-\d{1,10}\b", 0.4),
            new Pattern("ecgi_ncgi", @"\b\d{3}-\d{2,3}-\d{6,11}\b", 0.4),
        };

        public TelecomCellIdRecognizer(ChecksumMode checksumMode = ChecksumMode.Filter, IEnumerable<Pattern>? patterns = null, IReadOnlyList<string>? context = null)
            : base(Entity, patterns ?? DefaultPatterns, context ?? CellIdContext, checksumMode, "TelecomCellIDRecognizer")
        {
        }
    }

    /// <summary>
    /// Carrier billing account number. No industry-standard format exists, so patterns are
    /// required and the recognizer is never registered automatically.
    /// </summary>
    public sealed class TelecomAccountNumberRecognizer : TelecomRecognizer
    {
        public const string Entity = "TELECOM_ACCOUNT_NUMBER";

        public TelecomAccountNumberRecognizer(IEnumerable<Pattern> patterns, ChecksumMode checksumMode = ChecksumMode.Filter, IReadOnlyList<string>? context = null)
            : base(Entity, RequirePatterns(patterns), context ?? AccountContext, checksumMode, nameof(TelecomAccountNumberRecognizer))
        {
        }

        private static IEnumerable<Pattern> RequirePatterns(IEnumerable<Pattern>? patterns)
        {
            var list = patterns?.ToList();
            if (list == null || list.Count == 0)
            {
                throw new ArgumentException(
                    "TELECOM_ACCOUNT_NUMBER has no industry-standard format. Supply patterns matching your carrier's account-number schema.",
                    nameof(patterns));
            }
            return list;
        }
    }

    /// <summary>Telecom entity registry and conflict resolution against Presidio's built-ins.</summary>
    public static class Telecom
    {
        /// <summary>Entities registered automatically when requested.</summary>
        public static readonly IReadOnlyCollection<string> Entities = new[]
        {
            TelecomImeiRecognizer.Entity, TelecomImsiRecognizer.Entity, TelecomIccidRecognizer.Entity,
            TelecomEidRecognizer.Entity, TelecomCellIdRecognizer.Entity,
        };

        /// <summary>Every telecom entity, including the account-number stub.</summary>
        public static readonly IReadOnlyCollection<string> AllEntities = Entities.Concat(new[] { TelecomAccountNumberRecognizer.Entity }).ToArray();

        public static readonly IReadOnlyDictionary<string, string> RedactionLabels = new Dictionary<string, string>
        {
            ["TELECOM_IMEI"] = "[IMEI-REDACTED]",
            ["TELECOM_IMSI"] = "[IMSI-REDACTED]",
            ["TELECOM_ICCID"] = "[ICCID-REDACTED]",
            ["TELECOM_EID"] = "[EID-REDACTED]",
            ["TELECOM_CELL_ID"] = "[CELL-ID-REDACTED]",
            ["TELECOM_ACCOUNT_NUMBER"] = "[ACCOUNT-REDACTED]",
        };

        internal static TelecomRecognizer? CreateDefault(string entity, ChecksumMode mode)
        {
            switch (entity)
            {
                case TelecomImeiRecognizer.Entity: return new TelecomImeiRecognizer(mode);
                case TelecomImsiRecognizer.Entity: return new TelecomImsiRecognizer(mode);
                case TelecomIccidRecognizer.Entity: return new TelecomIccidRecognizer(mode);
                case TelecomEidRecognizer.Entity: return new TelecomEidRecognizer(mode);
                case TelecomCellIdRecognizer.Entity: return new TelecomCellIdRecognizer(mode);
                default: return null;
            }
        }

        /// <summary>Tie-break order for same-span, same-score telecom results; strongest evidence first.</summary>
        private static readonly string[] EntityPrecedence =
        {
            "TELECOM_EID", "TELECOM_ICCID", "TELECOM_IMEI", "TELECOM_IMSI", "TELECOM_CELL_ID", "TELECOM_ACCOUNT_NUMBER",
        };

        private static int Precedence(string entityType)
        {
            var i = Array.IndexOf(EntityPrecedence, entityType);
            return i >= 0 ? i : EntityPrecedence.Length;
        }

        private static bool IsImpossibleCreditCard(string spanText)
        {
            var digits = TelecomChecks.DigitsOnly(spanText);
            if (digits.Length != 15 || !TelecomChecks.LuhnOk(digits))
            {
                return false;
            }
            return !(digits.StartsWith("34", StringComparison.Ordinal) || digits.StartsWith("37", StringComparison.Ordinal));
        }

        private static bool IsChecksummedTelecomIdentifier(string spanText)
        {
            var digits = TelecomChecks.DigitsOnly(spanText);
            switch (digits.Length)
            {
                case 15:
                    return TelecomChecks.LuhnOk(digits);
                case 19:
                case 20:
                    return digits.StartsWith("89", StringComparison.Ordinal) && TelecomChecks.LuhnOk(digits);
                case 32:
                    return digits.StartsWith("89", StringComparison.Ordinal) && TelecomChecks.Mod97Ok(digits);
                default:
                    return false;
            }
        }

        private static bool Covers(RecognizerResult outer, RecognizerResult inner) => outer.Start <= inner.Start && outer.End >= inner.End;

        /// <summary>
        /// Drop built-in hits that a telecom identifier explains better. Must run before the
        /// confidence filter. A port of the Python <c>resolve_telecom_conflicts</c>; see its
        /// docstring for the three suppressions.
        /// </summary>
        public static List<RecognizerResult> ResolveConflicts(IEnumerable<RecognizerResult> input, string text, IEnumerable<string>? telecomEntities = null)
        {
            var results = input.ToList();
            var requested = new HashSet<string>(telecomEntities ?? AllEntities);
            var telecomSpans = results.Where(r => requested.Contains(r.EntityType)).ToList();
            var dropped = new HashSet<int>();

            for (var i = 0; i < results.Count; i++)
            {
                var r = results[i];
                var span = text.Substring(r.Start, r.End - r.Start);
                if (r.EntityType == "CREDIT_CARD" && IsImpossibleCreditCard(span))
                {
                    dropped.Add(i);
                }
                else if (r.EntityType == "DATE_TIME" && (IsChecksummedTelecomIdentifier(span) || telecomSpans.Any(s => Covers(s, r))))
                {
                    dropped.Add(i);
                }
            }

            var live = Enumerable.Range(0, results.Count).Where(i => !dropped.Contains(i) && requested.Contains(results[i].EntityType)).ToList();
            foreach (var i in live)
            {
                var inner = results[i];
                foreach (var j in live)
                {
                    var outer = results[j];
                    if (i == j || dropped.Contains(j))
                    {
                        continue;
                    }
                    if (!inner.EqualIndices(outer) && Covers(outer, inner))
                    {
                        dropped.Add(i);
                        break;
                    }
                }
            }

            var bySpan = new Dictionary<(int, int), List<int>>();
            var spanOrder = new List<(int, int)>();
            for (var i = 0; i < results.Count; i++)
            {
                if (dropped.Contains(i) || !requested.Contains(results[i].EntityType))
                {
                    continue;
                }
                var key = (results[i].Start, results[i].End);
                if (!bySpan.TryGetValue(key, out var list))
                {
                    bySpan[key] = list = new List<int>();
                    spanOrder.Add(key);
                }
                list.Add(i);
            }
            foreach (var key in spanOrder)
            {
                var indices = bySpan[key];
                if (indices.Count < 2)
                {
                    continue;
                }
                // max() keeps the first maximal element.
                var best = indices[0];
                foreach (var i in indices.Skip(1))
                {
                    var a = (results[i].Score, -Precedence(results[i].EntityType));
                    var b = (results[best].Score, -Precedence(results[best].EntityType));
                    if (a.CompareTo(b) > 0)
                    {
                        best = i;
                    }
                }
                foreach (var i in indices.Where(i => i != best))
                {
                    dropped.Add(i);
                }
            }

            return results.Where((r, i) => !dropped.Contains(i)).ToList();
        }
    }
}
