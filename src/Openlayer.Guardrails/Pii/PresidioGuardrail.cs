using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Openlayer.Guardrails.Analysis;
using Openlayer.Guardrails.Anonymization;
using Openlayer.Guardrails.Nlp;

namespace Openlayer.Guardrails.Pii
{
    /// <summary>Options shared by <see cref="PiiGuardrail"/> and <see cref="CpniGuardrail"/>. Mirrors the Python keyword arguments.</summary>
    public class PresidioGuardrailOptions
    {
        public string? Name { get; set; }

        public bool Enabled { get; set; } = true;

        /// <summary>Entity types that block. <c>null</c> uses the guardrail's defaults.</summary>
        public ISet<string>? BlockEntities { get; set; }

        /// <summary>Entity types that get redacted or pseudonymized. <c>null</c> uses the guardrail's defaults.</summary>
        public ISet<string>? RedactEntities { get; set; }

        /// <summary>Minimum score to act on (0-1). Default 0.7.</summary>
        public double ConfidenceThreshold { get; set; } = 0.7;

        /// <summary>Only <c>en</c> is supported, as in the Python default pipeline.</summary>
        public string Language { get; set; } = "en";

        public BlockStrategy BlockStrategy { get; set; } = BlockStrategy.ReturnErrorMessage;

        public string BlockMessage { get; set; } = "Request blocked due to sensitive information";

        public ChecksumMode ChecksumMode { get; set; } = ChecksumMode.Filter;

        /// <summary>Entity types replaced by a keyed pseudonym instead of a label. Requires <see cref="PseudonymKey"/>.</summary>
        public ISet<string>? PseudonymizeEntities { get; set; }

        /// <summary>Secret used to derive pseudonyms. Rotate per retention window.</summary>
        public string? PseudonymKey { get; set; }

        public int PseudonymTokenLength { get; set; } = HmacPseudonymOperator.DefaultTokenLength;

        /// <summary>Extra recognizers. Supplying one for an entity suppresses the built-in default for that entity.</summary>
        public IList<EntityRecognizer>? ExtraRecognizers { get; set; }

        /// <summary>Operators merged over the default labels, keyed by entity type (or <c>DEFAULT</c>).</summary>
        public IDictionary<string, IAnonymizerOperator>? RedactionOperators { get; set; }

        /// <summary>Tokens of trailing context considered when scoring. Default 1; see the Python <c>DEFAULT_CONTEXT_SUFFIX_COUNT</c>.</summary>
        public int ContextSuffixCount { get; set; } = PresidioGuardrail.DefaultContextSuffixCount;

        /// <summary>
        /// The NLP pipeline. <c>null</c> shares one default <see cref="NlpEngine"/>
        /// (spaCy tokenizer port, DATE_TIME detection, no NER model).
        /// </summary>
        public INlpEngine? NlpEngine { get; set; }

        internal PresidioGuardrailOptions Clone() => (PresidioGuardrailOptions)MemberwiseClone();
    }

    /// <summary>
    /// Base class for Presidio-style entity-detection guardrails: detection, telecom conflict
    /// resolution, the confidence filter, and redaction or pseudonymization. A port of
    /// <c>openlayer_guardrails.presidio_base.PresidioGuardrail</c>.
    /// </summary>
    /// <remarks>
    /// Unlike the Python class, an instance is thread-safe: detections are kept per call, not
    /// on the instance.
    /// </remarks>
    public abstract class PresidioGuardrail : Guardrail
    {
        public const int DefaultContextSuffixCount = 1;

        public static readonly IReadOnlyDictionary<string, string> DefaultRedactionLabels = new Dictionary<string, string>
        {
            ["DEFAULT"] = "[REDACTED]",
            ["PHONE_NUMBER"] = "[PHONE-REDACTED]",
            ["EMAIL_ADDRESS"] = "[EMAIL-REDACTED]",
            ["PERSON"] = "[NAME-REDACTED]",
            ["LOCATION"] = "[LOCATION-REDACTED]",
            ["BR_CPF"] = "[CPF-REDACTED]",
            ["BR_CNPJ"] = "[CNPJ-REDACTED]",
            ["BR_CEP"] = "[CEP-REDACTED]",
            ["BR_PHONE_NUMBER"] = "[PHONE-REDACTED]",
        };

        private static readonly Lazy<NlpEngine> SharedNlpEngine = new Lazy<NlpEngine>(() => new NlpEngine());

        private readonly AnonymizerEngine _anonymizer = new AnonymizerEngine();
        private readonly Dictionary<string, IAnonymizerOperator> _operators;

        protected PresidioGuardrail(PresidioGuardrailOptions options, string defaultName, ISet<string> defaultBlock, ISet<string> defaultRedact)
            : base(options.Name ?? defaultName, options.Enabled)
        {
            BlockEntities = new HashSet<string>(options.BlockEntities ?? defaultBlock);
            RedactEntities = new HashSet<string>(options.RedactEntities ?? defaultRedact);
            ConfidenceThreshold = options.ConfidenceThreshold;
            Language = options.Language;
            BlockStrategy = options.BlockStrategy;
            BlockMessage = options.BlockMessage;
            ChecksumMode = options.ChecksumMode;
            PseudonymizeEntities = new HashSet<string>(options.PseudonymizeEntities ?? new HashSet<string>());
            PseudonymTokenLength = options.PseudonymTokenLength;
            ContextSuffixCount = options.ContextSuffixCount;

            if (Language != "en")
            {
                throw new NotSupportedException("Only language \"en\" is supported.");
            }
            if (PseudonymizeEntities.Count > 0 && string.IsNullOrEmpty(options.PseudonymKey))
            {
                throw new ArgumentException(
                    "PseudonymizeEntities requires PseudonymKey. Deriving a key automatically would produce pseudonyms that stop joining across process restarts while appearing to work.");
            }

            var nlp = options.NlpEngine ?? SharedNlpEngine.Value;
            var requested = new HashSet<string>(BlockEntities.Concat(RedactEntities));
            var registry = PredefinedRecognizers.CreateDefault()
                .Select(r => r is NlpEntityRecognizer ? new NlpEntityRecognizer(nlp.SupportedEntities.ToList()) : r)
                .ToList();

            if (requested.Overlaps(Brazil.Entities))
            {
                registry.AddRange(Brazil.CreateRecognizers().Where(r => r.SupportedEntities.Any(requested.Contains)));
            }

            TelecomEntities = new HashSet<string>(requested.Intersect(Telecom.AllEntities));
            var overridden = new HashSet<string>();
            foreach (var recognizer in options.ExtraRecognizers ?? new List<EntityRecognizer>())
            {
                registry.Add(recognizer);
                overridden.UnionWith(recognizer.SupportedEntities);
                TelecomEntities.UnionWith(recognizer.SupportedEntities.Intersect(Telecom.AllEntities));
            }

            foreach (var entity in Telecom.Entities)
            {
                if (requested.Contains(entity) && !overridden.Contains(entity))
                {
                    registry.Add(Telecom.CreateDefault(entity, ChecksumMode)!);
                }
            }

            if (requested.Overlaps(Cpni.Entities))
            {
                foreach (var recognizer in Cpni.CreateRecognizers())
                {
                    if (recognizer.SupportedEntities.Any(requested.Contains) && !recognizer.SupportedEntities.Any(overridden.Contains))
                    {
                        registry.Add(recognizer);
                    }
                }
            }

            Analyzer = new AnalyzerEngine(nlp, registry, new LemmaContextAwareEnhancer(contextSuffixCount: ContextSuffixCount));
            _operators = BuildOperators(options);
        }

        public ISet<string> BlockEntities { get; }

        public ISet<string> RedactEntities { get; }

        public double ConfidenceThreshold { get; }

        public string Language { get; }

        public BlockStrategy BlockStrategy { get; }

        public string BlockMessage { get; }

        public ChecksumMode ChecksumMode { get; }

        public ISet<string> PseudonymizeEntities { get; }

        public int PseudonymTokenLength { get; }

        public int ContextSuffixCount { get; }

        /// <summary>Telecom entity types in play (requested, or supplied through extra recognizers).</summary>
        public ISet<string> TelecomEntities { get; }

        public AnalyzerEngine Analyzer { get; }

        private Dictionary<string, IAnonymizerOperator> BuildOperators(PresidioGuardrailOptions options)
        {
            var operators = new Dictionary<string, IAnonymizerOperator>();
            foreach (var labels in new[] { DefaultRedactionLabels, Telecom.RedactionLabels, Cpni.RedactionLabels })
            {
                foreach (var pair in labels)
                {
                    operators[pair.Key] = new ReplaceOperator(pair.Value);
                }
            }
            foreach (var entity in PseudonymizeEntities)
            {
                var prefix = entity.Replace("TELECOM_", "").Replace("CPNI_", "");
                operators[entity] = new HmacPseudonymOperator(options.PseudonymKey!, prefix, PseudonymTokenLength);
            }
            if (options.RedactionOperators != null)
            {
                foreach (var pair in options.RedactionOperators)
                {
                    operators[pair.Key] = pair.Value;
                }
            }
            return operators;
        }

        /// <summary>
        /// The full detection pipeline for one string: analysis, telecom conflict resolution,
        /// then the confidence filter (in that order; see the Python docstring).
        /// </summary>
        public List<RecognizerResult> AnalyzeText(string text)
        {
            var results = Analyzer.Analyze(text, BlockEntities.Concat(RedactEntities).Distinct().ToList());
            results = Telecom.ResolveConflicts(results, text, TelecomEntities);
            return results.Where(r => r.Score >= ConfidenceThreshold).ToList();
        }

        public override GuardrailResult CheckInput(IReadOnlyDictionary<string, object?> inputs) => CheckData(inputs, "input");

        public override GuardrailResult CheckOutput(object? output, IReadOnlyDictionary<string, object?> inputs) => CheckData(output, "output");

        private GuardrailResult CheckData(object? data, string dataType)
        {
            if (!Enabled)
            {
                return AllowResult("disabled");
            }

            var texts = TextExtractor.Extract(data);
            if (texts.Count == 0)
            {
                return AllowResult("no_text_content");
            }

            var detected = new HashSet<string>();
            var textToResults = new Dictionary<string, List<RecognizerResult>>(StringComparer.Ordinal);
            foreach (var text in texts)
            {
                var filtered = AnalyzeText(text);
                detected.UnionWith(filtered.Select(r => r.EntityType));
                textToResults[text] = filtered;
            }

            var blocked = Sorted(detected.Intersect(BlockEntities));
            var redacted = Sorted(detected.Intersect(RedactEntities));
            var metadata = new Dictionary<string, object?>
            {
                ["guardrail"] = Name,
                ["detected_entities"] = Sorted(detected),
                ["blocked_entities"] = blocked,
                ["redacted_entities"] = redacted,
                ["confidence_threshold"] = ConfidenceThreshold,
                ["data_type"] = dataType,
            };
            foreach (var pair in AnnotateDetections(detected))
            {
                metadata[pair.Key] = pair.Value;
            }

            if (blocked.Count > 0)
            {
                metadata["action"] = "blocked";
                return new GuardrailResult(
                    GuardrailAction.Block,
                    metadata: metadata,
                    reason: $"Detected high-risk PII entities: {string.Join(", ", blocked)}",
                    blockStrategy: BlockStrategy,
                    errorMessage: BlockMessage);
            }

            if (redacted.Count > 0)
            {
                metadata["action"] = "redacted";
                return new GuardrailResult(
                    GuardrailAction.Modify,
                    modifiedData: Redact(data, textToResults),
                    metadata: metadata,
                    reason: $"Redacted PII entities: {string.Join(", ", redacted)}");
            }

            metadata["action"] = "allow";
            metadata["reason"] = "no_pii_detected";
            return new GuardrailResult(GuardrailAction.Allow, metadata: metadata);
        }

        /// <summary>Extra metadata describing what was detected. Subclasses override; the default adds nothing.</summary>
        protected virtual IDictionary<string, object?> AnnotateDetections(ISet<string> detectedEntities) => new Dictionary<string, object?>();

        private object? Redact(object? data, Dictionary<string, List<RecognizerResult>> textToResults)
        {
            switch (data)
            {
                case null:
                    return null;
                case string s:
                    return RedactText(s, textToResults);
                case IDictionary dictionary:
                    {
                        var copy = new Dictionary<object, object?>();
                        foreach (DictionaryEntry entry in dictionary)
                        {
                            copy[entry.Key] = Redact(entry.Value, textToResults);
                        }
                        return copy;
                    }
            }

            if (data is IEnumerable enumerable)
            {
                if (TextExtractor.IsDictionaryLike(data, out _))
                {
                    var copy = new Dictionary<string, object?>();
                    foreach (var pair in (IEnumerable)data)
                    {
                        var type = pair.GetType();
                        var key = Convert.ToString(type.GetProperty("Key")!.GetValue(pair), CultureInfo.InvariantCulture)!;
                        copy[key] = Redact(type.GetProperty("Value")!.GetValue(pair), textToResults);
                    }
                    return copy;
                }

                var items = enumerable.Cast<object?>().Select(i => Redact(i, textToResults)).ToList();
                return data is Array ? items.ToArray() : (object)items;
            }

            if (TextExtractor.IsScalar(data))
            {
                // Python stringifies ints here (str(5) -> "5"); keeping the value is the intent.
                return data;
            }

            var text = Convert.ToString(data, CultureInfo.InvariantCulture);
            return string.IsNullOrEmpty(text) ? data : RedactText(text!, textToResults);
        }

        private string RedactText(string text, Dictionary<string, List<RecognizerResult>> textToResults)
        {
            if (string.IsNullOrEmpty(text) || !textToResults.TryGetValue(text, out var results))
            {
                return text;
            }
            var toRedact = results.Where(r => RedactEntities.Contains(r.EntityType) && r.Score >= ConfidenceThreshold).ToList();
            return toRedact.Count == 0 ? text : _anonymizer.Anonymize(text, toRedact, _operators);
        }

        public override IDictionary<string, object?> GetMetadata()
        {
            var metadata = base.GetMetadata();
            metadata["block_entities"] = Sorted(BlockEntities);
            metadata["redact_entities"] = Sorted(RedactEntities);
            metadata["confidence_threshold"] = ConfidenceThreshold;
            metadata["language"] = Language;
            metadata["presidio_available"] = true;
            metadata["telecom_entities"] = Sorted(TelecomEntities);
            metadata["checksum_mode"] = ChecksumMode == ChecksumMode.Filter ? "filter" : "off";
            metadata["pseudonymize_entities"] = Sorted(PseudonymizeEntities);
            return metadata;
        }

        protected static List<string> Sorted(IEnumerable<string> values) => values.OrderBy(v => v, StringComparer.Ordinal).ToList();
    }

    /// <summary>PII detection and protection. A port of <c>openlayer_guardrails.PIIGuardrail</c>.</summary>
    public sealed class PiiGuardrail : PresidioGuardrail
    {
        /// <summary>High-risk PII that blocks.</summary>
        public static readonly IReadOnlyCollection<string> DefaultBlockEntities = new[]
        {
            "CREDIT_CARD", "CRYPTO", "IBAN_CODE", "IP_ADDRESS", "US_SSN", "US_BANK_NUMBER", "US_DRIVER_LICENSE", "US_PASSPORT",
        };

        /// <summary>Medium-risk PII that is redacted.</summary>
        public static readonly IReadOnlyCollection<string> DefaultRedactEntities = new[]
        {
            "PHONE_NUMBER", "EMAIL_ADDRESS", "DATE_TIME", "MEDICAL_LICENSE", "URL",
        };

        public PiiGuardrail(PresidioGuardrailOptions? options = null)
            : base(options ?? new PresidioGuardrailOptions(), "PII Guardrail", new HashSet<string>(DefaultBlockEntities), new HashSet<string>(DefaultRedactEntities))
        {
        }
    }

    /// <summary>
    /// Customer Proprietary Network Information (47 U.S.C. 222): never blocks by default,
    /// pseudonymizes when a key is supplied, and reports statutory categories. A port of
    /// <c>openlayer_guardrails.CPNIGuardrail</c>.
    /// </summary>
    public sealed class CpniGuardrail : PresidioGuardrail
    {
        public static readonly IReadOnlyCollection<string> DefaultRedactEntities = Telecom.Entities.Concat(Cpni.Entities).ToArray();

        public CpniGuardrail(PresidioGuardrailOptions? options = null)
            : base(WithPseudonymDefaults(options ?? new PresidioGuardrailOptions()), "CPNI Guardrail", new HashSet<string>(), new HashSet<string>(DefaultRedactEntities))
        {
        }

        private static PresidioGuardrailOptions WithPseudonymDefaults(PresidioGuardrailOptions options)
        {
            options = options.Clone();
            // Pseudonymize by default when a key is available: a constant label would defeat the
            // joins that make CPNI useful to an observability product.
            if (!string.IsNullOrEmpty(options.PseudonymKey) && options.PseudonymizeEntities == null)
            {
                var redact = options.RedactEntities ?? new HashSet<string>(DefaultRedactEntities);
                options.PseudonymizeEntities = new HashSet<string>(redact.Where(e => Telecom.AllEntities.Contains(e) || Cpni.Entities.Contains(e)));
            }
            return options;
        }

        protected override IDictionary<string, object?> AnnotateDetections(ISet<string> detectedEntities) => new Dictionary<string, object?>
        {
            ["cpni_categories"] = Sorted(detectedEntities.Where(Cpni.Categories.ContainsKey).Select(e => Cpni.Categories[e]).Distinct()),
            ["statute"] = "47 U.S.C. 222",
            ["pseudonymized"] = PseudonymizeEntities.Count > 0,
        };

        public override IDictionary<string, object?> GetMetadata()
        {
            var metadata = base.GetMetadata();
            metadata["cpni_entities"] = Sorted(RedactEntities.Concat(BlockEntities));
            metadata["statute"] = "47 U.S.C. 222";
            return metadata;
        }
    }
}
