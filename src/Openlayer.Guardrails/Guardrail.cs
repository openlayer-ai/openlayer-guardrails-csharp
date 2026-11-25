using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;

namespace Openlayer.Guardrails
{
    /// <summary>What a guardrail decided. Mirrors <c>openlayer.lib.guardrails.GuardrailAction</c>.</summary>
    public enum GuardrailAction
    {
        /// <summary>Let the data through unchanged.</summary>
        Allow,
        /// <summary>Stop the data. See <see cref="GuardrailResult.BlockStrategy"/>.</summary>
        Block,
        /// <summary>Let the data through, replaced by <see cref="GuardrailResult.ModifiedData"/>.</summary>
        Modify,
    }

    /// <summary>How a caller should handle a blocked request. Mirrors the Python enum.</summary>
    public enum BlockStrategy
    {
        RaiseException,
        ReturnEmpty,
        ReturnErrorMessage,
        SkipFunction,
    }

    /// <summary>The outcome of one guardrail check.</summary>
    public sealed class GuardrailResult
    {
        public GuardrailResult(
            GuardrailAction action,
            object? modifiedData = null,
            IDictionary<string, object?>? metadata = null,
            string? reason = null,
            BlockStrategy? blockStrategy = null,
            string? errorMessage = null)
        {
            if (action == GuardrailAction.Modify && modifiedData == null)
            {
                throw new ArgumentException("modifiedData must be provided when action is Modify", nameof(modifiedData));
            }

            Action = action;
            ModifiedData = modifiedData;
            Metadata = metadata ?? new Dictionary<string, object?>();
            Reason = reason;
            // Same default as the Python dataclass: a block with no strategy raises.
            BlockStrategy = action == GuardrailAction.Block ? blockStrategy ?? Guardrails.BlockStrategy.RaiseException : blockStrategy;
            ErrorMessage = errorMessage;
        }

        public GuardrailAction Action { get; }

        /// <summary>The replacement data when <see cref="Action"/> is <see cref="GuardrailAction.Modify"/>.</summary>
        public object? ModifiedData { get; }

        public IDictionary<string, object?> Metadata { get; }

        public string? Reason { get; }

        public BlockStrategy? BlockStrategy { get; }

        public string? ErrorMessage { get; }

        /// <summary>
        /// Throw <see cref="GuardrailBlockedException"/> if this result blocks with
        /// <see cref="Guardrails.BlockStrategy.RaiseException"/>. A convenience for callers that
        /// want exception semantics without checking the strategy themselves.
        /// </summary>
        public void ThrowIfBlocked(string guardrailName)
        {
            if (Action == GuardrailAction.Block && BlockStrategy == Guardrails.BlockStrategy.RaiseException)
            {
                throw new GuardrailBlockedException(guardrailName, Reason ?? "blocked", Metadata);
            }
        }
    }

    /// <summary>Raised when a guardrail blocks with <see cref="BlockStrategy.RaiseException"/>.</summary>
    public class GuardrailBlockedException : Exception
    {
        public GuardrailBlockedException(string guardrailName, string reason, IDictionary<string, object?>? metadata = null)
            : base($"Guardrail '{guardrailName}' blocked execution: {reason}")
        {
            GuardrailName = guardrailName;
            Reason = reason;
            Metadata = metadata ?? new Dictionary<string, object?>();
        }

        public string GuardrailName { get; }

        public string Reason { get; }

        public IDictionary<string, object?> Metadata { get; }
    }

    /// <summary>
    /// Base class for every guardrail. Mirrors <c>openlayer.lib.guardrails.BaseGuardrail</c>:
    /// <see cref="CheckInput"/> sees a function's arguments, <see cref="CheckOutput"/> its return value.
    /// </summary>
    public abstract class Guardrail
    {
        protected Guardrail(string name, bool enabled = true)
        {
            Name = name;
            Enabled = enabled;
        }

        public string Name { get; }

        public bool Enabled { get; set; }

        public abstract GuardrailResult CheckInput(IReadOnlyDictionary<string, object?> inputs);

        public abstract GuardrailResult CheckOutput(object? output, IReadOnlyDictionary<string, object?> inputs);

        public virtual IDictionary<string, object?> GetMetadata() => new Dictionary<string, object?>
        {
            ["name"] = Name,
            ["type"] = GetType().Name,
            ["enabled"] = Enabled,
        };

        /// <summary>The result every guardrail returns when it is disabled.</summary>
        protected GuardrailResult AllowResult(string reason) => new GuardrailResult(
            GuardrailAction.Allow,
            metadata: new Dictionary<string, object?> { ["guardrail"] = Name, ["action"] = "allow", ["reason"] = reason });
    }

    /// <summary>
    /// Pulls every string out of an arbitrary object graph, in the same order as the Python
    /// guardrails' <c>_extract_text</c>: strings as-is, dictionary values and list items
    /// recursively, booleans and numbers skipped, anything else through <c>ToString()</c>.
    /// </summary>
    public static class TextExtractor
    {
        public static List<string> Extract(object? data)
        {
            var texts = new List<string>();
            Collect(data, texts);
            texts.RemoveAll(t => string.IsNullOrEmpty(t) || string.IsNullOrWhiteSpace(t));
            return texts;
        }

        private static void Collect(object? data, List<string> texts)
        {
            switch (data)
            {
                case null:
                    return;
                case string s:
                    texts.Add(s);
                    return;
                case IDictionary dictionary:
                    foreach (DictionaryEntry entry in dictionary)
                    {
                        Collect(entry.Value, texts);
                    }
                    return;
                case IEnumerable enumerable:
                    if (IsDictionaryLike(data, out var values))
                    {
                        foreach (var v in values)
                        {
                            Collect(v, texts);
                        }
                        return;
                    }
                    foreach (var item in enumerable)
                    {
                        Collect(item, texts);
                    }
                    return;
            }

            if (IsScalar(data))
            {
                return;
            }

            var text = Convert.ToString(data, CultureInfo.InvariantCulture);
            if (!string.IsNullOrEmpty(text))
            {
                texts.Add(text!);
            }
        }

        internal static bool IsScalar(object data) =>
            data is bool || data is char || data is byte || data is sbyte || data is short || data is ushort
            || data is int || data is uint || data is long || data is ulong || data is float || data is double
            || data is decimal || data is Enum;

        /// <summary>
        /// <c>IReadOnlyDictionary&lt;string, object?&gt;</c> and friends are not <see cref="IDictionary"/>;
        /// they enumerate as key/value pairs, and only the values hold text.
        /// </summary>
        internal static bool IsDictionaryLike(object data, out IEnumerable<object?> values)
        {
            var list = new List<object?>();
            values = list;
            foreach (var iface in data.GetType().GetInterfaces())
            {
                if (!iface.IsGenericType)
                {
                    continue;
                }

                var definition = iface.GetGenericTypeDefinition();
                if (definition != typeof(IReadOnlyDictionary<,>) && definition != typeof(IDictionary<,>))
                {
                    continue;
                }

                var valueProperty = typeof(KeyValuePair<,>).MakeGenericType(iface.GetGenericArguments()).GetProperty("Value")!;
                foreach (var pair in (IEnumerable)data)
                {
                    list.Add(valueProperty.GetValue(pair));
                }
                return true;
            }
            return false;
        }
    }
}
