using System;
using System.Collections.Concurrent;
using System.Text.RegularExpressions;

namespace Openlayer.Guardrails.Analysis
{
    /// <summary>The Python <c>re</c> flags that the exported patterns are written against.</summary>
    [Flags]
    public enum PythonRegexFlags
    {
        None = 0,
        IgnoreCase = 2,
        Multiline = 8,
        DotAll = 16,
    }

    /// <summary>
    /// Compiles patterns written for Python's <c>re</c>/<c>regex</c> modules with the equivalent
    /// .NET options. Python-only syntax is rewritten at export time
    /// (<c>tools/export/export_resources.py</c>), so patterns reach this class in .NET form.
    /// </summary>
    public static class PythonRegex
    {
        /// <summary>Same default as Presidio's <c>REGEX_TIMEOUT_SECONDS</c>.</summary>
        public static TimeSpan Timeout { get; set; } = TimeSpan.FromSeconds(60);

        private static readonly ConcurrentDictionary<(string, PythonRegexFlags), Regex> Cache =
            new ConcurrentDictionary<(string, PythonRegexFlags), Regex>();

        public static Regex Compile(string pattern, PythonRegexFlags flags = PythonRegexFlags.None) =>
            Cache.GetOrAdd((pattern, flags), key => new Regex(key.Item1, ToOptions(key.Item2), Timeout));

        public static RegexOptions ToOptions(PythonRegexFlags flags)
        {
            // CultureInvariant: Python case folding does not depend on the current culture
            // (no Turkish dotless-i surprises).
            var options = RegexOptions.CultureInvariant;
            if ((flags & PythonRegexFlags.IgnoreCase) != 0)
            {
                options |= RegexOptions.IgnoreCase;
            }
            if ((flags & PythonRegexFlags.Multiline) != 0)
            {
                options |= RegexOptions.Multiline;
            }
            if ((flags & PythonRegexFlags.DotAll) != 0)
            {
                options |= RegexOptions.Singleline;
            }
            return options;
        }
    }
}
