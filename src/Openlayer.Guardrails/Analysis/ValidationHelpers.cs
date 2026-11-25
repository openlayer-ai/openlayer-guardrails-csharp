using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace Openlayer.Guardrails.Analysis
{
    /// <summary>
    /// The part of <c>tldextract</c> that Presidio's email validator uses: does the host have a
    /// registrable domain under a public (ICANN) suffix? The suffix list is exported from the
    /// tldextract snapshot the parity suite ran against.
    /// </summary>
    internal static class PublicSuffixList
    {
        private sealed class Node
        {
            public readonly Dictionary<string, Node> Matches = new Dictionary<string, Node>(StringComparer.Ordinal);
            public bool End;
        }

        private static readonly Lazy<Node> Root = new Lazy<Node>(() =>
        {
            using var doc = ResourceLoader.LoadJson("public_suffixes.json.gz");
            var root = new Node();
            foreach (var suffix in doc.RootElement.GetProperty("public").EnumerateArray())
            {
                var node = root;
                foreach (var label in Enumerable.Reverse(suffix.GetString()!.Split('.')))
                {
                    if (!node.Matches.TryGetValue(label, out var next))
                    {
                        node.Matches[label] = next = new Node();
                    }
                    node = next;
                }
                node.End = true;
            }
            return root;
        });

        private const string SchemeChars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-.";

        /// <summary><c>tldextract.extract(text).fqdn != ""</c>.</summary>
        public static bool HasFqdn(string url)
        {
            var netloc = LenientNetloc(url)
                .Replace('。', '.').Replace('．', '.').Replace('｡', '.');

            if (netloc.Length >= 4 && netloc[0] == '[' && netloc[netloc.Length - 1] == ']'
                && PythonIpAddress.IsValidV6Address(netloc.Substring(1, netloc.Length - 2)))
            {
                return false;
            }

            var labels = netloc.Split('.');
            var suffixIndex = SuffixIndex(labels);
            if (suffixIndex == null)
            {
                return false;
            }

            var domain = suffixIndex.Value > 0 ? labels[suffixIndex.Value - 1] : string.Empty;
            var suffix = string.Join(".", labels.Skip(suffixIndex.Value));
            return suffix.Length > 0 && domain.Length > 0;
        }

        private static int? SuffixIndex(string[] labels)
        {
            var node = Root.Value;
            var suffixIdx = labels.Length;
            var labelIdx = labels.Length;
            for (var i = labels.Length - 1; i >= 0; i--)
            {
                var decoded = DecodePunycode(labels[i]);
                if (node.Matches.TryGetValue(decoded, out var next))
                {
                    labelIdx--;
                    node = next;
                    if (node.End)
                    {
                        suffixIdx = labelIdx;
                    }
                    continue;
                }

                if (node.Matches.ContainsKey("*"))
                {
                    return node.Matches.ContainsKey("!" + decoded) ? labelIdx : labelIdx - 1;
                }
                break;
            }
            return suffixIdx == labels.Length ? (int?)null : suffixIdx;
        }

        private static string DecodePunycode(string label)
        {
            var lowered = label.ToLowerInvariant();
            if (lowered.StartsWith("xn--", StringComparison.Ordinal))
            {
                try
                {
                    return new IdnMapping().GetUnicode(lowered);
                }
                catch (ArgumentException)
                {
                    // Python falls back to the lowered label on a decode error.
                }
            }
            return lowered;
        }

        private static string LenientNetloc(string url)
        {
            var authority = SchemelessUrl(url);
            authority = Before(Before(Before(authority, '/'), '?'), '#');
            var at = authority.LastIndexOf('@');
            var afterUserinfo = at >= 0 ? authority.Substring(at + 1) : authority;
            if (afterUserinfo.Length > 0 && afterUserinfo[0] == '[')
            {
                var close = afterUserinfo.IndexOf(']');
                if (close >= 0)
                {
                    return afterUserinfo.Substring(0, close) + "]";
                }
            }
            var hostname = Before(afterUserinfo, ':');
            hostname = TrimPython(hostname);
            return hostname.TrimEnd('.', '。', '．', '｡');
        }

        private static string SchemelessUrl(string url)
        {
            var idx = url.IndexOf("//", StringComparison.Ordinal);
            if (idx == 0)
            {
                return url.Substring(2);
            }
            if (idx < 2 || url[idx - 1] != ':' || url.Substring(0, idx - 1).Any(c => SchemeChars.IndexOf(c) < 0))
            {
                return url;
            }
            return url.Substring(idx + 2);
        }

        private static string Before(string s, char c)
        {
            var i = s.IndexOf(c);
            return i >= 0 ? s.Substring(0, i) : s;
        }

        private static string TrimPython(string s)
        {
            var start = 0;
            var end = s.Length;
            while (start < end && Nlp.SpacyTokenizer.IsPythonSpace(s[start])) start++;
            while (end > start && Nlp.SpacyTokenizer.IsPythonSpace(s[end - 1])) end--;
            return s.Substring(start, end - start);
        }
    }

    /// <summary>Python's <c>ipaddress</c> parsing rules, which are stricter than <see cref="System.Net.IPAddress"/>.</summary>
    internal static class PythonIpAddress
    {
        /// <summary><c>ipaddress.ip_interface(text)</c> succeeds.</summary>
        public static bool IsValidInterface(string text) => IsValidV4Interface(text) || IsValidV6Interface(text);

        private static bool IsValidV4Interface(string text)
        {
            var parts = text.Split('/');
            if (parts.Length > 2 || !TryParseV4(parts[0], out _))
            {
                return false;
            }
            return parts.Length == 1 || IsValidPrefix(parts[1], 32) || IsValidV4Netmask(parts[1]);
        }

        private static bool IsValidV6Interface(string text)
        {
            var parts = text.Split('/');
            if (parts.Length > 2 || !IsValidV6Address(parts[0]))
            {
                return false;
            }
            return parts.Length == 1 || IsValidPrefix(parts[1], 128);
        }

        private static bool IsAsciiDigits(string s) => s.Length > 0 && s.All(c => c >= '0' && c <= '9');

        private static bool IsValidPrefix(string s, int max) =>
            IsAsciiDigits(s) && int.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out var n) && n >= 0 && n <= max;

        private static bool IsValidV4Netmask(string s)
        {
            if (!TryParseV4(s, out var value))
            {
                return false;
            }
            // A netmask (leading ones) or a hostmask (leading zeros).
            bool Contiguous(uint v)
            {
                var inverted = ~v;
                return (inverted & (inverted + 1)) == 0;
            }
            return Contiguous(value) || Contiguous(~value);
        }

        public static bool TryParseV4(string s, out uint value)
        {
            value = 0;
            if (s.Length == 0)
            {
                return false;
            }
            var octets = s.Split('.');
            if (octets.Length != 4)
            {
                return false;
            }
            foreach (var octet in octets)
            {
                if (!IsAsciiDigits(octet) || octet.Length > 3 || (octet != "0" && octet[0] == '0'))
                {
                    return false;
                }
                var n = int.Parse(octet, CultureInfo.InvariantCulture);
                if (n > 255)
                {
                    return false;
                }
                value = (value << 8) | (uint)n;
            }
            return true;
        }

        public static bool IsValidV6Address(string text)
        {
            var percent = text.IndexOf('%');
            var address = text;
            if (percent >= 0)
            {
                var scope = text.Substring(percent + 1);
                if (scope.Length == 0 || scope.Contains("%"))
                {
                    return false;
                }
                address = text.Substring(0, percent);
            }
            if (address.Length == 0)
            {
                return false;
            }

            var parts = address.Split(':').ToList();
            if (parts.Count < 3)
            {
                return false;
            }
            if (parts[parts.Count - 1].Contains("."))
            {
                if (!TryParseV4(parts[parts.Count - 1], out var v4))
                {
                    return false;
                }
                parts.RemoveAt(parts.Count - 1);
                parts.Add(((v4 >> 16) & 0xFFFF).ToString("x", CultureInfo.InvariantCulture));
                parts.Add((v4 & 0xFFFF).ToString("x", CultureInfo.InvariantCulture));
            }
            if (parts.Count > 9)
            {
                return false;
            }

            int? skipIndex = null;
            for (var i = 1; i < parts.Count - 1; i++)
            {
                if (parts[i].Length == 0)
                {
                    if (skipIndex != null)
                    {
                        return false;
                    }
                    skipIndex = i;
                }
            }

            int partsHi, partsLo;
            if (skipIndex != null)
            {
                partsHi = skipIndex.Value;
                partsLo = parts.Count - skipIndex.Value - 1;
                if (parts[0].Length == 0)
                {
                    partsHi--;
                    if (partsHi != 0)
                    {
                        return false;
                    }
                }
                if (parts[parts.Count - 1].Length == 0)
                {
                    partsLo--;
                    if (partsLo != 0)
                    {
                        return false;
                    }
                }
                if (8 - (partsHi + partsLo) < 1)
                {
                    return false;
                }
            }
            else
            {
                if (parts.Count != 8 || parts[0].Length == 0 || parts[parts.Count - 1].Length == 0)
                {
                    return false;
                }
                partsHi = parts.Count;
                partsLo = 0;
            }

            var hextets = parts.Take(partsHi).Concat(parts.Skip(parts.Count - partsLo).Take(partsLo));
            return hextets.All(h => h.Length >= 1 && h.Length <= 4 && h.All(Uri.IsHexDigit));
        }
    }
}
