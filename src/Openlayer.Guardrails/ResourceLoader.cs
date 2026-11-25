using System;
using System.IO;
using System.IO.Compression;
using System.Text.Json;

namespace Openlayer.Guardrails
{
    /// <summary>Reads the data files embedded from <c>src/Openlayer.Guardrails/Resources</c>.</summary>
    internal static class ResourceLoader
    {
        private const string Prefix = "Openlayer.Guardrails.Resources.";

        public static Stream Open(string name)
        {
            var stream = typeof(ResourceLoader).Assembly.GetManifestResourceStream(Prefix + name)
                ?? throw new InvalidOperationException($"Embedded resource '{name}' is missing.");
            return name.EndsWith(".gz", StringComparison.Ordinal) ? new GZipStream(stream, CompressionMode.Decompress) : stream;
        }

        public static JsonDocument LoadJson(string name)
        {
            using var stream = Open(name);
            return JsonDocument.Parse(stream);
        }

        public static string ReadText(string name)
        {
            using var reader = new StreamReader(Open(name));
            return reader.ReadToEnd();
        }
    }
}
