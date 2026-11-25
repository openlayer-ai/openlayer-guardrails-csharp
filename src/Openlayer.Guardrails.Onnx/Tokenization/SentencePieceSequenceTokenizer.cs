using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Microsoft.ML.Tokenizers;

namespace Openlayer.Guardrails.Onnx.Tokenization
{
    /// <summary>
    /// SentencePiece (Unigram) tokenizer for DeBERTa-v2/v3 models such as Llama Prompt Guard 2,
    /// backed by <c>Microsoft.ML.Tokenizers</c>. Prefers <c>tokenizer.json</c> (what the Python
    /// pipeline uses) and falls back to <c>spm.model</c>.
    /// </summary>
    internal sealed class SentencePieceSequenceTokenizer : ISequenceTokenizer
    {
        // DeBERTa-v2/v3 vocabularies put [PAD]=0, [CLS]=1, [SEP]=2, [UNK]=3.
        private const int DefaultClsId = 1;
        private const int DefaultSepId = 2;

        private readonly SentencePieceTokenizer _tokenizer;

        private SentencePieceSequenceTokenizer(SentencePieceTokenizer tokenizer, int clsId, int sepId)
        {
            _tokenizer = tokenizer;
            ClsId = clsId;
            SepId = sepId;
        }

        public int ClsId { get; }

        public int SepId { get; }

        public static SentencePieceSequenceTokenizer FromDirectory(string directory)
        {
            var json = Path.Combine(directory, "tokenizer.json");
            if (!File.Exists(json))
            {
                using var spm = File.OpenRead(Path.Combine(directory, "spm.model"));
                return new SentencePieceSequenceTokenizer(SentencePieceTokenizer.Create(spm, false, false, null), DefaultClsId, DefaultSepId);
            }

            int cls = DefaultClsId, sep = DefaultSepId;
            using (var doc = JsonDocument.Parse(File.ReadAllText(json)))
            {
                if (doc.RootElement.TryGetProperty("added_tokens", out var added))
                {
                    foreach (var token in added.EnumerateArray())
                    {
                        var content = token.GetProperty("content").GetString();
                        if (content == "[CLS]")
                        {
                            cls = token.GetProperty("id").GetInt32();
                        }
                        else if (content == "[SEP]")
                        {
                            sep = token.GetProperty("id").GetInt32();
                        }
                    }
                }
            }

            using var stream = File.OpenRead(json);
            return new SentencePieceSequenceTokenizer(SentencePieceTokenizer.CreateFromTokenizerJson(stream, false, false, null), cls, sep);
        }

        public IReadOnlyList<TokenSpan> Tokenize(string text)
        {
            var ids = _tokenizer.EncodeToIds(text, considerPreTokenization: true, considerNormalization: true);
            var tokens = new List<TokenSpan>(ids.Count);
            foreach (var id in ids)
            {
                // Offsets are not needed for sequence classification.
                tokens.Add(new TokenSpan(id, 0, 0));
            }
            return tokens;
        }
    }
}
