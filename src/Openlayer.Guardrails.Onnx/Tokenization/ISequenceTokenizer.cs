using System;
using System.Collections.Generic;

namespace Openlayer.Guardrails.Onnx.Tokenization
{
    /// <summary>One content token: its vocabulary id and its span in the original text (UTF-16).</summary>
    internal readonly struct TokenSpan
    {
        public TokenSpan(int id, int start, int end)
        {
            Id = id;
            Start = start;
            End = end;
        }

        public int Id { get; }

        public int Start { get; }

        public int End { get; }
    }

    /// <summary>
    /// A tokenizer that produces content tokens only. Special tokens, truncation and windowing
    /// are applied by <see cref="SequenceEncoder"/>, the same way for every model, following the
    /// HuggingFace <c>tokenizers</c> template processing (<c>[CLS] A [SEP]</c> and
    /// <c>[CLS] A [SEP] B [SEP]</c>).
    /// </summary>
    internal interface ISequenceTokenizer
    {
        int ClsId { get; }

        int SepId { get; }

        IReadOnlyList<TokenSpan> Tokenize(string text);
    }

    /// <summary>An encoded model input: ids plus per-token offsets (special tokens have (0, 0)).</summary>
    internal sealed class EncodedSequence
    {
        public EncodedSequence(long[] ids, (int Start, int End)[] offsets, bool[] specialMask)
        {
            Ids = ids;
            Offsets = offsets;
            SpecialMask = specialMask;
        }

        public long[] Ids { get; }

        public (int Start, int End)[] Offsets { get; }

        public bool[] SpecialMask { get; }
    }

    internal static class SequenceEncoder
    {
        /// <summary>
        /// <c>tokenizer(text)</c> or <c>tokenizer(first, second)</c>, optionally with
        /// <c>truncation=True, max_length=maxLength</c> (strategy <c>longest_first</c>).
        /// </summary>
        public static EncodedSequence Encode(ISequenceTokenizer tokenizer, string first, string? second, int? maxLength)
        {
            var a = new List<TokenSpan>(tokenizer.Tokenize(first));
            var b = second == null ? null : new List<TokenSpan>(tokenizer.Tokenize(second));

            if (maxLength.HasValue)
            {
                var budget = maxLength.Value - (b == null ? 2 : 3);
                if (b == null)
                {
                    if (a.Count > budget)
                    {
                        a.RemoveRange(budget, a.Count - budget);
                    }
                }
                else
                {
                    // tokenizers' LongestFirst: drop one token at a time from the longer
                    // sequence; on a tie the second sequence loses the token.
                    int n1 = a.Count, n2 = b.Count;
                    var toRemove = n1 + n2 - budget;
                    for (var i = 0; i < toRemove; i++)
                    {
                        if (n1 > n2)
                        {
                            n1--;
                        }
                        else
                        {
                            n2--;
                        }
                    }
                    a.RemoveRange(n1, a.Count - n1);
                    b.RemoveRange(n2, b.Count - n2);
                }
            }

            return Assemble(tokenizer, a, b);
        }

        /// <summary>
        /// <c>tokenizer(text, truncation=True, max_length=maxLength, stride=stride,
        /// return_overflowing_tokens=True)</c>: windows of <c>maxLength - 2</c> content tokens that
        /// step forward by <c>maxLength - 2 - stride</c>, stopping at the first window that reaches
        /// the end of the text.
        /// </summary>
        public static List<EncodedSequence> EncodeWindows(ISequenceTokenizer tokenizer, string text, int maxLength, int stride)
        {
            var tokens = tokenizer.Tokenize(text);
            var capacity = maxLength - 2;
            var step = capacity - stride;
            if (step <= 0)
            {
                throw new ArgumentException("stride must be smaller than maxLength - 2", nameof(stride));
            }

            var windows = new List<EncodedSequence>();
            if (tokens.Count <= capacity)
            {
                windows.Add(Assemble(tokenizer, tokens, null));
                return windows;
            }

            for (var start = 0; start < tokens.Count; start += step)
            {
                var stop = Math.Min(start + capacity, tokens.Count);
                var slice = new List<TokenSpan>(stop - start);
                for (var i = start; i < stop; i++)
                {
                    slice.Add(tokens[i]);
                }
                windows.Add(Assemble(tokenizer, slice, null));
                if (stop == tokens.Count)
                {
                    break;
                }
            }
            return windows;
        }

        /// <summary><c>[CLS] + ids + [SEP]</c>, as the Python chunking paths build each chunk.</summary>
        public static long[] WrapChunk(ISequenceTokenizer tokenizer, IReadOnlyList<long> chunk)
        {
            var ids = new long[chunk.Count + 2];
            ids[0] = tokenizer.ClsId;
            for (var i = 0; i < chunk.Count; i++)
            {
                ids[i + 1] = chunk[i];
            }
            ids[ids.Length - 1] = tokenizer.SepId;
            return ids;
        }

        private static EncodedSequence Assemble(ISequenceTokenizer tokenizer, IReadOnlyList<TokenSpan> a, IReadOnlyList<TokenSpan>? b)
        {
            var count = a.Count + 2 + (b == null ? 0 : b.Count + 1);
            var ids = new long[count];
            var offsets = new (int, int)[count];
            var special = new bool[count];
            var i = 0;

            void Special(int id)
            {
                ids[i] = id;
                special[i] = true;
                i++;
            }

            void Content(IReadOnlyList<TokenSpan> tokens)
            {
                foreach (var t in tokens)
                {
                    ids[i] = t.Id;
                    offsets[i] = (t.Start, t.End);
                    i++;
                }
            }

            Special(tokenizer.ClsId);
            Content(a);
            Special(tokenizer.SepId);
            if (b != null)
            {
                Content(b);
                Special(tokenizer.SepId);
            }
            return new EncodedSequence(ids, offsets, special);
        }
    }
}
