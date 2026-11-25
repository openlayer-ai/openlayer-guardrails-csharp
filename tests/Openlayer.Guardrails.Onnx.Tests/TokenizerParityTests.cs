using System.Text.Json;
using Openlayer.Guardrails.Onnx.Tokenization;

namespace Openlayer.Guardrails.Onnx.Tests;

/// <summary>
/// Token ids (and NER offsets) must equal the HuggingFace fast tokenizer exactly. These run in CI
/// without the models: the WordPiece tokenizer files are committed under tests/parity/fixtures.
/// </summary>
public class TokenizerParityTests
{
    [Fact]
    public void ToxicBert_ids_match_huggingface()
    {
        var tokenizer = WordPieceTokenizer.FromTokenizerJson(Fixtures.TokenizerJson("toxic-bert"));
        foreach (var c in Fixtures.Reference.GetProperty("toxicity_en").GetProperty("cases").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString()!;
            Assert.Equal(Fixtures.Ids(c.GetProperty("ids_truncated")), SequenceEncoder.Encode(tokenizer, text, null, 512).Ids);
            Assert.Equal(Fixtures.Ids(c.GetProperty("ids_full")), SequenceEncoder.Encode(tokenizer, text, null, null).Ids);
        }
    }

    [Fact]
    public void ToxiGuardrailPt_single_and_pair_ids_match_huggingface()
    {
        var tokenizer = WordPieceTokenizer.FromTokenizerJson(Fixtures.TokenizerJson("toxiguardrail-pt"));
        var pt = Fixtures.Reference.GetProperty("toxicity_pt");
        foreach (var c in pt.GetProperty("singles").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString()!;
            Assert.Equal(Fixtures.Ids(c.GetProperty("ids_truncated")), SequenceEncoder.Encode(tokenizer, text, null, 512).Ids);
            Assert.Equal(Fixtures.Ids(c.GetProperty("ids_full")), SequenceEncoder.Encode(tokenizer, text, null, null).Ids);
        }

        foreach (var c in pt.GetProperty("pairs").EnumerateArray())
        {
            var prompt = c.GetProperty("prompt").GetString()!;
            var text = c.GetProperty("text").GetString()!;
            Assert.Equal(Fixtures.Ids(c.GetProperty("ids_truncated")), SequenceEncoder.Encode(tokenizer, prompt, text, 512).Ids);
            Assert.Equal(Fixtures.Ids(c.GetProperty("ids_full")), SequenceEncoder.Encode(tokenizer, prompt, text, null).Ids);
        }
    }

    [Fact]
    public void BertNer_windows_ids_and_offsets_match_huggingface()
    {
        var tokenizer = WordPieceTokenizer.FromTokenizerJson(Fixtures.TokenizerJson("bert-base-ner"));
        var ner = Fixtures.Reference.GetProperty("ner");
        var stride = ner.GetProperty("stride").GetInt32();
        foreach (var c in ner.GetProperty("cases").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString()!;
            var expected = c.GetProperty("windows").EnumerateArray().ToList();
            var actual = SequenceEncoder.EncodeWindows(tokenizer, text, 512, stride);
            Assert.Equal(expected.Count, actual.Count);
            for (var w = 0; w < expected.Count; w++)
            {
                Assert.Equal(Fixtures.Ids(expected[w].GetProperty("ids")), actual[w].Ids);
                var offsets = expected[w].GetProperty("offsets").EnumerateArray()
                    .Select(o => (o[0].GetInt32(), o[1].GetInt32())).ToArray();
                Assert.Equal(offsets, actual[w].Offsets);
            }
        }
    }

    [SkippableFact]
    public void DebertaV3_ids_match_huggingface()
    {
        var directory = Fixtures.RequireModel("deberta-injection");
        var tokenizer = SentencePieceSequenceTokenizer.FromDirectory(directory);
        foreach (var c in Fixtures.Reference.GetProperty("prompt_injection").GetProperty("cases").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString()!;
            Assert.Equal(Fixtures.Ids(c.GetProperty("ids")), SequenceEncoder.Encode(tokenizer, text, null, 512).Ids);
        }
    }

    [Fact]
    public void Pair_truncation_is_longest_first_with_ties_taken_from_the_second_sequence()
    {
        var tokenizer = new FakeTokenizer();
        // 6 + 6 content tokens into a budget of 12 - 3 = 9: the loop removes from the second on
        // ties, then alternates, leaving 5 + 4.
        var encoded = SequenceEncoder.Encode(tokenizer, "a a a a a a", "b b b b b b", 12);
        Assert.Equal(new long[] { 101, 1, 1, 1, 1, 1, 102, 2, 2, 2, 2, 102 }, encoded.Ids);
    }

    [Fact]
    public void Overflow_windows_step_by_capacity_minus_stride()
    {
        var tokenizer = new FakeTokenizer();
        var text = string.Join(" ", Enumerable.Repeat("a", 25));
        var windows = SequenceEncoder.EncodeWindows(tokenizer, text, maxLength: 12, stride: 3);
        // capacity 10, step 7: windows start at 0, 7, 14 and 21; only the last reaches token 25.
        Assert.Equal(new[] { 12, 12, 12, 6 }, windows.Select(w => w.Ids.Length));
    }

    private sealed class FakeTokenizer : ISequenceTokenizer
    {
        public int ClsId => 101;

        public int SepId => 102;

        public IReadOnlyList<TokenSpan> Tokenize(string text) =>
            text.Split(' ').Select((w, i) => new TokenSpan(w == "a" ? 1 : 2, i * 2, i * 2 + 1)).ToList();
    }
}
