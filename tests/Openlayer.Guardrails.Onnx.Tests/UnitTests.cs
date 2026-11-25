namespace Openlayer.Guardrails.Onnx.Tests;

public class UnitTests
{
    [Theory]
    [InlineData(0.5, "0.5")]
    [InlineData(0.0, "0.0")]
    [InlineData(5.0, "5.0")]
    [InlineData(-1.0, "-1.0")]
    [InlineData(0.1, "0.1")]
    [InlineData(0.0001, "0.0001")]
    [InlineData(0.00001, "1e-05")]
    [InlineData(1e16, "1e+16")]
    [InlineData(123456.789, "123456.789")]
    public void Float_formats_like_python_repr(double value, string expected) =>
        Assert.Equal(expected, PyFormat.Float(value));

    [Theory]
    [InlineData(0.9599999785423279, "0.960")]
    [InlineData(-7.0909, "-7.091")]
    [InlineData(0.0004704, "0.000")]
    public void Fixed3_formats_like_python(double value, string expected) =>
        Assert.Equal(expected, PyFormat.Fixed3(value));

    [Fact]
    public void Missing_model_directory_explains_how_to_export()
    {
        var error = Assert.Throws<FileNotFoundException>(() =>
            new ToxicityEnGuardrail(new ToxicityEnGuardrailOptions { ModelDirectory = Path.Combine(Path.GetTempPath(), "no-such-model") }));
        Assert.Contains("export_onnx.py", error.Message);
    }

    [Fact]
    public void Chunk_overlap_must_leave_room_for_a_stride()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new ToxicityPtGuardrail(new ToxicityPtGuardrailOptions { ModelDirectory = "unused", ChunkOverlap = 510 }));
    }
}
