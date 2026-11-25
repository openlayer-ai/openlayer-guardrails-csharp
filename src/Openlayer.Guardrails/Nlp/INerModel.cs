using System.Collections.Generic;

namespace Openlayer.Guardrails.Nlp
{
    /// <summary>One named entity found by an <see cref="INerModel"/>.</summary>
    public sealed class NerEntity
    {
        public NerEntity(string label, int start, int end, double score)
        {
            Label = label;
            Start = start;
            End = end;
            Score = score;
        }

        /// <summary>
        /// The model's own label, for example <c>PER</c>, <c>PERSON</c>, <c>LOC</c>, <c>GPE</c>,
        /// <c>ORG</c>, <c>DATE</c>. <see cref="NlpEngine"/> maps it to a Presidio entity type with
        /// the same table as Presidio's <c>NerModelConfiguration</c>.
        /// </summary>
        public string Label { get; }

        /// <summary>Start offset in the analyzed text (UTF-16 code units).</summary>
        public int Start { get; }

        /// <summary>End offset, exclusive.</summary>
        public int End { get; }

        /// <summary>The model's confidence. Informational: the engine reports a fixed NER score, as Presidio does for spaCy.</summary>
        public double Score { get; }
    }

    /// <summary>
    /// A named-entity recognizer that stands in for spaCy's NER component. The
    /// <c>Openlayer.Guardrails.Onnx</c> package provides a BERT implementation; any other model
    /// can be plugged in by implementing this interface.
    /// </summary>
    public interface INerModel
    {
        IReadOnlyList<NerEntity> Recognize(string text);
    }
}
