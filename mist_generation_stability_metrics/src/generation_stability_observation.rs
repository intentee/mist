use serde::Deserialize;
use serde::Serialize;

use crate::sequence_repetition_metrics::SequenceRepetitionMetrics;

/// One deterministic prompt run measured for stability and repetition.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct GenerationStabilityObservation {
    /// Stable prompt identifier.
    pub prompt_name: String,
    /// Token-ID repetition metrics over the generated output.
    pub repetition: SequenceRepetitionMetrics,
    /// Whether generation terminated naturally (`stop` or `tool_calls`) instead of hitting a token limit.
    pub completed_naturally: bool,
    /// Whether the model exited thinking mode and produced content or tool calls.
    pub closed_thinking: bool,
    /// Number of tokens emitted inside the thinking section.
    pub thinking_token_count: usize,
}
