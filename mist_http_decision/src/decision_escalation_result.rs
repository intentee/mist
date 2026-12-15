use serde::Serialize;

/// Escalated System-2 thinking-mode decision for a low-confidence question.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DecisionEscalationResult {
    pub selected_option_index: usize,
    pub selected_option: String,
    pub reasoning: String,
}
