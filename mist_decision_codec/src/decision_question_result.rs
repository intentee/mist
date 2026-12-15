use serde::Serialize;

/// Calibrated System-1 probability distribution and summary statistics for one decision question.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecisionQuestionResult {
    pub selected_option_index: usize,
    pub selected_option: String,
    pub probabilities: Vec<f64>,
    pub confidence: f64,
    pub entropy_nats: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_option_score: Option<f64>,
}
