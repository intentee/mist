use serde::Serialize;

/// Single evaluated decision question observation across all 9 metric axes.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecisionEvalObservation {
    pub group_id: String,
    pub probabilities: Vec<f64>,
    pub predicted_index: usize,
    pub true_index: usize,
    pub confidence: f64,
    pub is_abstention_case: bool,
    pub abstention_option_index: Option<usize>,
    pub option_scores: Option<Vec<f64>>,
    pub soft_target_probabilities: Option<Vec<f64>>,
}
