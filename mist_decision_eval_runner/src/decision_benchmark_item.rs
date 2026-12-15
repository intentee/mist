/// Normalized single decision benchmark item loaded from `JevBench`, KEV, or Eikos JSONL fixtures.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionBenchmarkItem {
    pub id: String,
    pub group_id: String,
    pub state: String,
    pub criterion: String,
    pub options: Vec<String>,
    pub true_index: usize,
    pub abstention_option_index: Option<usize>,
    pub option_scores: Option<Vec<f64>>,
    pub soft_target_probabilities: Option<Vec<f64>>,
}
