use serde::Deserialize;
use serde::Serialize;

/// Ground-truth BF16 log-probability of one multiple-choice answer option (e.g., `"A"`, `"B"`, `"C"`, `"D"`).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ChoiceLogProbability {
    pub label: String,
    pub token_id: u32,
    pub log_probability: f64,
}
