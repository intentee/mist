use serde::Deserialize;
use serde::Serialize;

use mist_qwen4_fidelity_metrics::top_k_reference_entry::TopKReferenceEntry;

use crate::choice_log_probability::ChoiceLogProbability;

/// Exact BF16 reference next-token distribution for one evaluated prompt.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Bf16PromptReference {
    pub prompt_id: String,
    pub category: String,
    pub prompt_token_ids: Vec<u32>,
    pub top_one_token_id: u32,
    pub top_k_log_probabilities: Vec<TopKReferenceEntry>,
    pub expected_choice: Option<String>,
    pub choice_log_probabilities: Vec<ChoiceLogProbability>,
}
