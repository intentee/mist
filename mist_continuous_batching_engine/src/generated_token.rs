use serde::Serialize;

use crate::generated_token_log_probabilities::GeneratedTokenLogProbabilities;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GeneratedToken {
    pub token_id: u32,
    pub log_probabilities: GeneratedTokenLogProbabilities,
}
