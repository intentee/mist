use serde::Deserialize;

use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum NativeLogProbabilities {
    Omitted,
    Included { top_count: usize },
}

impl From<NativeLogProbabilities> for LogProbabilityRequest {
    fn from(native_log_probabilities: NativeLogProbabilities) -> Self {
        match native_log_probabilities {
            NativeLogProbabilities::Omitted => Self::Omitted,
            NativeLogProbabilities::Included { top_count } => Self::Included { top_count },
        }
    }
}
