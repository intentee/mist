use serde::Deserialize;
use serde::Serialize;

/// Single token's log-probability entry inside a truncated top-K distribution.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct TopKLogProbabilityEntry {
    pub token_id: u32,
    pub log_probability: f64,
}
