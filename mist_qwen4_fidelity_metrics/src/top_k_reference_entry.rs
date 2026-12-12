use serde::Deserialize;
use serde::Serialize;

/// Single token's reference log-probability entry inside a truncated top-K distribution.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct TopKReferenceEntry {
    pub token_id: u32,
    pub log_probability: f64,
}
