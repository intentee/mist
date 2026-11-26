use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TokenLogProbability {
    pub token_id: u32,
    pub log_probability: f64,
}
