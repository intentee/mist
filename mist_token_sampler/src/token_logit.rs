use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TokenLogit {
    pub token_id: u32,
    pub logit: f64,
}
