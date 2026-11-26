use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct OptionScore {
    pub score: f64,
    pub probability: f64,
}
