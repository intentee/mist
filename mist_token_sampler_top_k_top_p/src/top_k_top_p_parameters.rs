use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopKTopPParameters {
    pub temperature: f64,
    pub top_k: NonZeroU32,
    pub top_p: f64,
    pub seed: u64,
}
