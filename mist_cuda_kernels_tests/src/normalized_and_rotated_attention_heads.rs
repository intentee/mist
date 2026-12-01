#[derive(Clone, Debug, PartialEq)]
pub struct NormalizedAndRotatedAttentionHeads {
    pub queries: Vec<f64>,
    pub keys: Vec<f64>,
}
