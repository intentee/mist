#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClefAttentionMemory {
    pub keys: Vec<Vec<f64>>,
    pub values: Vec<Vec<f64>>,
}
