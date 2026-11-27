#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClefAttentionKeysAndValues {
    pub keys: Vec<Vec<f64>>,
    pub values: Vec<Vec<f64>>,
}
