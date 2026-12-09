#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaRuleHeadNormalization {
    pub epsilon: f64,
    pub query_scale: f64,
}
