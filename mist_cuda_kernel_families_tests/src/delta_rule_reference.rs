#[derive(Clone, Debug, PartialEq)]
pub struct DeltaRuleReference {
    pub outputs: Vec<f64>,
    pub tolerances: Vec<f64>,
}
