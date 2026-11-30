#[derive(Clone, Debug, PartialEq)]
pub struct DeltaRuleKernelResults {
    pub outputs: Vec<f64>,
    pub normalized_queries: Vec<f64>,
    pub normalized_keys: Vec<f64>,
    pub log_decays_and_betas: Vec<f64>,
}
