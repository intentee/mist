pub struct ProjectedQsaInputs {
    pub queries: Vec<Vec<Vec<f64>>>,
    pub gates: Vec<Vec<f64>>,
    pub keys: Vec<Vec<Vec<f64>>>,
    pub values: Vec<Vec<Vec<f64>>>,
    pub index_queries: Vec<Vec<Vec<f64>>>,
    pub raw_index_keys: Vec<Vec<f64>>,
}
