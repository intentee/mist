use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[derive(Debug)]
pub struct CudaEvaluationReadouts {
    pub reference_readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
    pub quantized_readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
}
