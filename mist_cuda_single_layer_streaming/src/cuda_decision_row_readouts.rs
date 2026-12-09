use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[derive(Debug)]
pub struct CudaDecisionRowReadouts {
    pub kernels: CudaKernels,
    pub readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
}
