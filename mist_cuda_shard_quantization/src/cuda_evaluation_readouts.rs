use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[derive(Debug)]
pub struct CudaEvaluationReadouts {
    pub kernels: CudaKernels,
    pub reference_readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
    pub quantized_readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
}
