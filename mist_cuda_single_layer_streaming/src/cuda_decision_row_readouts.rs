use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[derive(Debug)]
pub struct CudaDecisionRowReadouts {
    pub kernels: KernelFamilies,
    pub readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
}
