use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;

pub struct CudaQuantizedShard {
    pub kernels: CudaKernels,
    pub quantized_readout_vectors_of_each_evaluation_request: Vec<Vec<DecisionRowReadoutVectors>>,
}
