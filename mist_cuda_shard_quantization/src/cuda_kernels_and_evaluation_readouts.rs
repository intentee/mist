use mist_cuda_kernels::cuda_kernels::CudaKernels;

use crate::cuda_evaluation_readouts::CudaEvaluationReadouts;

#[derive(Debug)]
pub struct CudaKernelsAndEvaluationReadouts {
    pub kernels: CudaKernels,
    pub evaluation_readouts: CudaEvaluationReadouts,
}
