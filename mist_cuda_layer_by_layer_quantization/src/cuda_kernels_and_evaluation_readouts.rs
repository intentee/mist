use mist_cuda_kernel_families::kernel_families::KernelFamilies;

use crate::cuda_evaluation_readouts::CudaEvaluationReadouts;

#[derive(Debug)]
pub struct CudaKernelsAndEvaluationReadouts {
    pub kernels: KernelFamilies,
    pub evaluation_readouts: CudaEvaluationReadouts,
}
