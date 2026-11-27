use crate::cuda_kernel::CudaKernel;
use crate::launch_shape::LaunchShape;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedKernelLaunch {
    pub kernel: CudaKernel,
    pub shape: LaunchShape,
}
