use std::num::NonZeroU32;

use crate::cuda_kernel::CudaKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionKernelChoice {
    pub kernel: CudaKernel,
    pub row_blocks_per_thread_block: NonZeroU32,
}
