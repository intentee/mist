use crate::cuda_kernel::CudaKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct GatherKernel {
    pub kernel: CudaKernel,
    pub embedding_element_bytes: usize,
    pub embedding_rows_argument: KernelBufferArgument,
    pub token_ids_argument: KernelBufferArgument,
    pub gathered_rows_argument: KernelBufferArgument,
}
