use crate::cuda_kernel::CudaKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct ProjectionKernel {
    pub rows_kernel: CudaKernel,
    pub row_tiles_kernel: CudaKernel,
    pub input_element_bytes: usize,
    pub weight_element_bytes: usize,
    pub output_element_bytes: usize,
    pub input_rows_argument: KernelBufferArgument,
    pub weight_argument: KernelBufferArgument,
    pub output_rows_argument: KernelBufferArgument,
}
