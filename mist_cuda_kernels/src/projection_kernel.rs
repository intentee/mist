use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::projection_kernels::ProjectionKernels;

#[derive(Clone, Copy, Debug)]
pub struct ProjectionKernel {
    pub kernels: ProjectionKernels,
    pub input_element_bytes: usize,
    pub weight_element_bytes: usize,
    pub output_element_bytes: usize,
    pub input_rows_argument: KernelBufferArgument,
    pub weight_argument: KernelBufferArgument,
    pub output_rows_argument: KernelBufferArgument,
}
