use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel_selector::DenseProjectionKernelSelector;

#[derive(Clone, Copy, Debug)]
pub struct DenseProjectionKind {
    pub kernels: DenseProjectionKernelSelector,
    pub input_element_bytes: usize,
    pub weight_element_bytes: usize,
    pub output_element_bytes: usize,
    pub input_rows_argument: DenseProjectionBufferArgument,
    pub weight_argument: DenseProjectionBufferArgument,
    pub output_rows_argument: DenseProjectionBufferArgument,
}
