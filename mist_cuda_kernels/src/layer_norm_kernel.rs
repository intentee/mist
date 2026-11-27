use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct LayerNormKernel {
    pub input_element_bytes: usize,
    pub input_rows_argument: KernelBufferArgument,
    pub weight_argument: KernelBufferArgument,
    pub bias_argument: KernelBufferArgument,
    pub output_rows_argument: KernelBufferArgument,
}
