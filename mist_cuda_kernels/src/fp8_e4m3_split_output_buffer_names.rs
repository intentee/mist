use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct Fp8E4m3SplitOutputBufferNames {
    pub input_code_rows: KernelBufferArgument,
    pub token_scales: KernelBufferArgument,
    pub weight_code_rows: KernelBufferArgument,
    pub output_channel_scales: KernelBufferArgument,
    pub output_segment_rows: KernelBufferArgument,
}
