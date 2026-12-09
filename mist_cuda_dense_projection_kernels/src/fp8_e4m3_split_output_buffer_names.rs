use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct Fp8E4m3SplitOutputBufferNames {
    pub input_code_rows: DenseProjectionBufferArgument,
    pub token_scales: DenseProjectionBufferArgument,
    pub weight_code_rows: DenseProjectionBufferArgument,
    pub output_channel_scales: DenseProjectionBufferArgument,
    pub output_segment_rows: DenseProjectionBufferArgument,
}
