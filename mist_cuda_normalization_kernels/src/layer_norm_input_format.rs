use crate::normalization_buffer_argument::NormalizationBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct LayerNormInputFormat {
    pub input_element_bytes: usize,
    pub input_rows_argument: NormalizationBufferArgument,
    pub weight_argument: NormalizationBufferArgument,
    pub bias_argument: NormalizationBufferArgument,
    pub output_rows_argument: NormalizationBufferArgument,
}
