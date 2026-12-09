use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::layer_norm_input_format::LayerNormInputFormat;
use crate::normalization_buffer_argument::NormalizationBufferArgument;

pub(crate) const F32_LAYER_NORM_ROWS_FORMAT: LayerNormInputFormat = LayerNormInputFormat {
    input_element_bytes: size_of::<f32>(),
    input_rows_argument: NormalizationBufferArgument::F32LayerNormRowsInputRows,
    weight_argument: NormalizationBufferArgument::F32LayerNormRowsWeight,
    bias_argument: NormalizationBufferArgument::F32LayerNormRowsBias,
    output_rows_argument: NormalizationBufferArgument::F32LayerNormRowsOutputRows,
};
/// Rows of one gated RMS norm thread block, a warp each: 4 / 8 / 16 / 32 rows measured 49.4 / 49.7 / 50.8 / 71.7 µs per call on the 27B and 14.0 / 13.8 / 14.0 / 18.9 µs on the 0.8B at 2,048 tokens (TODO.md, "Gated RMS norm a warp per row").
pub(crate) const GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK: NonZeroU32 =
    NonZeroU32::MIN.saturating_add(7);
pub(crate) const LAYER_NORM_ROWS_FORMAT: LayerNormInputFormat = LayerNormInputFormat {
    input_element_bytes: size_of::<u16>(),
    input_rows_argument: NormalizationBufferArgument::LayerNormRowsInputRows,
    weight_argument: NormalizationBufferArgument::LayerNormRowsWeight,
    bias_argument: NormalizationBufferArgument::LayerNormRowsBias,
    output_rows_argument: NormalizationBufferArgument::LayerNormRowsOutputRows,
};
pub const NORMALIZATION_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
/// The build script's `RMS_NORM_MAX_VECTORS_PER_THREAD` (`build/normalization_kernel_cubins.rs`), whose doc states its source.
pub(crate) const RMS_NORM_MAX_VECTORS_PER_THREAD: c_uint = include!(concat!(
    env!("OUT_DIR"),
    "/rms_norm_max_vectors_per_thread.rs"
));
