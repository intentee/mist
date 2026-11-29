use std::num::NonZeroU32;

use mist_decoder_layout::rms_norm_weight_form::RmsNormWeightForm;
use mist_decoder_layout::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

use crate::device_weight_format::DeviceWeightFormat;
use crate::row_range::RowRange;
use crate::tensor_row_ranges::TensorRowRanges;

#[derive(Clone, Debug, PartialEq)]
pub enum WeightUploadSource {
    ConcatenatedTensorRows {
        tensor_row_ranges: Vec<TensorRowRanges>,
        row_width: NonZeroU32,
        device_format: DeviceWeightFormat,
    },
    DeltaRuleDecayRates {
        a_log_tensor_name: String,
    },
    Nvfp4InputGlobalScale {
        input_global_scale_tensor_names: Vec<String>,
    },
    Nvfp4AccumulatorScale {
        input_global_scale_tensor_name: String,
        weight_global_scale_tensor_name: String,
    },
    NormScales {
        tensor_name: String,
        weight_form: RmsNormWeightForm,
    },
    RotaryInverseFrequencies(RotaryPositionEmbeddingLayout),
    TensorRows {
        tensor_name: String,
        row_width: NonZeroU32,
        row_ranges: Vec<RowRange>,
        device_format: DeviceWeightFormat,
    },
    Zeros,
}
