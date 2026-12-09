use thiserror::Error;

use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

#[derive(Debug, Error)]
pub enum WeightUploadEncoderError {
    #[error(
        "the NVFP4 projections sharing one input declare no input global scale in {tensor_names:?}"
    )]
    Nvfp4InputGlobalScaleAbsent { tensor_names: Vec<String> },
    #[error(
        "the accumulator scale of the weight global scale {weight_global_scale_tensor_name} divides by the NVFP4 input global scale {input_global_scale_tensor_name}, which is not encoded before it"
    )]
    Nvfp4InputGlobalScaleNotEncodedBeforeItsAccumulatorScale {
        input_global_scale_tensor_name: String,
        weight_global_scale_tensor_name: String,
    },
    #[error(
        "the NVFP4 input global scale in {tensor_names:?} or its reciprocal is not positive and finite: {input_global_scale:?}"
    )]
    Nvfp4InputGlobalScaleOrReciprocalNotPositiveFinite {
        tensor_names: Vec<String>,
        input_global_scale: Nvfp4InputGlobalScale,
    },
    #[error(
        "the NVFP4 projections sharing one input declare the input global scales {values:?} in {tensor_names:?}, which differ"
    )]
    Nvfp4InputGlobalScalesDiffer {
        tensor_names: Vec<String>,
        values: Vec<f32>,
    },
    #[error("the bytes of the weight tensor {tensor_name} are not values of its dtype")]
    WeightBytesNotDecodable { tensor_name: String },
    #[error("the weight tensor {tensor_name} holds values that BF16 cannot represent exactly")]
    WeightNotExactInBf16 { tensor_name: String },
    #[error(
        "the byte range of {row_count} rows from row {first_row} of {tensor_name}, {row_width} elements wide, does not fit in 64 bits"
    )]
    WeightRowByteRangeExceedsU64 {
        tensor_name: String,
        first_row: u32,
        row_count: u32,
        row_width: u32,
    },
    #[error("a weight tensor the layout uploads is not in the checkpoint")]
    WeightTensorMissing(#[source] SafetensorsCheckpointError),
    #[error("a weight tensor cannot be read")]
    WeightTensorNotReadable(#[source] SafetensorsCheckpointError),
}
