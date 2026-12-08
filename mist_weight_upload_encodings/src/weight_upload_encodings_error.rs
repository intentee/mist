use thiserror::Error;

use mist_nvfp4_token_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

#[derive(Debug, Error)]
pub enum WeightUploadEncodingsError {
    #[error("a weight tensor the layout uploads is not in the checkpoint")]
    WeightTensorMissing(#[source] SafetensorsCheckpointError),
    #[error("a weight tensor cannot be read")]
    WeightTensorNotReadable(#[source] SafetensorsCheckpointError),
    #[error("the bytes of the weight tensor {tensor_name} are not values of its dtype")]
    WeightBytesNotDecodable { tensor_name: String },
    #[error(
        "the NVFP4 input global scale {input_global_scale_tensor_name} is not encoded before the accumulator scale of the weight global scale {weight_global_scale_tensor_name}, which divides by it"
    )]
    Nvfp4InputGlobalScaleNotEncodedBeforeItsAccumulatorScale {
        input_global_scale_tensor_name: String,
        weight_global_scale_tensor_name: String,
    },
    #[error(
        "the NVFP4 input global scale in {tensor_names:?} gives the input scales {input_global_scale:?}, which are not both positive and finite"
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
    #[error("the weight tensor {tensor_name} holds values that BF16 cannot represent exactly")]
    WeightNotExactInBf16 { tensor_name: String },
    #[error(
        "the rows {first_row} to {first_row} + {row_count} of {tensor_name} lie outside the tensor"
    )]
    WeightRowsOutsideTensor {
        tensor_name: String,
        first_row: u32,
        row_count: u32,
    },
}
