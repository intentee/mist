use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

/// # Errors
///
/// Returns the [`Qwen3_5ArchitectureError`] of a tiny architecture whose layout cannot be derived.
pub fn tiny_qwen3_5_decoder_layout() -> Result<DecoderLayout, Qwen3_5ArchitectureError> {
    tiny_qwen3_5_architecture()
        .decoder_layout_and_tensor_schemas()
        .map(|DecoderLayoutAndTensorSchemas { decoder_layout, .. }| decoder_layout)
}
