use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[must_use]
pub fn tiny_qwen3_5_decoder_layout() -> Option<DecoderLayout> {
    tiny_qwen3_5_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .map(|DecoderLayoutAndTensorSchemas { decoder_layout, .. }| decoder_layout)
}
