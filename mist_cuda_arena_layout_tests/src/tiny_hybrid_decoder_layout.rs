use mist_decoder_layout_fixtures::decoder_layout_fixtures_error::DecoderLayoutFixturesError;
use mist_decoder_layout_fixtures::tiny_hybrid_decoder::tiny_hybrid_decoder;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

/// # Errors
///
/// Returns the [`DecoderLayoutFixturesError`] of a tiny decoder whose layout cannot be derived.
pub fn tiny_hybrid_decoder_layout() -> Result<DecoderLayout, DecoderLayoutFixturesError> {
    tiny_hybrid_decoder()
        .decoder_layout_and_tensor_schemas()
        .map(|DecoderLayoutAndTensorSchemas { decoder_layout, .. }| decoder_layout)
}
