use thiserror::Error;

use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;

#[derive(Debug, Error)]
pub enum DecoderLayoutFixturesError {
    #[error("synthetic decoder layout is invalid")]
    DecoderLayout(#[source] DecoderLayoutError),
}
