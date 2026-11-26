use thiserror::Error;

use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;

#[derive(Debug, Error)]
pub enum Qwen3ReferenceModelError {
    #[error(
        "the architecture has no decoder layout: a dimension is zero or past 32 bits, or its heads do not group evenly"
    )]
    DecoderLayoutNotDerivable,
    #[error("the reference transformer cannot be built from the checkpoint")]
    ReferenceTransformer(#[source] ReferenceTransformerError),
}
