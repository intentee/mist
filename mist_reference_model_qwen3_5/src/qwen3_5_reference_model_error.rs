use std::num::TryFromIntError;

use thiserror::Error;

use mist_lora_adapter::lora_adapter_error::LoraAdapterError;
use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum Qwen3_5ReferenceModelError {
    #[error("a dimension of the architecture does not fit in memory")]
    DimensionExceedsUsize(#[source] TryFromIntError),
    #[error("a width of the architecture does not fit in 64 bits")]
    DimensionArithmeticOverflow,
    #[error(
        "the architecture has no decoder layout: a dimension is zero or past 32 bits, or its heads do not group evenly"
    )]
    DecoderLayoutNotDerivable,
    #[error("the synthetic shard holds no header entry for the embedding {name}")]
    EmbeddingHeaderEntryMissing { name: String },
    #[error("the header entry of the embedding is not a tensor entry")]
    EmbeddingHeaderEntryUnparsable(#[source] serde_json::Error),
    #[error("the embedding row of the token {token_id} lies outside the synthetic shard data")]
    EmbeddingRowOutsideShardData { token_id: usize },
    #[error("the LoRA adapter cannot be merged into the base weights")]
    LoraAdapterNotMergeable(#[source] LoraAdapterError),
    #[error("the reference transformer cannot be built from the checkpoint")]
    ReferenceTransformer(#[source] ReferenceTransformerError),
    #[error("the synthetic shard contents cannot be generated")]
    SyntheticShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the tiny synthetic checkpoint cannot be written")]
    SyntheticShardNotWritten(#[source] WrittenShardError),
}
