use std::io;

use thiserror::Error;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum WrittenCheckpointError {
    #[error("the shard cannot be validated against the written tensors")]
    CheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the shard cannot be encoded")]
    ShardNotEncoded(#[source] SyntheticSafetensorsShardError),
    #[error("the shard cannot be generated for the written tensors")]
    ShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the shard cannot be written")]
    ShardNotWritten(#[source] io::Error),
    #[error("the bytes of a tensor cannot replace its generated data")]
    TensorBytesNotWritten(#[source] SyntheticSafetensorsShardError),
}
