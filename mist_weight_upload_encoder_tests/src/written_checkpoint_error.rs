use std::io;
use std::path::PathBuf;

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
    #[error("the shard cannot be written to {}", shard_path.display())]
    ShardNotWritten {
        shard_path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the {byte_count} bytes given for {name} are not the bytes of its whole tensor")]
    TensorBytesNotWholeTensor { name: String, byte_count: usize },
    #[error("the bytes of a tensor cannot replace its generated data")]
    TensorBytesNotReplaced(#[source] SyntheticSafetensorsShardError),
}
