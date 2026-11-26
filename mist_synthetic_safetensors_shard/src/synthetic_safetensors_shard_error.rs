use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SyntheticSafetensorsShardError {
    #[error("a byte count of the synthetic shard does not fit in 64 bits")]
    ByteCountExceedsU64(#[source] TryFromIntError),
    #[error("an element count of the synthetic shard does not fit in memory")]
    ElementCountExceedsUsize(#[source] TryFromIntError),
    #[error("the sizes of the tensors the architecture ignores do not fit in 64 bits")]
    IgnoredTensorSchemaArithmeticOverflow,
    #[error("the sizes of the tensors the architecture consumes do not fit in 64 bits")]
    ConsumedTensorSchemaArithmeticOverflow,
    #[error("the data of the synthetic shard exceeds 64-bit offsets at the tensor {name}")]
    TensorDataOffsetOverflow { name: String },
    #[error("the element count of the tensor {name} does not fit in 64 bits")]
    TensorElementCountOverflow { name: String },
    #[error("a tensor entry of the synthetic shard cannot be serialized")]
    TensorEntrySerializationFailed(#[source] serde_json::Error),
}
