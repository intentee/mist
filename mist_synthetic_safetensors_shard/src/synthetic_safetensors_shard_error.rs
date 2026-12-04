use std::num::TryFromIntError;

use thiserror::Error;

use mist_safetensors_shard_writer::safetensors_shard_writer_error::SafetensorsShardWriterError;

#[derive(Debug, Error)]
pub enum SyntheticSafetensorsShardError {
    #[error("a byte count of the synthetic shard does not fit in 64 bits")]
    ByteCountExceedsU64(#[source] TryFromIntError),
    #[error("an element count of the synthetic shard does not fit in memory")]
    ElementCountExceedsUsize(#[source] TryFromIntError),
    #[error("the header of the synthetic shard cannot be encoded")]
    HeaderNotEncoded(#[source] SafetensorsShardWriterError),
    #[error("the sizes of the tensors the architecture ignores do not fit in 64 bits")]
    IgnoredTensorSchemaArithmeticOverflow,
    #[error("the sizes of the tensors the architecture consumes do not fit in 64 bits")]
    ConsumedTensorSchemaArithmeticOverflow,
    #[error("the data of the synthetic shard exceeds 64-bit offsets at the tensor {name}")]
    TensorDataOffsetOverflow { name: String },
    #[error("the element count of the tensor {name} does not fit in 64 bits")]
    TensorElementCountOverflow { name: String },
    #[error("the synthetic shard holds no tensor {name}")]
    TensorEntryMissing { name: String },
    #[error("a tensor entry of the synthetic shard cannot be parsed")]
    TensorEntryUnparsable(#[source] serde_json::Error),
    #[error("a data offset of the synthetic shard does not fit in memory")]
    TensorDataOffsetExceedsUsize(#[source] TryFromIntError),
    #[error("the data of the tensor {name} lies outside the synthetic shard")]
    TensorDataOutsideShard { name: String },
    #[error("row {row_index} lies outside the data of the tensor {name}")]
    RowOutsideTensorData { name: String, row_index: usize },
    #[error("a tensor entry of the synthetic shard cannot be serialized")]
    TensorEntrySerializationFailed(#[source] serde_json::Error),
}
