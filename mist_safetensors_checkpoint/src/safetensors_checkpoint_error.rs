use std::io;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SafetensorsCheckpointError {
    #[error(
        "the shard {} declares a header of {declared_header_bytes} B, above the {maximum_header_bytes} B safetensors limit", shard_path.display()
    )]
    HeaderTooLarge {
        shard_path: PathBuf,
        declared_header_bytes: u64,
        maximum_header_bytes: u64,
    },
    #[error("the header of the shard {} is not a safetensors header", shard_path.display())]
    HeaderUnparsable {
        shard_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("the sizes of the tensors the architecture ignores do not fit in 64 bits")]
    IgnoredTensorSchemaArithmeticOverflow,
    #[error("the tensor {name} that the architecture ignores is in no shard")]
    IgnoredTensorMissing { name: String },
    #[error("the sizes of the tensors the architecture consumes do not fit in 64 bits")]
    ConsumedTensorSchemaArithmeticOverflow,
    #[error("the tensor {name} that the architecture consumes is in no shard")]
    ConsumedTensorMissing { name: String },
    #[error("the checkpoint consumes no tensor {name}")]
    TensorNotDeclaredConsumed { name: String },
    #[error("the shard {} cannot be read", shard_path.display())]
    ShardUnreadable {
        shard_path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error(
        "the byte length of the tensor {name} in the shard {} does not fit in 64 bits", shard_path.display()
    )]
    TensorByteLengthExceedsU64 { name: String, shard_path: PathBuf },
    #[error(
        "the tensor {name} in the shard {} occupies {found} B, but the architecture expects {expected} B", shard_path.display()
    )]
    TensorByteLengthMismatch {
        name: String,
        shard_path: PathBuf,
        expected: u64,
        found: u64,
    },
    #[error(
        "the tensor {name} occupies {byte_length} B from byte {file_offset} of the shard {}, which holds only {file_byte_length} B", shard_path.display()
    )]
    TensorDataBeyondShardEnd {
        name: String,
        shard_path: PathBuf,
        file_offset: u64,
        byte_length: u64,
        file_byte_length: u64,
    },
    #[error(
        "the tensor {name} in the shard {} is stored as {found}, but the architecture expects {expected}", shard_path.display()
    )]
    TensorDtypeMismatch {
        name: String,
        shard_path: PathBuf,
        expected: &'static str,
        found: String,
    },
    #[error("the entry {name} of the shard {} is not a tensor entry", shard_path.display())]
    TensorEntryUnparsable {
        name: String,
        shard_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("the bytes of the tensor {name} are not {dtype} values")]
    TensorBytesNotDecodable { name: String, dtype: &'static str },
    #[error("the tensor {name} is stored in more than one shard")]
    TensorInMultipleShards { name: String },
    #[error(
        "both joined checkpoints consume the tensor {name}, stored in the shards {} and {}", shard_path_in_first_checkpoint.display(), shard_path_in_second_checkpoint.display()
    )]
    TensorInBothCheckpoints {
        name: String,
        shard_path_in_first_checkpoint: PathBuf,
        shard_path_in_second_checkpoint: PathBuf,
    },
    #[error(
        "the shard {} holds the tensor {name}, which the architecture neither consumes nor ignores", shard_path.display()
    )]
    TensorNeitherConsumedNorIgnored { name: String, shard_path: PathBuf },
    #[error(
        "the data offsets of the tensor {name} do not describe a byte range of the shard {}", shard_path.display()
    )]
    TensorOffsetsInvalid { name: String, shard_path: PathBuf },
    #[error(
        "the tensor {name} in the shard {} has the shape {found:?}, but the architecture expects {expected:?}", shard_path.display()
    )]
    TensorShapeMismatch {
        name: String,
        shard_path: PathBuf,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    #[error(
        "the byte range of {length} bytes at {offset} does not lie within the {tensor_length} bytes of the tensor {name}"
    )]
    TensorByteRangeOutsideTensor {
        name: String,
        offset: u64,
        length: u64,
        tensor_length: u64,
    },
    #[error("the bytes of the tensor {name} cannot be read from the shard {}", shard_path.display())]
    TensorUnreadable {
        name: String,
        shard_path: PathBuf,
        #[source]
        source: io::Error,
    },
}
