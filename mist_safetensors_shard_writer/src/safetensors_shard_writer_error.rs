use std::io;
use std::num::TryFromIntError;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SafetensorsShardWriterError {
    #[error("the shard data of tensor {name} would end past 64-bit offsets")]
    DataOffsetOverflow { name: String },
    #[error("the safetensors header length does not fit in 64 bits")]
    HeaderByteCountExceedsU64(#[source] TryFromIntError),
    #[error(
        "the shard holds {data_byte_count} data bytes after a header of {data_section_offset}, past 64-bit offsets"
    )]
    ShardByteCountOverflow {
        data_byte_count: u64,
        data_section_offset: u64,
    },
    #[error("the shard {path} cannot be created")]
    ShardNotCreated {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the shard {path} cannot be written")]
    ShardNotWritten {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("tensor {name} is planned twice in the shard")]
    TensorPlannedTwice { name: String },
    #[error(
        "tensor {name} has {written_byte_count} bytes, but the shard plans {planned_byte_count}"
    )]
    TensorByteCountDiffersFromPlan {
        name: String,
        planned_byte_count: u64,
        written_byte_count: usize,
    },
    #[error("the safetensors entry of a tensor cannot be serialized")]
    TensorEntryNotSerialized(#[source] serde_json::Error),
    #[error("tensor {name} is not planned in the shard")]
    TensorNotPlanned { name: String },
    #[error("the byte count of tensor {name} does not fit in 64 bits")]
    TensorStorageBytesOverflow { name: String },
    #[error("tensor {name} is written twice")]
    TensorWrittenTwice { name: String },
    #[error("the shard {path} is finished without its tensors {unwritten_names:?}")]
    TensorsNotWritten {
        path: PathBuf,
        unwritten_names: Vec<String>,
    },
}
