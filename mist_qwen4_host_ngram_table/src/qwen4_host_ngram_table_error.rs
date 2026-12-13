use std::io;

use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

#[derive(Debug, Error)]
pub enum Qwen4HostNgramTableError {
    #[error("PLE n-gram table byte size overflows usize")]
    ByteSizeOverflow,
    #[error("PLE n-gram checkpoint tensor `{name}` cannot be read")]
    CheckpointTensorUnreadable {
        name: String,
        #[source]
        source: Box<SafetensorsCheckpointError>,
    },
    #[error("CUDA driver operation for PLE host n-gram table failed")]
    CudaDriver(#[source] CudaDriverError),
    #[error("PLE n-gram shard list must not be empty")]
    EmptyShardList,
    #[error(
        "PLE n-gram shard `{name}` contains FP8 E4M3 NaN byte {byte:#04x} at offset {byte_offset}"
    )]
    Fp8NanInShard {
        name: String,
        byte_offset: usize,
        byte: u8,
    },
    #[error("PLE n-gram row index {row_index} exceeds table row count {row_count}")]
    RowIndexOutOfBounds { row_index: u64, row_count: u64 },
    #[error(
        "PLE n-gram shard `{name}` has byte length {byte_length}, not a non-zero multiple of row width {row_byte_width}"
    )]
    ShardByteLengthInvalid {
        name: String,
        byte_length: u64,
        row_byte_width: usize,
    },
    #[error("PLE n-gram shard `{name}` must have dtype F8_E4M3")]
    ShardDtypeNotFp8E4m3 { name: String },
    #[error(
        "PLE n-gram step token count {token_count} exceeds staging capacity {max_tokens_per_step}"
    )]
    StepTokenCountExceedsCapacity {
        token_count: usize,
        max_tokens_per_step: usize,
    },
    #[error("PLE n-gram weight scale tensor `{name}` must hold one finite positive f32")]
    WeightScaleInvalid { name: String },
    #[error("PLE n-gram worker thread could not be spawned")]
    WorkerThreadSpawnFailed(#[source] io::Error),
}
