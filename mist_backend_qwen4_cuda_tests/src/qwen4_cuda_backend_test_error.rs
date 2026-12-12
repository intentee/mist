use std::io;

use thiserror::Error;

use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_shard_writer::safetensors_shard_writer_error::SafetensorsShardWriterError;

/// Error returned by synthetic Qwen4 CUDA backend test fixtures.
#[derive(Debug, Error)]
pub enum Qwen4CudaBackendTestError {
    #[error("Qwen4 CUDA backend operation failed")]
    Backend(#[source] Box<Qwen4CudaBackendError>),
    #[error("synthetic checkpoint validation failed")]
    Checkpoint(#[source] SafetensorsCheckpointError),
    #[error("CUDA driver operation failed")]
    CudaDriver(#[source] CudaDriverError),
    #[error("kernel families operation failed")]
    KernelFamilies(#[source] KernelFamiliesError),
    #[error("synthetic safetensors shard write failed")]
    ShardWriter(#[source] SafetensorsShardWriterError),
    #[error("temporary checkpoint directory creation failed")]
    TempDir(#[source] io::Error),
}
