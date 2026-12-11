use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_generation_http_server::cuda_generation_server_error::CudaGenerationServerError;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
use mist_cuda_opened_device_with_kernels::cuda_serving_device_error::CudaServingDeviceError;
use mist_decoder_layout_fixtures::decoder_layout_fixtures_error::DecoderLayoutFixturesError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum CudaBackendTestsError {
    #[error("the tiny synthetic shard does not hold the tensors of its decoder")]
    CheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the tiny CUDA backend cannot be closed")]
    BackendNotClosed(#[source] CudaBackendError),
    #[error("the tiny CUDA backend cannot be loaded")]
    BackendNotLoaded(#[source] CudaBackendError),
    #[error("the tiny capacity plan's KV page count is zero or exceeds 32-bit page indices")]
    CacheCapacityNotDerived(#[source] CudaBackendError),
    #[error("the device memory of a CUDA backend cannot be reserved")]
    BackendMemoryNotReserved(#[source] CudaBackendError),
    #[error("the step capacity of the tiny backend cannot be derived")]
    StepCapacityNotDerived(#[source] CudaBackendError),
    #[error("the tiny decoder's layout and tensor schemas cannot be derived")]
    LayoutAndSchemasNotDerivable(#[source] DecoderLayoutFixturesError),
    #[error("the embedding width of the tiny decoder does not fit usize")]
    EmbeddingWidthExceedsUsize(#[source] std::num::TryFromIntError),
    #[error("the device cannot be opened")]
    DeviceNotOpened(#[source] CudaDriverError),
    #[error("the kernels cannot be loaded")]
    KernelsNotLoaded(#[source] KernelFamiliesError),
    #[error("the tiny synthetic shard cannot be generated")]
    ShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the tiny synthetic shard cannot be written")]
    ShardNotWritten(#[source] WrittenShardError),
    #[error("a recurrent state page of a tiny sequence slot does not fit 32 bits")]
    RecurrentStatePageExceedsU32(#[source] std::num::TryFromIntError),
    #[error("the serving device cannot be opened")]
    ServingDeviceNotOpened(#[source] CudaServingDeviceError),
    #[error("the tiny CUDA generation server cannot be started")]
    GenerationServerNotStarted(#[source] CudaGenerationServerError),
}
