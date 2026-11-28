use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum CudaBackendTestsError {
    #[error("the tiny synthetic shard does not hold the tensors of its architecture")]
    CheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the tiny model's weights cannot be described to the backend")]
    ModelWeightsNotDescribable(#[source] CudaBackendError),
    #[error("the tiny CUDA backend cannot be closed")]
    BackendNotClosed(#[source] CudaBackendError),
    #[error("the tiny CUDA backend cannot be loaded")]
    BackendNotLoaded(#[source] CudaBackendError),
    #[error("the device memory of a CUDA backend cannot be reserved")]
    BackendMemoryNotReserved(#[source] CudaBackendError),
    #[error("the capacity of a CUDA backend cannot be planned")]
    BackendCapacityNotPlanned(#[source] CudaBackendError),
    #[error("the architecture of {served_model_id} has no decoder layout")]
    ModelDecoderLayoutNotDerivable { served_model_id: &'static str },
    #[error("the tiny architecture has no decoder layout")]
    DecoderLayoutNotDerivable,
    #[error("the embedding width of the tiny architecture does not fit usize")]
    EmbeddingWidthExceedsUsize(#[source] std::num::TryFromIntError),
    #[error("the device cannot be opened")]
    DeviceNotOpened(#[source] CudaDriverError),
    #[error("the NVFP4 global scale of the tiny model is not one F32")]
    Nvfp4GlobalScaleNotSingleF32(#[source] std::array::TryFromSliceError),
    #[error("an NVFP4 weight of the tiny model cannot be decompressed")]
    Nvfp4WeightNotDecompressed,
    #[error("the kernels cannot be loaded")]
    KernelsNotLoaded(#[source] CudaKernelsError),
    #[error("the reference values of the tiny synthetic shard cannot be read")]
    ReferenceValuesNotRead(#[source] ReferenceTransformerError),
    #[error("the tiny synthetic shard cannot be generated")]
    ShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the tiny synthetic shard cannot be written")]
    ShardNotWritten(#[source] WrittenShardError),
    #[error("a step of the tiny CUDA backend cannot be run")]
    StepNotRun(#[source] CudaBackendError),
    #[error("a recurrent state page of a tiny sequence slot does not fit 32 bits")]
    RecurrentStatePageExceedsU32(#[source] std::num::TryFromIntError),
}
