use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
use mist_f64_transformer::reference_transformer_error::ReferenceTransformerError;
use mist_model_architecture::model_architecture_error::ModelArchitectureError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum CudaBackendTestsError {
    #[error("the tiny activation rows do not count a nonzero u32")]
    ActivationRowCountZeroOrExceedsU32,
    #[error("the device cannot allocate the activation store")]
    ActivationStoreNotAllocated(#[source] CudaDriverError),
    #[error("the device cannot free the activation store")]
    ActivationStoreNotFreed(#[source] CudaDriverError),
    #[error("the device cannot write the activation store")]
    ActivationStoreNotWritten(#[source] CudaDriverError),
    #[error("the tiny synthetic shard does not hold the tensors of its architecture")]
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
    #[error("the capacity of a CUDA backend cannot be planned")]
    BackendCapacityNotPlanned(#[source] CudaBackendError),
    #[error("the catalogued architecture's decoder layout and tensor schemas cannot be derived")]
    DecoderLayoutAndTensorSchemasNotDerivable(#[source] ModelArchitectureError),
    #[error("the tiny architecture's decoder layout and tensor schemas cannot be derived")]
    LayoutAndSchemasNotDerivable(#[source] ModelArchitectureError),
    #[error("the embedding width of the tiny architecture does not fit usize")]
    EmbeddingWidthExceedsUsize(#[source] std::num::TryFromIntError),
    #[error("the device cannot be opened")]
    DeviceNotOpened(#[source] CudaDriverError),
    #[error("the kernels cannot be loaded")]
    KernelsNotLoaded(#[source] KernelFamiliesError),
    #[error("the kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] KernelFamiliesError),
    #[error("the reference values of the tiny synthetic shard cannot be read")]
    ReferenceValuesNotRead(#[source] ReferenceTransformerError),
    #[error("the tiny synthetic shard cannot be generated")]
    ShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the embedding bytes of the tiny synthetic shard cannot be read")]
    EmbeddingBytesNotRead(#[source] SyntheticSafetensorsShardError),
    #[error("the tiny synthetic shard cannot be written")]
    ShardNotWritten(#[source] WrittenShardError),
    #[error("a step of the tiny CUDA backend cannot be run")]
    StepNotRun(#[source] CudaBackendError),
    #[error("the decoder layout has no LM head whose rows the logits project onto")]
    LmHeadNotInModel,
    #[error("layer {layer_index} lies outside the decoder")]
    LayerOutsideTheDecoder { layer_index: usize },
    #[error("the calibration statistics of {width} columns do not fit usize bytes")]
    StatisticsByteCountOverflow { width: std::num::NonZeroU32 },
    #[error("the device cannot allocate calibration statistics")]
    StatisticsNotAllocated(#[source] CudaDriverError),
    #[error("the device cannot free calibration statistics")]
    StatisticsNotFreed(#[source] CudaDriverError),
    #[error("the device cannot read calibration statistics")]
    StatisticsNotRead(#[source] CudaDriverError),
    #[error("the device cannot zero calibration statistics")]
    StatisticsNotZeroed(#[source] CudaDriverError),
    #[error("token id {token_id} lies past the embedding rows")]
    TokenIdPastTheEmbedding { token_id: u32 },
    #[error("a recurrent state page of a tiny sequence slot does not fit 32 bits")]
    RecurrentStatePageExceedsU32(#[source] std::num::TryFromIntError),
}
