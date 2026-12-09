use std::io;

use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
use mist_cuda_layer_by_layer_quantization::cuda_shard_quantization_error::CudaShardQuantizationError;
use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum CudaShardQuantizationTestsError {
    #[error("the activation store cannot be gathered")]
    ActivationStoreNotGathered(#[source] CudaSingleLayerStreamingError),
    #[error("the activation store cannot be released")]
    ActivationStoreNotReleased(#[source] CudaSingleLayerStreamingError),
    #[error("the device cannot be opened")]
    DeviceNotOpened(#[source] CudaDriverError),
    #[error("the kernels cannot be loaded")]
    KernelsNotLoaded(#[source] KernelFamiliesError),
    #[error("the kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] KernelFamiliesError),
    #[error("the output directory cannot be created")]
    OutputDirectoryNotCreated(#[source] io::Error),
    #[error("the output shard cannot be read")]
    OutputShardNotRead(#[source] io::Error),
    #[error("the tiny quantization plan cannot be derived")]
    PlanNotDerived(#[source] QuantizationPlanError),
    #[error("the step capacity of the tiny target cannot be derived")]
    StepCapacityNotDerived(#[source] CudaBackendError),
    #[error("the whole model's KV page cannot be sized")]
    WholeModelKvPageNotSized(#[source] CudaBackendError),
    #[error("the tiny model cannot be quantized")]
    QuantizationNotRun(#[source] CudaShardQuantizationError),
    #[error("the tiny source checkpoint does not validate")]
    SourceCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the tiny source shard cannot be edited")]
    SourceShardContentsNotEdited(#[source] SyntheticSafetensorsShardError),
    #[error("the tiny source architecture's decoder layout and tensor schemas cannot be derived")]
    SourceLayoutAndSchemasNotDerivable(#[source] Qwen3_5ArchitectureError),
    #[error("the tiny source shard cannot be generated")]
    SourceShardContentsNotGenerated(#[source] CudaBackendTestsError),
    #[error("the tiny source shard cannot be written")]
    SourceShardNotWritten(#[source] WrittenShardError),
}
