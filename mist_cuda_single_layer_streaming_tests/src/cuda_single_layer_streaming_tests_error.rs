use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
use mist_cuda_layer_by_layer_quantization_tests::cuda_shard_quantization_tests_error::CudaShardQuantizationTestsError;
use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use mist_model_architecture::model_architecture_error::ModelArchitectureError;

#[derive(Debug, Error)]
pub enum CudaSingleLayerStreamingTestsError {
    #[error("the activation store cannot be gathered from the embedding")]
    ActivationStoreNotGathered(#[source] CudaSingleLayerStreamingError),
    #[error("the device does not release the activation store")]
    ActivationStoreNotReleased(#[source] CudaSingleLayerStreamingError),
    #[error("the device does not release the arena the single-layer backends shared")]
    SingleLayerArenaNotReleased(#[source] CudaSingleLayerStreamingError),
    #[error("the tiny memory budget cannot hold the activation store")]
    MemoryBudgetCannotHoldActivationStore,
    #[error("the device cannot be opened")]
    DeviceNotOpened(#[source] CudaDriverError),
    #[error("the kernels cannot be loaded")]
    KernelsNotLoaded(#[source] KernelFamiliesError),
    #[error("the tiny architecture's decoder layout and tensor schemas cannot be derived")]
    LayoutAndSchemasNotDerivable(#[source] ModelArchitectureError),
    #[error("the decision rows cannot be streamed through layer {layer_index}")]
    LayerNotStreamed {
        layer_index: usize,
        #[source]
        source: CudaSingleLayerStreamingError,
    },
    #[error("the step capacity of the tiny target cannot be derived")]
    StepCapacityNotDerived(#[source] CudaBackendError),
    #[error("the tiny source checkpoint cannot be written")]
    SourceNotWritten(#[source] CudaShardQuantizationTestsError),
    #[error("the whole model's KV page cannot be sized")]
    WholeModelKvPageNotSized(#[source] CudaBackendError),
}
