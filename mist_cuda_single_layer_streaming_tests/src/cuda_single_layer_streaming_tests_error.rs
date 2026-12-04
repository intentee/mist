use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_shard_quantization_tests::cuda_shard_quantization_tests_error::CudaShardQuantizationTestsError;
use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;

#[derive(Debug, Error)]
pub enum CudaSingleLayerStreamingTestsError {
    #[error("the device cannot be opened")]
    DeviceNotOpened(#[source] CudaDriverError),
    #[error("the kernels cannot be loaded")]
    KernelsNotLoaded(#[source] CudaKernelsError),
    #[error("the tiny source architecture has no decoder layout")]
    SourceDecoderLayoutNotDerivable,
    #[error("the tiny source checkpoint cannot be written")]
    SourceNotWritten(#[source] CudaShardQuantizationTestsError),
    #[error("the decision rows of the tiny source cannot be streamed")]
    StreamFailed(#[source] CudaSingleLayerStreamingError),
}
