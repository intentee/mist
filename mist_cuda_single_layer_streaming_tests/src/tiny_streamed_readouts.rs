use std::sync::atomic::AtomicBool;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_shard_quantization_tests::constants::TINY_QUANTIZATION_MEMORY_BUDGET_BYTES;
use mist_cuda_shard_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_shard_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_single_layer_streaming::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use mist_cuda_single_layer_streaming::cuda_streamed_decision_rows::CudaStreamedDecisionRows;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_model_architecture::model_architecture::ModelArchitecture;

use crate::cuda_single_layer_streaming_tests_error::CudaSingleLayerStreamingTestsError;

/// # Errors
///
/// Returns the [`CudaSingleLayerStreamingTestsError`] of a tiny source, device or stream that cannot be set up or run.
pub fn tiny_streamed_readouts(
    requests: &[DecisionRowsRequest],
    interrupted: &AtomicBool,
) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingTestsError> {
    let source = TinyQuantizationSource::written()
        .map_err(CudaSingleLayerStreamingTestsError::SourceNotWritten)?;
    let decoder_layout = source
        .architecture
        .checked_decoder_layout()
        .ok_or(CudaSingleLayerStreamingTestsError::SourceDecoderLayoutNotDerivable)?;
    let kernels = CudaDevice::open(0)
        .map_err(CudaSingleLayerStreamingTestsError::DeviceNotOpened)
        .and_then(|device| {
            CudaKernels::load(device).map_err(CudaSingleLayerStreamingTestsError::KernelsNotLoaded)
        })?;

    CudaStreamedDecisionRows {
        variant: &TinyQuantizationTarget::default(),
        decoder_layout: &decoder_layout,
        checkpoint: &source.checkpoint,
        requests,
        memory_budget_bytes: TINY_QUANTIZATION_MEMORY_BUDGET_BYTES,
        interrupted,
    }
    .readouts(kernels)
    .map_err(CudaSingleLayerStreamingTestsError::StreamFailed)
}
