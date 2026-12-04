use std::sync::atomic::AtomicBool;

use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_shard_quantization_tests::constants::TINY_QUANTIZATION_MEMORY_BUDGET_BYTES;
use mist_cuda_shard_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_shard_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_single_layer_streaming::cuda_activation_store_of_requests::CudaActivationStoreOfRequests;
use mist_cuda_single_layer_streaming::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use mist_cuda_single_layer_streaming::cuda_streamed_decision_rows::CudaStreamedDecisionRows;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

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

    tiny_streamed_readouts_of_checkpoint(
        &source.architecture,
        &source.checkpoint,
        requests,
        interrupted,
    )
}

/// # Errors
///
/// Returns the [`CudaSingleLayerStreamingTestsError`] of an architecture without a decoder layout, or of a device or stream that cannot be set up or run.
pub fn tiny_streamed_readouts_of_checkpoint(
    architecture: &dyn ModelArchitecture,
    checkpoint: &ValidatedSafetensorsCheckpoint,
    requests: &[DecisionRowsRequest],
    interrupted: &AtomicBool,
) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingTestsError> {
    let variant = TinyQuantizationTarget::default();
    let decoder_layout = architecture
        .checked_decoder_layout()
        .ok_or(CudaSingleLayerStreamingTestsError::DecoderLayoutNotDerivable)?;
    let whole_model_bytes_per_kv_page = ReservedCudaBackend::whole_model_bytes_per_kv_page(
        &decoder_layout,
        variant.max_context_tokens(),
    )
    .map_err(CudaSingleLayerStreamingTestsError::WholeModelKvPageNotSized)?;
    let kernels = CudaDevice::open(0)
        .map_err(CudaSingleLayerStreamingTestsError::DeviceNotOpened)
        .and_then(|device| {
            CudaKernels::load(device).map_err(CudaSingleLayerStreamingTestsError::KernelsNotLoaded)
        })?;
    let CudaActivationStoreOfRequests {
        store,
        requests: store_row_requests,
    } = CudaActivationStoreOfRequests::gathered(
        &kernels,
        &decoder_layout.embedding,
        checkpoint,
        requests,
    )
    .map_err(CudaSingleLayerStreamingTestsError::StreamFailed)?;

    CudaStreamedDecisionRows {
        variant: &variant,
        decoder_layout: &decoder_layout,
        checkpoint,
        store: &store,
        requests: &store_row_requests,
        whole_model_bytes_per_kv_page,
        memory_budget_bytes: TINY_QUANTIZATION_MEMORY_BUDGET_BYTES,
        interrupted,
    }
    .readouts(kernels)
    .and_then(|readouts| store.released(readouts.kernels.device()).map(|()| readouts))
    .map_err(CudaSingleLayerStreamingTestsError::StreamFailed)
}
