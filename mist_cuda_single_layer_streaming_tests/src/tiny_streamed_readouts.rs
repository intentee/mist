use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_layer_by_layer_quantization_tests::constants::TINY_QUANTIZATION_MEMORY_BUDGET_BYTES;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_single_layer_streaming::cuda_activation_store_of_requests::CudaActivationStoreOfRequests;
use mist_cuda_single_layer_streaming::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use mist_cuda_single_layer_streaming::cuda_single_layer_pass::CudaSingleLayerPass;
use mist_cuda_single_layer_streaming::cuda_single_layer_requests::CudaSingleLayerRequests;
use mist_cuda_single_layer_streaming::cuda_single_layer_runner::CudaSingleLayerRunner;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::cuda_single_layer_streaming_tests_error::CudaSingleLayerStreamingTestsError;

/// # Errors
///
/// Returns the [`CudaSingleLayerStreamingTestsError`] of a tiny source, device or stream that cannot be set up or run.
pub fn tiny_streamed_readouts(
    requests: &[DecisionRowsRequest],
) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingTestsError> {
    let source = TinyQuantizationSource::written()
        .map_err(CudaSingleLayerStreamingTestsError::SourceNotWritten)?;

    tiny_streamed_readouts_of_checkpoint(&source.architecture, &source.checkpoint, requests)
}

/// # Errors
///
/// Returns the [`CudaSingleLayerStreamingTestsError`] of an architecture without a decoder layout and tensor schemas, or of a device, activation store or layer that cannot be set up or run.
pub fn tiny_streamed_readouts_of_checkpoint(
    architecture: &dyn ModelArchitecture,
    checkpoint: &ValidatedSafetensorsCheckpoint,
    requests: &[DecisionRowsRequest],
) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingTestsError> {
    let variant = TinyQuantizationTarget::default();
    let DecoderLayoutAndTensorSchemas { decoder_layout, .. } = architecture
        .decoder_layout_and_tensor_schemas()
        .map_err(CudaSingleLayerStreamingTestsError::LayoutAndSchemasNotDerivable)?;
    let step_capacity =
        CudaBackendStepCapacity::of_max_context_tokens(variant.max_context_tokens())
            .map_err(CudaSingleLayerStreamingTestsError::StepCapacityNotDerived)?;
    let whole_model_bytes_per_kv_page =
        ReservedCudaBackend::whole_model_bytes_per_kv_page(&decoder_layout, step_capacity.device)
            .map_err(CudaSingleLayerStreamingTestsError::WholeModelKvPageNotSized)?;
    let kernels = CudaDevice::open(0)
        .map_err(CudaSingleLayerStreamingTestsError::DeviceNotOpened)
        .and_then(|device| {
            KernelFamilies::load(device)
                .map_err(CudaSingleLayerStreamingTestsError::KernelsNotLoaded)
        })?;
    let CudaActivationStoreOfRequests {
        store,
        store_row_requests,
    } = CudaActivationStoreOfRequests::gathered(
        &kernels,
        &decoder_layout.embedding,
        checkpoint,
        requests,
    )
    .map_err(CudaSingleLayerStreamingTestsError::ActivationStoreNotGathered)?;
    let single_layer_memory_budget_bytes = u64::try_from(store.rows.byte_count)
        .ok()
        .and_then(|store_byte_count| {
            TINY_QUANTIZATION_MEMORY_BUDGET_BYTES.checked_sub(store_byte_count)
        })
        .ok_or(CudaSingleLayerStreamingTestsError::MemoryBudgetCannotHoldActivationStore)?;
    let mut runner = CudaSingleLayerRunner::new(
        &variant,
        single_layer_memory_budget_bytes,
        store.row_count,
        step_capacity,
        checkpoint.tensors.keys().cloned().collect(),
    );
    let mut store_row_request_set = CudaSingleLayerRequests::new(&store_row_requests);
    let mut advancing_pass = CudaSingleLayerPass::new(
        CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
            activation_store_and_kv_page_size: store
                .with_whole_model_kv_page_size(whole_model_bytes_per_kv_page),
        },
        &mut store_row_request_set,
    );

    (0_usize..)
        .map_while(|layer_index| decoder_layout.single_layer(layer_index, store.row_count))
        .enumerate()
        .try_fold(
            CudaDecisionRowReadouts {
                kernels,
                readout_vectors_of_each_request: Vec::new(),
            },
            |CudaDecisionRowReadouts { kernels, .. }, (layer_index, single_layer_layout)| {
                runner
                    .run(
                        kernels,
                        &single_layer_layout,
                        checkpoint,
                        &mut advancing_pass,
                        &mut [],
                    )
                    .map_err(
                        |source| CudaSingleLayerStreamingTestsError::LayerNotStreamed {
                            layer_index,
                            source,
                        },
                    )
            },
        )
        .and_then(|readouts| {
            runner
                .released(readouts.kernels.device())
                .map_err(CudaSingleLayerStreamingTestsError::SingleLayerArenaNotReleased)
                .map(|()| readouts)
        })
        .and_then(|readouts| {
            store
                .released(readouts.kernels.device())
                .map_err(CudaSingleLayerStreamingTestsError::ActivationStoreNotReleased)
                .map(|()| readouts)
        })
}
