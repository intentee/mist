use std::num::NonZeroU32;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::constants::TINY_MAX_CONTEXT_TOKENS;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_single_layer_backend::tiny_single_layer_backend;
use mist_backend_cuda_tests::tiny_synthetic_shard::TinySyntheticShard;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn a_single_layer_backend_repurposed_for_serving_is_rejected() {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let decoder_layout_and_tensor_schemas = architecture
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap();
    let shard = WrittenShard::write(
        &TinySyntheticShard::calibrated_to_unit_activation_absmax()
            .contents_of(&decoder_layout_and_tensor_schemas)
            .unwrap(),
    )
    .unwrap();
    let model_weights = CudaModelWeights {
        decoder_layout: decoder_layout_and_tensor_schemas.decoder_layout.clone(),
        checkpoint: ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &decoder_layout_and_tensor_schemas.tensor_schemas,
            &[shard.path],
        )
        .unwrap(),
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let activation_row_count = NonZeroU32::new(8).unwrap();
    let store = kernels
        .device()
        .allocate_memory(usize::try_from(architecture.hidden_size).unwrap() * 2 * 8)
        .unwrap();
    let activation_store_and_kv_page_size = CudaActivationStoreAndKvPageSize {
        activation_store: *store,
        whole_model_bytes_per_kv_page: ReservedCudaBackend::whole_model_bytes_per_kv_page(
            &model_weights.decoder_layout,
            CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS)
                .unwrap()
                .device,
        )
        .unwrap(),
    };
    let backend = tiny_single_layer_backend(
        kernels,
        &model_weights,
        0,
        activation_row_count,
        CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
            activation_store_and_kv_page_size,
        },
    )
    .unwrap();

    assert!(matches!(
        backend.repurposed_with_rebuilt_forward_pass_launches(CudaForwardPassPurpose::Serving),
        Err(CudaBackendError::ForwardPassPurposeNeedsOtherLayoutScope {
            loaded_layout_scope: CudaLayoutScope::SingleLayer(loaded_placement),
            needed_layout_scope: CudaLayoutScope::WholeModel,
        }) if loaded_placement == activation_store_and_kv_page_size
    ));
}
