use std::collections::BTreeSet;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::constants::TINY_MAX_CONTEXT_TOKENS;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_decoder;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_kv_page_count::tiny_kv_page_count;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_weight_upload_encodings::weight_upload_encodings::WeightUploadEncodings;

#[test]
fn unloaded_backend_returns_kernels_that_load_another_backend() {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let decoder_layout_and_tensor_schemas = architecture
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap();
    let backend = tiny_cuda_backend_of_decoder(
        &decoder_layout_and_tensor_schemas,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = backend.profile();
    let shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&decoder_layout_and_tensor_schemas.tensor_schemas)
            .unwrap(),
    )
    .unwrap();

    let weights = CudaModelWeights {
        decoder_layout: decoder_layout_and_tensor_schemas.decoder_layout.clone(),
        checkpoint: ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &decoder_layout_and_tensor_schemas.tensor_schemas,
            &[shard.path],
        )
        .unwrap(),
    };
    let reserved_backend = ReservedCudaBackend::reserve(
        backend.unload().unwrap(),
        &weights.decoder_layout,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        Rtx5090.memory_budget_bytes(),
        &CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS).unwrap(),
        CudaForwardPassPurpose::Serving,
    )
    .unwrap();

    assert_eq!(
        CudaBackend::load(
            reserved_backend,
            &weights.checkpoint,
            CudaBackend::cache_capacity_of_plan(&CapacityPlan {
                bytes_per_kv_page: profile.memory_footprint.bytes_per_kv_page.get(),
                kv_page_count: tiny_kv_page_count(&profile),
                batch_row_capacity: profile.batch_row_capacity,
                kv_pages_per_recurrent_state: profile.kv_pages_per_recurrent_state,
                max_kv_pages_per_sequence: profile.max_kv_pages_per_sequence,
                served_context_tokens: 128,
            })
            .unwrap(),
            Arc::new(AllowedTokenIdSet {
                bit_words: Vec::new(),
            }),
            &mut WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(
                BTreeSet::new()
            ),
        )
        .unwrap()
        .profile(),
        profile
    );
}
