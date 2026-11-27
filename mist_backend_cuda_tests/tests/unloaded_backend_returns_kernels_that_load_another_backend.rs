use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

#[test]
fn unloaded_backend_returns_kernels_that_load_another_backend() {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let backend = tiny_cuda_backend(
        &architecture,
        8,
        3,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = backend.profile();
    let shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&architecture)
            .unwrap(),
    )
    .unwrap();

    let weights = CudaModelWeights::of_architecture(
        &architecture,
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(&architecture, &[shard.path])
            .unwrap(),
    )
    .unwrap();
    let reserved_backend = ReservedCudaBackend::reserve(
        backend.unload().unwrap(),
        &weights.decoder_layout,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        Rtx5090.memory_budget_bytes(),
        128,
    )
    .unwrap();

    assert_eq!(
        CudaBackend::load(
            reserved_backend,
            &weights,
            &CapacityPlan {
                bytes_per_kv_page: 8192,
                kv_page_count: 8,
                state_slot_count: 3,
                max_kv_pages_per_sequence: 2,
                kv_pages_per_state_snapshot: 1,
            },
            Arc::new(AllowedTokenIdSet {
                bit_words: Vec::new(),
            }),
        )
        .unwrap()
        .profile(),
        profile
    );
}
