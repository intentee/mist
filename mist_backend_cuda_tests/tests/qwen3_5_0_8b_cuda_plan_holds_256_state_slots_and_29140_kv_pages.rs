use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn qwen3_5_0_8b_cuda_plan_holds_256_state_slots_and_29140_kv_pages() {
    let variant = Qwen3_5_0_8b::default();

    assert_eq!(
        CapacityPlan::with_most_state_slots(
            &variant,
            &Rtx5090,
            &CudaBackend::backend_profile(
                &variant.architecture,
                &variant.architecture.checked_decoder_layout().unwrap(),
                variant.max_context_tokens()
            )
            .unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 786_432,
            kv_page_count: 29_140,
            state_slot_count: 256,
            max_kv_pages_per_sequence: 4096,
            kv_pages_per_state_snapshot: 26,
        }
    );
}
