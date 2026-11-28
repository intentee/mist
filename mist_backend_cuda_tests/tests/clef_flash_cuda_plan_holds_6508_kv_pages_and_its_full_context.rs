use mist_backend_cuda_tests::rtx5090_planned_cuda_backend::rtx5090_planned_cuda_backend;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn clef_flash_cuda_plan_holds_6508_kv_pages_and_its_full_context() {
    let variant = ClefFlash::default();

    assert_eq!(
        rtx5090_planned_cuda_backend(
            &variant,
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::Program(variant.head_layout().readout_program().unwrap()),
        )
        .unwrap()
        .capacity_plan,
        CapacityPlan {
            bytes_per_kv_page: 2_097_152,
            kv_page_count: 6_508,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 256,
            kv_pages_per_recurrent_state: 26,
            served_context_tokens: 16_384,
        }
    );
}
