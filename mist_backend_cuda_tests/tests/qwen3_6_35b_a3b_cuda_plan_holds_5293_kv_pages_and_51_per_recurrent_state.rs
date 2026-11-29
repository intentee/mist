use mist_backend_cuda_tests::rtx5090_planned_cuda_backend::rtx5090_planned_cuda_backend;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn qwen3_6_35b_a3b_cuda_plan_holds_5293_kv_pages_and_51_per_recurrent_state() {
    assert_eq!(
        rtx5090_planned_cuda_backend(
            &Qwen3_6_35bA3b::default(),
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
        )
        .unwrap()
        .capacity_plan,
        CapacityPlan {
            bytes_per_kv_page: 1_310_720,
            kv_page_count: 5_293,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 4096,
            kv_pages_per_recurrent_state: 51,
            served_context_tokens: 262_144,
        }
    );
}
