use mist_backend_cuda_tests::rtx5090_planned_cuda_backend::rtx5090_planned_cuda_backend;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn qwen3_5_0_8b_cuda_plan_holds_35706_kv_pages_and_29_per_recurrent_state() {
    assert_eq!(
        rtx5090_planned_cuda_backend(
            &Qwen3_5_0_8b::default(),
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
        )
        .unwrap()
        .capacity_plan,
        CapacityPlan {
            bytes_per_kv_page: 786_432,
            kv_page_count: 35_706,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 4096,
            kv_pages_per_recurrent_state: 29,
            served_context_tokens: 262_144,
        }
    );
}
