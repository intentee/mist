use mist_backend_cuda_tests::rtx5090_planned_cuda_backend::rtx5090_planned_cuda_backend;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn decision2_kai_0_6b_cuda_plan_holds_256_batch_rows() {
    assert_eq!(
        rtx5090_planned_cuda_backend(
            &Decision2Kai0_6b::default(),
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
        )
        .unwrap()
        .capacity_plan,
        CapacityPlan {
            bytes_per_kv_page: 7_340_032,
            kv_page_count: 3_874,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 128,
            kv_pages_per_recurrent_state: 0,
            served_context_tokens: 8_192,
        }
    );
}
